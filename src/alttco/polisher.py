"""Stage 2 1-Frame (60 Hz) Evolutionary TAS Polisher.

Mutates the top winning (or highest-progress) JSON input timeline directly at
1-frame resolution across parallel headless multi-agent Godot workers and
verifies every new PB from frame 0 in a clean single-player global-Input run.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import random
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from rich.console import Console

from .config import (
    CPU_COUNT,
    DEFAULT_PRESET,
    get_dashboard_config_path,
    get_runs_dir,
    get_runs_index_path,
    get_segment_seeds_path,
    resolve_num_workers,
)
from .curator import RunCurator
from .ipc import GodotWorker
from .level_inspector import LevelMap
from .replay import _atomic_write_json, load_index, load_replay, rle_decode, rle_encode


def detect_stall_loops(
    state_trace: list[tuple[float, float, bool, bool, float]],
    min_gap_frames: int = 30,
    pos_tol: float = 12.0,
    max_loops: int = 32,
) -> list[tuple[int, int]]:
    """Detect state-revisit loops (falls/stalls) in a per-frame state trace.

    Each trace entry is (x, y, on_floor, is_frozen, freeze_time_left).
    Returns up to `max_loops` deduplicated (f1, f2) pairs sorted longest-first.
    """
    n = len(state_trace)
    if n < min_gap_frames + 2:
        return []
    inv_tol = 1.0 / max(1.0, float(pos_tol))
    # Keep earliest occurrences per bucket (stride 2 frames for speed)
    buckets: dict[tuple[int, int, bool, bool], list[int]] = {}
    raw_loops: list[tuple[int, int]] = []
    for f2 in range(0, n, 2):
        x2, y2, fl2, fr2, ft2 = state_trace[f2]
        bx = int(round(x2 * inv_tol))
        by = int(round(y2 * inv_tol))
        best_f1: int | None = None
        for dbx in (-1, 0, 1):
            for dby in (-1, 0, 1):
                cands = buckets.get((bx + dbx, by + dby, fl2, fr2))
                if not cands:
                    continue
                for f1 in cands:
                    if f2 - f1 < min_gap_frames:
                        break
                    x1, y1, _fl1, _fr1, ft1 = state_trace[f1]
                    ft_ok = (abs(ft1 - ft2) <= 2.0) if fr2 else True
                    if (
                        abs(x1 - x2) <= pos_tol
                        and abs(y1 - y2) <= pos_tol
                        and ft_ok
                    ):
                        if best_f1 is None or f1 < best_f1:
                            best_f1 = f1
                        break
        if best_f1 is not None:
            raw_loops.append((best_f1, f2))
        bkey = (bx, by, fl2, fr2)
        blist = buckets.setdefault(bkey, [])
        if len(blist) < 12 and (not blist or (f2 - blist[-1]) >= 16):
            blist.append(f2)

    if not raw_loops:
        return []
    raw_loops.sort(key=lambda pair: -(pair[1] - pair[0]))
    deduped: list[tuple[int, int]] = []
    for f1, f2 in raw_loops:
        overlaps = False
        for d1, d2 in deduped:
            inter = max(0, min(f2, d2) - max(f1, d1))
            if inter > 0.65 * min(f2 - f1, d2 - d1):
                overlaps = True
                break
        if not overlaps:
            deduped.append((f1, f2))
            if len(deduped) >= max_loops:
                break
    return deduped


def build_big_loop_sweep_candidates(
    base_actions: list[int],
    loop_candidates: list[tuple[int, int]],
    min_loop_frames: int = 90,
    top_loops: int = 3,
    max_candidates: int = 60,
) -> list[list[int]]:
    """Build deterministic Gen-0 sweep candidates excising the longest detected stall loops."""
    n = len(base_actions)
    if n < 20 or not loop_candidates:
        return []
    big_loops = [
        (f1, f2) for f1, f2 in sorted(loop_candidates, key=lambda p: -(p[1] - p[0]))
        if (f2 - f1) >= min_loop_frames
    ][:top_loops]
    if not big_loops:
        return []
    offsets = [
        (0, 0), (-2, 0), (2, 0), (0, -2), (0, 2),
        (-4, 0), (4, 0), (0, -4), (0, 4),
        (-6, 0), (6, 0), (0, -6), (0, 6),
        (-2, -2), (2, 2), (-4, -4), (4, 4),
        (-4, 2), (4, -2), (-2, 4), (2, -4),
    ]
    out: list[list[int]] = []
    seen: set[tuple[int, int]] = set()
    for f1, f2 in big_loops:
        for d1, d2 in offsets:
            lo = max(0, min(n - 1, f1 + d1))
            hi = max(0, min(n, f2 + d2))
            if hi <= lo + 10 or (n - (hi - lo)) < 10:
                continue
            if (lo, hi) in seen:
                continue
            seen.add((lo, hi))
            cand = base_actions[:lo] + base_actions[hi:]
            out.append(cand)
            if len(out) >= max_candidates:
                return out
    return out


def _mutate_actions(
    base: list[int],
    rng: random.Random,
    loop_candidates: list[tuple[int, int]] | None = None,
) -> list[int]:
    """Apply TAS-grade 1-frame mutation operators (plus loop/stall excision when detected)."""
    if not base:
        return [rng.randint(0, 7) for _ in range(120)]
    arr = list(base)
    n = len(arr)
    if loop_candidates and rng.random() < 0.35:
        op = "stall_excision"
    else:
        op = rng.choice(["trim", "shift_edge", "window_reroll", "socd_micro", "dup_frame"])

    if op == "stall_excision" and loop_candidates:
        weights = [max(1.0, float(f2 - f1)) ** 2 for f1, f2 in loop_candidates]
        f1, f2 = rng.choices(loop_candidates, weights=weights, k=1)[0]
        d1 = rng.randint(-8, 8)
        d2 = rng.randint(-8, 8)
        lo = max(0, min(n - 1, f1 + d1))
        hi = max(0, min(n, f2 + d2))
        if hi > lo + 10 and (n - (hi - lo)) >= 10:
            del arr[lo:hi]
        return arr

    if op == "trim" and n > 20:
        # Segment trim: delete 1-5 frames
        k = rng.randint(1, min(5, n // 4))
        start = rng.randint(0, n - k)
        del arr[start : start + k]

    elif op == "shift_edge" and n > 6:
        # Shift a jump-hold / release / freeze-timing edge by +-1..5 frames
        edges = [i for i in range(1, n) if arr[i] != arr[i - 1]]
        if edges:
            e = rng.choice(edges)
            shift = rng.randint(1, 5)
            direction = rng.choice([-1, 1])
            new_val = arr[e] if direction < 0 else arr[e - 1]
            lo = max(0, e - shift) if direction < 0 else e
            hi = e if direction < 0 else min(n, e + shift)
            for i in range(lo, hi):
                arr[i] = new_val
        else:
            pos = rng.randint(0, n - 1)
            arr[pos] ^= 4

    elif op == "window_reroll" and n > 10:
        # Local window re-roll (5-20 frames around springs/ledges/water blocks)
        win = rng.randint(5, min(20, n))
        start = rng.randint(0, n - win)
        mode = rng.choice(["random_hold", "bias_right_jump", "bias_left_jump", "flip_jump"])
        if mode == "random_hold":
            i = start
            while i < start + win:
                m = rng.randint(0, 7)
                d = rng.randint(1, min(8, start + win - i))
                for j in range(i, i + d):
                    arr[j] = m
                i += d
        elif mode == "bias_right_jump":
            for i in range(start, start + win):
                arr[i] = rng.choice([2, 6, 6, 2])
        elif mode == "bias_left_jump":
            for i in range(start, start + win):
                arr[i] = rng.choice([1, 5, 5, 1])
        else:
            for i in range(start, start + win):
                arr[i] ^= 4

    elif op == "socd_micro" and n > 4:
        # 1-3 frame SOCD or micro-button flip
        start = rng.randint(0, n - 1)
        length = rng.randint(1, min(3, n - start))
        bit = rng.choice([1, 2, 4])
        for i in range(start, start + length):
            arr[i] ^= bit

    elif op == "dup_frame":
        # Insert 1-4 frames (for timing alignment around freeze/spring cooldowns)
        pos = rng.randint(0, n - 1)
        k = rng.randint(1, 4)
        arr[pos:pos] = [arr[pos]] * k

    return arr


def _eval_batch_on_worker(
    worker: GodotWorker,
    candidates: list[list[int]],
    level_map: LevelMap,
    abort_after_frames: int | None = None,
    seed_prog_curve: list[float] | None = None,
    pace_margin_pct: float = 8.0,
    record_curve: bool = False,
    record_state_trace: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate len(candidates) == worker.num_agents replays in parallel from frame 0.

    Supports early-aborting candidates that exceed `abort_after_frames` (when polishing a
    completed run) or trail `seed_prog_curve[f]` by more than `pace_margin_pct` at 120-frame
    checkpoints, yielding 3-10x faster Stage 2 polishing on long replays.
    """
    n = worker.num_agents
    max_len = max((len(c) for c in candidates), default=0)
    if abort_after_frames is not None and abort_after_frames > 0:
        max_len = min(max_len, int(abort_after_frames))
    worker.reset(None)

    best_dist = [level_map.spawn_dist_px] * n
    best_prog = [0.0] * n
    best_prog_frame = [0] * n
    completed = [False] * n
    comp_frame: list[int | None] = [None] * n
    peak_speed = [0.0] * n
    done_flags = [False] * n
    frames_eval = 0
    curve0: list[float] = []
    state_trace0: list[tuple[float, float, bool, bool, float]] = []

    for f in range(max_len):
        acts = [
            (candidates[i][f] if (i < len(candidates) and f < len(candidates[i]) and not done_flags[i]) else 0)
            for i in range(n)
        ]
        states = worker.step(acts, repeat=1)
        frames_eval = f + 1
        all_done = True
        check_pace = (
            seed_prog_curve is not None
            and f > 0
            and (f % 120 == 0)
            and f < len(seed_prog_curve)
        )
        pace_floor = (seed_prog_curve[f] - pace_margin_pct) if check_pace and seed_prog_curve is not None else -1.0

        for i in range(n):
            if i >= len(candidates):
                continue
            if done_flags[i]:
                continue
            st = states[i]
            spd = math.hypot(st["vx"], st["vy"])
            if spd > peak_speed[i]:
                peak_speed[i] = spd
            if st["completed"] and not completed[i]:
                completed[i] = True
                comp_frame[i] = f + 1
                best_prog[i] = 100.0
                best_prog_frame[i] = f
                done_flags[i] = True
            elif not completed[i]:
                dpx, _, _ = level_map.query_dist_and_grad(st["x"], st["y"])
                if dpx < best_dist[i] - 1e-3:
                    best_dist[i] = dpx
                    best_prog[i] = level_map.progress_pct(dpx)
                    best_prog_frame[i] = f
                if check_pace and best_prog[i] < pace_floor:
                    done_flags[i] = True
            if f + 1 >= len(candidates[i]):
                done_flags[i] = True
            if not done_flags[i]:
                all_done = False
        if record_curve:
            curve0.append(best_prog[0])
        if record_state_trace and states:
            st0 = states[0]
            state_trace0.append(
                (
                    float(st0["x"]),
                    float(st0["y"]),
                    bool(st0["on_floor"]),
                    bool(st0["is_frozen"]),
                    float(st0.get("freeze_time_left", 0.0)),
                )
            )
        if all_done:
            break

    out: list[dict[str, Any]] = []
    for i in range(len(candidates)):
        item: dict[str, Any] = {
            "completed": completed[i],
            "completion_frames": comp_frame[i],
            "max_progress_pct": best_prog[i],
            "best_dist_px": best_dist[i],
            "peak_progress_frame": best_prog_frame[i],
            "peak_speed": peak_speed[i],
            "total_frames": len(candidates[i]),
            "frames_evaluated": frames_eval,
        }
        if record_curve and i == 0:
            item["prog_curve"] = curve0
        if record_state_trace and i == 0:
            item["state_trace"] = state_trace0
        out.append(item)
    return out


def _select_seed_replay(replay_path: Path | None) -> Path:
    if replay_path is not None:
        return Path(replay_path)
    idx = load_index(get_runs_index_path())
    runs = idx.get("runs", [])
    ai_runs = [r for r in runs if r.get("source") != "human" and "human" not in (r.get("tags") or [])]
    pool = ai_runs if ai_runs else runs
    if not pool:
        raise FileNotFoundError("No replays found in runs/index.json. Run `alttco train` first or pass --replay.")
    runs_sorted = sorted(
        pool,
        key=lambda r: (
            0 if r.get("completed") else 1,
            r.get("completion_frames") if r.get("completed") and r.get("completion_frames") is not None else 10**9,
            -float(r.get("max_progress_pct", 0.0)),
        ),
    )
    return get_runs_dir() / runs_sorted[0]["file"]


def _is_better(cand: dict[str, Any], best: dict[str, Any]) -> bool:
    if cand["completed"] and not best["completed"]:
        return True
    if not cand["completed"] and best["completed"]:
        return False
    if cand["completed"] and best["completed"]:
        return int(cand["completion_frames"]) < int(best["completion_frames"])
    # Both uncompleted: maximize progress, break ties by fewer frames to peak progress
    if cand["max_progress_pct"] > best["max_progress_pct"] + 0.05:
        return True
    if abs(cand["max_progress_pct"] - best["max_progress_pct"]) <= 0.05:
        return int(cand["peak_progress_frame"]) < int(best["peak_progress_frame"])
    return False


def _start_caffeinate() -> subprocess.Popen | None:
    try:
        return subprocess.Popen(
            ["caffeinate", "-i", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return None


def save_segment_seed_prefix(
    actions: list[int],
    tag: str,
    progress_pct: float,
    frames: int,
    max_per_band: int = 2,
    max_total: int = 20,
) -> Path:
    """Persist a faster Frame-0 prefix into segment_seeds.json for Stage 1 archive ingestion."""
    path = get_segment_seeds_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                items = [x for x in raw if isinstance(x, dict)]
        except Exception:
            items = []
    band = max(0, min(9, int(float(progress_pct) // 10.0)))
    items.append(
        {
            "band": band,
            "progress_pct": round(float(progress_pct), 2),
            "frames": int(frames),
            "tag": str(tag),
            "inputs_rle": rle_encode(actions),
            "saved_at": time.time(),
        }
    )
    by_band: dict[int, list[dict[str, Any]]] = {}
    for it in items:
        b = int(it.get("band", 0))
        by_band.setdefault(b, []).append(it)
    pruned: list[dict[str, Any]] = []
    for b in sorted(by_band.keys()):
        b_list = sorted(by_band[b], key=lambda x: (int(x.get("frames", 10**9)), -float(x.get("progress_pct", 0.0))))
        pruned.extend(b_list[:max_per_band])
    pruned.sort(key=lambda x: (int(x.get("band", 0)), int(x.get("frames", 10**9))))
    pruned = pruned[:max_total]
    _atomic_write_json(path, pruned)
    return path


def extract_segments(
    worker: GodotWorker,
    actions: list[int],
    level_map: LevelMap,
    band_step_pct: float = 10.0,
) -> list[dict[str, Any]]:
    """Replay `actions` from Frame 0 and capture save-state snapshots at each progress band boundary."""
    if not actions:
        return []
    st0 = worker.reset([0])[0]
    blob0 = worker.snapshot(0)
    boundaries: list[tuple[float, int, bytes, dict[str, Any]]] = [(0.0, 0, blob0, dict(st0))]
    next_pct = float(band_step_pct)
    last_st = dict(st0)
    last_frame = 0
    best_prog = 0.0

    for f, a in enumerate(actions):
        st = worker.step([int(a) & 7] * worker.num_agents, repeat=1)[0]
        last_st = dict(st)
        last_frame = f + 1
        dpx, _, _ = level_map.query_dist_and_grad(float(st["x"]), float(st["y"]))
        prog = 100.0 if st["completed"] else float(level_map.progress_pct(dpx))
        if prog > best_prog:
            best_prog = prog
        if prog >= next_pct and next_pct < 100.0:
            blob = worker.snapshot(0)
            boundaries.append((float(next_pct), last_frame, blob, dict(st)))
            while next_pct <= prog and next_pct < 100.0:
                next_pct += float(band_step_pct)
        if st["completed"]:
            break

    boundaries.append((float(best_prog), last_frame, b"", last_st))
    segments: list[dict[str, Any]] = []
    for i in range(len(boundaries) - 1):
        s_pct, f_start, start_blob, _s_st = boundaries[i]
        e_pct, f_end, _e_blob, e_st = boundaries[i + 1]
        seg_frames = f_end - f_start
        if seg_frames >= 60 and start_blob:
            segments.append(
                {
                    "band": max(0, min(9, int(s_pct // 10.0))),
                    "start_pct": round(s_pct, 2),
                    "end_pct": round(e_pct, 2),
                    "f_start": int(f_start),
                    "f_end": int(f_end),
                    "seg_frames": int(seg_frames),
                    "start_blob": start_blob,
                    "end_state": dict(e_st),
                }
            )
    return segments


def _eval_segment_batch_on_worker(
    worker: GodotWorker,
    start_blob: bytes,
    seg_cands: list[list[int]],
    level_map: LevelMap,
    target_pct: float,
    end_state: dict[str, Any],
    max_seg_frames: int,
) -> list[dict[str, Any]]:
    """Evaluate segment candidates directly from `start_blob` (~10x faster than Frame-0 replay)."""
    n = worker.num_agents
    for aid in range(n):
        worker.restore(aid, start_blob)
    ex = float(end_state.get("x", 0.0))
    ey = float(end_state.get("y", 0.0))
    e_floor = bool(end_state.get("on_floor", False))
    e_frozen = bool(end_state.get("is_frozen", False))

    done = [i >= len(seg_cands) for i in range(n)]
    reached_fast = [False] * n
    fast_frames: list[int | None] = [None] * n
    reached_exact = [False] * n
    exact_frames: list[int | None] = [None] * n
    max_prog = [0.0] * n
    steps_limit = max(1, min(int(max_seg_frames), max((len(c) for c in seg_cands), default=1)))

    for f in range(steps_limit):
        acts = bytes(
            (seg_cands[i][f] & 7) if (i < len(seg_cands) and f < len(seg_cands[i]) and not done[i]) else 0
            for i in range(n)
        )
        states = worker.step(acts, repeat=1)
        all_done = True
        for i in range(n):
            if done[i]:
                continue
            st = states[i]
            dpx, _, _ = level_map.query_dist_and_grad(float(st["x"]), float(st["y"]))
            prog = 100.0 if st["completed"] else float(level_map.progress_pct(dpx))
            if prog > max_prog[i]:
                max_prog[i] = prog
            hit_target = bool(st["completed"]) or prog >= target_pct
            if hit_target:
                if not reached_fast[i]:
                    reached_fast[i] = True
                    fast_frames[i] = f + 1
                is_exact = bool(st["completed"]) or (
                    abs(float(st["x"]) - ex) <= 20.0
                    and abs(float(st["y"]) - ey) <= 20.0
                    and bool(st["on_floor"]) == e_floor
                    and bool(st["is_frozen"]) == e_frozen
                )
                if is_exact:
                    reached_exact[i] = True
                    exact_frames[i] = f + 1
                    done[i] = True
            if f + 1 >= len(seg_cands[i]):
                done[i] = True
            if not done[i]:
                all_done = False
        if all_done:
            break

    return [
        {
            "reached_fast": reached_fast[i],
            "fast_frames": fast_frames[i],
            "reached_exact": reached_exact[i],
            "exact_frames": exact_frames[i],
            "max_progress_pct": max_prog[i],
        }
        for i in range(len(seg_cands))
    ]


def polish_segments(
    workers: list[GodotWorker],
    pool: concurrent.futures.ThreadPoolExecutor,
    base_actions: list[int],
    best_metrics: dict[str, Any],
    level_map: LevelMap,
    curator: RunCurator,
    rng: random.Random,
    gens_per_seg: int = 6,
    max_segments: int = 3,
    population: int = 24,
    stop_check: Any = None,
    console: Console | None = None,
) -> tuple[list[int], dict[str, Any], list[dict[str, Any]], int]:
    """Run fast save-state per-segment TAS polishing with full-run stitching & archive injection."""
    if not workers or not base_actions:
        return base_actions, best_metrics, [], 0
    apw = workers[0].num_agents
    n_workers = len(workers)
    batch_size = n_workers * apw
    cur_actions = list(base_actions)
    cur_metrics = dict(best_metrics)
    saved: list[dict[str, Any]] = []
    seeds_injected = 0

    segments = extract_segments(workers[0], cur_actions, level_map)
    target_segs = [s for s in sorted(segments, key=lambda s: -s["seg_frames"]) if s["seg_frames"] >= 120][:max_segments]
    if not target_segs:
        return cur_actions, cur_metrics, saved, seeds_injected

    if console:
        desc = ", ".join(f"B{s['band']}({s['seg_frames']}f)" for s in target_segs)
        console.print(f"  [cyan]Segment Polish:[/] targeting {len(target_segs)} slowest segment(s): {desc}")

    for seg in target_segs:
        if stop_check and stop_check():
            break
        band = int(seg["band"])
        f_start = int(seg["f_start"])
        f_end = int(seg["f_end"])
        target_pct = float(seg["end_pct"])
        start_blob: bytes = seg["start_blob"]
        end_state: dict[str, Any] = seg["end_state"]
        best_seg_acts = cur_actions[f_start:f_end]
        best_seg_len = len(best_seg_acts)
        best_exact_acts: list[int] | None = None
        best_exact_len = best_seg_len
        best_fast_acts: list[int] | None = None
        best_fast_len = best_seg_len

        for _g in range(max(1, int(gens_per_seg))):
            if stop_check and stop_check():
                break
            cands = [_mutate_actions(best_seg_acts, rng) for _ in range(population)]
            for start in range(0, len(cands), batch_size):
                sub = cands[start : start + batch_size]
                futs = []
                active_chunks: list[list[int]] = []
                for wid in range(n_workers):
                    chunk = sub[wid * apw : (wid + 1) * apw]
                    if not chunk:
                        break
                    padded = chunk + [chunk[-1]] * (apw - len(chunk))
                    futs.append(
                        (
                            len(chunk),
                            pool.submit(
                                _eval_segment_batch_on_worker,
                                workers[wid],
                                start_blob,
                                padded,
                                level_map,
                                target_pct,
                                end_state,
                                best_seg_len,
                            ),
                        )
                    )
                    active_chunks.extend(chunk)
                offset = 0
                for real_len, fut in futs:
                    res_list = fut.result()
                    for j in range(real_len):
                        met = res_list[j]
                        cand_a = active_chunks[offset + j]
                        if met["reached_exact"] and met["exact_frames"] is not None:
                            ef = int(met["exact_frames"])
                            if ef < best_exact_len:
                                best_exact_len = ef
                                best_exact_acts = cand_a[:ef]
                                best_seg_acts = cand_a[:ef]
                        if met["reached_fast"] and met["fast_frames"] is not None:
                            ff = int(met["fast_frames"])
                            if ff < best_fast_len:
                                best_fast_len = ff
                                best_fast_acts = cand_a[:ff]
                    offset += real_len

        stitched_ok = False
        stitch_src = best_exact_acts if (best_exact_acts and best_exact_len < best_seg_len) else (
            best_fast_acts if (best_fast_acts and best_fast_len < best_seg_len) else None
        )
        if stitch_src is not None:
            # Path A: Try stitching back into full run across small seam offsets
            splice_cands: list[list[int]] = []
            for d in (0, -2, 2, -4, 4):
                suf_idx = max(f_start + 1, min(len(cur_actions), f_end + d))
                splice_cands.append(cur_actions[:f_start] + stitch_src + cur_actions[suf_idx:])
            abort_cap = (
                int(cur_metrics["completion_frames"])
                if cur_metrics.get("completed") and cur_metrics.get("completion_frames") is not None
                else None
            )
            best_sp_act: list[int] | None = None
            best_sp_met: dict[str, Any] = cur_metrics
            for sp_start in range(0, len(splice_cands), apw):
                sp_chunk = splice_cands[sp_start : sp_start + apw]
                padded_sp = sp_chunk + [sp_chunk[-1]] * (apw - len(sp_chunk))
                sp_res = _eval_batch_on_worker(workers[0], padded_sp, level_map, abort_after_frames=abort_cap)
                for j in range(len(sp_chunk)):
                    if _is_better(sp_res[j], best_sp_met):
                        best_sp_met = sp_res[j]
                        best_sp_act = sp_chunk[j]
            if best_sp_act is not None:
                cur_res = curator.evaluate_and_curate(
                    best_sp_act,
                    iteration=0,
                    source="polish",
                    extra_tags=["polished", "segment_polish"],
                    label=f"Segment Polish B{band}",
                    force_save=True,
                )
                if cur_res is not None:
                    ent = cur_res["entry"]
                    verified_met = {
                        "completed": ent["completed"],
                        "completion_frames": ent["completion_frames"],
                        "max_progress_pct": ent["max_progress_pct"],
                        "peak_progress_frame": best_sp_met["peak_progress_frame"],
                    }
                    if _is_better(verified_met, cur_metrics):
                        cur_actions = (
                            best_sp_act[: ent["completion_frames"]]
                            if ent["completed"] and ent["completion_frames"] is not None
                            else best_sp_act
                        )
                        cur_metrics = verified_met
                        saved.append(ent)
                        stitched_ok = True
                        if console:
                            console.print(
                                f"  [bold green]seg B{band} STITCHED PB:[/] "
                                f"DONE {ent['completion_frames']}f ({ent['frame0_seconds']:.3f}s) -> {ent['run_id']}"
                            )
                        break  # segment boundaries shifted; return cleanly so outer loop refreshes curve/loops

            # Path B: Freeze-phase-safe archive prefix injection if downstream suffix desynced
            if not stitched_ok and best_fast_acts is not None and (best_seg_len - best_fast_len) >= 15:
                pref_full = cur_actions[:f_start] + best_fast_acts
                save_segment_seed_prefix(
                    pref_full,
                    tag=f"seg_b{band}",
                    progress_pct=target_pct,
                    frames=len(pref_full),
                )
                seeds_injected += 1
                if console:
                    console.print(
                        f"  [yellow]seg B{band} SEED INJECTED:[/] saved {best_seg_len - best_fast_len}f "
                        f"({(best_seg_len - best_fast_len) / 60.0:.2f}s) -> segment_seeds.json"
                    )

    return cur_actions, cur_metrics, saved, seeds_injected


def polish_replay(
    replay_path: Path | None = None,
    generations: int = 20,
    max_runtime_min: float | None = None,
    patience_gens: int | None = None,
    target_seconds: float | None = None,
    population: int = 24,
    preset: str = DEFAULT_PRESET,
    cores: int | None = None,
    agents_per_worker: int = 4,
    no_caffeinate: bool = False,
    seed: int = 123,
    segment_polish: bool = True,
) -> dict[str, Any]:
    """Run Stage 2 1-frame Evolutionary TAS Polisher with multi-condition stop rules."""
    console = Console()
    rng = random.Random(seed)
    seed_file = _select_seed_replay(replay_path)
    seed_data = load_replay(seed_file)
    base_actions = rle_decode(seed_data["inputs_rle"])
    if not base_actions:
        raise ValueError(f"Replay {seed_file} has zero frames")

    gen_limit = generations if generations > 0 else None
    runtime_limit_s = (max_runtime_min * 60.0) if (max_runtime_min is not None and max_runtime_min > 0) else None
    patience_limit = patience_gens if (patience_gens is not None and patience_gens > 0) else None
    target_frames = (target_seconds * 60.0) if (target_seconds is not None and target_seconds > 0) else None

    level_map = LevelMap()
    curator = RunCurator(level_map=level_map)

    n_workers = min(resolve_num_workers(preset, cores), max(1, math.ceil(population / agents_per_worker)))
    apw = max(1, agents_per_worker)
    stop_desc = []
    if gen_limit is not None:
        stop_desc.append(f"gens={gen_limit}")
    if runtime_limit_s is not None:
        stop_desc.append(f"runtime={max_runtime_min:.2f}m")
    if patience_limit is not None:
        stop_desc.append(f"patience={patience_limit}")
    if target_frames is not None:
        stop_desc.append(f"target={target_seconds:.2f}s")
    if not stop_desc:
        stop_desc.append("until_stopped")

    console.print(
        f"[bold green]Stage 2 Evolutionary TAS Polisher[/] | seed=[cyan]{seed_file.name}[/] "
        f"({len(base_actions)} frames) | pop={population} workers={n_workers}x{apw} | "
        f"stop=[yellow]{', '.join(stop_desc)}[/]"
    )

    stop_requested = False
    stop_reason: str | None = None

    def _handle_sigint(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        console.print("\n[yellow]Stop requested (finishing current generation and keeping saved PBs)...[/]")

    prev_handler = signal.signal(signal.SIGINT, _handle_sigint)
    caff_proc = None if no_caffeinate else _start_caffeinate()

    t0 = time.perf_counter()
    best_actions = list(base_actions)
    best_metrics: dict[str, Any] | None = None
    improvements = 0
    saved_runs: list[dict[str, Any]] = []
    gen = 0
    no_improve_gens = 0
    base_res: dict[str, Any] = {}

    dash_cfg_path = get_dashboard_config_path()

    def _read_dash_cfg() -> tuple[float, int, int | None]:
        if not dash_cfg_path.exists():
            return 0.0, 0, None
        try:
            st_f = dash_cfg_path.stat()
            d = json.loads(dash_cfg_path.read_text(encoding="utf-8"))
            return float(st_f.st_mtime), int(d.get("revision", 0)), (int(d["cores"]) if d.get("cores") else None)
        except Exception:
            return 0.0, 0, None

    last_cfg_mtime, last_cfg_rev, _ = _read_dash_cfg()

    try:
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(n_workers, CPU_COUNT))
        workers = list(pool.map(lambda wid: GodotWorker(apw, wid), range(n_workers)))
        try:
            # Evaluate seed baseline, record per-frame progress curve & detect stall loops for excision
            padded = [best_actions] + [best_actions] * (apw - 1)
            base_res = _eval_batch_on_worker(
                workers[0], padded, level_map, record_curve=True, record_state_trace=True
            )[0]
            seed_prog_curve: list[float] | None = base_res.pop("prog_curve", None)
            seed_trace = base_res.pop("state_trace", None) or []
            loop_candidates = detect_stall_loops(seed_trace)
            best_metrics = base_res
            seed_summary = (
                f"DONE {base_res['completion_frames']}f"
                if base_res["completed"]
                else f"prog={base_res['max_progress_pct']:.2f}% @f{base_res['peak_progress_frame']}"
            )
            console.print(
                f"  [dim]Seed baseline:[/] {seed_summary} | detected {len(loop_candidates)} stall loop(s)"
            )

            # Deterministic Gen-0 big-loop sweep (up to 2 passes) before random evolution
            for sweep_pass in range(2):
                if stop_requested:
                    break
                sweep_cands = build_big_loop_sweep_candidates(best_actions, loop_candidates)
                if not sweep_cands:
                    break
                sweep_best_act: list[int] | None = None
                sweep_best_met: dict[str, Any] = best_metrics
                batch_size_sw = n_workers * apw
                abort_cap_sw = (
                    int(best_metrics["completion_frames"])
                    if best_metrics.get("completed") and best_metrics.get("completion_frames") is not None
                    else None
                )
                for start in range(0, len(sweep_cands), batch_size_sw):
                    sub = sweep_cands[start : start + batch_size_sw]
                    futs_sw = []
                    active_chunks_sw: list[list[int]] = []
                    for wid in range(n_workers):
                        chunk = sub[wid * apw : (wid + 1) * apw]
                        if not chunk:
                            break
                        padded_chunk = chunk + [chunk[-1]] * (apw - len(chunk))
                        futs_sw.append(
                            (
                                wid,
                                len(chunk),
                                pool.submit(
                                    _eval_batch_on_worker,
                                    workers[wid],
                                    padded_chunk,
                                    level_map,
                                    abort_cap_sw,
                                    seed_prog_curve,
                                ),
                            )
                        )
                        active_chunks_sw.extend(chunk)
                    offset = 0
                    for _wid, real_len, fut in futs_sw:
                        res_list = fut.result()
                        for j in range(real_len):
                            met = res_list[j]
                            if _is_better(met, sweep_best_met):
                                sweep_best_met = met
                                sweep_best_act = active_chunks_sw[offset + j]
                        offset += real_len

                sweep_improved = False
                if sweep_best_act is not None:
                    cur_res = curator.evaluate_and_curate(
                        sweep_best_act,
                        iteration=0,
                        source="polish",
                        extra_tags=["polished", "big_loop_sweep"],
                        label=f"Big-Loop Sweep Pass {sweep_pass + 1}",
                        force_save=True,
                    )
                    if cur_res is not None:
                        ent = cur_res["entry"]
                        verified_met = {
                            "completed": ent["completed"],
                            "completion_frames": ent["completion_frames"],
                            "max_progress_pct": ent["max_progress_pct"],
                            "peak_progress_frame": sweep_best_met["peak_progress_frame"],
                        }
                        if _is_better(verified_met, best_metrics):
                            best_actions = (
                                sweep_best_act[: ent["completion_frames"]]
                                if ent["completed"] and ent["completion_frames"] is not None
                                else sweep_best_act
                            )
                            best_metrics = verified_met
                            improvements += 1
                            sweep_improved = True
                            saved_runs.append(ent)
                            msg = (
                                f"DONE {ent['completion_frames']}f ({ent['frame0_seconds']:.3f}s)"
                                if ent["completed"]
                                else f"prog={ent['max_progress_pct']:.2f}% @f{verified_met['peak_progress_frame']}"
                            )
                            console.print(f"  [bold green]sweep {sweep_pass + 1} NEW PB:[/] {msg} -> {ent['run_id']}")
                if sweep_improved:
                    padded_pb = [best_actions] + [best_actions] * (apw - 1)
                    pb_eval = _eval_batch_on_worker(
                        workers[0], padded_pb, level_map, record_curve=True, record_state_trace=True
                    )[0]
                    seed_prog_curve = pb_eval.pop("prog_curve", seed_prog_curve)
                    pb_trace = pb_eval.pop("state_trace", None) or []
                    loop_candidates = detect_stall_loops(pb_trace)
                else:
                    break

            # Save-state per-segment TAS polishing + freeze-phase-safe archive injection (v11)
            seg_seeds_injected = 0
            if segment_polish and best_metrics.get("completed") and not stop_requested:
                seg_actions, seg_metrics, seg_saved, seg_seeds_injected = polish_segments(
                    workers=workers,
                    pool=pool,
                    base_actions=best_actions,
                    best_metrics=best_metrics,
                    level_map=level_map,
                    curator=curator,
                    rng=rng,
                    gens_per_seg=6,
                    max_segments=3,
                    population=population,
                    stop_check=lambda: stop_requested,
                    console=console,
                )
                if seg_saved:
                    best_actions = seg_actions
                    best_metrics = seg_metrics
                    improvements += len(seg_saved)
                    saved_runs.extend(seg_saved)
                    padded_pb = [best_actions] + [best_actions] * (apw - 1)
                    pb_eval = _eval_batch_on_worker(
                        workers[0], padded_pb, level_map, record_curve=True, record_state_trace=True
                    )[0]
                    seed_prog_curve = pb_eval.pop("prog_curve", seed_prog_curve)
                    pb_trace = pb_eval.pop("state_trace", None) or []
                    loop_candidates = detect_stall_loops(pb_trace)

            while stop_reason is None and not stop_requested:
                # Live mid-polish core rescale check at generation boundary
                cur_mtime, cur_rev, cfg_cores = _read_dash_cfg()
                if cfg_cores is not None and (cur_mtime > last_cfg_mtime or cur_rev > last_cfg_rev):
                    last_cfg_mtime, last_cfg_rev = cur_mtime, cur_rev
                    desired = min(max(1, min(cfg_cores, CPU_COUNT)), max(1, math.ceil(population / apw)))
                    if desired != n_workers:
                        old_nw = n_workers
                        if desired < old_nw:
                            for w in workers[desired:]:
                                try:
                                    w.close()
                                except Exception:
                                    pass
                            workers = workers[:desired]
                        else:
                            extra = list(pool.map(lambda wid: GodotWorker(apw, wid), range(old_nw, desired)))
                            workers.extend(extra)
                        n_workers = len(workers)
                        console.print(f"  [bold cyan][Live Rescale][/] polisher workers {old_nw} -> {n_workers}")

                gen += 1
                cands = [_mutate_actions(best_actions, rng, loop_candidates=loop_candidates) for _ in range(population)]
                # Chunk across workers
                batch_size = n_workers * apw
                gen_best_act: list[int] | None = None
                gen_best_met: dict[str, Any] = best_metrics

                abort_cap = (
                    int(best_metrics["completion_frames"])
                    if best_metrics.get("completed") and best_metrics.get("completion_frames") is not None
                    else None
                )
                for start in range(0, len(cands), batch_size):
                    sub = cands[start : start + batch_size]
                    futs = []
                    active_chunks: list[list[int]] = []
                    for wid in range(n_workers):
                        chunk = sub[wid * apw : (wid + 1) * apw]
                        if not chunk:
                            break
                        padded_chunk = chunk + [chunk[-1]] * (apw - len(chunk))
                        futs.append(
                            (
                                wid,
                                len(chunk),
                                pool.submit(
                                    _eval_batch_on_worker,
                                    workers[wid],
                                    padded_chunk,
                                    level_map,
                                    abort_cap,
                                    seed_prog_curve,
                                ),
                            )
                        )
                        active_chunks.extend(chunk)
                    offset = 0
                    for _wid, real_len, fut in futs:
                        res_list = fut.result()
                        for j in range(real_len):
                            met = res_list[j]
                            if _is_better(met, gen_best_met):
                                gen_best_met = met
                                gen_best_act = active_chunks[offset + j]
                        offset += real_len

                improved_this_gen = False
                if gen_best_act is not None:
                    # Clean single-player global-Input verification from frame 0
                    cur_res = curator.evaluate_and_curate(
                        gen_best_act,
                        iteration=gen,
                        source="polish",
                        extra_tags=["polished"],
                        label=f"Polished Gen {gen}",
                        force_save=True,
                    )
                    if cur_res is not None:
                        ent = cur_res["entry"]
                        verified_met = {
                            "completed": ent["completed"],
                            "completion_frames": ent["completion_frames"],
                            "max_progress_pct": ent["max_progress_pct"],
                            "peak_progress_frame": gen_best_met["peak_progress_frame"],
                        }
                        if _is_better(verified_met, best_metrics):
                            best_actions = (
                                gen_best_act[: ent["completion_frames"]]
                                if ent["completed"] and ent["completion_frames"] is not None
                                else gen_best_act
                            )
                            best_metrics = verified_met
                            improvements += 1
                            improved_this_gen = True
                            saved_runs.append(ent)
                            msg = (
                                f"DONE {ent['completion_frames']}f ({ent['frame0_seconds']:.3f}s)"
                                if ent["completed"]
                                else f"prog={ent['max_progress_pct']:.2f}% @f{verified_met['peak_progress_frame']}"
                            )
                            console.print(f"  [bold green]gen {gen:02d} NEW PB:[/] {msg} -> {ent['run_id']}")

                if improved_this_gen:
                    no_improve_gens = 0
                    # Refresh pace curve & stall loop targets against the newly tightened PB
                    padded_pb = [best_actions] + [best_actions] * (apw - 1)
                    pb_eval = _eval_batch_on_worker(
                        workers[0], padded_pb, level_map, record_curve=True, record_state_trace=True
                    )[0]
                    seed_prog_curve = pb_eval.pop("prog_curve", seed_prog_curve)
                    pb_trace = pb_eval.pop("state_trace", None) or []
                    loop_candidates = detect_stall_loops(pb_trace)
                else:
                    no_improve_gens += 1
                    if gen % 5 == 0 or (gen_limit is not None and gen == gen_limit):
                        console.print(f"  [dim]gen {gen:02d}: no improvement (patience {no_improve_gens})[/]")

                elapsed_now = time.perf_counter() - t0
                if stop_requested:
                    stop_reason = "manual_stop"
                elif runtime_limit_s is not None and elapsed_now >= runtime_limit_s:
                    stop_reason = "max_runtime"
                elif gen_limit is not None and gen >= gen_limit:
                    stop_reason = "max_generations"
                elif (
                    target_frames is not None
                    and best_metrics.get("completed")
                    and best_metrics.get("completion_frames") is not None
                    and int(best_metrics["completion_frames"]) <= target_frames
                ):
                    stop_reason = "target_time"
                elif patience_limit is not None and no_improve_gens >= patience_limit:
                    stop_reason = "patience"
        finally:
            for w in workers:
                try:
                    w.close()
                except Exception:
                    pass
            pool.shutdown(wait=False)
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        if caff_proc is not None:
            try:
                caff_proc.terminate()
                caff_proc.wait(timeout=2.0)
            except Exception:
                pass

    if stop_reason is None and stop_requested:
        stop_reason = "manual_stop"

    elapsed = time.perf_counter() - t0
    return {
        "seed": str(seed_file),
        "generations": gen,
        "population": population,
        "improvements": improvements,
        "seed_metrics": base_res,
        "best_metrics": best_metrics,
        "saved_runs": saved_runs,
        "segment_seeds_injected": seg_seeds_injected,
        "elapsed_s": round(elapsed, 2),
        "stopped_early": stop_requested or (stop_reason not in (None, "max_generations")),
        "stop_reason": stop_reason or "max_generations",
    }
