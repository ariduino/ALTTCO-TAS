"""Notable Run & Glitch Curator writing deduplicated, verified replays to runs/index.json."""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any

from .config import (
    ANOMALY_FREEZE_MIN_FRAMES,
    ANOMALY_VELOCITY_THRESHOLD,
    PHYSICS_HZ,
    get_runs_dir,
    get_runs_index_path,
)
from .level_inspector import LevelMap
from .replay import (
    ReplayData,
    index_lock,
    load_index,
    make_replay_from_actions,
    save_index,
    save_replay,
)
from .verifier import verify_replay_single_player

# Per-tag retention caps (never drops first_completion, pb_fastest, pb_progress, final_run)
TAG_CAPS: dict[str, int] = {
    "milestone": 100,
    "anomaly_velocity": 100,
    "anomaly_clip_oob": 100,
    "anomaly_sequence_break": 100,
    "anomaly_freeze": 100,
    "novel_route": 100,
    "pb_progress": 100,
    "pb_fastest": 100,
    "polished": 100,
}

PROTECTED_TAGS = {"first_completion", "final_run", "human"}
# Non-PB, non-completion replays with identical (0.1% progress, route_sig) must beat the
# prior shortest length by at least this many frames (0.5 s) to avoid plateau clutter.
MIN_SAME_PROG_IMPROVE_FRAMES = 30


def detect_anomalies(
    trace: list[dict[str, Any]],
    level_map: LevelMap,
) -> list[dict[str, Any]]:
    """Inspect a verified frame-by-frame trace for physics glitches & skips."""
    anomalies: list[dict[str, Any]] = []
    seen_cooldown: dict[str, int] = {}

    def _add(tag: str, frame: int, x: float, y: float, detail: str, cooldown: int = 120) -> None:
        last_f = seen_cooldown.get(tag, -10**9)
        if frame - last_f >= cooldown:
            seen_cooldown[tag] = frame
            anomalies.append(
                {
                    "tag": tag,
                    "frame": int(frame),
                    "time_s": round(frame / float(PHYSICS_HZ), 3),
                    "x": round(x, 1),
                    "y": round(y, 1),
                    "detail": detail,
                }
            )

    prev_dist: float | None = None
    prev_frozen = False
    freeze_transitions: list[int] = []
    prev_x: float | None = None
    prev_y: float | None = None

    for r in trace:
        f = int(r["frame"])
        x = float(r["x"])
        y = float(r["y"])
        vx = float(r["vx"])
        vy = float(r["vy"])
        is_frozen = bool(r["is_frozen"])
        spd = math.hypot(vx, vy)

        # 1) Velocity spike / abnormal speed (normal jump=-300, spring=-400, terminal=500)
        if spd > ANOMALY_VELOCITY_THRESHOLD and vy < -10.0:
            _add("anomaly_velocity", f, x, y, f"upward spd={spd:.0f}px/s")
        elif abs(vx) > 160.0:
            _add("anomaly_velocity", f, x, y, f"horiz vx={vx:.0f}px/s")
        elif spd > 560.0:
            _add("anomaly_velocity", f, x, y, f"extreme spd={spd:.0f}px/s")

        # 2) Solid tile clip / out-of-bounds escape
        if x < level_map.wb_left - 2.0 or x > level_map.wb_right + 2.0 or y > level_map.wb_bottom + 40.0:
            _add("anomaly_clip_oob", f, x, y, f"oob ({x:.0f},{y:.0f})")
        elif level_map.is_solid(x, y):
            _add("anomaly_clip_oob", f, x, y, f"inside solid ({x:.0f},{y:.0f})")

        # 3) Sudden large BFS progress jump (sequence break / skip)
        dpx, _, _ = level_map.query_dist_and_grad(x, y)
        if prev_dist is not None and (prev_dist - dpx) > 110.0:
            _add("anomaly_sequence_break", f, x, y, f"skip Δ={prev_dist - dpx:.0f}px")
        if prev_x is not None and prev_y is not None:
            disp = math.hypot(x - prev_x, y - prev_y)
            if disp > 20.0:
                _add("anomaly_sequence_break", f, x, y, f"teleport Δ={disp:.1f}px")
        prev_dist = dpx
        prev_x = x
        prev_y = y

        # 4) Freeze anomaly: rapid freeze/thaw chaining OR impossible freeze/slide state
        if is_frozen and not prev_frozen:
            freeze_transitions.append(f)
            if len(freeze_transitions) >= 3 and (f - freeze_transitions[-3]) <= ANOMALY_FREEZE_MIN_FRAMES * 3:
                _add("anomaly_freeze", f, x, y, f"rapid freeze chain x{len(freeze_transitions)}")
        if is_frozen and abs(vx) > 130.0:
            _add("anomaly_freeze", f, x, y, f"frozen fast slide vx={vx:.0f}")
        prev_frozen = is_frozen

    return anomalies


def _route_signature(trajectory: list[list[Any]]) -> str:
    """Coarse spatial route fingerprint for deduplication & novel_route detection."""
    if not trajectory:
        return "empty"
    buckets: list[tuple[int, int]] = []
    for pt in trajectory:
        b = (int(round(pt[0] / 32.0)), int(round(pt[1] / 64.0)))
        if not buckets or buckets[-1] != b:
            buckets.append(b)
    raw = "|".join(f"{x},{y}" for x, y in buckets[:120])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


class RunCurator:
    """Tracks PBs, completions, milestones, anomalies, and novel routes."""

    def __init__(
        self,
        level_map: LevelMap | None = None,
        runs_dir: Path | None = None,
        index_path: Path | None = None,
    ) -> None:
        self.level_map = level_map or LevelMap()
        self.runs_dir = Path(runs_dir) if runs_dir is not None else get_runs_dir()
        self.index_path = (
            Path(index_path)
            if index_path is not None
            else (self.runs_dir / "index.json" if runs_dir is not None else get_runs_index_path())
        )
        self.runs_dir.mkdir(parents=True, exist_ok=True)

        self.best_progress_pct: float = 0.0
        self.best_completion_frames: int | None = None
        self.has_completion: bool = False
        self.seen_route_sigs: set[str] = set()
        self.seen_action_hashes: set[str] = set()
        self.seen_prog_routes: dict[tuple[float, str], int] = {}
        self._load_existing_stats()

    def _load_existing_stats(self) -> None:
        idx = load_index(self.index_path)
        for r in idx.get("runs", []):
            # Human runs are strictly benchmark/ghost references and never affect AI PB tracking
            if r.get("source") == "human" or "human" in (r.get("tags") or []):
                continue
            prog = float(r.get("max_progress_pct", 0.0))
            if prog > self.best_progress_pct:
                self.best_progress_pct = prog
            if r.get("completed"):
                self.has_completion = True
                cf = r.get("completion_frames")
                if cf is not None and (self.best_completion_frames is None or cf < self.best_completion_frames):
                    self.best_completion_frames = int(cf)
            if r.get("route_sig"):
                rs = str(r["route_sig"])
                self.seen_route_sigs.add(rs)
                pr_key = (round(prog, 1), rs)
                tf = int(r.get("total_frames") or 10**9)
                prev = self.seen_prog_routes.get(pr_key)
                if prev is None or tf < prev:
                    self.seen_prog_routes[pr_key] = tf

    def _enforce_caps(self, idx: dict[str, Any]) -> None:
        runs: list[dict[str, Any]] = idx.get("runs", [])
        if len(runs) <= 100:
            return
        keep_ids: set[str] = set()
        # Protect essential runs
        for r in runs:
            tags = set(r.get("tags", []))
            if tags & PROTECTED_TAGS:
                keep_ids.add(r["run_id"])
        # Always keep absolute best completion and best progress
        comps = [r for r in runs if r.get("completed") and r.get("completion_frames") is not None]
        if comps:
            best_c = min(comps, key=lambda r: int(r["completion_frames"]))
            keep_ids.add(best_c["run_id"])
        if runs:
            best_p = max(runs, key=lambda r: float(r.get("max_progress_pct", 0.0)))
            keep_ids.add(best_p["run_id"])

        for tag, cap in TAG_CAPS.items():
            matching = [r for r in runs if tag in r.get("tags", [])]
            matching.sort(
                key=lambda r: (
                    0 if r.get("completed") else 1,
                    r.get("completion_frames") if r.get("completion_frames") is not None else 10**9,
                    -float(r.get("max_progress_pct", 0.0)),
                    -float(r.get("created_at", 0.0)),
                )
            )
            for r in matching[:cap]:
                keep_ids.add(r["run_id"])

        pruned = [r for r in runs if r["run_id"] in keep_ids]
        removed = [r for r in runs if r["run_id"] not in keep_ids]
        for r in removed:
            f = self.runs_dir / Path(r.get("file", "")).name
            if f.exists():
                try:
                    f.unlink()
                except OSError:
                    pass
        idx["runs"] = pruned

    def evaluate_and_curate(
        self,
        actions: list[int] | bytes,
        iteration: int = 0,
        source: str = "train",
        extra_tags: list[str] | None = None,
        label: str = "",
        force_save: bool = False,
        verify: bool = True,
        max_verify_frames: int = 0,
    ) -> dict[str, Any] | None:
        """Verify candidate replay from frame 0 in single-player mode and curate if notable."""
        if not actions:
            return None

        ah = hashlib.sha1(bytes(int(a) & 7 for a in actions)).hexdigest()[:12]
        if ah in self.seen_action_hashes and not force_save:
            return None

        if verify:
            res = verify_replay_single_player(
                actions, level_map=self.level_map, max_frames=max_verify_frames
            )
        else:
            raise ValueError("Curated runs must be single-player verified from frame 0")

        trace = res["trace"]
        if not trace:
            return None

        anomalies = detect_anomalies(trace, self.level_map)
        route_sig = _route_signature(res["trajectory"])
        tags: set[str] = set(extra_tags or [])

        is_pb_prog = res["max_progress_pct"] > self.best_progress_pct + 0.5
        if is_pb_prog:
            tags.add("pb_progress")
            self.best_progress_pct = res["max_progress_pct"]

        is_first_comp = res["completed"] and not self.has_completion
        is_pb_fast = False
        if res["completed"] and res["completion_frames"] is not None:
            if is_first_comp:
                tags.add("first_completion")
                self.has_completion = True
            if self.best_completion_frames is None or res["completion_frames"] < self.best_completion_frames:
                tags.add("pb_fastest")
                self.best_completion_frames = int(res["completion_frames"])
                is_pb_fast = True

        for a in anomalies:
            tags.add(a["tag"])

        if route_sig not in self.seen_route_sigs and (res["completed"] or res["max_progress_pct"] >= 10.0):
            if res["completed"] or len(self.seen_route_sigs) < 12:
                tags.add("novel_route")
            self.seen_route_sigs.add(route_sig)

        if not tags and not force_save:
            return None

        # Deduplicate near-identical milestone/anomaly runs during plateaus unless meaningfully faster
        # (>= MIN_SAME_PROG_IMPROVE_FRAMES) or a PB/completion/force_save.
        eff_len = (
            int(res["completion_frames"])
            if res["completed"] and res["completion_frames"] is not None
            else len(actions)
        )
        pr_key = (round(float(res["max_progress_pct"]), 1), route_sig)
        is_special = force_save or is_pb_prog or is_first_comp or is_pb_fast or res["completed"] or ("final_run" in tags)
        if not is_special:
            prev_best_len = self.seen_prog_routes.get(pr_key)
            if prev_best_len is not None and eff_len > prev_best_len - MIN_SAME_PROG_IMPROVE_FRAMES:
                return None

        self.seen_action_hashes.add(ah)
        prev_len = self.seen_prog_routes.get(pr_key)
        if prev_len is None or eff_len < prev_len:
            self.seen_prog_routes[pr_key] = eff_len

        # Deterministic concise run ID
        primary = (
            "first_comp"
            if is_first_comp
            else ("pb_fast" if is_pb_fast else ("pb_prog" if is_pb_prog else sorted(tags)[0] if tags else "run"))
        )
        run_id = f"{source}_{primary}_it{iteration:04d}_{ah[:6]}"
        nice_label = label or f"{source.upper()} {primary.replace('_', ' ').title()}"

        eff_actions = (
            list(actions[: res["completion_frames"]])
            if res["completed"] and res["completion_frames"] is not None
            else list(actions)
        )
        replay: ReplayData = make_replay_from_actions(
            run_id=run_id,
            actions=eff_actions,
            source=source,
            label=nice_label,
            iteration=iteration,
            completed=res["completed"],
            completion_frames=res["completion_frames"],
            ingame_timer_seconds=res["ingame_timer_seconds"],
            max_progress_pct=res["max_progress_pct"],
            peak_speed=res["peak_speed"],
            freeze_count=res["freeze_count"],
            tags=sorted(tags),
            verified=True,
            meta={
                "route_sig": route_sig,
                "peak_progress_frame": res["peak_progress_frame"],
                "anomalies": anomalies,
                "trajectory": res["trajectory"],
            },
        )
        path = save_replay(replay, self.runs_dir)
        entry = replay.index_entry(path.name)
        entry["route_sig"] = route_sig

        with index_lock(self.index_path):
            idx = load_index(self.index_path)
            runs = [r for r in idx.get("runs", []) if r.get("run_id") != entry["run_id"]]
            runs.append(entry)
            idx["runs"] = runs
            self._enforce_caps(idx)
            save_index(idx, self.index_path)

        return {"path": str(path), "entry": entry, "anomalies": anomalies}
