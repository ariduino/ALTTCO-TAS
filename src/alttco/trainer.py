"""Stage 1 Parallel PPO + Curiosity (RND + count novelty) + Go-Explore Trainer.

Includes:
- `caffeinate -i` sleep guard during active training
- ~16 GB RAM ceiling monitor (auto-trims Go-Explore archive & count table)
- Action-repeat curriculum (2-3 frames -> 1-frame 60 Hz precision on first completion)
- Pause/resume checkpointing (`checkpoints/latest.pt`, SIGINT handler, checkpoint pruning)
- Live metrics log (`checkpoints/metrics.jsonl`)
- Automatic single-player verified curation via RunCurator (`runs/index.json`)
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from rich.console import Console

from .benchmark import load_recommended_config
from .config import (
    CPU_COUNT,
    DEFAULT_MAX_RAM_GB,
    DEFAULT_PRESET,
    OBS_DIM,
    get_archive_points_path,
    get_checkpoints_dir,
    get_dashboard_config_path,
    get_metrics_path,
    get_runs_dir,
    get_runs_index_path,
    get_segment_seeds_path,
    resolve_num_workers,
)
from .curator import RunCurator
from .env import DEFAULT_MAX_ARCHIVE_PREFIX_FRAMES, GodotVecEnv
from .ipc import GodotWorker
from .level_inspector import LevelMap
from .models import ActorCritic, RNDModule, RunningMeanStd, infer_hidden_dim, widen_actor_critic
from .replay import _atomic_write_json, load_index, load_replay, rle_decode
from .sync import sync_game_project

SNAPSHOT_VERSION = 3


def _resolve_devices(device_mode: str) -> tuple[str, torch.device, torch.device]:
    has_mps = torch.backends.mps.is_available()
    mode = device_mode.lower()
    if mode == "auto":
        mode, _ = load_recommended_config()
    if mode == "hybrid" and has_mps:
        return "hybrid", torch.device("cpu"), torch.device("mps")
    if mode == "mps" and has_mps:
        return "mps", torch.device("mps"), torch.device("mps")
    return "cpu", torch.device("cpu"), torch.device("cpu")


class _ProcessCpuTracker:
    """Tracks cumulative job CPU cores & host CPU % across trainer + child Godot workers."""

    def __init__(self) -> None:
        self._cache: dict[int, tuple[float, psutil.Process]] = {}
        psutil.cpu_percent(interval=None)
        self.sample()  # prime baseline

    def sample(self) -> tuple[float, float, float]:
        """Return (rss_gb, job_cpu_cores, host_cpu_pct)."""
        rss_total = 0
        cpu_cores = 0.0
        live_pids: set[int] = set()
        try:
            my_pid = os.getpid()
            cached_root = self._cache.get(my_pid)
            if cached_root is not None:
                root = cached_root[1]
            else:
                root = psutil.Process(my_pid)
                ct = root.create_time()
                root.cpu_percent(interval=None)
                self._cache[my_pid] = (ct, root)
            all_procs = [root] + root.children(recursive=True)
            for p in all_procs:
                try:
                    pid = p.pid
                    ct = p.create_time()
                    live_pids.add(pid)
                    cached = self._cache.get(pid)
                    if cached is not None and cached[0] == ct:
                        handle = cached[1]
                        cpu_cores += handle.cpu_percent(interval=None) / 100.0
                    else:
                        p.cpu_percent(interval=None)
                        self._cache[pid] = (ct, p)
                        handle = p
                    rss_total += handle.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except Exception:
            pass
        for dead in list(self._cache):
            if dead not in live_pids:
                self._cache.pop(dead, None)
        host_pct = float(psutil.cpu_percent(interval=None))
        return rss_total / (1024.0**3), cpu_cores, host_pct


def compute_torch_num_threads(target_cores: int) -> int:
    """Map target worker core count to a proportional PyTorch intra-op CPU thread budget."""
    c = max(1, int(target_cores))
    if c <= 2:
        return 1
    if c <= 6:
        return 2
    if c <= 10:
        return 4
    return min(6, c)


def _apply_cpu_thread_budget(target_cores: int) -> int:
    """Apply proportional PyTorch CPU thread cap so low-core modes reduce total CPU usage."""
    n_threads = compute_torch_num_threads(target_cores)
    try:
        torch.set_num_threads(n_threads)
    except Exception:
        pass
    return n_threads


def compute_minibatch_size(batch_n: int) -> int:
    """Auto-scale PPO minibatch size with rollout batch size to balance throughput & gradient density."""
    bn = max(1, int(batch_n))
    if bn <= 7_168:
        mb = 512
    elif bn <= 16_384:
        mb = 1024
    else:
        mb = 2048
    return min(mb, bn)


def compute_adaptive_coefs(
    no_improve_iters: int,
    last_entropy: float,
    speedrun_mode: bool,
    dedicated_speedrun: bool = False,
    wavefront_stagnant_iters: int = 0,
) -> tuple[float, float]:
    """Compute adaptive (ent_coef, rnd_coef) with plateau, low-entropy & wavefront guards."""
    if dedicated_speedrun:
        # Sharp speedrun policy (~0.50 entropy sweet spot) with low-entropy & wavefront stagnation guards
        low_ent = min(1.0, max(0.0, (0.50 - last_entropy) / 0.25)) if last_entropy > 0.0 else 0.0
        wf_boost = min(1.0, max(0.0, (wavefront_stagnant_iters - 300) / 300.0))
        ent_coef = 0.005 + 0.009 * max(low_ent, 0.78 * wf_boost)
        rnd_coef = 0.05 + 0.05 * max(low_ent, wf_boost)
        return ent_coef, rnd_coef
    if speedrun_mode:
        return 0.004, 0.05
    plateau_factor = min(1.0, max(0.0, (no_improve_iters - 150) / 300.0))
    low_ent_boost = min(1.0, max(0.0, (0.68 - last_entropy) / 0.25)) if last_entropy > 0.0 else 0.0
    boost = max(plateau_factor, low_ent_boost)
    ent_coef = 0.008 + 0.010 * boost
    rnd_coef = 0.20 + 0.10 * boost
    return ent_coef, rnd_coef


def _read_live_core_config(cfg_path: Path) -> tuple[float, int, int | None, str | None]:
    if not cfg_path.exists():
        return 0.0, 0, None, None
    try:
        st_f = cfg_path.stat()
        d = json.loads(cfg_path.read_text(encoding="utf-8"))
        cores_val = int(d["cores"]) if d.get("cores") is not None else None
        preset_val = str(d.get("preset")) if d.get("preset") else None
        return float(st_f.st_mtime), int(d.get("revision", 0)), cores_val, preset_val
    except Exception:
        return 0.0, 0, None, None


def _total_rss_gb() -> float:
    try:
        proc = psutil.Process(os.getpid())
        total = proc.memory_info().rss
        for ch in proc.children(recursive=True):
            try:
                total += ch.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total / (1024.0**3)
    except Exception:
        return 0.0


def _start_caffeinate() -> subprocess.Popen | None:
    try:
        return subprocess.Popen(
            ["caffeinate", "-i", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return None


def _prune_checkpoints(ckpt_dir: Path, keep_recent: int = 3) -> None:
    snaps = sorted(ckpt_dir.glob("ckpt_it*.pt"), key=lambda p: p.stat().st_mtime)
    for old in snaps[:-keep_recent]:
        try:
            old.unlink()
        except OSError:
            pass


def _rle_chunks(prefix_bytes: bytes, max_chunk: int = 30) -> list[tuple[int, int]]:
    """Group consecutive identical actions into (action, count) chunks for fast IPC stepping."""
    out: list[tuple[int, int]] = []
    n = len(prefix_bytes)
    i = 0
    while i < n:
        act = int(prefix_bytes[i]) & 7
        j = i + 1
        limit = min(n, i + max_chunk)
        while j < limit and (int(prefix_bytes[j]) & 7) == act:
            j += 1
        out.append((act, j - i))
        i = j
    return out


def _seed_archive_from_verified_actions(
    actions_list: list[bytes],
    level_map: LevelMap,
    step_interval_frames: int = 180,
) -> list[tuple[dict[str, Any], bytes, bytes, float, float]]:
    """Replay verified Frame-0 AI action sequences in a v3 worker and capture zero-drift split snapshots."""
    snapshots: list[tuple[dict[str, Any], bytes, bytes, float, float]] = []
    valid = [a for a in actions_list if a]
    if not valid:
        return snapshots
    with GodotWorker(num_agents=1, worker_id=902) as w:
        for seq in valid:
            w.reset([0])
            cur_f = 0
            best_dist = float(level_map.spawn_dist_px)
            next_split = step_interval_frames
            next_prog_mark = 4.0
            for act, rep in _rle_chunks(seq, max_chunk=24):
                st = w.step(bytes([act]), repeat=rep)[0]
                cur_f = int(st["frame"])
                if st["completed"]:
                    break
                dpx, _, _ = level_map.query_dist_and_grad(st["x"], st["y"])
                prog = float(level_map.progress_pct(dpx))
                improved = dpx < best_dist - 12.0
                if improved:
                    best_dist = float(dpx)
                should_snap = (
                    (cur_f >= next_split and (st.get("on_floor") or cur_f >= next_split + 60))
                    or (prog >= next_prog_mark and st.get("on_floor"))
                    or (improved and prog >= 15.0 and len(snapshots) < 64)
                )
                if should_snap and cur_f <= len(seq):
                    try:
                        blob = w.snapshot(0)
                        snapshots.append((dict(st), blob, bytes(seq[:cur_f]), float(dpx), prog))
                        if cur_f >= next_split:
                            next_split = cur_f + step_interval_frames
                        if prog >= next_prog_mark:
                            next_prog_mark = prog + 3.0
                    except Exception:
                        pass
    return snapshots


def _run_frame0_policy_eval(
    model_state_cpu: dict[str, torch.Tensor],
    level_map: LevelMap,
    max_frames: int,
    action_repeat: int,
) -> dict[str, Any]:
    """Run clean Frame-0 evaluation (agent 0 = greedy argmax, agent 1 = low-temp stochastic)."""
    h_dim = infer_hidden_dim(model_state_cpu)
    model = ActorCritic(OBS_DIM, hidden=h_dim)
    model.load_state_dict(model_state_cpu)
    model.eval()
    rep = max(1, int(action_repeat))
    actions_pair = [bytearray(), bytearray()]
    best_prog = [0.0, 0.0]
    next_snap_prog = [5.0, 5.0]
    completed = [False, False]
    done = [False, False]
    cur_frames = [0, 0]
    snapshots: list[tuple[dict[str, Any], bytes, bytes, float, float]] = []

    with GodotWorker(num_agents=2, worker_id=900) as w:
        sts = w.reset(None)
        while not (done[0] and done[1]):
            obs = level_map.build_observations(sts)
            with torch.no_grad():
                logits, _ = model(torch.from_numpy(obs))
                act0 = int(torch.argmax(logits[0]).item()) & 7
                probs1 = torch.softmax(logits[1] / 0.5, dim=-1)
                act1 = int(torch.multinomial(probs1, 1).item()) & 7
            acts = [0 if done[0] else act0, 0 if done[1] else act1]
            sts = w.step(bytes(acts), repeat=rep)
            for idx in range(2):
                if done[idx]:
                    continue
                st = sts[idx]
                nf = int(st["frame"])
                df = max(0, nf - cur_frames[idx])
                if df > 0:
                    actions_pair[idx].extend([acts[idx]] * df)
                cur_frames[idx] = nf
                dpx, _, _ = level_map.query_dist_and_grad(st["x"], st["y"])
                prog = 100.0 if st["completed"] else float(level_map.progress_pct(dpx))
                if prog > best_prog[idx]:
                    best_prog[idx] = prog
                if st["completed"]:
                    completed[idx] = True
                    done[idx] = True
                elif nf >= max_frames:
                    done[idx] = True
                elif prog >= next_snap_prog[idx] and len(snapshots) < 10:
                    try:
                        blob = w.snapshot(idx)
                        snapshots.append((dict(st), blob, bytes(actions_pair[idx]), float(dpx), float(prog)))
                        next_snap_prog[idx] = prog + 5.0
                    except Exception:
                        pass

    # Pick the better of greedy vs low-temp stochastic
    win_idx = 0
    if completed[1] and (not completed[0] or len(actions_pair[1]) < len(actions_pair[0])):
        win_idx = 1
    elif not completed[0] and best_prog[1] > best_prog[0]:
        win_idx = 1

    return {
        "actions": bytes(actions_pair[win_idx]),
        "completed": completed[win_idx],
        "frames": len(actions_pair[win_idx]),
        "max_progress_pct": round(best_prog[win_idx], 2),
        "snapshots": snapshots,
    }


def _run_frame0_resnap(
    cells_info: list[tuple[tuple[int, int, int, int], bytes, float]],
    level_map: LevelMap,
) -> list[dict[str, Any]]:
    """Replay top Go-Explore action prefixes from Frame 0 using fast RLE-chunked stepping."""
    results: list[dict[str, Any]] = []
    if not cells_info:
        return results
    with GodotWorker(num_agents=1, worker_id=901) as w:
        for orig_key, prefix_bytes, old_prog in cells_info:
            if not prefix_bytes:
                continue
            st = w.reset([0])[0]
            best_dist = float(level_map.spawn_dist_px)
            best_prog = 0.0
            peak_idx = 0
            peak_st = dict(st)
            peak_blob: bytes | None = None
            completed = False
            comp_frame: int | None = None

            # Fast RLE-grouped replay from Frame 0 (~10x fewer IPC round-trips, bit-exact physics)
            for act, rep in _rle_chunks(prefix_bytes, max_chunk=30):
                st = w.step(bytes([act]), repeat=rep)[0]
                cur_f = int(st["frame"])
                dpx, _, _ = level_map.query_dist_and_grad(st["x"], st["y"])
                prog = 100.0 if st["completed"] else float(level_map.progress_pct(dpx))
                if st["completed"]:
                    completed = True
                    comp_frame = cur_f
                    best_dist = 0.0
                    best_prog = 100.0
                    peak_idx = comp_frame
                    peak_st = dict(st)
                    break
                if dpx < best_dist - 1e-3:
                    best_dist = float(dpx)
                    best_prog = float(prog)
                    peak_idx = cur_f
                    peak_st = dict(st)
                    if best_prog >= old_prog - 3.0 or best_prog >= 10.0:
                        peak_blob = w.snapshot(0)

            end_dpx, _, _ = level_map.query_dist_and_grad(st["x"], st["y"])
            end_prog = 100.0 if completed else float(level_map.progress_pct(end_dpx))
            end_blob = None if completed else w.snapshot(0)
            if peak_blob is None and not completed:
                peak_blob = end_blob
                peak_idx = len(prefix_bytes)
                peak_st = dict(st)
            results.append(
                {
                    "orig_key": orig_key,
                    "old_prog": float(old_prog),
                    "completed": completed,
                    "completion_frames": comp_frame,
                    "end_st": dict(st),
                    "end_blob": end_blob,
                    "end_dpx": float(end_dpx),
                    "end_prog": float(end_prog),
                    "end_prefix": prefix_bytes[:comp_frame] if comp_frame is not None else prefix_bytes,
                    "peak_st": peak_st,
                    "peak_blob": peak_blob,
                    "peak_dpx": float(best_dist),
                    "peak_prog": float(best_prog),
                    "peak_prefix": prefix_bytes[:peak_idx] if peak_idx > 0 else prefix_bytes,
                }
            )
    return results


def train_stage1(
    preset: str = DEFAULT_PRESET,
    cores: int | None = None,
    agents_per_worker: int | None = None,
    device: str = "auto",
    total_steps: int | None = 50_000,
    max_iterations: int | None = None,
    max_runtime_min: float | None = None,
    stop_on_first_completion: bool = False,
    target_pb_seconds: float | None = None,
    patience_iters: int | None = None,
    rollout_len: int = 64,
    episode_max_frames: int = 4800,
    action_repeat: int = 2,
    frontier_prob: float = 0.50,
    lr: float = 3e-4,
    max_ram_gb: float = DEFAULT_MAX_RAM_GB,
    resume: str | None = None,
    no_caffeinate: bool = False,
    seed: int = 42,
    curate_every_iters: int = 20,
    eval_every_iters: int = 25,
    resnap_every_iters: int = 50,
    max_archive_prefix_frames: int = DEFAULT_MAX_ARCHIVE_PREFIX_FRAMES,
    async_ppo: bool = True,
    training_mode: str = "standard",
    speedrun_fresh_archive: bool = True,
    hidden_dim: int | None = None,
) -> dict[str, Any]:
    """Run Stage 1 PPO + RND + Go-Explore training with multi-condition stop rules."""
    console = Console()
    sync_game_project(force=False)
    ckpt_dir = get_checkpoints_dir()
    metrics_path = get_metrics_path()
    archive_pts_path = get_archive_points_path()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Normalize optional stop limits (<= 0 means unlimited)
    step_limit = total_steps if (total_steps is not None and total_steps > 0) else None
    iter_limit = max_iterations if (max_iterations is not None and max_iterations > 0) else None
    runtime_limit_s = (max_runtime_min * 60.0) if (max_runtime_min is not None and max_runtime_min > 0) else None
    target_frames = (target_pb_seconds * 60.0) if (target_pb_seconds is not None and target_pb_seconds > 0) else None
    patience_limit = patience_iters if (patience_iters is not None and patience_iters > 0) else None

    n_workers = resolve_num_workers(preset, cores)
    torch_threads = _apply_cpu_thread_budget(n_workers)
    rec_mode, rec_apw = load_recommended_config()
    apw = agents_per_worker or rec_apw
    eff_mode, rollout_dev, train_dev = _resolve_devices(device if device != "auto" else rec_mode)

    stop_desc = []
    if step_limit is not None:
        stop_desc.append(f"steps={step_limit:,}")
    if iter_limit is not None:
        stop_desc.append(f"iters={iter_limit}")
    if runtime_limit_s is not None:
        stop_desc.append(f"runtime={max_runtime_min:.2f}m")
    if stop_on_first_completion:
        stop_desc.append("first_completion")
    if target_frames is not None:
        stop_desc.append(f"target={target_pb_seconds:.2f}s")
    if patience_limit is not None:
        stop_desc.append(f"patience={patience_limit}")
    if not stop_desc:
        stop_desc.append("until_stopped")

    eff_training_mode = "speedrun" if str(training_mode).lower() == "speedrun" else "standard"
    dedicated_speedrun = eff_training_mode == "speedrun"
    if dedicated_speedrun and eval_every_iters > 0:
        eval_every_iters = min(eval_every_iters, 15)
    if dedicated_speedrun and resnap_every_iters > 0:
        resnap_every_iters = min(resnap_every_iters, 25)

    console.print(
        f"[bold green]Stage 1 PPO Training[/] | mode=[magenta]{eff_training_mode.upper()}[/] | "
        f"preset=[cyan]{preset}[/] workers=[cyan]{n_workers}[/]x{apw}={n_workers * apw} agents | "
        f"device=[cyan]{eff_mode}[/] (rollout={rollout_dev}, train={train_dev}) | "
        f"RAM cap={max_ram_gb:.1f} GB | stop=[yellow]{', '.join(stop_desc)}[/]"
    )

    level_map = LevelMap()
    curator = RunCurator(level_map=level_map)

    # Load checkpoint metadata before building ActorCritic so Net2Net widening works seamlessly
    ckpt: dict[str, Any] | None = None
    ckpt_path: Path | None = None
    ckpt_hidden: int | None = None
    if resume:
        ckpt_path = (ckpt_dir / "latest.pt") if resume == "latest" else Path(resume)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=train_dev, weights_only=False)
        ckpt_hidden = int(ckpt.get("hidden_dim") or infer_hidden_dim(ckpt["model"]))
        eff_hidden = (
            max(ckpt_hidden, int(hidden_dim))
            if (hidden_dim is not None and hidden_dim > 0)
            else ckpt_hidden
        )
    else:
        eff_hidden = int(hidden_dim) if (hidden_dim is not None and hidden_dim > 0) else 256

    model_train = ActorCritic(OBS_DIM, hidden=eff_hidden).to(train_dev)
    need_separate_roll = async_ppo or (rollout_dev != train_dev)
    model_roll = ActorCritic(OBS_DIM, hidden=eff_hidden).to(rollout_dev) if need_separate_roll else model_train
    if need_separate_roll:
        model_roll.load_state_dict({k: v.to(rollout_dev) for k, v in model_train.state_dict().items()})
    rnd = RNDModule(OBS_DIM).to(train_dev)
    rnd_rms = RunningMeanStd()

    opt_ppo = torch.optim.Adam(model_train.parameters(), lr=lr, eps=1e-5)
    opt_rnd = torch.optim.Adam(rnd.predictor.parameters(), lr=lr)

    start_step = 0
    iteration = 0
    best_progress = curator.best_progress_pct
    frontier_peak_prog = best_progress
    best_completion_frames = curator.best_completion_frames
    last_best_ep: dict[str, Any] | None = None
    cur_action_repeat = 1 if dedicated_speedrun else max(1, action_repeat)

    resume_env_state: dict[str, Any] | None = None
    ckpt_bfs_ver = level_map.bfs_version
    bfs_upgraded = False
    snapshot_upgraded = False
    widened_from: int | None = None

    # Resume from checkpoint
    if ckpt is not None and ckpt_path is not None and ckpt_hidden is not None:
        if eff_hidden > ckpt_hidden:
            widened_from = ckpt_hidden
            widened_sd = widen_actor_critic(ckpt["model"], new_hidden=eff_hidden, noise_std=1e-4, seed=seed)
            old_m = ActorCritic(OBS_DIM, hidden=ckpt_hidden).to(train_dev)
            old_m.load_state_dict(ckpt["model"])
            old_m.eval()
            model_train.load_state_dict(widened_sd)
            model_train.eval()
            with torch.no_grad():
                probe_obs = torch.randn(16, OBS_DIM, device=train_dev)
                ol, ov = old_m(probe_obs)
                nl, nv = model_train(probe_obs)
                d_logits = float((nl - ol).abs().max().item())
                d_val = float((nv - ov).abs().max().item())
            model_train.train()
            del old_m
            console.print(
                f"[bold magenta]Net2Net Widening:[/] ActorCritic {ckpt_hidden} -> {eff_hidden} "
                f"(parity max|Δlogits|={d_logits:.2e}, max|Δvalue|={d_val:.2e}; fresh opt_ppo, RND/archive preserved)"
            )
        else:
            model_train.load_state_dict(ckpt["model"])
            opt_ppo.load_state_dict(ckpt["opt_ppo"])
        model_roll.load_state_dict({k: v.to(rollout_dev) for k, v in model_train.state_dict().items()})
        rnd.load_state_dict(ckpt["rnd"])
        opt_rnd.load_state_dict(ckpt["opt_rnd"])
        if ckpt.get("rnd_rms"):
            rnd_rms.load_state_dict(ckpt["rnd_rms"])
        resume_env_state = ckpt.get("env_state")
        ckpt_bfs_ver = int(ckpt.get("bfs_version", 1))
        bfs_upgraded = ckpt_bfs_ver != level_map.bfs_version
        ckpt_snap_ver = int(ckpt.get("snapshot_version", 2))
        snapshot_upgraded = ckpt_snap_ver < SNAPSHOT_VERSION
        start_step = int(ckpt.get("global_step", 0))
        iteration = int(ckpt.get("iteration", 0))
        if snapshot_upgraded:
            # Legacy v2 archives had spawn-fireplace restore drift; keep weights/RND/visit_counts
            # and rebuild the Go-Explore archive cleanly from verified Frame-0 AI runs.
            best_progress = curator.best_progress_pct
            frontier_peak_prog = best_progress
        else:
            best_progress = max(best_progress, float(ckpt.get("best_progress", 0.0)))
            frontier_peak_prog = max(
                best_progress,
                float(ckpt.get("frontier_peak_prog", 0.0)),
            )
        if ckpt.get("best_completion_frames") is not None:
            bcf = int(ckpt["best_completion_frames"])
            best_completion_frames = bcf if best_completion_frames is None else min(best_completion_frames, bcf)
        cur_action_repeat = 1 if dedicated_speedrun else int(ckpt.get("action_repeat", cur_action_repeat))
        arch_n = len(resume_env_state.get("archive", [])) if isinstance(resume_env_state, dict) else 0
        console.print(
            f"[yellow]Resumed from {ckpt_path} at step {start_step:,}, iter {iteration}, hidden={eff_hidden}"
            + (
                f" (upgrading snapshot v{ckpt_snap_ver}->v{SNAPSHOT_VERSION}: purging {arch_n} drifted v2 cells, keeping weights/RND/counts)[/]"
                if snapshot_upgraded
                else (f" (restoring {arch_n} Go-Explore cells)[/]" if arch_n else "[/]")
            )
        )

    stop_requested = False
    stop_reason: str | None = None

    def _handle_sigint(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        console.print("\n[yellow]Pause requested (saving checkpoint after current rollout)...[/]")

    prev_handler = signal.signal(signal.SIGINT, _handle_sigint)
    caff_proc = None if no_caffeinate else _start_caffeinate()

    global_step = start_step
    session_iters = 0
    no_improve_iters = 0
    session_prev_best_prog = best_progress
    session_prev_best_cf = best_completion_frames
    session_completed_any = False

    gamma = 0.99
    gae_lambda = 0.95
    clip_coef = 0.2
    ent_coef = 0.008
    vf_coef = 0.5
    rnd_coef = 0.2
    ppo_epochs = 3
    last_iter_entropy = 1.0
    last_pg_loss = 0.0
    last_vf_loss = 0.0
    last_ent = 1.0
    last_rnd_loss = 0.0
    last_ppo_wall_ms = 0.0
    last_pb_ckpt_prog = best_progress
    last_pb_ckpt_cf = best_completion_frames
    wf_prev_band: int | None = None
    wf_prev_gap: float = 0.0
    wf_prev_lead_pct: float = 0.0
    wf_stagnant_iters: int = 0

    dash_cfg_path = get_dashboard_config_path()
    last_cfg_mtime, last_cfg_rev, _, _ = _read_live_core_config(dash_cfg_path)
    cpu_tracker = _ProcessCpuTracker()
    rescale_count = 0

    t_train_start = time.perf_counter()

    def _run_ppo_rnd_update(
        obs_b: np.ndarray,
        act_b: np.ndarray,
        logp_b: np.ndarray,
        rew_b: np.ndarray,
        done_b: np.ndarray,
        val_b: np.ndarray,
        next_v_arr: np.ndarray,
        cur_ent_coef: float,
        cur_rnd_coef: float,
    ) -> tuple[float, float, float, float, float, int]:
        t_u0 = time.perf_counter()
        r_len, env_n = rew_b.shape
        obs_flat_t = torch.from_numpy(obs_b.reshape(-1, OBS_DIM)).to(train_dev, dtype=torch.float32)
        with torch.no_grad():
            rnd_err = rnd.intrinsic_error(obs_flat_t).cpu().numpy()
        rnd_rms.update(rnd_err)
        rnd_norm = np.clip(rnd_err / rnd_rms.std(), 0.0, 5.0).reshape(r_len, env_n)
        total_rew_buf = rew_b + cur_rnd_coef * rnd_norm.astype(np.float32)

        adv_buf = np.zeros((r_len, env_n), dtype=np.float32)
        last_gae = np.zeros(env_n, dtype=np.float32)
        for t in reversed(range(r_len)):
            non_term = 1.0 - done_b[t]
            next_v = next_v_arr if t == r_len - 1 else val_b[t + 1]
            delta = total_rew_buf[t] + gamma * next_v * non_term - val_b[t]
            last_gae = delta + gamma * gae_lambda * non_term * last_gae
            adv_buf[t] = last_gae
        ret_buf = adv_buf + val_b

        b_obs = obs_flat_t
        b_act = torch.from_numpy(act_b.reshape(-1)).to(train_dev)
        b_logp = torch.from_numpy(logp_b.reshape(-1)).to(train_dev)
        b_adv = torch.from_numpy(adv_buf.reshape(-1)).to(train_dev)
        b_ret = torch.from_numpy(ret_buf.reshape(-1)).to(train_dev)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        batch_n = b_obs.shape[0]
        mb = compute_minibatch_size(batch_n)
        pg_v = 0.0
        vf_v = 0.0
        ent_v = 0.0
        for _epoch in range(ppo_epochs):
            perm = torch.randperm(batch_n, device=train_dev)
            for start in range(0, batch_n, mb):
                idx = perm[start : start + mb]
                _, new_logp, ent, new_val = model_train.get_action_and_value(b_obs[idx], b_act[idx])
                ratio = (new_logp - b_logp[idx]).exp()
                surr1 = ratio * b_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * b_adv[idx]
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = F.mse_loss(new_val, b_ret[idx])
                ent_loss = ent.mean()
                loss = pg_loss + vf_coef * vf_loss - cur_ent_coef * ent_loss

                opt_ppo.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model_train.parameters(), 0.5)
                opt_ppo.step()

                pg_v = float(pg_loss.item())
                vf_v = float(vf_loss.item())
                ent_v = float(ent_loss.item())

        r_idx = torch.randperm(batch_n, device=train_dev)[: min(1024, batch_n)]
        rnd_loss = rnd.intrinsic_error(b_obs[r_idx]).mean()
        opt_rnd.zero_grad()
        rnd_loss.backward()
        opt_rnd.step()
        if train_dev.type == "mps":
            torch.mps.synchronize()
        return pg_v, vf_v, ent_v, float(rnd_loss.item()), (time.perf_counter() - t_u0) * 1000.0, mb

    def _save_ckpt(path: Path, env_ref: GodotVecEnv | None = None) -> None:
        tmp = path.with_suffix(".pt.tmp")
        payload: dict[str, Any] = {
            "model": model_train.state_dict(),
            "rnd": rnd.state_dict(),
            "rnd_rms": rnd_rms.state_dict(),
            "opt_ppo": opt_ppo.state_dict(),
            "opt_rnd": opt_rnd.state_dict(),
            "global_step": global_step,
            "iteration": iteration,
            "best_progress": best_progress,
            "frontier_peak_prog": frontier_peak_prog,
            "best_completion_frames": best_completion_frames,
            "bfs_version": level_map.bfs_version,
            "snapshot_version": SNAPSHOT_VERSION,
            "training_mode": eff_training_mode,
            "hidden_dim": int(eff_hidden),
            "action_repeat": cur_action_repeat,
            "preset": preset,
            "workers": n_workers,
            "agents_per_worker": apw,
            "session_elapsed_s": round(time.perf_counter() - t_train_start, 2),
            "saved_at": time.time(),
        }
        if env_ref is not None:
            payload["env_state"] = env_ref.export_resume_state()
        torch.save(payload, tmp)
        tmp.replace(path)

    def _export_live_archive_points(env_ref: GodotVecEnv) -> None:
        try:
            pts_payload = env_ref.archive.export_points(max_points=1200)
            pts_payload["updated_at"] = time.time()
            pts_payload["iteration"] = iteration
            pts_payload["frontier_peak_prog"] = round(frontier_peak_prog, 2)
            _atomic_write_json(archive_pts_path, pts_payload)
        except Exception:
            pass

    completions_total = 0
    last_anomaly_curate_iter = -10**9
    speedrun_mode_active = best_completion_frames is not None
    curate_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    eval_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    ppo_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_curation_futs: list[concurrent.futures.Future] = []
    pending_eval_fut: concurrent.futures.Future | None = None
    pending_resnap_fut: concurrent.futures.Future | None = None
    pending_seed_fut: concurrent.futures.Future | None = None
    pending_ppo_fut: concurrent.futures.Future | None = None
    frame0_eval_count = 0
    frame0_resnap_count = 0

    def _sync_roll_weights() -> None:
        if model_roll is not model_train:
            model_roll.load_state_dict({k: v.detach().to(rollout_dev) for k, v in model_train.state_dict().items()})

    def _drain_pending_ppo() -> float:
        nonlocal pending_ppo_fut, last_pg_loss, last_vf_loss, last_ent, last_rnd_loss, last_ppo_wall_ms, last_mb_used
        if pending_ppo_fut is None:
            return 0.0
        t_w0 = time.perf_counter()
        last_pg_loss, last_vf_loss, last_ent, last_rnd_loss, last_ppo_wall_ms, last_mb_used = pending_ppo_fut.result()
        pending_ppo_fut = None
        _sync_roll_weights()
        return time.perf_counter() - t_w0

    last_mb_used = 512

    def _activate_speedrun_mode(env_ref: GodotVecEnv, cf: int, winning_actions: bytes | None = None) -> None:
        nonlocal cur_action_repeat, ent_coef, rnd_coef, speedrun_mode_active, pending_seed_fut
        pruned = env_ref.set_speedrun_target(cf)
        cur_action_repeat = 1
        ent_coef = 0.004
        rnd_coef = 0.05
        if not speedrun_mode_active:
            speedrun_mode_active = True
            console.print(
                f"[bold magenta]Speedrun Optimization Mode active![/] PB={cf}f ({cf / 60.0:.2f}s) | "
                f"1-frame 60Hz precision | pruned {pruned} slower cells | focusing on faster routes."
            )
        elif pruned > 0:
            console.print(
                f"  [green]Speedrun PB tightened to {cf}f ({cf / 60.0:.2f}s)[/] — pruned {pruned} slower archive cells."
            )
        if winning_actions and pending_seed_fut is None:
            pending_seed_fut = eval_exec.submit(
                _seed_archive_from_verified_actions,
                [bytes(winning_actions)],
                level_map,
                180,
            )

    def _reap_curation(env_ref: GodotVecEnv, wait_all: bool = False) -> int:
        nonlocal best_progress, best_completion_frames
        done_count = 0
        still_running: list[concurrent.futures.Future] = []
        for fut in pending_curation_futs:
            if wait_all or fut.done():
                try:
                    res_c = fut.result()
                except Exception as exc:
                    console.print(f"  [red]Curation error:[/] {exc}")
                    res_c = None
                if res_c is not None:
                    done_count += 1
                    ent_meta = res_c["entry"]
                    if ent_meta["max_progress_pct"] > best_progress:
                        best_progress = ent_meta["max_progress_pct"]
                    if ent_meta["completed"] and ent_meta["completion_frames"] is not None:
                        cf = int(ent_meta["completion_frames"])
                        if best_completion_frames is None or cf < best_completion_frames:
                            best_completion_frames = cf
                            try:
                                rdata = load_replay(Path(res_c["path"]))
                                win_acts = bytes(rle_decode(rdata["inputs_rle"]))
                            except Exception:
                                win_acts = None
                            _activate_speedrun_mode(env_ref, cf, win_acts)
                    console.print(
                        f"  [magenta]Curated[/] {ent_meta['run_id']} "
                        f"prog={ent_meta['max_progress_pct']:.1f}% tags={ent_meta['tags']}"
                    )
            else:
                still_running.append(fut)
        pending_curation_futs[:] = still_running
        return done_count

    def _reap_eval_and_resnap(env_ref: GodotVecEnv, wait_all: bool = False) -> None:
        nonlocal pending_eval_fut, pending_resnap_fut, pending_seed_fut, frame0_eval_count, frame0_resnap_count
        if pending_seed_fut is not None and (wait_all or pending_seed_fut.done()):
            fut = pending_seed_fut
            pending_seed_fut = None
            try:
                snaps = fut.result()
                added = 0
                for st_s, blob_s, pref_s, dpx_s, prog_s in snaps:
                    if env_ref.archive.maybe_add(
                        st_s,
                        blob_s,
                        pref_s,
                        dpx_s,
                        prog_s,
                        interesting=True,
                        best_completion_frames=env_ref.best_completion_frames,
                    ):
                        c = env_ref.archive.cells.get(env_ref.archive.cell_key(st_s))
                        if c is not None:
                            c.verified_frame0 = True
                        added += 1
                if added > 0:
                    console.print(
                        f"  [cyan]Seeded {added} zero-drift Frame-0 split cells into v3 archive[/]"
                    )
            except Exception as exc:
                console.print(f"  [yellow]Archive split seed skipped:[/] {exc}")

        if pending_eval_fut is not None and (wait_all or pending_eval_fut.done()):
            fut = pending_eval_fut
            pending_eval_fut = None
            try:
                ev = fut.result()
                frame0_eval_count += 1
                for st_s, blob_s, pref_s, dpx_s, prog_s in ev.get("snapshots", []):
                    if env_ref.archive.maybe_add(
                        st_s,
                        blob_s,
                        pref_s,
                        dpx_s,
                        prog_s,
                        interesting=True,
                        best_completion_frames=env_ref.best_completion_frames,
                    ):
                        c = env_ref.archive.cells.get(env_ref.archive.cell_key(st_s))
                        if c is not None:
                            c.verified_frame0 = True
                if ev["actions"] and (
                    (ev["completed"] and (best_completion_frames is None or ev["frames"] < best_completion_frames))
                    or (best_completion_frames is None and ev["max_progress_pct"] > best_progress + 0.25)
                ):
                    pending_curation_futs.append(
                        curate_exec.submit(
                            curator.evaluate_and_curate,
                            bytes(ev["actions"]),
                            iteration,
                            "train",
                            ["eval_frame0"],
                            f"Frame-0 Eval (it {iteration})",
                            False,
                            True,
                            0,
                        )
                    )
            except Exception as exc:
                console.print(f"  [yellow]Frame-0 eval skipped:[/] {exc}")

        if pending_resnap_fut is not None and (wait_all or pending_resnap_fut.done()):
            fut = pending_resnap_fut
            pending_resnap_fut = None
            try:
                rlist = fut.result()
                for rr in rlist:
                    frame0_resnap_count += 1
                    orig_key = rr["orig_key"]
                    old_prog = rr["old_prog"]
                    peak_prog = rr["peak_prog"]
                    end_prog = rr["end_prog"]
                    if rr["completed"]:
                        cf = rr.get("completion_frames")
                        if best_completion_frames is None or (cf is not None and cf < best_completion_frames):
                            pending_curation_futs.append(
                                curate_exec.submit(
                                    curator.evaluate_and_curate,
                                    bytes(rr["end_prefix"]),
                                    iteration,
                                    "train",
                                    ["resnap_frame0"],
                                    f"Frame-0 Re-Snap Win (it {iteration})",
                                    True,
                                    True,
                                    0,
                                )
                            )
                    elif end_prog >= old_prog - 2.5 and rr["end_blob"] is not None:
                        cell = env_ref.archive.cells.get(orig_key)
                        if cell is not None:
                            cell.blob = rr["end_blob"]
                            cell.state = dict(rr["end_st"])
                            cell.best_dist_px = rr["end_dpx"]
                            cell.progress_pct = end_prog
                            cell.verified_frame0 = True
                    elif peak_prog < old_prog - 5.0:
                        # Stale/drifted legacy cell: remove it and add clean Frame-0 peak snapshot
                        env_ref.archive.cells.pop(orig_key, None)
                        if rr["peak_blob"] is not None and peak_prog > 0.0:
                            env_ref.archive.maybe_add(
                                rr["peak_st"],
                                rr["peak_blob"],
                                rr["peak_prefix"],
                                rr["peak_dpx"],
                                peak_prog,
                                interesting=True,
                                best_completion_frames=env_ref.best_completion_frames,
                            )
                            c_new = env_ref.archive.cells.get(env_ref.archive.cell_key(rr["peak_st"]))
                            if c_new is not None:
                                c_new.verified_frame0 = True
                    if not rr["completed"] and best_completion_frames is None and peak_prog > best_progress + 0.25 and rr["peak_prefix"]:
                        pending_curation_futs.append(
                            curate_exec.submit(
                                curator.evaluate_and_curate,
                                bytes(rr["peak_prefix"]),
                                iteration,
                                "train",
                                ["resnap_frame0"],
                                f"Frame-0 Re-Snap PB (it {iteration})",
                                False,
                                True,
                                0,
                            )
                        )
            except Exception as exc:
                console.print(f"  [yellow]Frame-0 re-snap skipped:[/] {exc}")

    try:
        with GodotVecEnv(
            num_workers=n_workers,
            agents_per_worker=apw,
            max_episode_frames=episode_max_frames,
            frontier_prob=frontier_prob,
            action_repeat=1 if dedicated_speedrun else cur_action_repeat,
            seed=seed,
            level_map=level_map,
            max_archive_prefix_frames=max_archive_prefix_frames,
            training_mode=eff_training_mode,
        ) as env:
            if resume_env_state is not None:
                if dedicated_speedrun and speedrun_fresh_archive:
                    # Shed legacy stalled archive blobs while keeping weights, RND, visit_counts & PB target,
                    # then seed clean zero-drift Frame-0 splits across all 10 bands from the fastest verified AI win
                    # (100% pure AI, never human) and initialize real 5% split baselines immediately!
                    env.load_resume_state(
                        {
                            "visit_counts": resume_env_state.get("visit_counts", {}),
                            "best_split_frames": resume_env_state.get("best_split_frames", {}),
                        },
                        rescore_bfs=False,
                    )
                    idx_runs = load_index(get_runs_index_path()).get("runs", [])
                    ai_runs = [
                        r for r in idx_runs
                        if r.get("source") != "human" and "human" not in (r.get("tags") or [])
                    ]
                    ai_runs.sort(
                        key=lambda r: (
                            0 if r.get("completed") else 1,
                            r.get("completion_frames")
                            if r.get("completed") and r.get("completion_frames") is not None
                            else 10**9,
                            -float(r.get("max_progress_pct", 0.0)),
                        )
                    )
                    seed_seq: bytes | None = None
                    for r in ai_runs[:1]:
                        rpath = get_runs_dir() / Path(r["file"]).name
                        if rpath.exists():
                            try:
                                rd = load_replay(rpath)
                                raw_seq = bytes(rle_decode(rd.get("inputs_rle", [])))
                                if raw_seq:
                                    seed_seq = raw_seq
                            except Exception:
                                pass
                    seeded_n = 0
                    if seed_seq:
                        snaps = _seed_archive_from_verified_actions([seed_seq], level_map, step_interval_frames=90)
                        for st_s, blob_s, pref_s, dpx_s, prog_s in snaps:
                            if env.archive.maybe_add(
                                st_s,
                                blob_s,
                                pref_s,
                                dpx_s,
                                prog_s,
                                interesting=True,
                                best_completion_frames=best_completion_frames,
                            ):
                                c_s = env.archive.cells.get(env.archive.cell_key(st_s))
                                if c_s is not None:
                                    c_s.verified_frame0 = True
                                seeded_n += 1
                            if prog_s >= 5.0 and len(pref_s) > 0:
                                m_band = min(100, int(prog_s // 5.0) * 5)
                                prev_sf = env.best_split_frames.get(m_band)
                                if prev_sf is None or len(pref_s) < prev_sf:
                                    env.best_split_frames[m_band] = len(pref_s)
                    console.print(
                        f"[bold magenta]Dedicated Speedrun Mode:[/] seeded {seeded_n} zero-drift Frame-0 split cells "
                        f"across all 10 bands from fastest verified AI run (splits={env.split_summary_sec()})."
                    )
                elif snapshot_upgraded:
                    # Restore visit_counts only; drop drifted v2 archive blobs and re-seed from verified AI runs
                    env.load_resume_state({"visit_counts": resume_env_state.get("visit_counts", {})}, rescore_bfs=False)
                    idx_runs = load_index(get_runs_index_path()).get("runs", [])
                    ai_runs = [
                        r for r in idx_runs
                        if r.get("source") != "human" and "human" not in (r.get("tags") or [])
                    ]
                    ai_runs.sort(
                        key=lambda r: (
                            0 if r.get("completed") else 1,
                            r.get("completion_frames") if r.get("completed") and r.get("completion_frames") is not None else 10**9,
                            -float(r.get("max_progress_pct", 0.0)),
                        )
                    )
                    seed_seqs: list[bytes] = []
                    for r in ai_runs[:2]:
                        rpath = get_runs_dir() / Path(r["file"]).name
                        if rpath.exists():
                            try:
                                rd = load_replay(rpath)
                                seq = bytes(rle_decode(rd.get("inputs_rle", [])))
                                if seq:
                                    seed_seqs.append(seq)
                            except Exception:
                                pass
                    if seed_seqs:
                        pending_seed_fut = eval_exec.submit(
                            _seed_archive_from_verified_actions,
                            seed_seqs,
                            level_map,
                            180,
                        )
                else:
                    n_rescored = env.load_resume_state(resume_env_state, rescore_bfs=bfs_upgraded)
                    if bfs_upgraded:
                        best_progress = max((c.progress_pct for c in env.archive.cells.values()), default=0.0)
                        frontier_peak_prog = max(best_progress, env.archive_peak_prog)
                        session_prev_best_prog = best_progress
                        console.print(
                            f"[cyan]BFS map upgraded v{ckpt_bfs_ver} -> v{level_map.bfs_version}; "
                            f"re-scored {n_rescored} archive cells (PB baseline={best_progress:.2f}%, "
                            f"frontier={frontier_peak_prog:.2f}%)[/]"
                        )
                    else:
                        frontier_peak_prog = max(frontier_peak_prog, env.archive_peak_prog)
                        if dedicated_speedrun:
                            # Merge any faster verified AI splits (e.g. newly Stage-2-polished PB) into kept archive
                            idx_runs = load_index(get_runs_index_path()).get("runs", [])
                            ai_runs = [
                                r for r in idx_runs
                                if r.get("source") != "human" and "human" not in (r.get("tags") or [])
                            ]
                            ai_runs.sort(
                                key=lambda r: (
                                    0 if r.get("completed") else 1,
                                    r.get("completion_frames")
                                    if r.get("completed") and r.get("completion_frames") is not None
                                    else 10**9,
                                    -float(r.get("max_progress_pct", 0.0)),
                                )
                            )
                            merged_n = 0
                            for r in ai_runs[:1]:
                                rpath = get_runs_dir() / Path(r["file"]).name
                                if rpath.exists():
                                    try:
                                        rd = load_replay(rpath)
                                        raw_seq = bytes(rle_decode(rd.get("inputs_rle", [])))
                                        if raw_seq:
                                            snaps = _seed_archive_from_verified_actions(
                                                [raw_seq], level_map, step_interval_frames=90
                                            )
                                            for st_s, blob_s, pref_s, dpx_s, prog_s in snaps:
                                                if env.archive.maybe_add(
                                                    st_s,
                                                    blob_s,
                                                    pref_s,
                                                    dpx_s,
                                                    prog_s,
                                                    interesting=True,
                                                    best_completion_frames=best_completion_frames,
                                                ):
                                                    c_s = env.archive.cells.get(env.archive.cell_key(st_s))
                                                    if c_s is not None:
                                                        c_s.verified_frame0 = True
                                                    merged_n += 1
                                                if prog_s >= 5.0 and len(pref_s) > 0:
                                                    m_band = min(100, int(prog_s // 5.0) * 5)
                                                    prev_sf = env.best_split_frames.get(m_band)
                                                    if prev_sf is None or len(pref_s) < prev_sf:
                                                        env.best_split_frames[m_band] = len(pref_s)
                                    except Exception:
                                        pass
                            # Also merge faster unstitchable segment prefixes saved by v11 Stage 2 Segment Polish
                            seg_seeds_merged = 0
                            seg_seeds_path = get_segment_seeds_path()
                            if seg_seeds_path.exists():
                                try:
                                    seg_data = json.loads(seg_seeds_path.read_text(encoding="utf-8"))
                                    seg_seqs: list[bytes] = []
                                    for item in (seg_data if isinstance(seg_data, list) else []):
                                        rle = item.get("inputs_rle")
                                        if rle:
                                            seq_b = bytes(rle_decode(rle))
                                            if seq_b:
                                                seg_seqs.append(seq_b)
                                    if seg_seqs:
                                        snaps = _seed_archive_from_verified_actions(
                                            seg_seqs, level_map, step_interval_frames=60
                                        )
                                        for st_s, blob_s, pref_s, dpx_s, prog_s in snaps:
                                            if env.archive.maybe_add(
                                                st_s,
                                                blob_s,
                                                pref_s,
                                                dpx_s,
                                                prog_s,
                                                interesting=True,
                                                best_completion_frames=best_completion_frames,
                                            ):
                                                c_s = env.archive.cells.get(env.archive.cell_key(st_s))
                                                if c_s is not None:
                                                    c_s.verified_frame0 = True
                                                seg_seeds_merged += 1
                                            if prog_s >= 5.0 and len(pref_s) > 0:
                                                m_band = min(100, int(prog_s // 5.0) * 5)
                                                prev_sf = env.best_split_frames.get(m_band)
                                                if prev_sf is None or len(pref_s) < prev_sf:
                                                    env.best_split_frames[m_band] = len(pref_s)
                                except Exception:
                                    pass
                            wf_b0, wf_g0 = env.wavefront_info()
                            console.print(
                                f"[bold magenta]Dedicated Speedrun Mode (v11 Wavefront):[/] hidden={eff_hidden} | "
                                f"kept {len(env.archive.cells)} archive cells "
                                f"(merged {merged_n} PB splits + {seg_seeds_merged} segment seeds) | "
                                f"active wavefront={wf_b0} (+{wf_g0:.1f}s) | splits={env.split_summary_sec()}"
                            )
            if best_completion_frames is not None:
                _activate_speedrun_mode(env, best_completion_frames, None)
            obs = env.reset_all()
            n_envs = env.num_envs
            cpu_tracker.sample()  # prime child Godot worker PIDs after spawn

            # Pre-check if step limit already reached on resume
            if step_limit is not None and global_step >= step_limit:
                stop_reason = "total_steps"

            while stop_reason is None and not stop_requested:
                # Check for live mid-training core rescale from Dashboard topbar
                cur_mtime, cur_rev, cfg_cores, cfg_preset = _read_live_core_config(dash_cfg_path)
                if cfg_cores is not None and (cur_mtime > last_cfg_mtime or cur_rev > last_cfg_rev):
                    last_cfg_mtime, last_cfg_rev = cur_mtime, cur_rev
                    target_workers = max(1, min(int(cfg_cores), CPU_COUNT))
                    if target_workers != n_workers:
                        old_w, old_envs = n_workers, n_envs
                        _drain_pending_ppo()
                        obs = env.resize_workers(target_workers, current_obs=obs)
                        n_workers = env.num_workers
                        n_envs = env.num_envs
                        torch_threads = _apply_cpu_thread_budget(n_workers)
                        if cfg_preset:
                            preset = cfg_preset
                        rescale_count += 1
                        cpu_tracker.sample()  # prime any newly spawned workers
                        console.print(
                            f"[bold cyan][Live Rescale][/] workers {old_w} -> {n_workers} "
                            f"({old_envs} -> {n_envs} agents, torch_threads={torch_threads})"
                        )

                # Track active wavefront gap & periodically prune obsolete legacy cells in Speedrun Mode
                wf_band: int | None = None
                wf_gap: float = 0.0
                wf_lead_pct: float = 0.0
                wf_lead_sec: float = 0.0
                if dedicated_speedrun:
                    if session_iters > 0 and session_iters % 50 == 0:
                        env.archive.prune_obsolete_legacy(margin_sec=15.0)
                    wf_band, wf_gap = env.wavefront_info()
                    wf_lead_pct = env.last_wavefront_fast_lead_pct
                    wf_lead_sec = env.last_wavefront_fast_lead_sec
                    if wf_band != wf_prev_band or wf_gap < wf_prev_gap - 0.5 or wf_lead_pct > wf_prev_lead_pct + 0.25:
                        wf_stagnant_iters = 0
                        wf_prev_lead_pct = wf_lead_pct if wf_band != wf_prev_band else max(wf_prev_lead_pct, wf_lead_pct)
                        wf_prev_band = wf_band
                        wf_prev_gap = wf_gap
                    else:
                        wf_stagnant_iters += 1
                    env.wavefront_stagnant_iters = wf_stagnant_iters

                # Adaptive plateau entropy & curiosity boost (pre-completion only; Speedrun Mode stays sharp)
                ent_coef, rnd_coef = compute_adaptive_coefs(
                    no_improve_iters,
                    last_iter_entropy,
                    speedrun_mode_active,
                    dedicated_speedrun=dedicated_speedrun,
                    wavefront_stagnant_iters=wf_stagnant_iters,
                )

                t_iter = time.perf_counter()
                t_godot_sum = 0.0
                t_ppo_wait = 0.0
                env.action_repeat = cur_action_repeat

                obs_buf = np.zeros((rollout_len, n_envs, OBS_DIM), dtype=np.float32)
                act_buf = np.zeros((rollout_len, n_envs), dtype=np.int64)
                logp_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
                rew_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
                done_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
                val_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)

                finished_this_iter: list[dict[str, Any]] = []
                for t in range(rollout_len):
                    obs_buf[t] = obs
                    acts, logps, vals = model_roll.act_np(obs, rollout_dev)
                    next_obs, rews, dones, fin_eps = env.step(acts)
                    t_godot_sum += env.last_godot_ipc_s
                    act_buf[t] = acts
                    logp_buf[t] = logps
                    rew_buf[t] = rews
                    done_buf[t] = dones.astype(np.float32)
                    val_buf[t] = vals
                    obs = next_obs
                    global_step += n_envs * cur_action_repeat
                    if fin_eps:
                        finished_this_iter.extend(fin_eps)

                # Bootstrap value
                with torch.no_grad():
                    _, _, next_vals = model_roll.act_np(obs, rollout_dev)

                # 1-iteration async PPO pipeline: join previous background PPO update (if any)
                # so model_train is idle & model_roll receives fresh weights, then run/submit this update.
                t_ppo_wait += _drain_pending_ppo()
                run_sync_this_iter = (not async_ppo) or (session_iters == 0)
                if run_sync_this_iter:
                    t_p0 = time.perf_counter()
                    last_pg_loss, last_vf_loss, last_ent, last_rnd_loss, last_ppo_wall_ms, last_mb_used = (
                        _run_ppo_rnd_update(
                            obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, next_vals, ent_coef, rnd_coef
                        )
                    )
                    _sync_roll_weights()
                    t_ppo_wait += time.perf_counter() - t_p0

                iteration += 1

                # Track best progress / completions & submit notable runs to Curator
                iter_best_prog = float(np.max(env.ep_best_prog))
                iter_completions = 0
                curated_count = 0
                for ep in finished_this_iter:
                    if ep["max_progress_pct"] > iter_best_prog:
                        iter_best_prog = ep["max_progress_pct"]
                    if ep["completed"]:
                        iter_completions += 1
                        completions_total += 1
                        # Curriculum: unlock 1-frame (60 Hz) control once completions begin!
                        if cur_action_repeat > 1:
                            cur_action_repeat = 1
                            console.print("[bold magenta]First completion! Unlocking 1-frame (60 Hz) TAS precision.[/]")
                    if (
                        last_best_ep is None
                        or (ep["completed"] and not last_best_ep["completed"])
                        or (ep["completed"] and last_best_ep["completed"] and ep["frames"] < last_best_ep["frames"])
                        or (not last_best_ep["completed"] and ep["max_progress_pct"] > last_best_ep["max_progress_pct"])
                    ):
                        last_best_ep = ep

                # Reap any completed background curation / Frame-0 eval / re-snap jobs
                _reap_eval_and_resnap(env, wait_all=False)
                curated_count = _reap_curation(env, wait_all=False)

                # Periodic Frame-0 re-snapping of top unverified frontier cells (async, non-blocking)
                # eval_exec(max_workers=1) naturally serializes eval and resnap jobs without stalling workers.
                if (
                    resnap_every_iters > 0
                    and (session_iters + 1) % resnap_every_iters == 0
                    and pending_resnap_fut is None
                    and env.archive.cells
                ):
                    unverified = [
                        c for c in env.archive.cells.values()
                        if not c.verified_frame0 and len(c.action_prefix) > 0
                    ]
                    unverified.sort(key=lambda c: (c.progress_pct, c.score), reverse=True)
                    top_to_resnap = [
                        (c.key, bytes(c.action_prefix), float(c.progress_pct))
                        for c in unverified[:4]
                    ]
                    if top_to_resnap:
                        pending_resnap_fut = eval_exec.submit(
                            _run_frame0_resnap,
                            top_to_resnap,
                            level_map,
                        )
                if (
                    eval_every_iters > 0
                    and (session_iters + 1) % eval_every_iters == 0
                    and pending_eval_fut is None
                ):
                    cpu_sd = {k: v.detach().cpu().clone() for k, v in model_train.state_dict().items()}
                    eval_horizon = (
                        min(max(episode_max_frames, 5400), best_completion_frames + 60)
                        if best_completion_frames is not None
                        else max(episode_max_frames, 5400)
                    )
                    pending_eval_fut = eval_exec.submit(
                        _run_frame0_policy_eval,
                        cpu_sd,
                        level_map,
                        eval_horizon,
                        cur_action_repeat,
                    )

                # Submit completions (strictly faster once won!), new PBs, throttled anomaly hints, and periodic milestones asynchronously
                if finished_this_iter and len(pending_curation_futs) < 6:
                    candidates = sorted(
                        finished_this_iter,
                        key=lambda e: (0 if e["completed"] else 1, e["frames"] if e["completed"] else 10**9, -e["max_progress_pct"]),
                    )
                    to_check: list[tuple[dict[str, Any], list[str]]] = []
                    best_ep = candidates[0]
                    is_milestone = (iteration % max(1, curate_every_iters) == 0)
                    is_faster_win = best_ep["completed"] and (
                        best_completion_frames is None or best_ep["frames"] < best_completion_frames
                    )
                    is_pb_prog = (
                        best_completion_frames is None
                        and best_ep["max_progress_pct"] > best_progress + 0.5
                    )
                    can_check_anomaly = (
                        len(pending_curation_futs) == 0
                        and (iteration - last_anomaly_curate_iter) >= 10
                    )
                    extra = ["milestone"] if is_milestone else []
                    if is_faster_win or is_pb_prog or (is_milestone and len(pending_curation_futs) < 2):
                        to_check.append((best_ep, extra))
                    elif best_ep["anomaly_hint"] and can_check_anomaly:
                        to_check.append((best_ep, extra))
                        last_anomaly_curate_iter = iteration
                    for ep in candidates[1:]:
                        if ep["completed"] and (
                            best_completion_frames is None or ep["frames"] < best_completion_frames
                        ):
                            to_check.append((ep, []))
                            if len(to_check) >= 2:
                                break
                        elif ep["anomaly_hint"] and can_check_anomaly:
                            to_check.append((ep, []))
                            last_anomaly_curate_iter = iteration
                            can_check_anomaly = False
                            if len(to_check) >= 2:
                                break

                    for ep, extra in to_check:
                        pending_curation_futs.append(
                            curate_exec.submit(
                                curator.evaluate_and_curate,
                                bytes(ep["actions"]),
                                iteration,
                                "train",
                                extra,
                                "",
                                False,
                                True,
                                0,
                            )
                        )

                # RAM safeguard + live CPU usage telemetry (trainer + child Godot workers)
                rss_gb, job_cpu_cores, host_cpu_pct = cpu_tracker.sample()
                last_iter_entropy = last_ent
                if rss_gb > max_ram_gb * 0.85:
                    env.trim_memory()
                    gc.collect()
                    if train_dev.type == "mps":
                        torch.mps.empty_cache()

                # Update live frontier peak progress
                arch_peak_now = env.archive_peak_prog
                frontier_peak_prog = max(frontier_peak_prog, arch_peak_now, iter_best_prog, best_progress)

                # Save checkpoint periodically (every 10 iters + first session iter) & protected milestones
                # Note: model_train is guaranteed idle right here before submitting async PPO for this iter.
                if session_iters == 0 or iteration % 10 == 0:
                    _save_ckpt(ckpt_dir / "latest.pt", env)
                    _export_live_archive_points(env)
                if iteration % 10 == 0:
                    _save_ckpt(ckpt_dir / f"ckpt_it{iteration:04d}.pt", env)
                    _prune_checkpoints(ckpt_dir, keep_recent=3)

                # Protected milestone checkpoints (never deleted by _prune_checkpoints)
                first_comp_ckpt = ckpt_dir / "ckpt_first_completion.pt"
                if best_completion_frames is not None and not first_comp_ckpt.exists():
                    _save_ckpt(first_comp_ckpt, env)
                    console.print(f"  [bold green]Protected milestone saved:[/] {first_comp_ckpt.name}")
                pb_improved_milestone = (
                    best_completion_frames is not None
                    and (last_pb_ckpt_cf is None or best_completion_frames < last_pb_ckpt_cf)
                ) or (
                    best_completion_frames is None and best_progress >= last_pb_ckpt_prog + 2.0
                )
                if pb_improved_milestone:
                    _save_ckpt(ckpt_dir / "ckpt_best_pb.pt", env)
                    last_pb_ckpt_prog = best_progress
                    last_pb_ckpt_cf = best_completion_frames

                # Track improvement for patience condition
                session_iters += 1
                if iter_completions > 0:
                    session_completed_any = True
                improved_this_iter = (best_progress > session_prev_best_prog + 0.05) or (
                    best_completion_frames is not None
                    and (session_prev_best_cf is None or best_completion_frames < session_prev_best_cf)
                )
                if improved_this_iter:
                    no_improve_iters = 0
                    session_prev_best_prog = best_progress
                    session_prev_best_cf = best_completion_frames
                else:
                    no_improve_iters += 1

                elapsed_now = time.perf_counter() - t_train_start
                # Evaluate multi-condition "first-hit wins" stop rules
                if stop_requested:
                    stop_reason = "manual_stop"
                elif runtime_limit_s is not None and elapsed_now >= runtime_limit_s:
                    stop_reason = "max_runtime"
                elif iter_limit is not None and session_iters >= iter_limit:
                    stop_reason = "max_iterations"
                elif step_limit is not None and global_step >= step_limit:
                    stop_reason = "total_steps"
                elif stop_on_first_completion and session_completed_any:
                    stop_reason = "first_completion"
                elif (
                    target_frames is not None
                    and best_completion_frames is not None
                    and best_completion_frames <= target_frames
                ):
                    stop_reason = "target_pb"
                elif patience_limit is not None and no_improve_iters >= patience_limit:
                    stop_reason = "patience"

                # Submit iter's PPO/RND update asynchronously to overlap with next rollout
                if not run_sync_this_iter:
                    pending_ppo_fut = ppo_exec.submit(
                        _run_ppo_rnd_update,
                        obs_buf,
                        act_buf,
                        logp_buf,
                        rew_buf,
                        done_buf,
                        val_buf,
                        next_vals,
                        ent_coef,
                        rnd_coef,
                    )

                dt = max(1e-6, time.perf_counter() - t_iter)
                fps = (rollout_len * n_envs * cur_action_repeat) / dt
                t_godot_clamped = min(dt, t_godot_sum)
                t_ppo_clamped = min(max(0.0, dt - t_godot_clamped), t_ppo_wait)
                godot_pct = round(100.0 * t_godot_clamped / dt, 1)
                ppo_pct = round(100.0 * t_ppo_clamped / dt, 1)
                py_pct = round(max(0.0, 100.0 - godot_pct - ppo_pct), 1)
                metric = {
                    "ts": time.time(),
                    "iteration": iteration,
                    "session_iter": session_iters,
                    "global_step": global_step,
                    "fps": round(fps, 1),
                    "godot_pct": godot_pct,
                    "py_pct": py_pct,
                    "ppo_pct": ppo_pct,
                    "ppo_wall_ms": round(last_ppo_wall_ms, 1),
                    "mean_reward": round(float(rew_buf.mean()), 4),
                    "pg_loss": round(last_pg_loss, 4),
                    "vf_loss": round(last_vf_loss, 4),
                    "entropy": round(last_ent, 4),
                    "ent_coef": round(ent_coef, 4),
                    "rnd_loss": round(last_rnd_loss, 5),
                    "iter_best_prog": round(iter_best_prog, 2),
                    "best_progress": round(best_progress, 2),
                    "frontier_peak_prog": round(frontier_peak_prog, 2),
                    "archive_peak_prog": round(arch_peak_now, 2),
                    "best_completion_frames": best_completion_frames,
                    "completions_iter": iter_completions,
                    "completions_total": completions_total,
                    "archive_cells": len(env.archive.cells),
                    "action_repeat": cur_action_repeat,
                    "curated": curated_count,
                    "rss_gb": round(rss_gb, 2),
                    "job_cpu_cores": round(job_cpu_cores, 2),
                    "host_cpu_pct": round(host_cpu_pct, 1),
                    "device": eff_mode,
                    "training_mode": eff_training_mode,
                    "hidden_dim": int(eff_hidden),
                    "splits_sec": env.split_summary_sec(),
                    "wavefront_band": wf_band,
                    "wavefront_gap_sec": round(wf_gap, 2),
                    "wavefront_fast_lead_pct": round(wf_lead_pct, 2),
                    "wavefront_fast_lead_sec": round(wf_lead_sec, 2),
                    "workers": n_workers,
                    "agents_per_worker": apw,
                    "minibatch_size": last_mb_used,
                    "async_ppo": bool(async_ppo),
                    "no_improve_iters": no_improve_iters,
                    "stop_reason": stop_reason,
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(metric) + "\n")

                step_target = f"{step_limit:,}" if step_limit is not None else "∞"
                console.print(
                    f"[cyan]it {iteration:03d}[/] step={global_step:,}/{step_target} "
                    f"fps={fps:,.0f} (G{godot_pct:.0f}/P{py_pct:.0f}/U{ppo_pct:.0f}%) "
                    f"rew={metric['mean_reward']:+.3f} "
                    f"pb={best_progress:.1f}% peak={frontier_peak_prog:.1f}% arch={len(env.archive.cells)} "
                    f"rep={cur_action_repeat} rss={rss_gb:.1f}GB"
                    + (f" [yellow]stop={stop_reason}[/]" if stop_reason else "")
                )

            if stop_reason is None and stop_requested:
                stop_reason = "manual_stop"

            # Drain pending async PPO + eval/resnap/curation jobs before saving final_run so weights & index.json stay race-free
            _drain_pending_ppo()
            _reap_eval_and_resnap(env, wait_all=True)
            _reap_curation(env, wait_all=True)

            # Save final_run snapshot (use best finished ep or current agent 0 action history)
            final_actions = last_best_ep["actions"] if last_best_ep else env.ep_actions[0]
            if final_actions:
                curator.evaluate_and_curate(
                    bytes(final_actions),
                    iteration=iteration,
                    source="train",
                    extra_tags=["final_run"],
                    label=f"Final Run (it {iteration})",
                    force_save=True,
                    max_verify_frames=0,
                )
            _save_ckpt(ckpt_dir / "latest.pt", env)
            _export_live_archive_points(env)
    finally:
        ppo_exec.shutdown(wait=True)
        eval_exec.shutdown(wait=True)
        curate_exec.shutdown(wait=True)
        signal.signal(signal.SIGINT, prev_handler)
        if caff_proc is not None:
            try:
                caff_proc.terminate()
                caff_proc.wait(timeout=2.0)
            except Exception:
                pass

    elapsed = time.perf_counter() - t_train_start
    return {
        "iterations": iteration,
        "session_iterations": session_iters,
        "global_step": global_step,
        "best_progress_pct": round(best_progress, 2),
        "frontier_peak_prog": round(frontier_peak_prog, 2),
        "best_completion_frames": best_completion_frames,
        "completions_total": completions_total,
        "frame0_evals": frame0_eval_count,
        "frame0_resnaps": frame0_resnap_count,
        "live_rescales": rescale_count,
        "device": eff_mode,
        "workers": n_workers,
        "agents_per_worker": apw,
        "elapsed_s": round(elapsed, 2),
        "stopped_early": stop_requested or (stop_reason not in (None, "total_steps", "max_iterations")),
        "stop_reason": stop_reason or "completed",
        "checkpoint": str(ckpt_dir / "latest.pt"),
    }
