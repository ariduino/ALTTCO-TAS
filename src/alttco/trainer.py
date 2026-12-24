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
    DEFAULT_MAX_RAM_GB,
    DEFAULT_PRESET,
    OBS_DIM,
    get_archive_points_path,
    get_checkpoints_dir,
    get_metrics_path,
    resolve_num_workers,
)
from .curator import RunCurator
from .env import DEFAULT_MAX_ARCHIVE_PREFIX_FRAMES, GodotVecEnv
from .ipc import GodotWorker
from .level_inspector import LevelMap
from .models import ActorCritic, RNDModule, RunningMeanStd
from .replay import _atomic_write_json
from .sync import sync_game_project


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


def _run_frame0_policy_eval(
    model_state_cpu: dict[str, torch.Tensor],
    level_map: LevelMap,
    max_frames: int,
    action_repeat: int,
) -> dict[str, Any]:
    """Run a clean deterministic Frame-0 policy evaluation in an isolated worker."""
    model = ActorCritic(OBS_DIM)
    model.load_state_dict(model_state_cpu)
    model.eval()
    rep = max(1, int(action_repeat))
    actions = bytearray()
    best_dist = float(level_map.spawn_dist_px)
    best_prog = 0.0
    next_snap_prog = 5.0
    completed = False
    snapshots: list[tuple[dict[str, Any], bytes, bytes, float, float]] = []

    with GodotWorker(num_agents=1, worker_id=900) as w:
        st = w.reset([0])[0]
        cur_frame = 0
        while cur_frame < max_frames and not completed:
            obs = level_map.build_observations([st])
            with torch.no_grad():
                logits, _ = model(torch.from_numpy(obs))
                act = int(torch.argmax(logits, dim=-1).item()) & 7
            st = w.step(bytes([act]), repeat=rep)[0]
            new_frame = int(st["frame"])
            df = max(0, new_frame - cur_frame)
            if df > 0:
                actions.extend([act] * df)
            cur_frame = new_frame

            dpx, _, _ = level_map.query_dist_and_grad(st["x"], st["y"])
            prog = 100.0 if st["completed"] else float(level_map.progress_pct(dpx))
            if dpx < best_dist:
                best_dist = float(dpx)
            if prog > best_prog:
                best_prog = prog
            if st["completed"]:
                completed = True
                break
            if prog >= next_snap_prog and len(snapshots) < 6:
                try:
                    blob = w.snapshot(0)
                    snapshots.append((dict(st), blob, bytes(actions), float(dpx), float(prog)))
                    next_snap_prog = prog + 5.0
                except Exception:
                    pass

    return {
        "actions": bytes(actions),
        "completed": completed,
        "frames": len(actions),
        "max_progress_pct": round(best_prog, 2),
        "snapshots": snapshots,
    }


def _run_frame0_resnap(
    cells_info: list[tuple[tuple[int, int, int, int], bytes, float]],
    level_map: LevelMap,
) -> list[dict[str, Any]]:
    """Replay top Go-Explore action prefixes from Frame 0 and capture zero-drift snapshots."""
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

            # Replay exact 1-frame prefix from Frame 0
            for idx_f, act in enumerate(prefix_bytes):
                st = w.step(bytes([int(act) & 7]), repeat=1)[0]
                dpx, _, _ = level_map.query_dist_and_grad(st["x"], st["y"])
                prog = 100.0 if st["completed"] else float(level_map.progress_pct(dpx))
                if st["completed"]:
                    completed = True
                    comp_frame = idx_f + 1
                    best_dist = 0.0
                    best_prog = 100.0
                    peak_idx = comp_frame
                    peak_st = dict(st)
                    break
                if dpx < best_dist - 1e-3:
                    best_dist = float(dpx)
                    best_prog = float(prog)
                    peak_idx = idx_f + 1
                    peak_st = dict(st)
                    if peak_prog_should_snap := (best_prog >= old_prog - 3.0 or best_prog >= 10.0):
                        if peak_prog_should_snap:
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
    episode_max_frames: int = 1800,
    action_repeat: int = 2,
    frontier_prob: float = 0.30,
    lr: float = 3e-4,
    max_ram_gb: float = DEFAULT_MAX_RAM_GB,
    resume: str | None = None,
    no_caffeinate: bool = False,
    seed: int = 42,
    curate_every_iters: int = 20,
    eval_every_iters: int = 25,
    resnap_every_iters: int = 50,
    max_archive_prefix_frames: int = DEFAULT_MAX_ARCHIVE_PREFIX_FRAMES,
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

    console.print(
        f"[bold green]Stage 1 PPO Training[/] | preset=[cyan]{preset}[/] "
        f"workers=[cyan]{n_workers}[/]x{apw}={n_workers * apw} agents | "
        f"device=[cyan]{eff_mode}[/] (rollout={rollout_dev}, train={train_dev}) | "
        f"RAM cap={max_ram_gb:.1f} GB | stop=[yellow]{', '.join(stop_desc)}[/]"
    )

    level_map = LevelMap()
    curator = RunCurator(level_map=level_map)

    model_train = ActorCritic(OBS_DIM).to(train_dev)
    model_roll = model_train if rollout_dev == train_dev else ActorCritic(OBS_DIM).to(rollout_dev)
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
    cur_action_repeat = max(1, action_repeat)

    resume_env_state: dict[str, Any] | None = None
    ckpt_bfs_ver = level_map.bfs_version
    bfs_upgraded = False

    # Resume from checkpoint
    if resume:
        ckpt_path = (ckpt_dir / "latest.pt") if resume == "latest" else Path(resume)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=train_dev, weights_only=False)
        model_train.load_state_dict(ckpt["model"])
        model_roll.load_state_dict({k: v.to(rollout_dev) for k, v in model_train.state_dict().items()})
        rnd.load_state_dict(ckpt["rnd"])
        opt_ppo.load_state_dict(ckpt["opt_ppo"])
        opt_rnd.load_state_dict(ckpt["opt_rnd"])
        if ckpt.get("rnd_rms"):
            rnd_rms.load_state_dict(ckpt["rnd_rms"])
        resume_env_state = ckpt.get("env_state")
        ckpt_bfs_ver = int(ckpt.get("bfs_version", 1))
        bfs_upgraded = ckpt_bfs_ver != level_map.bfs_version
        start_step = int(ckpt.get("global_step", 0))
        iteration = int(ckpt.get("iteration", 0))
        best_progress = max(best_progress, float(ckpt.get("best_progress", 0.0)))
        frontier_peak_prog = max(
            best_progress,
            float(ckpt.get("frontier_peak_prog", 0.0)),
        )
        if ckpt.get("best_completion_frames") is not None:
            bcf = int(ckpt["best_completion_frames"])
            best_completion_frames = bcf if best_completion_frames is None else min(best_completion_frames, bcf)
        cur_action_repeat = int(ckpt.get("action_repeat", cur_action_repeat))
        arch_n = len(resume_env_state.get("archive", [])) if isinstance(resume_env_state, dict) else 0
        console.print(
            f"[yellow]Resumed from {ckpt_path} at step {start_step:,}, iter {iteration}"
            + (f" (restoring {arch_n} Go-Explore cells)[/]" if arch_n else "[/]")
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
    minibatch_size = 512

    t_train_start = time.perf_counter()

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
    curate_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    eval_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_curation_futs: list[concurrent.futures.Future] = []
    pending_eval_fut: concurrent.futures.Future | None = None
    pending_resnap_fut: concurrent.futures.Future | None = None
    frame0_eval_count = 0
    frame0_resnap_count = 0

    def _reap_curation(wait_all: bool = False) -> int:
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
                    console.print(
                        f"  [magenta]Curated[/] {ent_meta['run_id']} "
                        f"prog={ent_meta['max_progress_pct']:.1f}% tags={ent_meta['tags']}"
                    )
            else:
                still_running.append(fut)
        pending_curation_futs[:] = still_running
        return done_count

    def _reap_eval_and_resnap(env_ref: GodotVecEnv, wait_all: bool = False) -> None:
        nonlocal pending_eval_fut, pending_resnap_fut, frame0_eval_count, frame0_resnap_count
        if pending_eval_fut is not None and (wait_all or pending_eval_fut.done()):
            fut = pending_eval_fut
            pending_eval_fut = None
            try:
                ev = fut.result()
                frame0_eval_count += 1
                for st_s, blob_s, pref_s, dpx_s, prog_s in ev.get("snapshots", []):
                    if env_ref.archive.maybe_add(st_s, blob_s, pref_s, dpx_s, prog_s, interesting=True):
                        c = env_ref.archive.cells.get(env_ref.archive.cell_key(st_s))
                        if c is not None:
                            c.verified_frame0 = True
                if ev["actions"] and (ev["completed"] or ev["max_progress_pct"] > best_progress + 0.25):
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
                            )
                            c_new = env_ref.archive.cells.get(env_ref.archive.cell_key(rr["peak_st"]))
                            if c_new is not None:
                                c_new.verified_frame0 = True
                    if not rr["completed"] and peak_prog > best_progress + 0.25 and rr["peak_prefix"]:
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
            action_repeat=cur_action_repeat,
            seed=seed,
            level_map=level_map,
            max_archive_prefix_frames=max_archive_prefix_frames,
        ) as env:
            if resume_env_state is not None:
                n_rescored = env.load_resume_state(resume_env_state, rescore_bfs=bfs_upgraded)
                frontier_peak_prog = max(frontier_peak_prog, env.archive_peak_prog)
                if bfs_upgraded:
                    best_progress = max((c.progress_pct for c in env.archive.cells.values()), default=0.0)
                    session_prev_best_prog = best_progress
                    console.print(
                        f"[cyan]BFS map upgraded v{ckpt_bfs_ver} -> v{level_map.bfs_version}; "
                        f"re-scored {n_rescored} archive cells (PB baseline={best_progress:.2f}%)[/]"
                    )
            obs = env.reset_all()
            n_envs = env.num_envs

            # Pre-check if step limit already reached on resume
            if step_limit is not None and global_step >= step_limit:
                stop_reason = "total_steps"

            while stop_reason is None and not stop_requested:
                t_iter = time.perf_counter()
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

                # RND intrinsic reward bonus
                obs_flat_t = torch.from_numpy(obs_buf.reshape(-1, OBS_DIM)).to(train_dev, dtype=torch.float32)
                with torch.no_grad():
                    rnd_err = rnd.intrinsic_error(obs_flat_t).cpu().numpy()
                rnd_rms.update(rnd_err)
                rnd_norm = np.clip(rnd_err / rnd_rms.std(), 0.0, 5.0).reshape(rollout_len, n_envs)
                total_rew_buf = rew_buf + rnd_coef * rnd_norm.astype(np.float32)

                # GAE
                adv_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
                last_gae = np.zeros(n_envs, dtype=np.float32)
                for t in reversed(range(rollout_len)):
                    non_term = 1.0 - done_buf[t]
                    next_v = next_vals if t == rollout_len - 1 else val_buf[t + 1]
                    delta = total_rew_buf[t] + gamma * next_v * non_term - val_buf[t]
                    last_gae = delta + gamma * gae_lambda * non_term * last_gae
                    adv_buf[t] = last_gae
                ret_buf = adv_buf + val_buf

                # Flatten tensors for PPO update
                b_obs = obs_flat_t
                b_act = torch.from_numpy(act_buf.reshape(-1)).to(train_dev)
                b_logp = torch.from_numpy(logp_buf.reshape(-1)).to(train_dev)
                b_adv = torch.from_numpy(adv_buf.reshape(-1)).to(train_dev)
                b_ret = torch.from_numpy(ret_buf.reshape(-1)).to(train_dev)
                b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

                batch_n = b_obs.shape[0]
                mb = min(minibatch_size, batch_n)
                last_pg_loss = 0.0
                last_vf_loss = 0.0
                last_ent = 0.0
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
                        loss = pg_loss + vf_coef * vf_loss - ent_coef * ent_loss

                        opt_ppo.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model_train.parameters(), 0.5)
                        opt_ppo.step()

                        last_pg_loss = float(pg_loss.item())
                        last_vf_loss = float(vf_loss.item())
                        last_ent = float(ent_loss.item())

                # RND predictor update (subsample up to 1024)
                r_idx = torch.randperm(batch_n, device=train_dev)[: min(1024, batch_n)]
                rnd_loss = rnd.intrinsic_error(b_obs[r_idx]).mean()
                opt_rnd.zero_grad()
                rnd_loss.backward()
                opt_rnd.step()

                if rollout_dev != train_dev:
                    model_roll.load_state_dict({k: v.to(rollout_dev) for k, v in model_train.state_dict().items()})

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
                curated_count = _reap_curation(wait_all=False)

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
                        for c in unverified[:2]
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
                    pending_eval_fut = eval_exec.submit(
                        _run_frame0_policy_eval,
                        cpu_sd,
                        level_map,
                        episode_max_frames,
                        cur_action_repeat,
                    )

                # Submit completions, new PBs, throttled anomaly hints, and periodic milestones asynchronously
                if finished_this_iter:
                    candidates = sorted(
                        finished_this_iter,
                        key=lambda e: (0 if e["completed"] else 1, e["frames"] if e["completed"] else 10**9, -e["max_progress_pct"]),
                    )
                    to_check: list[tuple[dict[str, Any], list[str]]] = []
                    best_ep = candidates[0]
                    is_milestone = (iteration % max(1, curate_every_iters) == 0)
                    is_pb_or_win = (
                        best_ep["completed"]
                        or best_ep["max_progress_pct"] > best_progress + 0.5
                    )
                    can_check_anomaly = (
                        len(pending_curation_futs) == 0
                        and (iteration - last_anomaly_curate_iter) >= 10
                    )
                    extra = ["milestone"] if is_milestone else []
                    if is_pb_or_win or (is_milestone and len(pending_curation_futs) < 2):
                        to_check.append((best_ep, extra))
                    elif best_ep["anomaly_hint"] and can_check_anomaly:
                        to_check.append((best_ep, extra))
                        last_anomaly_curate_iter = iteration
                    for ep in candidates[1:]:
                        if ep["completed"]:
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

                # RAM safeguard
                rss_gb = _total_rss_gb()
                if rss_gb > max_ram_gb * 0.85:
                    env.trim_memory()
                    gc.collect()
                    if train_dev.type == "mps":
                        torch.mps.empty_cache()

                # Update live frontier peak progress
                arch_peak_now = env.archive_peak_prog
                frontier_peak_prog = max(frontier_peak_prog, arch_peak_now, iter_best_prog, best_progress)

                # Save checkpoint periodically (every 5 iters + first session iter) & prune old snapshots
                if session_iters == 0 or iteration % 5 == 0:
                    _save_ckpt(ckpt_dir / "latest.pt", env)
                    _export_live_archive_points(env)
                if iteration % 5 == 0:
                    _save_ckpt(ckpt_dir / f"ckpt_it{iteration:04d}.pt", env)
                    _prune_checkpoints(ckpt_dir, keep_recent=3)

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

                dt = max(1e-6, time.perf_counter() - t_iter)
                fps = (rollout_len * n_envs * cur_action_repeat) / dt
                metric = {
                    "ts": time.time(),
                    "iteration": iteration,
                    "session_iter": session_iters,
                    "global_step": global_step,
                    "fps": round(fps, 1),
                    "mean_reward": round(float(rew_buf.mean()), 4),
                    "pg_loss": round(last_pg_loss, 4),
                    "vf_loss": round(last_vf_loss, 4),
                    "entropy": round(last_ent, 4),
                    "rnd_loss": round(float(rnd_loss.item()), 5),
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
                    "device": eff_mode,
                    "workers": n_workers,
                    "no_improve_iters": no_improve_iters,
                    "stop_reason": stop_reason,
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(metric) + "\n")

                step_target = f"{step_limit:,}" if step_limit is not None else "∞"
                console.print(
                    f"[cyan]it {iteration:03d}[/] step={global_step:,}/{step_target} "
                    f"fps={fps:,.0f} rew={metric['mean_reward']:+.3f} "
                    f"pb={best_progress:.1f}% peak={frontier_peak_prog:.1f}% arch={len(env.archive.cells)} "
                    f"rep={cur_action_repeat} rss={rss_gb:.1f}GB"
                    + (f" [yellow]stop={stop_reason}[/]" if stop_reason else "")
                )

            if stop_reason is None and stop_requested:
                stop_reason = "manual_stop"

            # Drain pending async eval/resnap/curation jobs before saving final_run so index.json stays race-free
            _reap_eval_and_resnap(env, wait_all=True)
            _reap_curation(wait_all=True)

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
        "device": eff_mode,
        "workers": n_workers,
        "agents_per_worker": apw,
        "elapsed_s": round(elapsed, 2),
        "stopped_early": stop_requested or (stop_reason not in (None, "total_steps", "max_iterations")),
        "stop_reason": stop_reason or "completed",
        "checkpoint": str(ckpt_dir / "latest.pt"),
    }
