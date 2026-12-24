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
    CHECKPOINTS_DIR,
    DEFAULT_MAX_RAM_GB,
    DEFAULT_PRESET,
    METRICS_PATH,
    OBS_DIM,
    resolve_num_workers,
)
from .curator import RunCurator
from .env import GodotVecEnv
from .level_inspector import LevelMap
from .models import ActorCritic, RNDModule, RunningMeanStd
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


def train_stage1(
    preset: str = DEFAULT_PRESET,
    cores: int | None = None,
    agents_per_worker: int | None = None,
    device: str = "auto",
    total_steps: int = 50_000,
    rollout_len: int = 64,
    episode_max_frames: int = 1800,
    action_repeat: int = 2,
    frontier_prob: float = 0.30,
    lr: float = 3e-4,
    max_ram_gb: float = DEFAULT_MAX_RAM_GB,
    resume: str | None = None,
    no_caffeinate: bool = False,
    seed: int = 42,
    curate_every_iters: int = 2,
) -> dict[str, Any]:
    """Run Stage 1 PPO + RND + Go-Explore training."""
    console = Console()
    sync_game_project(force=False)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_workers = resolve_num_workers(preset, cores)
    rec_mode, rec_apw = load_recommended_config()
    apw = agents_per_worker or rec_apw
    eff_mode, rollout_dev, train_dev = _resolve_devices(device if device != "auto" else rec_mode)

    # Bound worker count for short smoke tests only if user explicitly passed cores
    console.print(
        f"[bold green]Stage 1 PPO Training[/] | preset=[cyan]{preset}[/] "
        f"workers=[cyan]{n_workers}[/]x{apw}={n_workers * apw} agents | "
        f"device=[cyan]{eff_mode}[/] (rollout={rollout_dev}, train={train_dev}) | "
        f"RAM cap={max_ram_gb:.1f} GB"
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
    best_completion_frames = curator.best_completion_frames
    last_best_ep: dict[str, Any] | None = None
    cur_action_repeat = max(1, action_repeat)

    # Resume from checkpoint
    if resume:
        ckpt_path = (CHECKPOINTS_DIR / "latest.pt") if resume == "latest" else Path(resume)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=train_dev, weights_only=False)
        model_train.load_state_dict(ckpt["model"])
        model_roll.load_state_dict({k: v.to(rollout_dev) for k, v in model_train.state_dict().items()})
        rnd.load_state_dict(ckpt["rnd"])
        opt_ppo.load_state_dict(ckpt["opt_ppo"])
        opt_rnd.load_state_dict(ckpt["opt_rnd"])
        start_step = int(ckpt.get("global_step", 0))
        iteration = int(ckpt.get("iteration", 0))
        best_progress = max(best_progress, float(ckpt.get("best_progress", 0.0)))
        if ckpt.get("best_completion_frames") is not None:
            bcf = int(ckpt["best_completion_frames"])
            best_completion_frames = bcf if best_completion_frames is None else min(best_completion_frames, bcf)
        cur_action_repeat = int(ckpt.get("action_repeat", cur_action_repeat))
        console.print(f"[yellow]Resumed from {ckpt_path} at step {start_step:,}, iter {iteration}[/]")

    stop_requested = False

    def _handle_sigint(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        console.print("\n[yellow]Pause requested (saving checkpoint after current rollout)...[/]")

    prev_handler = signal.signal(signal.SIGINT, _handle_sigint)
    caff_proc = None if no_caffeinate else _start_caffeinate()

    global_step = start_step
    gamma = 0.99
    gae_lambda = 0.95
    clip_coef = 0.2
    ent_coef = 0.02
    vf_coef = 0.5
    rnd_coef = 0.2
    ppo_epochs = 3
    minibatch_size = 512

    def _save_ckpt(path: Path) -> None:
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "model": model_train.state_dict(),
                "rnd": rnd.state_dict(),
                "opt_ppo": opt_ppo.state_dict(),
                "opt_rnd": opt_rnd.state_dict(),
                "global_step": global_step,
                "iteration": iteration,
                "best_progress": best_progress,
                "best_completion_frames": best_completion_frames,
                "action_repeat": cur_action_repeat,
                "preset": preset,
                "workers": n_workers,
                "agents_per_worker": apw,
            },
            tmp,
        )
        tmp.replace(path)

    t_train_start = time.perf_counter()
    completions_total = 0

    try:
        with GodotVecEnv(
            num_workers=n_workers,
            agents_per_worker=apw,
            max_episode_frames=episode_max_frames,
            frontier_prob=frontier_prob,
            action_repeat=cur_action_repeat,
            seed=seed,
            level_map=level_map,
        ) as env:
            obs = env.reset_all()
            n_envs = env.num_envs

            while global_step < total_steps and not stop_requested:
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

                # Curate completions, anomaly hints, and periodic milestones
                if finished_this_iter:
                    candidates = sorted(
                        finished_this_iter,
                        key=lambda e: (0 if e["completed"] else 1, e["frames"] if e["completed"] else 10**9, -e["max_progress_pct"]),
                    )
                    to_check: list[tuple[dict[str, Any], list[str]]] = []
                    # Always check best finished run of iteration
                    best_ep = candidates[0]
                    is_milestone = (iteration % max(1, curate_every_iters) == 0)
                    extra = ["milestone"] if is_milestone else []
                    if (
                        best_ep["completed"]
                        or best_ep["max_progress_pct"] > best_progress + 0.5
                        or best_ep["anomaly_hint"]
                        or is_milestone
                    ):
                        to_check.append((best_ep, extra))
                    for ep in candidates[1:]:
                        if ep["completed"] or ep["anomaly_hint"]:
                            to_check.append((ep, []))
                            if len(to_check) >= 2:
                                break

                    for ep, extra in to_check:
                        res_c = curator.evaluate_and_curate(
                            ep["actions"],
                            iteration=iteration,
                            source="train",
                            extra_tags=extra,
                            max_verify_frames=episode_max_frames,
                        )
                        if res_c is not None:
                            curated_count += 1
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

                # RAM safeguard
                rss_gb = _total_rss_gb()
                if rss_gb > max_ram_gb * 0.85:
                    env.trim_memory()
                    gc.collect()
                    if train_dev.type == "mps":
                        torch.mps.empty_cache()

                # Save checkpoint & prune old ones
                _save_ckpt(CHECKPOINTS_DIR / "latest.pt")
                if iteration % 5 == 0:
                    _save_ckpt(CHECKPOINTS_DIR / f"ckpt_it{iteration:04d}.pt")
                    _prune_checkpoints(CHECKPOINTS_DIR, keep_recent=3)

                dt = max(1e-6, time.perf_counter() - t_iter)
                fps = (rollout_len * n_envs * cur_action_repeat) / dt
                metric = {
                    "ts": time.time(),
                    "iteration": iteration,
                    "global_step": global_step,
                    "fps": round(fps, 1),
                    "mean_reward": round(float(rew_buf.mean()), 4),
                    "pg_loss": round(last_pg_loss, 4),
                    "vf_loss": round(last_vf_loss, 4),
                    "entropy": round(last_ent, 4),
                    "rnd_loss": round(float(rnd_loss.item()), 5),
                    "iter_best_prog": round(iter_best_prog, 2),
                    "best_progress": round(best_progress, 2),
                    "best_completion_frames": best_completion_frames,
                    "completions_iter": iter_completions,
                    "completions_total": completions_total,
                    "archive_cells": len(env.archive.cells),
                    "action_repeat": cur_action_repeat,
                    "curated": curated_count,
                    "rss_gb": round(rss_gb, 2),
                    "device": eff_mode,
                    "workers": n_workers,
                }
                with METRICS_PATH.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(metric) + "\n")

                console.print(
                    f"[cyan]it {iteration:03d}[/] step={global_step:,}/{total_steps:,} "
                    f"fps={fps:,.0f} rew={metric['mean_reward']:+.3f} "
                    f"best={best_progress:.1f}% arch={len(env.archive.cells)} "
                    f"rep={cur_action_repeat} rss={rss_gb:.1f}GB"
                )

            # Save final_run snapshot (use best finished ep or current agent 0 action history)
            final_actions = last_best_ep["actions"] if last_best_ep else env.ep_actions[0]
            if final_actions:
                curator.evaluate_and_curate(
                    final_actions,
                    iteration=iteration,
                    source="train",
                    extra_tags=["final_run"],
                    label=f"Final Run (it {iteration})",
                    force_save=True,
                    max_verify_frames=episode_max_frames,
                )
            _save_ckpt(CHECKPOINTS_DIR / "latest.pt")
    finally:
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
        "global_step": global_step,
        "best_progress_pct": round(best_progress, 2),
        "best_completion_frames": best_completion_frames,
        "completions_total": completions_total,
        "device": eff_mode,
        "workers": n_workers,
        "agents_per_worker": apw,
        "elapsed_s": round(elapsed, 2),
        "stopped_early": stop_requested,
        "checkpoint": str(CHECKPOINTS_DIR / "latest.pt"),
    }
