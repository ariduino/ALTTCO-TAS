"""5-second Apple M5 Pro auto-benchmark: CPU vs Hybrid (CPU+MPS) vs Full MPS + agents/worker."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table

from .config import OBS_DIM, get_benchmark_path, resolve_num_workers
from .env import GodotVecEnv
from .models import ActorCritic


def _bench_device_combo(
    mode: str,
    rollout_dev: torch.device,
    train_dev: torch.device,
    num_workers: int,
    agents_per_worker: int,
    duration_s: float = 1.2,
) -> dict[str, Any]:
    model_roll = ActorCritic(OBS_DIM).to(rollout_dev)
    model_train = model_roll if rollout_dev == train_dev else ActorCritic(OBS_DIM).to(train_dev)
    opt = torch.optim.Adam(model_train.parameters(), lr=3e-4)

    with GodotVecEnv(
        num_workers=num_workers,
        agents_per_worker=agents_per_worker,
        max_episode_frames=600,
        frontier_prob=0.0,
        action_repeat=1,
    ) as env:
        obs = env.reset_all()
        # Warmup
        for _ in range(3):
            acts, _, _ = model_roll.act_np(obs, rollout_dev)
            obs, _, _, _ = env.step(acts)

        t0 = time.perf_counter()
        env_steps = 0
        obs_buf: list[np.ndarray] = []
        while time.perf_counter() - t0 < duration_s:
            acts, _, _ = model_roll.act_np(obs, rollout_dev)
            obs, _, _, _ = env.step(acts)
            obs_buf.append(obs)
            env_steps += env.num_envs
            if len(obs_buf) >= 16:
                batch = torch.from_numpy(np.concatenate(obs_buf, axis=0)).to(train_dev, dtype=torch.float32)
                logits, val = model_train(batch)
                loss = logits.pow(2).mean() + F.mse_loss(val, torch.zeros_like(val))
                opt.zero_grad()
                loss.backward()
                opt.step()
                if rollout_dev != train_dev:
                    model_roll.load_state_dict({k: v.to(rollout_dev) for k, v in model_train.state_dict().items()})
                obs_buf.clear()

        if train_dev.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t0

    return {
        "mode": mode,
        "workers": num_workers,
        "agents_per_worker": agents_per_worker,
        "total_agents": num_workers * agents_per_worker,
        "frames_per_sec": round(env_steps / max(1e-6, elapsed), 1),
        "elapsed_s": round(elapsed, 2),
        "env_steps": env_steps,
    }


def run_benchmark(
    preset: str = "balanced",
    cores: int | None = None,
    workers_override: int | None = None,
) -> dict[str, Any]:
    """Run a ~5-second benchmark comparing CPU vs Hybrid vs Full MPS and agents/worker."""
    console = Console()
    n_workers = workers_override or min(4, resolve_num_workers(preset, cores))
    has_mps = torch.backends.mps.is_available()

    candidates: list[tuple[str, torch.device, torch.device, int]] = [
        ("cpu", torch.device("cpu"), torch.device("cpu"), 8),
        ("cpu", torch.device("cpu"), torch.device("cpu"), 12),
        ("cpu", torch.device("cpu"), torch.device("cpu"), 16),
        ("cpu", torch.device("cpu"), torch.device("cpu"), 24),
    ]
    if has_mps:
        candidates.extend(
            [
                ("hybrid", torch.device("cpu"), torch.device("mps"), 12),
                ("hybrid", torch.device("cpu"), torch.device("mps"), 16),
                ("hybrid", torch.device("cpu"), torch.device("mps"), 24),
                ("mps", torch.device("mps"), torch.device("mps"), 16),
            ]
        )

    results: list[dict[str, Any]] = []
    console.print(f"[bold cyan]Benchmarking ALTTCO TAS on {n_workers} Godot workers (MPS available: {has_mps})...[/]")
    for mode, rdev, tdev, apw in candidates:
        res = _bench_device_combo(mode, rdev, tdev, n_workers, apw, duration_s=1.0)
        results.append(res)

    best = max(results, key=lambda r: r["frames_per_sec"])

    table = Table(title="ALTTCO TAS M5 Pro Benchmark")
    table.add_column("Mode", style="cyan")
    table.add_column("Workers", justify="right")
    table.add_column("Agents/W", justify="right")
    table.add_column("Total Agents", justify="right")
    table.add_column("Physics FPS", justify="right", style="green")
    table.add_column("Winner", justify="center")
    for r in results:
        win = "★" if r is best else ""
        table.add_row(
            r["mode"],
            str(r["workers"]),
            str(r["agents_per_worker"]),
            str(r["total_agents"]),
            f"{r['frames_per_sec']:,.1f}",
            win,
        )
    console.print(table)

    payload = {
        "best_mode": best["mode"],
        "best_agents_per_worker": best["agents_per_worker"],
        "best_fps": best["frames_per_sec"],
        "mps_available": has_mps,
        "preset": preset,
        "benchmark_workers": n_workers,
        "results": results,
        "timestamp": time.time(),
    }
    bench_path = get_benchmark_path()
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    bench_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_recommended_config() -> tuple[str, int]:
    """Return (mode, agents_per_worker) from work/benchmark.json if present."""
    bench_path = get_benchmark_path()
    if bench_path.exists():
        try:
            d = json.loads(bench_path.read_text(encoding="utf-8"))
            return str(d.get("best_mode", "cpu")), int(d.get("best_agents_per_worker", 6))
        except Exception:
            pass
    return "cpu", 6
