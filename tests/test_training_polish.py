"""Smoke tests for benchmark, Stage 1 PPO training + resume, and Stage 2 TAS polisher."""

from pathlib import Path

from alttco.benchmark import run_benchmark
from alttco.config import (
    get_benchmark_path,
    get_checkpoints_dir,
    get_metrics_path,
    get_runs_index_path,
)
from alttco.polisher import polish_replay
from alttco.replay import load_index
from alttco.trainer import train_stage1


def test_benchmark_selects_winner():
    res = run_benchmark(preset="quiet", workers_override=2)
    assert get_benchmark_path().exists()
    assert res["best_mode"] in {"cpu", "hybrid", "mps"}
    assert res["best_fps"] > 0
    modes = {r["mode"] for r in res["results"]}
    assert "cpu" in modes
    if res["mps_available"]:
        assert "hybrid" in modes
        assert "mps" in modes


def test_train_resume_and_polish_smoke():
    # Stage 1 short smoke run
    s1 = train_stage1(
        preset="quiet",
        cores=2,
        agents_per_worker=4,
        total_steps=2048,
        rollout_len=32,
        episode_max_frames=180,
        action_repeat=2,
        no_caffeinate=False,
    )
    assert s1["global_step"] >= 2048
    assert (get_checkpoints_dir() / "latest.pt").exists()
    assert get_metrics_path().exists()
    assert get_runs_index_path().exists()

    idx = load_index(get_runs_index_path())
    assert len(idx["runs"]) >= 1

    # Resume checkpoint smoke test
    s2 = train_stage1(
        preset="quiet",
        cores=2,
        agents_per_worker=4,
        total_steps=3072,
        rollout_len=32,
        episode_max_frames=180,
        resume="latest",
        no_caffeinate=True,
    )
    assert s2["global_step"] >= 3072
    assert s2["iterations"] > s1["iterations"]

    # Stage 2 1-frame Evolutionary TAS Polisher smoke test
    p_res = polish_replay(
        generations=2,
        population=8,
        preset="quiet",
        cores=2,
        agents_per_worker=4,
    )
    assert p_res["generations"] == 2
    assert p_res["best_metrics"] is not None
    assert Path(p_res["seed"]).exists()
