"""Global pytest fixtures ensuring 100% isolation from live checkpoints, benchmark, and runs."""

from __future__ import annotations

from pathlib import Path

import pytest

from alttco import dashboard
from alttco.job_manager import job_manager


@pytest.fixture(autouse=True)
def isolate_mutable_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect all mutable state paths (in-process AND child subprocesses) into tmp_path."""
    ckpt_dir = tmp_path / "checkpoints"
    runs_dir = tmp_path / "runs"
    renders_dir = tmp_path / "renders"
    bench_path = tmp_path / "benchmark.json"
    dash_cfg_path = tmp_path / "dashboard_config.json"
    arch_pts_path = tmp_path / "archive_points.json"
    seg_seeds_path = tmp_path / "segment_seeds.json"

    monkeypatch.setenv("ALTTCO_CHECKPOINTS_DIR", str(ckpt_dir))
    monkeypatch.setenv("ALTTCO_RUNS_DIR", str(runs_dir))
    monkeypatch.setenv("ALTTCO_RENDERS_DIR", str(renders_dir))
    monkeypatch.setenv("ALTTCO_BENCHMARK_PATH", str(bench_path))
    monkeypatch.setenv("ALTTCO_DASHBOARD_CONFIG_PATH", str(dash_cfg_path))
    monkeypatch.setenv("ALTTCO_ARCHIVE_POINTS_PATH", str(arch_pts_path))
    monkeypatch.setenv("ALTTCO_SEGMENT_SEEDS_PATH", str(seg_seeds_path))

    dashboard._ckpt_cache.clear()
    dashboard._archive_ckpt_cache.clear()
    dashboard._video_probe_cache.clear()
    dashboard._metrics_cache.clear()
    dashboard._ro_cache["ts"] = 0.0
    job_manager._proc_cache.clear()

    yield tmp_path

    # Ensure no test subprocesses leak into subsequent tests
    job_manager.shutdown_all()
    dashboard._ckpt_cache.clear()
    dashboard._archive_ckpt_cache.clear()
    dashboard._video_probe_cache.clear()
    dashboard._metrics_cache.clear()
    dashboard._ro_cache["ts"] = 0.0
    job_manager._proc_cache.clear()
