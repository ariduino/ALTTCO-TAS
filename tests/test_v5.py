"""Comprehensive verification tests for ALTTCO TAS v5."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import psutil
import torch
from fastapi.testclient import TestClient

from alttco.config import (
    BENCHMARK_PATH,
    CHECKPOINTS_DIR,
    GAME_ML_DIR,
    RUNS_INDEX_PATH,
    get_checkpoints_dir,
    get_metrics_path,
)
from alttco.curator import MIN_SAME_PROG_IMPROVE_FRAMES, RunCurator
from alttco.dashboard import app
from alttco.job_manager import job_manager
from alttco.level_inspector import BFS_VERSION, LevelMap, inspect_and_save
from alttco.sync import sync_game_project, verify_alttco_untouched
from alttco.trainer import _apply_cpu_thread_budget, compute_torch_num_threads, train_stage1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def test_v5_bfs_v4_vertical_cloud_walls_and_top_monotonicity():
    """Verify BFS v4 eliminates both vertical cloud wall traps (84.9% and 91%) and keeps 80->100% monotonic."""
    assert BFS_VERSION == 4
    _info, bfs = inspect_and_save()
    assert bfs["bfs_version"] == 4
    lm = LevelMap()
    assert lm.bfs_version == 4

    def _prog(x: float, y: float) -> float:
        d, _, _ = lm.query_dist_and_grad(x, y)
        return lm.progress_pct(d)

    # Trap 3 (84.9% overnight plateau): left vertical cloud wall (-80, -2380) < real right staircase
    wall1 = _prog(-80.0, -2380.0)
    right_route = [
        _prog(96.0, -2288.0),
        _prog(180.0, -2352.0),
        _prog(164.0, -2384.0),
        _prog(100.0, -2408.0),
        _prog(0.0, -2416.0),
    ]
    assert wall1 < right_route[0] < right_route[1] < right_route[2] < right_route[3] < right_route[4]

    # Trap 4 (~91%): second vertical cloud wall (-40, -2620) < real right cloud ledge (24, -2616) < water plat
    wall2 = _prog(-40.0, -2620.0)
    right_cloud2 = _prog(24.0, -2616.0)
    water_plat = _prog(-24.0, -2664.0)
    assert wall2 < right_cloud2 < water_plat

    # Final ascent 92% -> 100% strictly increasing
    top_route = [
        water_plat,
        _prog(48.0, -2720.0),
        _prog(-48.0, -2768.0),
        _prog(-136.0, -2792.0),
        _prog(-96.0, -2824.0),
        _prog(-144.0, -2856.0),
        _prog(-96.0, -2880.0),
        _prog(-144.0, -2912.0),
        _prog(0.0, -2944.0),
    ]
    for a, b in zip(top_route, top_route[1:]):
        assert a < b, f"Non-monotonic top ascent: {a:.2f}% -> {b:.2f}%"


def test_v5_godot_worker_pool_cap_and_torch_thread_budget():
    """Verify work/game_ml/project.godot caps worker_pool/max_threads=1 and torch threads scale cleanly."""
    sync_game_project(force=False)
    pg_text = (GAME_ML_DIR / "project.godot").read_text(encoding="utf-8")
    assert "worker_pool/max_threads=1" in pg_text

    assert compute_torch_num_threads(1) == 1
    assert compute_torch_num_threads(2) == 1
    assert compute_torch_num_threads(6) == 2
    assert compute_torch_num_threads(10) == 4
    assert compute_torch_num_threads(14) == 6

    orig_threads = torch.get_num_threads()
    try:
        assert _apply_cpu_thread_budget(2) == 1
        assert torch.get_num_threads() == 1
        assert _apply_cpu_thread_budget(6) == 2
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(orig_threads)

    ok, diff = verify_alttco_untouched()
    assert ok and diff["file_count"] == 421


def test_v5_live_rescale_reduces_cpu_and_ram():
    """Verify live mid-training rescale (8 -> 1) measurably reduces BOTH job_cpu_cores and rss_gb."""
    client = TestClient(app)
    r_tr = client.post(
        "/api/train/start",
        json={
            "preset": "balanced",
            "cores": 8,
            "agents_per_worker": 8,
            "rollout_len": 64,
            "episode_max_frames": 300,
            "no_caffeinate": True,
        },
    )
    assert r_tr.status_code == 200
    jid = r_tr.json()["job_id"]
    mpath = get_metrics_path()

    try:
        # Wait for >= 5 iterations at 8 workers so psutil CPU readings settle
        deadline = time.time() + 30.0
        rows_hi: list[dict] = []
        while time.time() < deadline:
            if mpath.exists():
                rows = [json.loads(l) for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
                rows_hi = [r for r in rows if r.get("workers") == 8]
                if len(rows_hi) >= 5:
                    break
            time.sleep(0.25)
        assert len(rows_hi) >= 5, f"Expected >=5 iters at 8 workers, got {len(rows_hi)}"

        # Rescale down to 1 worker live
        r_pre = client.post("/api/preset", json={"cores": 1})
        assert r_pre.status_code == 200 and r_pre.json()["live_rescale"] is True

        deadline = time.time() + 30.0
        rows_1: list[dict] = []
        while time.time() < deadline:
            rows = [json.loads(l) for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
            rows_1 = [r for r in rows if r.get("workers") == 1]
            if len(rows_1) >= 6:
                break
            time.sleep(0.25)
        assert len(rows_1) >= 6, f"Expected >=6 iters at 1 worker, got {len(rows_1)}"

        # Compare steady-state tail metrics (ignore first transitional iteration after rescale)
        cpu_hi = sum(float(r["job_cpu_cores"]) for r in rows_hi[-3:]) / 3.0
        cpu_1 = sum(float(r["job_cpu_cores"]) for r in rows_1[-3:]) / 3.0
        ram_hi = sum(float(r["rss_gb"]) for r in rows_hi[-3:]) / 3.0
        ram_1 = sum(float(r["rss_gb"]) for r in rows_1[-3:]) / 3.0
        assert ram_1 < ram_hi * 0.65, f"Expected RAM drop on 8->1 rescale: {ram_hi:.2f} -> {ram_1:.2f} GB"
        assert cpu_1 < cpu_hi * 0.70, f"Expected CPU drop on 8->1 rescale: {cpu_hi:.2f}c -> {cpu_1:.2f}c"
    finally:
        client.post(f"/api/jobs/{jid}/stop")
        for _ in range(60):
            j = job_manager.get_job(jid)
            if j and j["status"] in ("stopped", "done", "error", "killed"):
                break
            time.sleep(0.2)


def test_v5_curator_same_progress_improvement_threshold(tmp_path: Path):
    """Verify same-(progress, route_sig) non-PB replays require >=30f speedup to save."""
    assert MIN_SAME_PROG_IMPROVE_FRAMES == 30
    runs_dir = tmp_path / "runs_v5"
    curator = RunCurator(runs_dir=runs_dir, index_path=runs_dir / "index.json")

    # Initial run (120 frames, trailing idle frames so trimming changes length without changing progress/route)
    base = [2] * 30 + [6] * 25 + [2] * 30 + [0] * 45
    r1 = curator.evaluate_and_curate(base, iteration=1, source="train", extra_tags=["milestone"])
    assert r1 is not None

    # Faster by only 10 frames (< 30) -> deduplicated!
    r2 = curator.evaluate_and_curate(base[:-10], iteration=2, source="train", extra_tags=["milestone"])
    assert r2 is None

    # Faster by 35 frames (>= 30) -> saved!
    r3 = curator.evaluate_and_curate(base[:-35], iteration=3, source="train", extra_tags=["milestone"])
    assert r3 is not None


def test_v5_resume_v3_checkpoint_upgrades_bfs_to_v4():
    """Verify resuming read-only from live latest.pt cleanly upgrades BFS v3->v4 without mutating live files."""
    live_ckpt = CHECKPOINTS_DIR / "latest.pt"
    if not live_ckpt.exists():
        return
    h_ckpt = _sha256(live_ckpt)
    h_bench = _sha256(BENCHMARK_PATH)
    h_idx = _sha256(RUNS_INDEX_PATH)

    live_meta = torch.load(live_ckpt, map_location="cpu", weights_only=False)
    orig_arch_len = len((live_meta.get("env_state") or {}).get("archive", []))

    res = train_stage1(
        preset="quiet",
        cores=1,
        agents_per_worker=2,
        total_steps=None,
        max_iterations=1,
        rollout_len=16,
        episode_max_frames=120,
        resume=str(live_ckpt),
        no_caffeinate=True,
        eval_every_iters=0,
        resnap_every_iters=0,
    )
    iso_ck = torch.load(get_checkpoints_dir() / "latest.pt", map_location="cpu", weights_only=False)
    assert iso_ck["bfs_version"] == 4
    assert len(iso_ck["env_state"]["archive"]) >= min(2048, orig_arch_len)
    assert res["stop_reason"] == "max_iterations"

    # Live files completely untouched
    assert _sha256(live_ckpt) == h_ckpt
    assert _sha256(BENCHMARK_PATH) == h_bench
    assert _sha256(RUNS_INDEX_PATH) == h_idx
    ok, diff = verify_alttco_untouched()
    assert ok and diff["file_count"] == 421
