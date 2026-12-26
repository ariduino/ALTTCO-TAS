"""Comprehensive verification tests for ALTTCO TAS v4."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from fastapi.testclient import TestClient

from alttco.config import (
    BENCHMARK_PATH,
    CHECKPOINTS_DIR,
    RUNS_INDEX_PATH,
    get_checkpoints_dir,
    get_metrics_path,
)
from alttco.curator import RunCurator
from alttco.dashboard import app
from alttco.env import GoExploreArchive, GodotVecEnv
from alttco.job_manager import job_manager
from alttco.sync import verify_alttco_untouched
from alttco.trainer import compute_adaptive_coefs, train_stage1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def _godot_pids() -> set[int]:
    pids: set[int] = set()
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = " ".join(p.info.get("cmdline") or [])
            if "Godot" in (p.info.get("name") or "") or "train_harness" in cmd:
                pids.add(p.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return pids


def test_env_live_resize_workers_down_and_up():
    """Verify zero-restart GodotVecEnv.resize_workers down (3->1) and up (1->2)."""
    before_pids = _godot_pids()
    with GodotVecEnv(num_workers=3, agents_per_worker=2, max_episode_frames=180, frontier_prob=0.5) as env:
        obs = env.reset_all()
        assert obs.shape == (6, 66)
        for _ in range(6):
            obs, _, _, _ = env.step(np.array([2, 6, 1, 5, 2, 0], dtype=np.uint8))
        arch_before = len(env.archive.cells)
        vc_before = len(env.visit_counts)
        assert arch_before > 0

        # Scale DOWN 3 -> 1
        obs = env.resize_workers(1, current_obs=obs)
        assert env.num_workers == 1
        assert env.num_envs == 2
        assert obs.shape == (2, 66)
        assert len(env.archive.cells) == arch_before
        assert len(env.visit_counts) == vc_before
        for _ in range(5):
            obs, _, _, _ = env.step(np.array([2, 6], dtype=np.uint8))
            for i in range(env.num_envs):
                assert len(env.ep_actions[i]) == int(env.ep_frames[i])

        # Scale UP 1 -> 2
        obs = env.resize_workers(2, current_obs=obs)
        assert env.num_workers == 2
        assert env.num_envs == 4
        assert obs.shape == (4, 66)
        for _ in range(5):
            obs, _, _, _ = env.step(np.array([2, 6, 1, 5], dtype=np.uint8))
            for i in range(env.num_envs):
                assert len(env.ep_actions[i]) == int(env.ep_frames[i])

    time.sleep(0.4)
    assert not (_godot_pids() - before_pids), "Orphan Godot PIDs left after live resize!"


def test_trainer_live_mid_run_rescale_and_cpu_metrics():
    """Verify POST /api/preset mid-training rescales active Godot workers & persists CPU metrics."""
    client = TestClient(app)
    before_pids = _godot_pids()

    r_tr = client.post(
        "/api/train/start",
        json={
            "preset": "quiet",
            "cores": 3,
            "agents_per_worker": 2,
            "rollout_len": 16,
            "episode_max_frames": 120,
            "no_caffeinate": True,
        },
    )
    assert r_tr.status_code == 200
    jid = r_tr.json()["job_id"]
    mpath = get_metrics_path()

    try:
        # Wait until at least 2 iterations are logged with workers=3
        deadline = time.time() + 20.0
        saw_3 = False
        while time.time() < deadline:
            if mpath.exists():
                rows = [json.loads(l) for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
                if any(r.get("workers") == 3 for r in rows) and len(rows) >= 2:
                    saw_3 = True
                    break
            time.sleep(0.2)
        assert saw_3, "Expected initial training iterations with workers=3"

        # Live rescale mid-run to 1 core!
        r_pre = client.post("/api/preset", json={"cores": 1})
        assert r_pre.status_code == 200
        assert r_pre.json()["cores"] == 1
        assert r_pre.json()["live_rescale"] is True

        # Wait until training logs iterations with workers=1
        deadline = time.time() + 20.0
        saw_1 = False
        while time.time() < deadline:
            rows = [json.loads(l) for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
            if any(r.get("workers") == 1 for r in rows):
                saw_1 = True
                break
            time.sleep(0.2)
        assert saw_1, "Expected live mid-run rescale to workers=1 in metrics.jsonl"

        rows = [json.loads(l) for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert any("job_cpu_cores" in r and "host_cpu_pct" in r and "ent_coef" in r for r in rows)
        assert max(float(r.get("job_cpu_cores", 0.0)) for r in rows) >= 0.0
    finally:
        client.post(f"/api/jobs/{jid}/stop")
        for _ in range(60):
            j = job_manager.get_job(jid)
            if j and j["status"] in ("stopped", "done", "error", "killed"):
                break
            time.sleep(0.2)

    time.sleep(0.4)
    assert not (_godot_pids() - before_pids), "Orphan Godot PIDs left after mid-run rescale!"


def test_grounded_first_split_frontier_sampling_and_export():
    """Verify grounded platforms receive >=45% of samples even when mid-air cells score higher."""
    arch = GoExploreArchive(max_cells=256, seed=42)
    # Add 20 higher-scoring mid-air frozen dead-ends (like the 72.17% overhang trap)
    for i in range(20):
        st = {
            "x": float(80 + i * 16),
            "y": float(-1860 - (i % 3) * 16),
            "vx": 0.0,
            "vy": 50.0,
            "is_frozen": True,
            "on_floor": False,
            "active_tiles": {},
        }
        arch.maybe_add(st, b"air", bytes([2] * 500), 1700.0, 72.2)

    # Add 5 grounded unfrozen Fireplace ledges slightly lower in BFS (71.7%)
    gnd_keys = set()
    for i in range(5):
        st = {
            "x": float(160 + i * 16),
            "y": -1844.0,
            "vx": 0.0,
            "vy": 0.0,
            "is_frozen": False,
            "on_floor": True,
            "active_tiles": {},
        }
        arch.maybe_add(st, b"gnd", bytes([2] * 480), 1730.0, 71.7)
        gnd_keys.add(arch.cell_key(st))

    gnd_hits = sum(1 for _ in range(400) if arch.sample().key in gnd_keys)  # type: ignore[union-attr]
    assert gnd_hits / 400.0 >= 0.45, f"Expected >=45% grounded frontier samples, got {gnd_hits}/400"

    # export_state(max_save=10) must preserve all 5 grounded ledges even with 20 higher mid-air cells
    exported = arch.export_state(max_save=10)
    exp_keys = {tuple(d["key"]) for d in exported}
    assert gnd_keys.issubset(exp_keys)


def test_adaptive_plateau_entropy_boost():
    """Verify adaptive entropy/RND boost ramps on plateaus/low entropy and stays sharp in Speedrun Mode."""
    e0, r0 = compute_adaptive_coefs(no_improve_iters=0, last_entropy=1.0, speedrun_mode=False)
    assert abs(e0 - 0.008) < 1e-6 and abs(r0 - 0.20) < 1e-6

    ep, rp = compute_adaptive_coefs(no_improve_iters=450, last_entropy=0.95, speedrun_mode=False)
    assert ep >= 0.017 and rp >= 0.29

    el, rl = compute_adaptive_coefs(no_improve_iters=10, last_entropy=0.45, speedrun_mode=False)
    assert el >= 0.015 and rl >= 0.27

    es, rs = compute_adaptive_coefs(no_improve_iters=999, last_entropy=0.20, speedrun_mode=True)
    assert abs(es - 0.004) < 1e-6 and abs(rs - 0.05) < 1e-6


def test_curator_deduplicates_plateau_runs(tmp_path: Path):
    """Verify duplicate non-PB milestone runs with identical (progress, route_sig) are skipped."""
    runs_dir = tmp_path / "dedup_runs"
    curator = RunCurator(runs_dir=runs_dir, index_path=runs_dir / "index.json")

    base_actions = [2] * 30 + [6] * 25 + [2] * 30
    r1 = curator.evaluate_and_curate(base_actions, iteration=1, source="train", extra_tags=["milestone"])
    assert r1 is not None

    # Slightly longer run with identical trajectory/progress -> deduplicated!
    r2 = curator.evaluate_and_curate(base_actions + [0] * 10, iteration=2, source="train", extra_tags=["milestone"])
    assert r2 is None

    # force_save=True (e.g. final_run) always saves
    r3 = curator.evaluate_and_curate(
        base_actions + [0] * 10,
        iteration=3,
        source="train",
        extra_tags=["final_run"],
        force_save=True,
    )
    assert r3 is not None


def test_dashboard_v4_cpu_chart_and_v3_resume_compat():
    """Verify Dashboard v4 endpoints/UI, seamless v3 checkpoint resume, and ALTTCO/ read-only."""
    client = TestClient(app)
    assert client.get("/api/health").json()["version"] == "10.0.0"

    html = client.get("/").text
    for marker in ("ALTTCO TAS Control Center v10", "svgChartEntropy", "svgChartCpu", "svgChartRam", "legCpu", "legRam", "topCoresInput", "topCoresApply"):
        assert marker in html

    # Resume read-only from live v3 checkpoints/latest.pt and confirm archive preserved + live untouched
    live_ckpt = CHECKPOINTS_DIR / "latest.pt"
    if live_ckpt.exists():
        h_ckpt = _sha256(live_ckpt)
        h_bench = _sha256(BENCHMARK_PATH)
        h_idx = _sha256(RUNS_INDEX_PATH)
        live_meta = torch.load(live_ckpt, map_location="cpu", weights_only=False)
        if live_meta.get("snapshot_version") == 3:
            orig_arch_len = len(live_meta["env_state"]["archive"])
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
            assert res["iterations"] == int(live_meta["iteration"]) + 1
            iso_ck = torch.load(get_checkpoints_dir() / "latest.pt", map_location="cpu", weights_only=False)
            assert len(iso_ck["env_state"]["archive"]) >= min(2048, orig_arch_len)
            rows = [json.loads(l) for l in get_metrics_path().read_text(encoding="utf-8").splitlines() if l.strip()]
            assert "job_cpu_cores" in rows[-1] and "host_cpu_pct" in rows[-1]
            assert _sha256(live_ckpt) == h_ckpt
            assert _sha256(BENCHMARK_PATH) == h_bench
            assert _sha256(RUNS_INDEX_PATH) == h_idx

    ok, diff = verify_alttco_untouched()
    assert ok and diff["file_count"] == 421
