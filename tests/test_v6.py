"""Comprehensive verification tests for ALTTCO TAS v6."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from alttco.config import get_checkpoints_dir, get_metrics_path
from alttco.dashboard import app
from alttco.env import GodotVecEnv
from alttco.ipc import GodotWorker
from alttco.level_inspector import LevelMap
from alttco.polisher import _eval_batch_on_worker
from alttco.sync import verify_alttco_untouched
from alttco.trainer import _prune_checkpoints, compute_minibatch_size, train_stage1


def test_v6_minibatch_autoscaling_and_vectorized_env_timing():
    """Verify compute_minibatch_size scaling, vectorized GodotVecEnv.step(), and Godot IPC timing."""
    assert compute_minibatch_size(256) == 256
    assert compute_minibatch_size(4096) == 512
    assert compute_minibatch_size(7168) == 512
    assert compute_minibatch_size(14336) == 1024
    assert compute_minibatch_size(21504) == 2048

    with GodotVecEnv(num_workers=2, agents_per_worker=4, max_episode_frames=180, frontier_prob=0.5) as env:
        obs = env.reset_all()
        assert obs.shape == (8, 66)
        for _ in range(5):
            obs, rews, dones, _ = env.step(np.array([2, 6, 1, 5, 2, 6, 0, 4], dtype=np.uint8))
            assert env.last_godot_ipc_s > 0.0
            assert obs.shape == (8, 66)
            assert rews.shape == (8,)
            assert np.all(np.isfinite(rews))
            assert dones.shape == (8,)


def test_v6_async_ppo_pipeline_timing_telemetry_and_protected_checkpoints():
    """Verify 1-iter async PPO pipeline, bottleneck telemetry (godot/py/ppo %), and protected milestones."""
    res = train_stage1(
        preset="quiet",
        cores=2,
        agents_per_worker=4,
        total_steps=None,
        max_iterations=4,
        rollout_len=16,
        episode_max_frames=120,
        no_caffeinate=True,
        eval_every_iters=0,
        resnap_every_iters=0,
        async_ppo=True,
    )
    assert res["stop_reason"] == "max_iterations"
    mpath = get_metrics_path()
    rows = [json.loads(l) for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 4
    for r in rows:
        assert r["async_ppo"] is True
        assert r["agents_per_worker"] == 4
        assert r["minibatch_size"] == 128
        assert "godot_pct" in r and "py_pct" in r and "ppo_pct" in r
        total_pct = r["godot_pct"] + r["py_pct"] + r["ppo_pct"]
        assert 99.0 <= total_pct <= 101.0

    # Verify _prune_checkpoints never deletes protected milestone checkpoints
    ckpt_dir = get_checkpoints_dir()
    for it in (10, 20, 30, 40, 50):
        (ckpt_dir / f"ckpt_it{it:04d}.pt").write_bytes(b"iter")
    first_comp = ckpt_dir / "ckpt_first_completion.pt"
    best_pb = ckpt_dir / "ckpt_best_pb.pt"
    first_comp.write_bytes(b"first_comp")
    best_pb.write_bytes(b"best_pb")

    _prune_checkpoints(ckpt_dir, keep_recent=2)
    assert first_comp.exists(), "ckpt_first_completion.pt must never be pruned!"
    assert best_pb.exists(), "ckpt_best_pb.pt must never be pruned!"
    assert len(list(ckpt_dir.glob("ckpt_it*.pt"))) == 2


def test_v6_polisher_early_abort_saves_frames():
    """Verify Stage 2 Polisher early-aborts candidates exceeding abort_after_frames or trailing seed pace."""
    lm = LevelMap()
    with GodotWorker(num_agents=2, worker_id=960) as w:
        # 1) abort_after_frames caps evaluation strictly
        cands = [[2] * 300, [0] * 300]
        res = _eval_batch_on_worker(w, cands, lm, abort_after_frames=90)
        assert res[0]["frames_evaluated"] == 90

        # 2) Pace-gate early-aborts an idle run when seed curve requires progress at frame 120
        high_seed_curve = [50.0] * 300
        res2 = _eval_batch_on_worker(w, [[0] * 300, [0] * 300], lm, seed_prog_curve=high_seed_curve, pace_margin_pct=8.0)
        assert res2[0]["frames_evaluated"] <= 125, f"Expected early abort around f=120, got {res2[0]['frames_evaluated']}"


def test_v6_dashboard_and_lan_readonly_monitor():
    """Verify Dashboard v6 UI, /monitor read-only page, and strict 403 LAN read-only guard."""
    local_client = TestClient(app)
    health = local_client.get("/api/health").json()
    assert health["version"] == "12.0.0"

    dash_html = local_client.get("/").text
    assert "ALTTCO TAS Control Center v12" in dash_html
    assert 'value="16"' in dash_html and 'value="24"' in dash_html

    mon_html = local_client.get("/monitor").text
    assert "ALTTCO <span>TAS</span> Monitor" in mon_html
    assert "READ-ONLY" in mon_html
    assert "REFRESH_SEC = 60" in mon_html
    # Monitor must contain zero mutating control endpoints
    for forbidden in ("/api/train/start", "/api/polish/start", "/api/preset", "/stop", "/kill"):
        assert forbidden not in mon_html

    # Simulate a phone on the same Wi-Fi LAN (non-loopback client IP)
    lan_client = TestClient(app, client=("192.168.1.55", 54321))
    # Root `/` on LAN serves read-only monitor instead of Control Center
    lan_root = lan_client.get("/")
    assert lan_root.status_code == 200
    assert "READ-ONLY" in lan_root.text
    assert "/api/train/start" not in lan_root.text
    # GET telemetry/metrics/status allowed on LAN
    assert lan_client.get("/api/health").status_code == 200
    assert lan_client.get("/api/telemetry").status_code == 200
    assert lan_client.get("/api/metrics").status_code == 200
    # Mutating requests from LAN must be strictly rejected with 403 Forbidden
    assert lan_client.post("/api/preset", json={"cores": 4}).status_code == 403
    assert lan_client.post("/api/train/start", json={"preset": "quiet"}).status_code == 403
    assert lan_client.delete("/api/videos/nonexistent.mp4").status_code == 403

    ok, diff = verify_alttco_untouched()
    assert ok and diff["file_count"] == 421
