"""Comprehensive verification tests for ALTTCO TAS v7."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from alttco.config import BENCHMARK_PATH, CHECKPOINTS_DIR, RUNS_INDEX_PATH, get_checkpoints_dir, get_metrics_path
from alttco.dashboard import app
from alttco.env import GoExploreArchive, GodotVecEnv
from alttco.renderer import _build_atempo_chain, _validate_playback_speed, render_single
from alttco.replay import make_replay_from_actions, save_replay
from alttco.sync import verify_alttco_untouched
from alttco.trainer import compute_adaptive_coefs, train_stage1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def test_v7_speedrun_archive_band_sampling_and_export():
    """Verify Dedicated Speedrun Mode samples slow bands more heavily and preserves 0-60% bands on export."""
    arch = GoExploreArchive(max_cells=512, seed=7)
    # Populate all 10 bands (0-10% .. 90-100%) with multiple cells each
    for band in range(10):
        for j in range(6):
            st = {
                "x": float(band * 16 + j * 4),
                "y": float(-band * 200 - j * 8),
                "vx": 0.0,
                "vy": 0.0,
                "is_frozen": False,
                "on_floor": True,
                "active_tiles": {},
            }
            prog = band * 10.0 + 2.0 + j * 0.5
            pref_len = (band + 1) * 100 + j * 20
            arch.maybe_add(st, b"blob", bytes([2] * pref_len), 6000.0 - prog * 60.0, prog)

    # Heavily weight band 4 (40-50%) and band 6 (60-70%) as slow bottlenecks
    weights = [1.0, 1.0, 1.0, 1.0, 5.0, 1.0, 5.0, 1.0, 1.0, 1.0]
    counts = [0] * 10
    for _ in range(500):
        c = arch.sample(best_completion_frames=5000, speedrun_mode=True, band_weights=weights)
        assert c is not None
        counts[int(c.progress_pct // 10.0)] += 1
    assert counts[4] > counts[0] * 2
    assert counts[6] > counts[0] * 2
    assert all(cnt > 0 for cnt in counts), f"All 10 bands should be sampled: {counts}"

    # Band-preserving export_state(max_save=20, speedrun_mode=True) must keep cells from EVERY band 0..9
    exported = arch.export_state(max_save=20, speedrun_mode=True)
    exp_bands = {int(d["progress_pct"] // 10.0) for d in exported}
    assert exp_bands == set(range(10)), f"Expected all 10 bands preserved, got {exp_bands}"


def test_v7_parallel_snapshot_restore_and_speedrun_env():
    """Verify multi-worker parallel snapshot/restore/reset and Dedicated Speedrun reward shaping."""
    with GodotVecEnv(
        num_workers=4,
        agents_per_worker=4,
        max_episode_frames=120,
        frontier_prob=0.6,
        action_repeat=1,
        training_mode="speedrun",
    ) as env:
        assert env.training_mode == "speedrun"
        assert env.action_repeat == 1
        assert env.w_vel > 0.0 and env.w_idle_socd > 0.0
        obs = env.reset_all()
        assert obs.shape == (16, 66)
        # Step enough frames to trigger multiple parallel snapshots, episode timeouts, and parallel restores/resets
        acts = np.array([6, 2, 6, 2, 5, 1, 6, 2, 6, 2, 4, 2, 6, 2, 0, 3], dtype=np.uint8)
        for _ in range(140):
            obs, rews, dones, _ = env.step(acts)
            assert np.all(np.isfinite(rews))
            for i in range(env.num_envs):
                assert len(env.ep_actions[i]) == int(env.ep_frames[i])
        assert len(env.archive.cells) > 0
        assert env.last_godot_ipc_s > 0.0


def test_v7_dedicated_speedrun_training_and_standard_preserved():
    """Verify training_mode='speedrun' runs at rep=1, low-entropy guard, fresh archive resume, & preserves standard mode."""
    e_sr, r_sr = compute_adaptive_coefs(0, 0.8, speedrun_mode=True, dedicated_speedrun=True)
    assert abs(e_sr - 0.005) < 1e-6 and abs(r_sr - 0.05) < 1e-6
    # Low-entropy guard ramps ent_coef up sharply if entropy drops below 0.50
    e_low, r_low = compute_adaptive_coefs(0, 0.20, speedrun_mode=True, dedicated_speedrun=True)
    assert e_low >= 0.013 and r_low >= 0.09
    e_std, r_std = compute_adaptive_coefs(0, 0.8, speedrun_mode=False, dedicated_speedrun=False)
    assert abs(e_std - 0.008) < 1e-6 and abs(r_std - 0.20) < 1e-6

    live_ckpt = CHECKPOINTS_DIR / "latest.pt"
    h_ckpt = _sha256(live_ckpt) if live_ckpt.exists() else ""
    h_bench = _sha256(BENCHMARK_PATH) if BENCHMARK_PATH.exists() else ""
    h_idx = _sha256(RUNS_INDEX_PATH) if RUNS_INDEX_PATH.exists() else ""

    res = train_stage1(
        preset="quiet",
        cores=2,
        agents_per_worker=4,
        total_steps=None,
        max_iterations=2,
        rollout_len=16,
        episode_max_frames=120,
        action_repeat=2,  # must be overridden to 1 in dedicated speedrun mode!
        resume=str(live_ckpt) if live_ckpt.exists() else None,
        no_caffeinate=True,
        eval_every_iters=0,
        resnap_every_iters=0,
        training_mode="speedrun",
        speedrun_fresh_archive=True,
    )
    assert res["stop_reason"] == "max_iterations"
    rows = [json.loads(l) for l in get_metrics_path().read_text(encoding="utf-8").splitlines() if l.strip()]
    assert rows[-1]["training_mode"] == "speedrun"
    assert rows[-1]["action_repeat"] == 1
    assert 0.005 <= rows[-1]["ent_coef"] <= 0.0141
    assert "splits_sec" in rows[-1]

    iso_ck = torch.load(get_checkpoints_dir() / "latest.pt", map_location="cpu", weights_only=False)
    assert iso_ck["training_mode"] == "speedrun"
    assert iso_ck["action_repeat"] == 1
    # Fresh archive rebuild means legacy 2048 cells were cleared on speedrun entry
    assert len(iso_ck["env_state"]["archive"]) < 500

    if live_ckpt.exists():
        assert _sha256(live_ckpt) == h_ckpt
    if BENCHMARK_PATH.exists():
        assert _sha256(BENCHMARK_PATH) == h_bench
    if RUNS_INDEX_PATH.exists():
        assert _sha256(RUNS_INDEX_PATH) == h_idx


def test_v7_video_export_playback_speed(tmp_path: Path):
    """Verify playback_speed (0.5x and 2.0x) produces valid 1080p60 MP4s with proportional duration and audio."""
    assert _build_atempo_chain(0.25) == "atempo=0.5,atempo=0.500000"
    assert _build_atempo_chain(4.0) == "atempo=2.0,atempo=2.000000"
    assert _validate_playback_speed(2.0) == 2.0
    with pytest.raises(ValueError):
        _validate_playback_speed(0.1)
    with pytest.raises(ValueError):
        _validate_playback_speed(10.0)

    rp = make_replay_from_actions(
        run_id="speed_test",
        actions=[2] * 60 + [6] * 60,
        source="test",
        label="Speed Test",
        iteration=1,
    )
    rpath = save_replay(rp, tmp_path)

    info_1x = render_single(rpath, output_mp4=tmp_path / "out_1x.mp4", extra_frames=0, max_frames=120, playback_speed=1.0)
    info_2x = render_single(rpath, output_mp4=tmp_path / "out_2x.mp4", extra_frames=0, max_frames=120, playback_speed=2.0)
    info_05x = render_single(rpath, output_mp4=tmp_path / "out_05x.mp4", extra_frames=0, max_frames=120, playback_speed=0.5)

    for info in (info_1x, info_2x, info_05x):
        assert info["width"] == 1920 and info["height"] == 1080
        assert info["has_audio"] is True
        assert info["video_codec"] == "h264"
    assert info_2x["duration_s"] < info_1x["duration_s"] * 0.70
    assert info_05x["duration_s"] > info_1x["duration_s"] * 1.60


def test_v7_dashboard_ui_and_alttco_readonly():
    """Verify Dashboard v7 UI markers (Training Mode + Playback Speed) and ALTTCO/ read-only integrity."""
    client = TestClient(app)
    assert client.get("/api/health").json()["version"] == "10.0.0"
    html = client.get("/").text
    for marker in ("ALTTCO TAS Control Center v10", "trMode", "trSrFresh", "rnSpeed", "Export Playback Speed"):
        assert marker in html

    mon_html = client.get("/monitor").text
    for marker in ("splitsCard", "mSplitsBody", "delta-good", "delta-bad", "renderSplitsCard"):
        assert marker in mon_html

    ok, diff = verify_alttco_untouched()
    assert ok and diff["file_count"] == 421
