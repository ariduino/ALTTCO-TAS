"""Comprehensive tests for ALTTCO TAS Dashboard v2 (Control Center)."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import psutil
from fastapi.testclient import TestClient

from alttco.config import TILE_SIZE, get_checkpoints_dir
from alttco.dashboard import app
from alttco.level_inspector import SPECIAL_TYPE_ORDER, LevelMap
from alttco.polisher import polish_replay
from alttco.sync import verify_alttco_untouched
from alttco.trainer import train_stage1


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


def test_vectorized_obs_matches_scalar_reference():
    lm = LevelMap()
    # Include spawn, mid-level near special tiles, active tile timer, and OOB coordinates
    states = [
        {
            "x": lm.spawn_x,
            "y": lm.spawn_y,
            "vx": 12.5,
            "vy": -150.0,
            "facing_dir": 1,
            "slide_dir": -1,
            "on_floor": False,
            "on_wall": True,
            "is_frozen": False,
            "can_release_jump": True,
            "in_fireplace": False,
            "freeze_time_left": 11.2,
            "coyote_timer": 0.05,
            "jump_buffer_timer": 0.02,
            "active_tiles": {},
        },
        {
            "x": -350.0,  # OOB left
            "y": -500.0,
            "vx": -100.0,
            "vy": 200.0,
            "facing_dir": -1,
            "slide_dir": -1,
            "on_floor": True,
            "on_wall": False,
            "is_frozen": True,
            "can_release_jump": False,
            "in_fireplace": True,
            "freeze_time_left": 3.5,
            "coyote_timer": 0.1,
            "jump_buffer_timer": 0.0,
            "active_tiles": {int(lm.special_id["water_block"][0]): 0.65},
        },
    ]
    vec = lm.build_observations(states)
    assert vec.shape == (2, 66)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))

    # Spot-check against scalar BFS, nearest tile, 5x5 patch, and raycasts
    for i, st in enumerate(states):
        dpx, gdx, gdy = lm.query_dist_and_grad(st["x"], st["y"])
        assert math.isclose(vec[i, 14], dpx / lm.spawn_dist_px, abs_tol=1e-5)
        assert math.isclose(vec[i, 15], gdx, abs_tol=1e-5)
        assert math.isclose(vec[i, 16], gdy, abs_tol=1e-5)
        base = 18
        for tname in SPECIAL_TYPE_ORDER:
            xy = lm.special_xy[tname]
            d2 = (xy[:, 0] - st["x"]) ** 2 + (xy[:, 1] - st["y"]) ** 2
            j = int(np.argmin(d2))
            assert math.isclose(vec[i, base], np.clip((xy[j, 0] - st["x"]) / 128.0, -1, 1), abs_tol=1e-5)
            assert math.isclose(vec[i, base + 1], np.clip((xy[j, 1] - st["y"]) / 128.0, -1, 1), abs_tol=1e-5)
            base += 3
        for r in range(8):
            rdx, rdy = float(lm.RAY_DIRS[r, 0]), float(lm.RAY_DIRS[r, 1])
            hit = 16
            for s in range(1, 17):
                wx = st["x"] + rdx * s * 4.0
                wy = st["y"] + rdy * s * 4.0
                if wx <= lm.wb_left or wx >= lm.wb_right:
                    hit = s
                    break
                cgx = math.floor(wx / TILE_SIZE) - lm.min_cx
                cgy = math.floor(wy / TILE_SIZE) - lm.min_cy
                if 0 <= cgx < lm.width and 0 <= cgy < lm.height and lm.solid[cgy, cgx]:
                    hit = s
                    break
            assert math.isclose(vec[i, 58 + r], hit / 16.0, abs_tol=1e-5)


def test_trainer_and_polisher_stop_conditions():
    # max_iterations=1
    r1 = train_stage1(
        preset="quiet",
        cores=2,
        agents_per_worker=4,
        total_steps=None,
        max_iterations=1,
        rollout_len=16,
        episode_max_frames=120,
        no_caffeinate=True,
    )
    assert r1["stop_reason"] == "max_iterations"
    assert r1["session_iterations"] == 1

    # max_runtime_min tiny -> stops after 1st iter
    r2 = train_stage1(
        preset="quiet",
        cores=2,
        agents_per_worker=4,
        total_steps=None,
        max_runtime_min=0.0001,
        rollout_len=16,
        episode_max_frames=120,
        no_caffeinate=True,
    )
    assert r2["stop_reason"] == "max_runtime"

    # patience_iters=1 (when no improvement)
    r3 = train_stage1(
        preset="quiet",
        cores=2,
        agents_per_worker=4,
        total_steps=None,
        max_iterations=5,
        patience_iters=1,
        rollout_len=16,
        episode_max_frames=120,
        no_caffeinate=True,
    )
    assert r3["stop_reason"] in {"patience", "max_iterations"}

    # polisher max_runtime_min & patience_gens
    p1 = polish_replay(
        generations=0,
        max_runtime_min=0.0001,
        population=8,
        preset="quiet",
        cores=2,
        agents_per_worker=4,
    )
    assert p1["stop_reason"] == "max_runtime"
    assert p1["generations"] >= 1

    p2 = polish_replay(
        generations=10,
        patience_gens=1,
        population=8,
        preset="quiet",
        cores=2,
        agents_per_worker=4,
    )
    assert p2["stop_reason"] in {"patience", "max_generations"}


def test_dashboard_v2_endpoints_and_managed_stop():
    client = TestClient(app)

    assert client.get("/api/health").json()["version"] == "10.0.0"

    telem = client.get("/api/telemetry")
    assert telem.status_code == 200
    assert telem.json()["cpu_count"] >= 1

    ckpts = client.get("/api/checkpoints")
    assert ckpts.status_code == 200
    assert isinstance(ckpts.json()["checkpoints"], list)

    vids = client.get("/api/videos")
    assert vids.status_code == 200
    if vids.json()["videos"]:
        vname = vids.json()["videos"][0]["name"]
        rng = client.get(f"/api/videos/{vname}", headers={"Range": "bytes=0-1023"})
        assert rng.status_code == 206
        assert rng.headers.get("accept-ranges") == "bytes"
        assert len(rng.content) == 1024

    # Path traversal protection
    assert client.get("/api/videos/..%2FPLAN.md").status_code in (400, 404)
    assert client.delete("/api/videos/..%2FPLAN.md").status_code in (400, 404)

    # Start inspect job via managed subprocess and wait
    r_insp = client.post("/api/inspect/run")
    assert r_insp.status_code == 200
    insp_id = r_insp.json()["job_id"]
    for _ in range(40):
        st = client.get("/api/jobs").json()
        j = next(x for x in st["jobs"] if x["job_id"] == insp_id)
        if j["status"] in ("done", "error", "killed", "stopped"):
            break
        time.sleep(0.25)
    assert j["status"] == "done"
    logs = client.get(f"/api/jobs/{insp_id}/logs?since=0").json()
    assert len(logs["lines"]) > 0

    # Start unlimited Train job, verify live logs + lock (409 conflict), then graceful SIGINT stop
    before_godot = _godot_pids()
    r_tr = client.post(
        "/api/train/start",
        json={
            "preset": "quiet",
            "cores": 2,
            "agents_per_worker": 4,
            "rollout_len": 32,
            "episode_max_frames": 180,
            "no_caffeinate": True,
        },
    )
    assert r_tr.status_code == 200
    tr_id = r_tr.json()["job_id"]

    # Second compute job must be rejected with 409 Conflict
    r_conflict = client.post("/api/polish/start", json={"generations": 1, "population": 8, "preset": "quiet", "cores": 2})
    assert r_conflict.status_code == 409

    # Let it run a couple seconds so logs stream
    time.sleep(2.5)
    tr_logs = client.get(f"/api/jobs/{tr_id}/logs?since=0").json()
    assert len(tr_logs["lines"]) > 0

    # Graceful Stop (SIGINT)
    r_stop = client.post(f"/api/jobs/{tr_id}/stop")
    assert r_stop.status_code == 200
    final_status = None
    for _ in range(60):
        jobs_d = client.get("/api/jobs").json()["jobs"]
        j = next(x for x in jobs_d if x["job_id"] == tr_id)
        if j["status"] in ("stopped", "done", "error", "killed"):
            final_status = j["status"]
            break
        time.sleep(0.25)

    assert final_status in ("stopped", "done"), f"Unexpected train stop status: {final_status}"
    assert (get_checkpoints_dir() / "latest.pt").exists()
    assert len(client.get("/api/checkpoints").json()["checkpoints"]) >= 1

    # Zero orphan Godot processes left behind!
    time.sleep(0.5)
    after_godot = _godot_pids()
    assert not (after_godot - before_godot), f"Orphan Godot PIDs left: {after_godot - before_godot}"

    # Verify new Dashboard HTML contains all 5 tabs
    html = client.get("/").text
    for marker in ("Overview &amp; Runs", "Train", "Polish", "Render &amp; Videos", "System &amp; Benchmark"):
        assert marker in html

    # Verify ALTTCO/ remains strictly read-only
    ok, diff = verify_alttco_untouched()
    assert ok, f"ALTTCO/ modified: {diff}"


def test_env_action_alignment_and_resume_persistence():
    """Verify exact delta_frames action logging (incl. winning frame),
    fresh state on Go-Explore restore, and checkpoint resume persistence.
    """
    import torch
    from alttco.env import GodotVecEnv
    from alttco.models import RunningMeanStd

    with GodotVecEnv(num_workers=1, agents_per_worker=4, max_episode_frames=60, frontier_prob=1.0, action_repeat=2) as env:
        env.reset_all()
        for _ in range(10):
            acts = np.array([2, 6, 1, 0], dtype=np.uint8)
            obs, _rew, _done, _fin = env.step(acts)
            assert obs.shape == (4, 66)
            assert np.all(np.isfinite(obs))
            for i in range(4):
                assert len(env.ep_actions[i]) == int(env.ep_frames[i])

        # Verify archive stores compact bytes prefix + state dict & exports/imports cleanly
        assert len(env.archive.cells) > 0
        any_cell = next(iter(env.archive.cells.values()))
        assert isinstance(any_cell.action_prefix, bytes)
        assert isinstance(env.ep_actions[0], bytearray)
        assert "x" in any_cell.state and "y" in any_cell.state

        from alttco.replay import rle_decode, rle_encode
        assert rle_decode(rle_encode(any_cell.action_prefix)) == list(any_cell.action_prefix)

        saved = env.export_resume_state()
        assert len(saved["archive"]) == len(env.archive.cells)
        assert isinstance(saved["archive"][0]["action_prefix"], bytes)
        assert len(saved["visit_counts"]) > 0

        # Clear and restore (also test legacy list[int] backwards-compat)
        n_arch = len(env.archive.cells)
        n_vc = len(env.visit_counts)
        legacy_saved = {
            **saved,
            "archive": [
                {**d, "action_prefix": list(d["action_prefix"])} for d in saved["archive"]
            ],
        }
        env.archive.cells.clear()
        env.visit_counts.clear()
        env.load_resume_state(legacy_saved)
        assert len(env.archive.cells) == n_arch
        assert len(env.visit_counts) == n_vc
        assert isinstance(next(iter(env.archive.cells.values())).action_prefix, bytes)

        # Verify Go-Explore eviction NEVER drops a heavily-visited high-progress cell
        from alttco.env import GoExploreArchive
        arch = GoExploreArchive(max_cells=2, seed=0)
        high_st = {"x": 100.0, "y": -400.0, "vx": 0.0, "vy": 0.0, "is_frozen": False, "active_tiles": {}}
        mid_st = {"x": 20.0, "y": -200.0, "vx": 0.0, "vy": 0.0, "is_frozen": False, "active_tiles": {}}
        low_st = {"x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "is_frozen": False, "active_tiles": {}}
        arch.maybe_add(high_st, b"h", bytes([2, 6]), 2500.0, 15.5)
        arch.cells[arch.cell_key(high_st)].visits = 500
        arch.maybe_add(mid_st, b"m", bytes([2]), 2800.0, 8.0)
        arch.maybe_add(low_st, b"l", bytes([0]), 3100.0, 1.0)
        assert arch.cell_key(high_st) in arch.cells
        assert arch.cell_key(low_st) not in arch.cells

        # Verify grounded replacement (on_floor=True replaces on_floor=False even with longer prefix)
        from alttco.level_inspector import LevelMap
        arch_floor = GoExploreArchive(max_cells=4, seed=0)
        air_st = {"x": 97.3, "y": -440.9, "vx": 0.0, "vy": 0.0, "is_frozen": False, "on_floor": False, "active_tiles": {}}
        gnd_st = {"x": 97.5, "y": -440.5, "vx": 0.0, "vy": 0.0, "is_frozen": False, "on_floor": True, "active_tiles": {}}
        assert arch_floor.cell_key(air_st) == arch_floor.cell_key(gnd_st)
        assert arch_floor.maybe_add(air_st, b"air", bytes([2] * 10), 2600.0, 15.7)
        assert arch_floor.maybe_add(gnd_st, b"gnd", bytes([2] * 20), 2600.0, 15.7)
        replaced = arch_floor.cells[arch_floor.cell_key(gnd_st)]
        assert replaced.blob == b"gnd"
        assert replaced.state.get("on_floor") is True
        # Air state must NOT overwrite grounded cell even with shorter prefix
        assert not arch_floor.maybe_add(air_st, b"air2", bytes([2] * 5), 2600.0, 15.7)
        assert arch_floor.cells[arch_floor.cell_key(gnd_st)].blob == b"gnd"

        # Verify rescore() updates stale distances/scores against current LevelMap
        lm = LevelMap()
        replaced.best_dist_px = 999.0
        replaced.progress_pct = 99.0
        replaced.score = 99.0
        n_rescored = arch_floor.rescore(lm)
        assert n_rescored == 1
        expected_dpx, _, _ = lm.query_dist_and_grad(97.5, -440.5)
        assert math.isclose(replaced.best_dist_px, expected_dpx, abs_tol=1e-4)
        assert math.isclose(replaced.progress_pct, lm.progress_pct(expected_dpx), abs_tol=1e-4)
        assert math.isclose(replaced.score, lm.progress_pct(expected_dpx) + 8.0, abs_tol=1e-4)

        # Verify leading-edge frontier focus concentrates >45% of samples in top-40 cells
        arch_lead = GoExploreArchive(max_cells=500, seed=123)
        for idx in range(200):
            prog_i = float(idx) * 0.2
            st_i = {
                "x": float(idx * 16),
                "y": float(-idx * 16),
                "vx": 0.0,
                "vy": 0.0,
                "is_frozen": False,
                "on_floor": (idx % 2 == 0),
                "active_tiles": {},
            }
            arch_lead.maybe_add(st_i, b"b", bytes([0]), 3000.0 - prog_i * 10.0, prog_i)
        top40_keys = {
            c.key
            for c in sorted(arch_lead.cells.values(), key=lambda c: (c.progress_pct, c.score), reverse=True)[:40]
        }
        hits = sum(1 for _ in range(400) if arch_lead.sample().key in top40_keys)  # type: ignore[union-attr]
        assert hits / 400.0 > 0.45, f"Expected >45% top-40 samples, got {hits}/400"

        # Verify RunningMeanStd round-trip
        rms = RunningMeanStd()
        rms.update(np.array([1.0, 2.0, 3.0, 4.0]))
        rms2 = RunningMeanStd()
        rms2.load_state_dict(rms.state_dict())
        assert math.isclose(float(rms.std()), float(rms2.std()), rel_tol=1e-9)
        assert math.isclose(float(rms.mean), float(rms2.mean), rel_tol=1e-9)

        # Verify job_manager.get_active_job includes numeric elapsed_s
        from alttco.job_manager import job_manager
        assert job_manager.get_active_job() is None or isinstance(job_manager.get_active_job()["elapsed_s"], (int, float))

        # Verify latest checkpoint saved by trainer contains rnd_rms + env_state
        ckpt_path = get_checkpoints_dir() / "latest.pt"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            assert "rnd_rms" in ckpt
            assert "env_state" in ckpt
            assert "archive" in ckpt["env_state"]

