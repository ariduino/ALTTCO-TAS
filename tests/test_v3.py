"""Comprehensive verification tests for ALTTCO TAS v3 upgrade."""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from alttco.config import (
    BENCHMARK_PATH,
    CHECKPOINTS_DIR,
    GODOT_OVERLAY_DIR,
    RUNS_INDEX_PATH,
    get_archive_points_path,
    get_checkpoints_dir,
    get_metrics_path,
    get_runs_dir,
    get_runs_index_path,
)
from alttco.dashboard import app
from alttco.env import DEFAULT_MAX_ARCHIVE_PREFIX_FRAMES, GoExploreArchive, GodotVecEnv
from alttco.ipc import GodotWorker
from alttco.job_manager import compute_goal_progress, job_manager
from alttco.replay import load_index, make_replay_from_actions, save_replay, upsert_index_entry
from alttco.sync import verify_alttco_untouched
from alttco.trainer import train_stage1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def test_snapshot_restore_fidelity_and_v2_compat():
    """Verify v3 snapshot/restore parity across FreezeTimer, floor/wall, frozen slide, and v2 blobs."""
    rng = random.Random(42)
    actions: list[int] = []
    for mask, dur in [
        (0, 10), (2, 20), (6, 15), (2, 10), (6, 4), (0, 30),
        (3, 15), (7, 12), (1, 25), (5, 25), (0, 40), (2, 30),
        (0, 920), (0, 340),
    ]:
        actions.extend([mask] * dur)
    while len(actions) < 2000:
        actions.extend([rng.choice(range(8))] * rng.randint(1, 30))
    actions = actions[:2000]

    with GodotWorker(num_agents=2, worker_id=91) as w:
        orig = []
        snaps: dict[int, bytes] = {}
        snap_frames = (25, 100, 950, 1050, 1115, 1200)
        for f in range(2000):
            st = w.step([actions[f], 0], repeat=1)[0]
            orig.append(st)
            if f in snap_frames:
                snaps[f] = w.snapshot(0)

        for sf in snap_frames:
            assert w.restore(1, snaps[sf])
            for f in range(sf + 1, min(2000, sf + 500)):
                st = w.step([0, actions[f]], repeat=1)[1]
                o = orig[f]
                assert st["is_frozen"] == o["is_frozen"], f"snap@{sf} frozen mismatch at f={f}"
                assert abs(st["freeze_time_left"] - o["freeze_time_left"]) <= 1e-4, (
                    f"snap@{sf} FreezeTimer drift at f={f}: {st['freeze_time_left']} vs {o['freeze_time_left']}"
                )
                assert abs(st["x"] - o["x"]) <= 1e-4 and abs(st["y"] - o["y"]) <= 1e-4, (
                    f"snap@{sf} pos drift at f={f}: ({st['x']},{st['y']}) vs ({o['x']},{o['y']})"
                )
                assert abs(st["vx"] - o["vx"]) <= 1e-4 and abs(st["vy"] - o["vy"]) <= 1e-4, (
                    f"snap@{sf} vel drift at f={f}"
                )

        # Backwards-compat: restore a real v2 blob from live checkpoints/latest.pt (read-only)
        live_ckpt = CHECKPOINTS_DIR / "latest.pt"
        if live_ckpt.exists():
            ck = torch.load(live_ckpt, map_location="cpu", weights_only=False)
            arch = ck.get("env_state", {}).get("archive", [])
            if arch:
                top_cell = max(arch, key=lambda c: c["progress_pct"])
                assert w.restore(1, bytes(top_cell["blob"]))
                st_next = w.step([0, 0], repeat=1)[1]
                assert abs(st_next["x"] - top_cell["state"]["x"]) < 10.0
                assert abs(st_next["y"] - top_cell["state"]["y"]) < 10.0


def test_archive_prefix_cap_36000_and_peak_prog():
    """Verify prefix cap is 36,000 frames and archive_peak_prog + export_points work."""
    assert DEFAULT_MAX_ARCHIVE_PREFIX_FRAMES == 36_000
    arch = GoExploreArchive(max_cells=128, seed=0)
    assert arch.peak_progress_pct == 0.0

    long_prefix = bytes([2] * 12_000)
    st_high = {"x": -120.0, "y": -1500.0, "vx": 0.0, "vy": 0.0, "is_frozen": False, "on_floor": True, "active_tiles": {}}
    st_low = {"x": -65.0, "y": -3.0, "vx": 0.0, "vy": 0.0, "is_frozen": False, "on_floor": True, "active_tiles": {}}
    assert arch.maybe_add(st_low, b"low", bytes([2] * 100), 6000.0, 4.5)
    assert arch.maybe_add(st_high, b"high", long_prefix, 2500.0, 61.25)
    assert arch.peak_progress_pct == 61.25
    assert len(arch.cells[arch.cell_key(st_high)].action_prefix) == 12_000

    pts = arch.export_points(max_points=50)
    assert pts["count"] == 2
    assert pts["peak_prog"] == 61.25
    assert pts["peak_point"][:2] == [-120.0, -1500.0]
    assert len(pts["points"]) == 2

    with GodotVecEnv(num_workers=1, agents_per_worker=2, max_episode_frames=120) as env:
        assert env.max_archive_prefix_frames == 36_000
        assert env.archive_peak_prog == 0.0


def test_resume_from_live_v2_checkpoint_read_only():
    """Verify v2->v3 resume preserves weights/RND/visit_counts, purges drifted v2 archive blobs,
    writes snapshot_version=3, and v3->v3 resume preserves all v3 archive cells intact.
    """
    live_ckpt = CHECKPOINTS_DIR / "latest.pt"
    if not live_ckpt.exists():
        return
    h_ckpt_before = _sha256(live_ckpt)
    h_bench_before = _sha256(BENCHMARK_PATH)
    h_idx_before = _sha256(RUNS_INDEX_PATH)

    summary = train_stage1(
        preset="quiet",
        cores=1,
        agents_per_worker=2,
        total_steps=None,
        max_iterations=1,
        rollout_len=16,
        episode_max_frames=180,
        resume=str(live_ckpt),
        no_caffeinate=True,
        eval_every_iters=0,
        resnap_every_iters=0,
    )
    assert summary["iterations"] >= 10240
    assert summary["global_step"] > 233_726_976
    v3_ckpt_path = get_checkpoints_dir() / "latest.pt"
    assert v3_ckpt_path.exists()
    assert get_archive_points_path().exists()

    v3_ck = torch.load(v3_ckpt_path, map_location="cpu", weights_only=False)
    assert v3_ck.get("snapshot_version") == 3
    v3_arch_len = len(v3_ck["env_state"]["archive"])
    assert v3_arch_len > 0
    assert len(v3_ck["env_state"]["visit_counts"]) > 100  # preserved from v2

    # Second resume (v3 -> v3): archive cells MUST be preserved (not purged!)
    summary2 = train_stage1(
        preset="quiet",
        cores=1,
        agents_per_worker=2,
        total_steps=None,
        max_iterations=1,
        rollout_len=16,
        episode_max_frames=180,
        resume="latest",
        no_caffeinate=True,
        eval_every_iters=0,
        resnap_every_iters=0,
    )
    assert summary2["iterations"] == summary["iterations"] + 1
    v3_ck2 = torch.load(v3_ckpt_path, map_location="cpu", weights_only=False)
    assert len(v3_ck2["env_state"]["archive"]) >= v3_arch_len

    rows = [json.loads(ln) for ln in get_metrics_path().read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    assert "best_progress" in rows[-1]
    assert "frontier_peak_prog" in rows[-1]

    # Live files MUST remain bit-for-bit untouched
    assert _sha256(live_ckpt) == h_ckpt_before
    assert _sha256(BENCHMARK_PATH) == h_bench_before
    assert _sha256(RUNS_INDEX_PATH) == h_idx_before


def test_speedrun_optimization_mode_pruning_and_pace_sampling():
    """Verify post-completion Speedrun Mode prunes slow cells, rejects slow prefixes,
    and prioritizes fast-pace split cells.
    """
    arch = GoExploreArchive(max_cells=256, seed=7)
    fast_st = {"x": -100.0, "y": -900.0, "vx": 0.0, "vy": 0.0, "is_frozen": False, "on_floor": True, "active_tiles": {}}
    slow_st = {"x": -140.0, "y": -1100.0, "vx": 0.0, "vy": 0.0, "is_frozen": False, "on_floor": True, "active_tiles": {}}
    arch.maybe_add(fast_st, b"fast", bytes([2] * 1200), 3000.0, 45.0)
    arch.maybe_add(slow_st, b"slow", bytes([2] * 4200), 2500.0, 55.0)

    pruned = arch.prune_slower_than(3600)
    assert pruned == 1
    assert arch.cell_key(fast_st) in arch.cells
    assert arch.cell_key(slow_st) not in arch.cells

    # Rejects new cells >= best_completion_frames
    assert not arch.maybe_add(slow_st, b"slow2", bytes([2] * 3600), 2500.0, 55.0, best_completion_frames=3600)
    assert arch.maybe_add(slow_st, b"ok", bytes([2] * 2400), 2500.0, 55.0, best_completion_frames=3600)

    with GodotVecEnv(num_workers=1, agents_per_worker=2, max_episode_frames=4800) as env:
        env.archive.maybe_add(fast_st, b"f", bytes([2] * 1200), 3000.0, 45.0)
        env.archive.maybe_add(slow_st, b"s", bytes([2] * 4500), 2500.0, 55.0)
        n_pruned = env.set_speedrun_target(3000)
        assert n_pruned == 1
        assert env.best_completion_frames == 3000
        assert env.w_time > 0.002
        assert env.w_count_novelty < 0.15


def test_frame0_eval_and_resnap_in_trainer():
    """Verify periodic Frame-0 policy evaluation and archive re-snapping execute cleanly."""
    summary = train_stage1(
        preset="quiet",
        cores=1,
        agents_per_worker=2,
        total_steps=None,
        max_iterations=2,
        rollout_len=16,
        episode_max_frames=90,
        action_repeat=2,
        no_caffeinate=True,
        eval_every_iters=1,
        resnap_every_iters=2,
    )
    assert summary["session_iterations"] == 2
    assert summary["frame0_evals"] >= 1
    assert summary["frame0_resnaps"] >= 1


def test_auto_polish_gating_rules():
    """Verify Auto-Polish never triggers on manual Stop, skips when 0 completions (default),
    and chains when opted in or when a verified 100% completion exists.
    """
    client = TestClient(app)

    def _wait_done(jid: str, timeout_s: float = 30.0) -> dict:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            j = job_manager.get_job(jid)
            if j and j["status"] in ("done", "stopped", "error", "killed"):
                return j
            time.sleep(0.15)
        raise TimeoutError(f"Job {jid} did not finish")

    # (a) Manual Stop -> NEVER spawns Auto-Polish even with only_if_completed=False
    r1 = client.post(
        "/api/train/start",
        json={
            "preset": "quiet",
            "cores": 1,
            "agents_per_worker": 2,
            "rollout_len": 16,
            "episode_max_frames": 90,
            "no_caffeinate": True,
            "auto_polish": {"enabled": True, "only_if_completed": False, "generations": 1, "population": 4},
        },
    )
    assert r1.status_code == 200
    j1_id = r1.json()["job_id"]
    time.sleep(1.5)
    assert client.post(f"/api/jobs/{j1_id}/stop").status_code == 200
    j1 = _wait_done(j1_id)
    assert j1["status"] == "stopped"
    assert j1["chained_job_id"] is None
    assert j1["auto_polish_skipped_reason"] == "manual_stop"

    # (b) Natural completion with default only_if_completed=True and 0 completions -> SKIPS Auto-Polish
    r2 = client.post(
        "/api/train/start",
        json={
            "preset": "quiet",
            "cores": 1,
            "agents_per_worker": 2,
            "max_iterations": 1,
            "rollout_len": 16,
            "episode_max_frames": 90,
            "no_caffeinate": True,
            "auto_polish": {"enabled": True, "generations": 1, "population": 4},
        },
    )
    assert r2.status_code == 200
    j2 = _wait_done(r2.json()["job_id"])
    assert j2["status"] == "done"
    assert j2["chained_job_id"] is None
    assert j2["auto_polish_skipped_reason"] == "no_completion"

    # (c) Natural completion with only_if_completed=False -> CHAINS Auto-Polish on partial PB
    r3 = client.post(
        "/api/train/start",
        json={
            "preset": "quiet",
            "cores": 1,
            "agents_per_worker": 2,
            "max_iterations": 1,
            "rollout_len": 16,
            "episode_max_frames": 90,
            "no_caffeinate": True,
            "auto_polish": {"enabled": True, "only_if_completed": False, "generations": 1, "population": 4, "preset": "quiet"},
        },
    )
    assert r3.status_code == 200
    j3 = _wait_done(r3.json()["job_id"])
    # Give watcher thread a tiny moment to record chained_job_id
    for _ in range(30):
        j3 = job_manager.get_job(j3["job_id"])
        if j3["chained_job_id"]:
            break
        time.sleep(0.1)
    assert j3["chained_job_id"] is not None
    chained3 = _wait_done(j3["chained_job_id"], timeout_s=40.0)
    assert chained3["kind"] == "polish"
    assert chained3["status"] == "done"

    # (d) Natural completion with only_if_completed=True when a verified 100% completion exists -> CHAINS Auto-Polish
    comp_rep = make_replay_from_actions(
        "test_win_001",
        [2] * 30,
        source="test",
        completed=True,
        completion_frames=30,
        max_progress_pct=100.0,
        tags=["first_completion"],
        verified=True,
    )
    comp_path = save_replay(comp_rep, get_runs_dir())
    upsert_index_entry(comp_rep.index_entry(comp_path.name), get_runs_index_path())

    r4 = client.post(
        "/api/train/start",
        json={
            "preset": "quiet",
            "cores": 1,
            "agents_per_worker": 2,
            "max_iterations": 1,
            "rollout_len": 16,
            "episode_max_frames": 90,
            "no_caffeinate": True,
            "auto_polish": {"enabled": True, "only_if_completed": True, "generations": 1, "population": 4, "preset": "quiet"},
        },
    )
    assert r4.status_code == 200
    j4 = _wait_done(r4.json()["job_id"])
    for _ in range(30):
        j4 = job_manager.get_job(j4["job_id"])
        if j4["chained_job_id"]:
            break
        time.sleep(0.1)
    assert j4["chained_job_id"] is not None
    chained4 = _wait_done(j4["chained_job_id"], timeout_s=40.0)
    assert chained4["kind"] == "polish"
    assert chained4["status"] == "done"


def test_concurrent_index_json_flock_zero_loss(tmp_path: Path):
    """Spawn 6 OS processes concurrently upserting 10 entries each -> zero lost entries."""
    idx_path = tmp_path / "lock_test" / "index.json"
    worker_code = (
        "import sys; from pathlib import Path; "
        "from alttco.replay import upsert_index_entry; "
        "idx = Path(sys.argv[1]); wid = int(sys.argv[2]); "
        "[upsert_index_entry({'run_id': f'p{wid}_r{k}', 'file': f'p{wid}_r{k}.json', 'max_progress_pct': float(k), 'tags': []}, idx) for k in range(10)]"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", worker_code, str(idx_path), str(w)])
        for w in range(6)
    ]
    for p in procs:
        assert p.wait(timeout=30.0) == 0

    idx = load_index(idx_path)
    run_ids = {r["run_id"] for r in idx.get("runs", [])}
    assert len(run_ids) == 60
    assert (idx_path.with_name(idx_path.name + ".lock")).exists()


def test_worker_respawn_diagnostics():
    """Killing a Godot worker triggers clean respawn and logs structured diagnostics."""
    with GodotVecEnv(num_workers=1, agents_per_worker=2, max_episode_frames=120) as env:
        env.reset_all()
        assert env.workers[0].proc is not None
        env.workers[0].proc.kill()
        env.workers[0].proc.wait(timeout=5.0)

        obs, rew, dones, _ = env.step(np.array([2, 6], dtype=np.uint8))
        assert obs.shape == (2, 66)
        assert env.respawn_count == 1
        assert len(env.respawn_events) == 1
        ev = env.respawn_events[0]
        assert ev["worker_id"] == 0
        assert ev["exit_code"] is not None
        assert ev["last_cmd"] in ("STEP", "RESET")
        assert ev["elapsed_s"] >= 0.0
        assert "stderr_tail" in ev


def test_dashboard_v3_telemetry_cpu_goal_progress_and_endpoints():
    """Verify Dashboard v3 endpoints, live non-zero job_cpu_cores, and Stop-Goal calculations."""
    # Unit-check compute_goal_progress across all stop rules
    now = time.time()
    gp_rt = compute_goal_progress(
        {"kind": "train", "created_at": now - 120.0, "ended_at": None, "config": {"max_runtime_min": 10.0}},
        None,
    )
    assert gp_rt["mode"] == "progress"
    assert 19.0 <= gp_rt["pct"] <= 21.0
    assert "left" in gp_rt["summary"]

    gp_it = compute_goal_progress(
        {"kind": "train", "created_at": now - 20.0, "ended_at": None, "config": {"max_iterations": 10}},
        {"ts": now, "session_iter": 4, "global_step": 10000, "fps": 5000.0, "no_improve_iters": 1},
    )
    assert gp_it["pct"] == 40.0
    assert "Iter 4 / 10" in gp_it["summary"]

    gp_none = compute_goal_progress(
        {"kind": "train", "created_at": now - 5.0, "ended_at": None, "config": {}},
        None,
    )
    assert gp_none["mode"] == "until_stopped"
    assert gp_none["summary"] == "Until Manually Stopped"

    gp_pol = compute_goal_progress(
        {"kind": "polish", "created_at": now - 10.0, "ended_at": None, "config": {"generations": 20}, "polish_progress": {"gen": 5}},
        None,
    )
    assert gp_pol["pct"] == 25.0
    assert "Gen 5 / 20" in gp_pol["summary"]

    client = TestClient(app)
    assert client.get("/api/health").json()["version"] == "10.0.0"

    for win in ("30m", "2h", "session", "all"):
        r_m = client.get(f"/api/metrics?window={win}")
        assert r_m.status_code == 200
        assert "points" in r_m.json()

    r_ap = client.get("/api/archive/points")
    assert r_ap.status_code == 200
    assert "points" in r_ap.json()

    # Start a live training job and verify cached psutil handles report non-zero job_cpu_cores + goal_progress
    r_tr = client.post(
        "/api/train/start",
        json={
            "preset": "quiet",
            "cores": 2,
            "agents_per_worker": 4,
            "max_runtime_min": 5.0,
            "rollout_len": 32,
            "episode_max_frames": 180,
            "no_caffeinate": True,
        },
    )
    assert r_tr.status_code == 200
    jid = r_tr.json()["job_id"]
    try:
        # First poll primes psutil.Process handles; subsequent polls measure live CPU cores
        client.get("/api/telemetry")
        max_cpu = 0.0
        saw_goal = False
        for _ in range(8):
            time.sleep(0.5)
            t = client.get("/api/telemetry").json()
            max_cpu = max(max_cpu, float(t["job_cpu_cores"]))
            if t.get("goal_progress") and t["goal_progress"]["mode"] == "progress":
                saw_goal = True
            if max_cpu > 0.05 and saw_goal:
                break
        assert max_cpu > 0.05, f"Expected non-zero job_cpu_cores, got {max_cpu}"
        assert saw_goal, "Expected live goal_progress during active training"
    finally:
        client.post(f"/api/jobs/{jid}/stop")
        for _ in range(60):
            j = job_manager.get_job(jid)
            if j and j["status"] in ("stopped", "done", "error", "killed"):
                break
            time.sleep(0.2)

    html = client.get("/").text
    for marker in (
        "svgChartProgress",
        "svgChartFps",
        "svgChartArchive",
        "svgChartEntropy",
        "svgChartCpu",
        "svgChartRam",
        "chartWindowToggle",
        "trApw",
        "trApOnlyCompleted",
        "topGoalWrap",
        "trainGoalBanner",
        "chkArchiveDots",
    ):
        assert marker in html


def test_record_human_runs_in_realtime_and_alttco_untouched():
    """Verify record_human_run uses real-time pacing (no --fixed-fps) and ALTTCO/ is untouched."""
    import inspect
    from alttco.renderer import record_human_run

    src = inspect.getsource(record_human_run)
    assert '"--fixed-fps"' not in src and "'--fixed-fps'" not in src
    gd = (GODOT_OVERLAY_DIR / "record_human.gd").read_text(encoding="utf-8")
    assert "Engine.max_fps = 60" in gd
    assert "Engine.time_scale = 1.0" in gd

    ok, diff = verify_alttco_untouched()
    assert ok, f"ALTTCO/ modified: {diff}"
    assert diff["file_count"] == 421
