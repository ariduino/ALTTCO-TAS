"""Comprehensive verification tests for ALTTCO TAS v8."""

from __future__ import annotations

import random

from fastapi.testclient import TestClient

from alttco.config import PHYSICS_HZ
from alttco.dashboard import app
from alttco.env import GoExploreArchive, GodotVecEnv
from alttco.polisher import _mutate_actions, detect_stall_loops
from alttco.sync import verify_alttco_untouched
from alttco.trainer import compute_adaptive_coefs


def test_v8_wavefront_detection_sampling_and_legacy_pruning():
    """Verify wavefront bottleneck detection, >=45% concentrated sampling, and obsolete cell pruning."""
    arch = GoExploreArchive(max_cells=512, seed=42)
    # Build 10 bands with a huge +45s gap between band 8 (105s) and band 9 (150s)
    band_fastest_sec = [1.0, 4.0, 10.0, 20.0, 35.0, 55.0, 75.0, 95.0, 105.0, 150.0]
    for b, sec in enumerate(band_fastest_sec):
        for j in range(6):
            st = {
                "x": float(b * 200 + j * 16),
                "y": float(-b * 250 - j * 16),
                "vx": 0.0,
                "vy": 0.0,
                "is_frozen": False,
                "on_floor": True,
                "active_tiles": {},
            }
            prog = b * 10.0 + 1.0 + j * 0.5
            # Add a couple of very stale legacy cells in band 8 (175s >> 150+15=165s)
            extra_s = 70.0 if (b == 8 and j == 5) else j * 0.2
            pref_len = int((sec + extra_s) * PHYSICS_HZ)
            arch.maybe_add(st, b"blob", bytes([2] * pref_len), 6000.0 - prog * 60.0, prog)

    wf_band, wf_gap, ru_band = arch.find_wavefront_band(best_completion_frames=161 * PHYSICS_HZ)
    assert wf_band == 8, f"Expected wavefront band 8 (80->90% +45s), got {wf_band}"
    assert 44.0 <= wf_gap <= 46.0, f"Expected ~45s gap, got {wf_gap:.2f}s"
    assert ru_band is not None

    # Concentrated sampling must draw >=45% of samples from band 8
    hits_8 = 0
    for _ in range(500):
        c = arch.sample(
            best_completion_frames=161 * PHYSICS_HZ,
            speedrun_mode=True,
            wavefront_band=wf_band,
            runner_up_band=ru_band,
        )
        assert c is not None
        if int(c.progress_pct // 10.0) == 8:
            hits_8 += 1
    assert hits_8 / 500.0 >= 0.45, f"Expected >=45% samples from wavefront band 8, got {hits_8}/500"

    # Prune obsolete legacy cells (>15s slower than band b+1's fastest cell)
    pruned = arch.prune_obsolete_legacy(margin_sec=15.0)
    assert pruned >= 1, f"Expected stale 175s cell in band 8 to be pruned, got {pruned}"
    band8_cells = [c for c in arch.cells.values() if int(c.progress_pct // 10.0) == 8]
    assert len(band8_cells) >= 5
    assert max(len(c.action_prefix) / PHYSICS_HZ for c in band8_cells) <= 165.1


def test_v8_wavefront_stagnation_boost_and_speedrun_runway():
    """Verify wavefront stagnation entropy boost and 60s (3600f) Speedrun Mode frontier runway."""
    e_base, r_base = compute_adaptive_coefs(0, 0.70, speedrun_mode=True, dedicated_speedrun=True, wavefront_stagnant_iters=0)
    assert abs(e_base - 0.005) < 1e-6 and abs(r_base - 0.05) < 1e-6

    e_wf, r_wf = compute_adaptive_coefs(0, 0.70, speedrun_mode=True, dedicated_speedrun=True, wavefront_stagnant_iters=600)
    assert e_wf >= 0.0115, f"Expected wavefront stagnation boost >=0.0115, got {e_wf}"
    assert r_wf >= 0.095, f"Expected wavefront rnd boost >=0.095, got {r_wf}"

    with GodotVecEnv(
        num_workers=1,
        agents_per_worker=2,
        max_episode_frames=4800,
        training_mode="speedrun",
    ) as env:
        assert env.frontier_budget_frames == 3600


def test_v8_polisher_detect_stall_loops_and_excision():
    """Verify detect_stall_loops finds a 90-frame revisit loop and _mutate_actions excises it."""
    # Construct synthetic state trace: climb 0->40, loop back to (100, -500) at frame 130, finish 130->180
    trace: list[tuple[float, float, bool, bool, float]] = []
    for f in range(40):
        trace.append((float(f * 2.5), float(-f * 12.5), True, False, 15.0))
    # Frame 40 is at (100, -500); frames 41..129 wander away and come back
    for f in range(40, 130):
        offset = 60.0 if 55 <= f <= 115 else 0.0
        trace.append((100.0 + offset, -500.0 + offset, True, False, 15.0))
    for f in range(130, 180):
        step = f - 130
        trace.append((100.0 + step * 3.0, -500.0 - step * 10.0, True, False, 15.0))

    loops = detect_stall_loops(trace, min_gap_frames=30, pos_tol=12.0)
    assert loops, "Expected revisit loop to be detected"
    longest = loops[0]
    assert longest[1] - longest[0] >= 75, f"Expected ~90f loop, got {longest}"

    base_actions = [2] * len(trace)
    rng = random.Random(123)
    saw_big_excision = False
    for _ in range(40):
        cand = _mutate_actions(base_actions, rng, loop_candidates=loops)
        if len(cand) <= len(base_actions) - 70:
            saw_big_excision = True
            break
    assert saw_big_excision, "Expected stall_excision mutation to remove >=70 frames in one step"


def test_v8_dashboard_and_monitor_polish_sync_and_ro():
    """Verify Dashboard v8, Phone Monitor /api/archive/points fix & Polish-Sync, and ALTTCO/ read-only."""
    local_client = TestClient(app)
    health = local_client.get("/api/health").json()
    assert health["version"] == "11.0.0"

    dash_html = local_client.get("/").text
    assert "ALTTCO TAS Control Center v11" in dash_html
    assert "wavefront_band" in dash_html and "wavefront_gap_sec" in dash_html

    mon_html = local_client.get("/monitor").text
    assert "/api/archive/points" in mon_html
    assert "/api/archive_points" not in mon_html
    assert "statusBestSec" in mon_html
    assert "wavefront_band" in mon_html

    lan_client = TestClient(app, client=("192.168.1.55", 54321))
    assert lan_client.get("/").status_code == 200
    assert lan_client.post("/api/preset", json={"cores": 4}).status_code == 403

    ok, diff = verify_alttco_untouched()
    assert ok and diff["file_count"] == 421
