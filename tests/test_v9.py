"""Comprehensive verification tests for ALTTCO TAS v9."""

from __future__ import annotations

import random

from fastapi.testclient import TestClient

from alttco.config import PHYSICS_HZ
from alttco.dashboard import app
from alttco.env import GoExploreArchive, GodotVecEnv
from alttco.polisher import (
    _mutate_actions,
    build_big_loop_sweep_candidates,
    detect_stall_loops,
)
from alttco.sync import verify_alttco_untouched


def test_v9_fast_cohort_blocks_legacy_visit_theft():
    """Verify slow legacy cells (150.3s) receive 0% of wavefront samples when a fast cohort exists."""
    arch = GoExploreArchive(max_cells=512, seed=7)
    # Build Band 8: fast cohort around 105-112s (80.1%-88.4%), plus 4 slow legacy cells around 150.3s (89.5%-90.0%)
    for j in range(10):
        prog = 80.2 + j * 0.9
        sec = 105.2 + j * 0.72
        st = {
            "x": float(-200 + j * 18),
            "y": float(-2400 - j * 16),
            "vx": 0.0,
            "vy": 0.0,
            "is_frozen": False,
            "on_floor": True,
            "active_tiles": {},
        }
        arch.maybe_add(st, b"fast", bytes([2] * int(sec * PHYSICS_HZ)), 6000.0 - prog * 60.0, prog)

    for j in range(4):
        prog = 89.4 + j * 0.18
        sec = 150.1 + j * 0.1
        st = {
            "x": float(-120 + j * 18),
            "y": float(-2574),
            "vx": 0.0,
            "vy": 0.0,
            "is_frozen": False,
            "on_floor": True,
            "active_tiles": {},
        }
        arch.maybe_add(st, b"legacy", bytes([2] * int(sec * PHYSICS_HZ)), 6000.0 - prog * 60.0, prog)

    # Add a Band 9 cell at 150.5s so Band 8 is the active wavefront (+45s gap)
    arch.maybe_add(
        {"x": -100.0, "y": -2574.0, "vx": 0.0, "vy": 0.0, "is_frozen": False, "on_floor": True, "active_tiles": {}},
        b"b9",
        bytes([2] * int(150.5 * PHYSICS_HZ)),
        580.0,
        90.2,
    )

    lead_pct, lead_sec = arch.wavefront_fast_lead(8, margin_sec=18.0)
    assert 88.0 <= lead_pct <= 88.6, f"Expected fast lead ~88.3%, got {lead_pct}%"
    assert 111.0 <= lead_sec <= 112.5, f"Expected fast lead sec ~111.7s, got {lead_sec}s"

    legacy_hits = 0
    for _ in range(400):
        c = arch.sample(
            best_completion_frames=161 * PHYSICS_HZ,
            speedrun_mode=True,
            wavefront_band=8,
            runner_up_band=None,
        )
        assert c is not None
        if int(c.progress_pct // 10.0) == 8 and len(c.action_prefix) / PHYSICS_HZ > 130.0:
            legacy_hits += 1
    assert legacy_hits == 0, f"Expected 0 legacy Band 8 hits, got {legacy_hits}/400"


def test_v9_directional_cell_key_and_legacy_4tuple_resume():
    """Verify 5-tuple vx_dir keys coexist on a switchback ledge & legacy 4-tuple archives re-key cleanly."""
    arch = GoExploreArchive(max_cells=64, seed=42)
    base = {"x": -200.0, "y": -2534.0, "vy": 0.0, "is_frozen": False, "on_floor": True, "active_tiles": {}}
    st_left = {**base, "vx": -120.0}
    st_turn = {**base, "vx": 0.0}
    st_right = {**base, "vx": 80.0}

    k_left = arch.cell_key(st_left)
    k_turn = arch.cell_key(st_turn)
    k_right = arch.cell_key(st_right)
    assert len(k_left) == 5 and k_left[4] == -1
    assert len(k_turn) == 5 and k_turn[4] == 0
    assert len(k_right) == 5 and k_right[4] == 1
    assert len({k_left, k_turn, k_right}) == 3

    # Even when turning/rightward arrives later (longer prefix), all 3 states coexist!
    assert arch.maybe_add(st_left, b"L", bytes([1] * 600), 800.0, 88.44)
    assert arch.maybe_add(st_turn, b"T", bytes([0] * 612), 800.0, 88.44)
    assert arch.maybe_add(st_right, b"R", bytes([2] * 620), 800.0, 88.44)
    assert len(arch.cells) == 3

    # Legacy 4-tuple checkpoint resume seamlessly re-keys from stored state with zero loss
    legacy_items = [
        {
            "key": (-13, -159, 0, 0),
            "blob": b"L",
            "action_prefix": bytes([1] * 600),
            "best_dist_px": 800.0,
            "progress_pct": 88.44,
            "visits": 100,
            "score": 96.44,
            "state": st_left,
            "verified_frame0": True,
        },
        {
            "key": (-13, -159, 0, 0),
            "blob": b"R",
            "action_prefix": bytes([2] * 620),
            "best_dist_px": 800.0,
            "progress_pct": 88.44,
            "visits": 5,
            "score": 96.44,
            "state": st_right,
            "verified_frame0": True,
        },
        {
            "key": (-10, -100, 0, 1),
            "blob": b"NS",
            "action_prefix": bytes([2] * 300),
            "best_dist_px": 2500.0,
            "progress_pct": 50.0,
            "visits": 2,
            "score": 58.0,
            "state": {},
            "verified_frame0": False,
        },
    ]
    arch2 = GoExploreArchive(max_cells=64, seed=0)
    arch2.load_state(legacy_items)
    assert len(arch2.cells) == 3
    assert all(len(k) == 5 for k in arch2.cells.keys())
    assert k_left in arch2.cells and k_right in arch2.cells


def test_v9_stagnation_approach_backoff_and_visit_decay():
    """Verify >=400 stagnant iters activates ~25% approach-backoff & steepens heavy-visit decay."""
    arch = GoExploreArchive(max_cells=64, seed=99)
    # Fast cohort in Band 8: lead at 88.4% (heavily visited=2000), backoff cells at 85.0%-87.0% (fresh=10)
    lead_st = {"x": -200.0, "y": -2534.0, "vx": -120.0, "vy": 0.0, "is_frozen": False, "on_floor": True, "active_tiles": {}}
    arch.maybe_add(lead_st, b"lead", bytes([2] * int(111.7 * PHYSICS_HZ)), 700.0, 88.4)
    arch.cells[arch.cell_key(lead_st)].visits = 2000

    for j in range(4):
        prog = 85.0 + j * 0.6
        st = {"x": float(-100 + j * 16), "y": -2480.0, "vx": 0.0, "vy": 0.0, "is_frozen": False, "on_floor": True, "active_tiles": {}}
        arch.maybe_add(st, f"bo{j}".encode(), bytes([2] * int((109.0 + j * 0.3) * PHYSICS_HZ)), 900.0 - j * 30.0, prog)
        arch.cells[arch.cell_key(st)].visits = 10

    backoff_hits = 0
    lead_hits = 0
    n_samples = 600
    for _ in range(n_samples):
        c = arch.sample(
            best_completion_frames=None,
            speedrun_mode=True,
            wavefront_band=8,
            runner_up_band=None,
            wavefront_stagnant_iters=450,
        )
        assert c is not None
        if 84.4 <= c.progress_pct <= 87.4:
            backoff_hits += 1
        elif c.progress_pct >= 88.0:
            lead_hits += 1
    assert backoff_hits >= int(n_samples * 0.60), f"Expected strong shift away from stalled 2000-visit lead, got backoff={backoff_hits}, lead={lead_hits}"
    assert lead_hits <= int(n_samples * 0.40)


def test_v9_polisher_furthest_match_loops_and_big_loop_sweep():
    """Verify furthest-match loop detection, duration^2 weighting, and deduplicated Gen-0 sweep candidates."""
    # Construct a trace with a genuine 140-frame revisit loop plus a long stall at (100, -500)
    trace: list[tuple[float, float, bool, bool, float]] = []
    for f in range(30):
        trace.append((float(f * 3.0), float(-f * 10.0), True, False, 15.0))
    # Frame 30 is at (90, -300). Stay near (90, -300) for 20f, wander away for 100f, return at frame 170!
    for f in range(30, 170):
        if f < 50 or f >= 166:
            trace.append((90.0, -300.0, True, False, 15.0))
        else:
            trace.append((250.0, -180.0, True, False, 15.0))
    for f in range(170, 220):
        step = f - 170
        trace.append((90.0 + step * 3.0, -300.0 - step * 10.0, True, False, 15.0))

    loops = detect_stall_loops(trace, min_gap_frames=30, pos_tol=12.0)
    assert loops, "Expected loop to be detected"
    longest_dur = loops[0][1] - loops[0][0]
    assert longest_dur >= 130, f"Expected furthest-match loop >=130f, got {loops[0]} (dur={longest_dur})"

    # Duration^2 weighting strongly prefers the 138f loop over a tiny 32f loop
    base = [2] * len(trace)
    rng = random.Random(123)
    test_loops = [(loops[0][0], loops[0][1]), (180, 212)]
    big_hits = 0
    small_hits = 0
    for _ in range(200):
        cand = _mutate_actions(base, rng, loop_candidates=test_loops)
        removed = len(base) - len(cand)
        if removed >= 100:
            big_hits += 1
        elif 20 <= removed <= 50:
            small_hits += 1
    assert big_hits > small_hits * 4, f"Expected duration^2 to dominate, got big={big_hits}, small={small_hits}"

    # Big-loop sweep produces deduplicated, valid excised candidates
    sweep = build_big_loop_sweep_candidates(base, test_loops, min_loop_frames=90, top_loops=6, max_candidates=48)
    assert 5 <= len(sweep) <= 9
    assert all(len(c) < len(base) - 80 for c in sweep)


def test_v9_dashboard_v9_ui_polish_and_ro():
    """Verify Dashboard v9, clean #rnSpeed labels, 100% Cleared map badge, wavefront lead, LAN 403, and ALTTCO/ RO."""
    local_client = TestClient(app)
    health = local_client.get("/api/health").json()
    assert health["version"] == "9.0.0"

    dash_html = local_client.get("/").text
    assert "ALTTCO TAS Control Center v9" in dash_html
    assert "100% Cleared" in dash_html
    assert "wavefront_fast_lead_pct" in dash_html
    assert "wavefront_fast_lead_sec" in dash_html
    assert "(Ultra Slow-Mo)" not in dash_html
    assert "(Real-Time)" not in dash_html
    assert "(2× Speed)" not in dash_html
    assert "(Slow-Mo)" not in dash_html
    assert "(Fast)" not in dash_html
    for lbl in ('>0.25×</option>', '>0.5×</option>', '>1×</option>', '>1.5×</option>', '>2×</option>', '>3×</option>', '>4×</option>'):
        assert lbl in dash_html, f"Missing clean speed option {lbl}"

    mon_html = local_client.get("/monitor").text
    assert "wavefront_fast_lead_pct" in mon_html
    assert "100% cleared" in mon_html

    lan_client = TestClient(app, client=("192.168.1.55", 54321))
    assert lan_client.get("/").status_code == 200
    assert lan_client.post("/api/preset", json={"cores": 4}).status_code == 403

    ok, diff = verify_alttco_untouched()
    assert ok and diff["file_count"] == 421
