"""Comprehensive verification tests for ALTTCO TAS v10."""

from __future__ import annotations

from fastapi.testclient import TestClient

from alttco.config import PHYSICS_HZ
from alttco.dashboard import app
from alttco.env import GoExploreArchive
from alttco.polisher import build_big_loop_sweep_candidates, detect_stall_loops
from alttco.sync import verify_alttco_untouched


def test_v10_tight_adaptive_cohort_blocks_15s_legacy_leak():
    """Verify tight adaptive cohort locks out +15-16s legacy tracks (133.3s vs 117.0s) even at 2000 visits."""
    arch = GoExploreArchive(max_cells=128, seed=10)
    # Fast Band 9 landing (90.19% @ 117.02s, heavily visited=2000)
    st_fast = {
        "x": -111.2,
        "y": -2573.8,
        "vx": 100.0,
        "vy": 0.0,
        "is_frozen": True,
        "on_floor": True,
        "active_tiles": {},
    }
    arch.maybe_add(st_fast, b"fast", bytes([2] * int(117.0 * PHYSICS_HZ)), 580.0, 90.19)
    arch.cells[arch.cell_key(st_fast)].visits = 2000

    # Legacy Band 9 cells (91.34% @ 133.2s, fresh visits=5 — only +16.2s slower!)
    for j in range(4):
        st_leg = {
            "x": float(j * 16),
            "y": -2582.1,
            "vx": 100.0,
            "vy": 0.0,
            "is_frozen": False,
            "on_floor": True,
            "active_tiles": {},
        }
        arch.maybe_add(
            st_leg,
            b"leg",
            bytes([2] * int((133.0 + j * 0.2) * PHYSICS_HZ)),
            510.0 - j * 5.0,
            91.1 + j * 0.08,
        )
        arch.cells[arch.cell_key(st_leg)].visits = 5

    lead_pct, lead_sec = arch.wavefront_fast_lead(9, gap_sec=24.7)
    assert lead_pct == 90.19, f"Expected fast lead 90.19%, got {lead_pct}%"
    assert 116.9 <= lead_sec <= 117.1, f"Expected fast lead sec 117.0s, got {lead_sec}s"

    legacy_hits = 0
    for _ in range(400):
        c = arch.sample(
            best_completion_frames=142 * PHYSICS_HZ,
            speedrun_mode=True,
            wavefront_band=9,
            runner_up_band=None,
            wavefront_gap_sec=24.7,
            wavefront_stagnant_iters=500,
        )
        assert c is not None
        if len(c.action_prefix) / PHYSICS_HZ > 128.0:
            legacy_hits += 1
    assert legacy_hits == 0, f"Expected 0 legacy Band 9 leaks (133.3s), got {legacy_hits}/400"


def test_v10_cross_boundary_approach_backoff():
    """Verify stalled Band 9 entry (90.19% @ 117.0s) backs off into Band 8's fast top during stagnation."""
    arch = GoExploreArchive(max_cells=128, seed=21)
    # Single grounded fast entry into Band 9 (90.19% @ 117.0s)
    st_b9 = {
        "x": -111.2,
        "y": -2573.8,
        "vx": 100.0,
        "vy": 0.0,
        "is_frozen": True,
        "on_floor": True,
        "active_tiles": {},
    }
    arch.maybe_add(st_b9, b"b9", bytes([2] * int(117.0 * PHYSICS_HZ)), 580.0, 90.19)
    arch.cells[arch.cell_key(st_b9)].visits = 1000

    # Band 8 fast top cells (87.5%..89.5% @ 111.0..116.0s)
    for j in range(5):
        prog = 87.5 + j * 0.5
        sec = 111.0 + j * 1.2
        st_b8 = {
            "x": float(-200 + j * 18),
            "y": float(-2510 - j * 14),
            "vx": 0.0,
            "vy": 0.0,
            "is_frozen": False,
            "on_floor": True,
            "active_tiles": {},
        }
        arch.maybe_add(st_b8, b"b8", bytes([2] * int(sec * PHYSICS_HZ)), 760.0 - j * 30.0, prog)
        arch.cells[arch.cell_key(st_b8)].visits = 10

    # Compare stagnant=500 against non-stagnant=0 to prove cross-boundary backoff triggers strictly on stagnation
    arch_ctrl = GoExploreArchive(max_cells=128, seed=21)
    arch_ctrl.load_state(arch.export_state())
    b8_ctrl = 0
    for _ in range(600):
        c = arch_ctrl.sample(
            best_completion_frames=142 * PHYSICS_HZ,
            speedrun_mode=True,
            wavefront_band=9,
            runner_up_band=None,
            wavefront_gap_sec=24.7,
            wavefront_stagnant_iters=0,
        )
        assert c is not None
        if 86.0 <= c.progress_pct < 90.0:
            b8_ctrl += 1

    b8_hits = 0
    for _ in range(600):
        c = arch.sample(
            best_completion_frames=142 * PHYSICS_HZ,
            speedrun_mode=True,
            wavefront_band=9,
            runner_up_band=None,
            wavefront_gap_sec=24.7,
            wavefront_stagnant_iters=500,
        )
        assert c is not None
        if 86.0 <= c.progress_pct < 90.0:
            b8_hits += 1
    assert b8_hits > b8_ctrl + 35, f"Expected stagnation cross-boundary backoff > control+35, got stagnant={b8_hits} vs ctrl={b8_ctrl}"


def test_v10_unfrozen_detect_stall_loops_and_dense_sweep():
    """Verify unfrozen revisit detects loop even with |Δft|=6.0, frozen still rejects |Δft|=6.0, and dense sweep >=15."""
    # Unfrozen pacing loop where freeze_time_left counts down from 11.0 -> 5.0
    unfrozen_trace: list[tuple[float, float, bool, bool, float]] = []
    for f in range(180):
        ft = 12.0 - f * 0.05
        if 20 <= f <= 160:
            pos_x = -50.0 if (f < 26 or f >= 154) else -120.0
            unfrozen_trace.append((pos_x, -700.0, False, False, ft))
        else:
            unfrozen_trace.append((float(-50.0 + (f - 160) * 3.0), -700.0 - (f - 160) * 5.0, False, False, ft))
    loops_u = detect_stall_loops(unfrozen_trace, min_gap_frames=30, pos_tol=12.0)
    assert loops_u and (loops_u[0][1] - loops_u[0][0]) >= 120, f"Expected full unfrozen loop >=120f, got {loops_u}"

    # Frozen revisit with |Δft|=6.0 MUST still be rejected
    frozen_trace = [
        (-50.0 if (f < 26 or f >= 154) else -120.0, -700.0, True, True, 12.0 - f * 0.05)
        for f in range(180)
    ]
    loops_f = detect_stall_loops(frozen_trace, min_gap_frames=30, pos_tol=12.0)
    assert not any((f2 - f1) >= 100 for f1, f2 in loops_f), f"Frozen |Δft|=6 loop must be rejected, got {loops_f}"

    # Denser Gen-0 sweep grid produces >=15 unique candidates for a long loop
    sweep = build_big_loop_sweep_candidates([2] * 300, [(40, 200)], min_loop_frames=90)
    assert len(sweep) >= 15, f"Expected >=15 dense sweep candidates, got {len(sweep)}"


def test_v10_dashboard_v10_and_ro():
    """Verify Dashboard v10 version bump, LAN read-only 403 guard, and ALTTCO/ read-only."""
    local_client = TestClient(app)
    health = local_client.get("/api/health").json()
    assert health["version"] == "12.0.0"

    dash_html = local_client.get("/").text
    assert "ALTTCO TAS Control Center v12" in dash_html

    lan_client = TestClient(app, client=("192.168.1.55", 54321))
    assert lan_client.get("/").status_code == 200
    assert lan_client.post("/api/preset", json={"cores": 4}).status_code == 403

    ok, diff = verify_alttco_untouched()
    assert ok and diff["file_count"] == 421
