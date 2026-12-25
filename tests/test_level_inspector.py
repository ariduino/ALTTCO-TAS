"""Tests for level geometry parsing and 2D BFS distance-to-goal map."""

import math

import numpy as np

from alttco.config import OBS_DIM
from alttco.level_inspector import LevelMap, inspect_and_save


def test_level_inspector_counts_and_bfs():
    info, bfs = inspect_and_save()
    assert info["terrain_count"] == 2699
    assert info["special_count"] == 449
    assert info["special_counts"] == {
        "water_block": 100,
        "fireplace": 15,
        "freezer_block": 180,
        "cloud_block": 143,
        "spring": 11,
    }

    lm = LevelMap()
    assert bfs["bfs_version"] == 4
    assert lm.bfs_version == 4
    # Goal distance == 0
    g_dist, _, _ = lm.query_dist_and_grad(info["goal"]["cx"], info["goal"]["cy"])
    assert g_dist == 0.0

    # Spawn has finite positive distance (~6283px launch-pad jump-reachable climb)
    s_dist, s_gx, s_gy = lm.query_dist_and_grad(info["spawn"]["x"], info["spawn"]["y"])
    assert math.isfinite(s_dist)
    assert s_dist > 2500.0
    assert abs(math.hypot(s_gx, s_gy) - 1.0) < 1e-3 or (s_gx == 0.0 and s_gy == 0.0)

    # Jump-reachability regression #1: mid-air trap on right must score strictly lower than real left staircase
    trap_prog = lm.progress_pct(lm.query_dist_and_grad(97.3, -440.9)[0])
    for plat_x, plat_y in [(-32.0, -424.0), (-112.0, -448.0), (-192.0, -464.0), (-160.0, -528.0)]:
        assert lm.progress_pct(lm.query_dist_and_grad(plat_x, plat_y)[0]) > trap_prog

    # Jump-reachability regression #2: 56px gap trap must score strictly lower than right stepping-stone route
    trap2_prog = lm.progress_pct(lm.query_dist_and_grad(-66.5, -1009.4)[0])
    route2 = [
        lm.progress_pct(lm.query_dist_and_grad(px, py)[0])
        for px, py in [(40.0, -964.0), (120.0, -988.0), (40.0, -1020.0), (-40.0, -1028.0)]
    ]
    assert route2[0] > trap2_prog
    assert route2[0] < route2[1] < route2[2] < route2[3]

    # Jump-reachability regression #3 (BFS v4): vertical cloud_block wall at x=-80 must score strictly
    # lower than the real right-side staircase (y=-2288 -> -2352 -> -2384 -> -2408 -> -2416)
    trap3_prog = lm.progress_pct(lm.query_dist_and_grad(-80.0, -2380.0)[0])
    route3 = [
        lm.progress_pct(lm.query_dist_and_grad(px, py)[0])
        for px, py in [(96.0, -2288.0), (180.0, -2352.0), (164.0, -2384.0), (100.0, -2408.0), (0.0, -2416.0)]
    ]
    assert route3[0] > trap3_prog
    assert route3[0] < route3[1] < route3[2] < route3[3] < route3[4]

    # All solid / unreachable cells have finite smooth Euclidean fallback (no inf/nan!)
    assert np.all(np.isfinite(lm.dist_px))
    assert lm.solid.sum() == 2699

    # WaterBlock and CloudBlock must be marked traversable (solid == 0)
    for t in info["special_tiles"]:
        if t["type"] in ("water_block", "cloud_block"):
            gx, gy = lm.world_to_grid(t["x"], t["y"])
            assert lm.solid[gy, gx] == 0

    # Out-of-bounds Euclidean fallback works cleanly
    oob_dist, _, _ = lm.query_dist_and_grad(-500.0, -2950.0)
    assert math.isfinite(oob_dist) and oob_dist > 0.0

    # Observation vector has exact shape & finite values
    obs = lm.build_observations(
        [
            {
                "x": info["spawn"]["x"],
                "y": info["spawn"]["y"],
                "vx": 0.0,
                "vy": 0.0,
                "facing_dir": 1,
                "slide_dir": 1,
                "on_floor": True,
                "on_wall": False,
                "is_frozen": False,
                "can_release_jump": False,
                "in_fireplace": False,
                "freeze_time_left": 15.0,
                "coyote_timer": 0.1,
                "jump_buffer_timer": 0.0,
                "active_tiles": {},
            }
        ]
    )
    assert obs.shape == (1, OBS_DIM)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
