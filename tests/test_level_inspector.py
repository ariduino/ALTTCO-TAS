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
    assert bfs["bfs_version"] == 2
    assert lm.bfs_version == 2
    # Goal distance == 0
    g_dist, _, _ = lm.query_dist_and_grad(info["goal"]["cx"], info["goal"]["cy"])
    assert g_dist == 0.0

    # Spawn has finite positive distance (~4991px jump-reachable climb)
    s_dist, s_gx, s_gy = lm.query_dist_and_grad(info["spawn"]["x"], info["spawn"]["y"])
    assert math.isfinite(s_dist)
    assert s_dist > 2500.0
    assert abs(math.hypot(s_gx, s_gy) - 1.0) < 1e-3 or (s_gx == 0.0 and s_gy == 0.0)

    # Jump-reachability regression: mid-air trap on right must score strictly lower than real left staircase
    trap_prog = lm.progress_pct(lm.query_dist_and_grad(97.3, -440.9)[0])
    for plat_x, plat_y in [(-32.0, -424.0), (-112.0, -448.0), (-192.0, -464.0), (-160.0, -528.0)]:
        assert lm.progress_pct(lm.query_dist_and_grad(plat_x, plat_y)[0]) > trap_prog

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
