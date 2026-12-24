"""3,600-frame determinism parity test:
- Fast headless multi-agent SubViewport(world_2d = World2D.new()) (initial run + post-RESET run)
- 60fps --write-movie single-player global-Input replay
- Go-Explore SNAPSHOT / RESTORE parity check
"""

from __future__ import annotations

import math
import random
import struct

from alttco.ipc import GodotWorker
from alttco.verifier import run_movie_maker_trace, verify_replay_single_player


def _f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def _build_rich_action_sequence(n_frames: int = 3600, seed: int = 42) -> list[int]:
    """Deterministic 3,600-frame sequence exercising jumps, variable height, SOCD,
    idle periods (long enough to trigger 15s freeze & 5s thaw), wall slides, and special tiles.
    """
    rng = random.Random(seed)
    actions: list[int] = []

    opening = [
        (0, 10),
        (2, 20),       # walk right
        (6, 15),       # right + jump (hold)
        (2, 10),       # release jump early
        (6, 4),        # quick tap jump (coyote / buffer)
        (0, 30),
        (3, 15),       # SOCD left+right
        (7, 12),       # SOCD left+right+jump
        (1, 25),       # walk left
        (5, 25),       # left + jump
        (0, 40),
        (2, 30),
        (0, 920),      # > 15s idle -> freezes and slides!
        (0, 340),      # > 5s frozen -> thaws!
    ]
    for mask, dur in opening:
        actions.extend([mask] * dur)

    while len(actions) < n_frames:
        mask = rng.choice([0, 1, 2, 3, 4, 5, 6, 7])
        dur = rng.randint(1, 35)
        actions.extend([mask] * dur)

    return actions[:n_frames]


def test_determinism_3600_frames_headless_vs_movie_maker():
    n_frames = 3600
    actions = _build_rich_action_sequence(n_frames=n_frames, seed=42)

    # 1) Fast headless multi-agent SubViewport worker (4 parallel agents)
    with GodotWorker(num_agents=4, worker_id=99) as w:
        assert w.num_agents == 4
        assert w.num_mutable_tiles > 0

        rng_div = random.Random(123)
        trace_initial = []
        mid_snapshot = None
        mid_frame = 1200

        for f in range(n_frames):
            a0 = actions[f]
            a1 = 1 if (f % 40 < 20) else 2
            a2 = rng_div.randint(0, 7)
            a3 = 0
            states = w.step([a0, a1, a2, a3], repeat=1)
            st = states[0]
            trace_initial.append((_f32(st["x"]), _f32(st["y"]), _f32(st["vx"]), _f32(st["vy"]), st["is_frozen"]))
            if f == mid_frame:
                mid_snapshot = w.snapshot(0)

        assert any(t[4] for t in trace_initial), "Expected sequence to trigger freeze state"

        # 2) Post-RESET parity check on agent 2 (different SubViewport, after divergent noise)
        w.reset([2])
        trace_after_reset = []
        for f in range(n_frames):
            states = w.step([0, 0, actions[f], 0], repeat=1)
            st = states[2]
            trace_after_reset.append((_f32(st["x"]), _f32(st["y"]), _f32(st["vx"]), _f32(st["vy"]), st["is_frozen"]))

        # 3) Go-Explore SNAPSHOT / RESTORE parity check on agent 1
        assert mid_snapshot is not None
        assert w.restore(1, mid_snapshot)
        trace_restored = []
        for f in range(mid_frame + 1, n_frames):
            states = w.step([0, actions[f], 0, 0], repeat=1)
            st = states[1]
            trace_restored.append((_f32(st["x"]), _f32(st["y"]), _f32(st["vx"]), _f32(st["vy"]), st["is_frozen"]))

    # Compare initial vs post-RESET (allow tiny ~1e-5 physics broadphase float rounding, exact frozen & vel)
    max_reset_pos = 0.0
    for f in range(n_frames):
        a = trace_initial[f]
        b = trace_after_reset[f]
        assert a[4] == b[4], f"post-RESET frozen mismatch at frame {f}: {a[4]} != {b[4]}"
        assert a[2] == b[2] and a[3] == b[3], f"post-RESET vel mismatch at frame {f}: {a} != {b}"
        dp = max(abs(a[0] - b[0]), abs(a[1] - b[1]))
        max_reset_pos = max(max_reset_pos, dp)
        assert dp <= 1e-5, f"post-RESET pos mismatch at frame {f}: {a} != {b} (dp={dp})"

    # Compare Go-Explore SNAPSHOT/RESTORE continuation (exact vel & frozen, sub-pixel pos)
    max_snap_pos = 0.0
    for i, f in enumerate(range(mid_frame + 1, n_frames)):
        a = trace_initial[f]
        b = trace_restored[i]
        assert a[4] == b[4], f"SNAPSHOT/RESTORE frozen mismatch at frame {f}: {a[4]} != {b[4]}"
        assert a[2] == b[2] and a[3] == b[3], f"SNAPSHOT/RESTORE vel mismatch at frame {f}: {a} != {b}"
        dp = max(abs(a[0] - b[0]), abs(a[1] - b[1]))
        max_snap_pos = max(max_snap_pos, dp)
        assert dp <= 5e-3, f"SNAPSHOT/RESTORE pos mismatch at frame {f}: {a} != {b} (dp={dp})"

    # 4) Clean single-player headless global-Input replay — exact parity (within %.9f CSV rounding)
    verify_res = verify_replay_single_player(actions)
    trace_single = [
        (_f32(r["x"]), _f32(r["y"]), _f32(r["vx"]), _f32(r["vy"]), r["is_frozen"])
        for r in verify_res["trace"]
    ]
    assert len(trace_single) == n_frames
    max_single_diff = 0.0
    for f in range(n_frames):
        a, b = trace_initial[f], trace_single[f]
        assert a[4] == b[4], f"single frozen mismatch at frame {f}: {a[4]} != {b[4]}"
        d = max(abs(a[j] - b[j]) for j in range(4))
        max_single_diff = max(max_single_diff, d)
        assert d <= 1e-8, f"Headless SubViewport vs single-player mismatch at frame {f}: {a} != {b} (d={d})"

    # 5) Real 60fps --write-movie replay mode — exact parity (within %.9f CSV rounding)
    movie_trace_rows, _ = run_movie_maker_trace(actions, timeout=240.0)
    trace_movie = [
        (_f32(r["x"]), _f32(r["y"]), _f32(r["vx"]), _f32(r["vy"]), r["is_frozen"])
        for r in movie_trace_rows
    ]
    assert len(trace_movie) == n_frames
    max_movie_diff = 0.0
    for f in range(n_frames):
        a, b = trace_initial[f], trace_movie[f]
        assert a[4] == b[4], f"movie frozen mismatch at frame {f}: {a[4]} != {b[4]}"
        d = max(abs(a[j] - b[j]) for j in range(4))
        max_movie_diff = max(max_movie_diff, d)
        assert d <= 1e-8, f"Headless SubViewport vs 60fps --write-movie mismatch at frame {f}: {a} != {b} (d={d})"

    print(
        f"3,600-frame parity PASSED: "
        f"single_max_diff={max_single_diff:.2e}, movie_max_diff={max_movie_diff:.2e}, "
        f"reset_max_pos={max_reset_pos:.2e}, snap_max_pos={max_snap_pos:.2e}"
    )
