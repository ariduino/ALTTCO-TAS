"""Clean single-player replay verifier (global Input) and Movie Maker trace runner."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .config import GAME_ML_DIR, GODOT_BIN, PHYSICS_HZ
from .level_inspector import LevelMap
from .replay import rle_encode
from .sync import sync_game_project


def parse_trace_csv(trace_path: Path) -> list[dict[str, Any]]:
    """Parse replay_harness.gd trace CSV lines into dicts."""
    rows: list[dict[str, Any]] = []
    if not trace_path.exists():
        return rows
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 11:
            continue
        rows.append(
            {
                "frame": int(parts[0]),
                "x": float(parts[1]),
                "y": float(parts[2]),
                "vx": float(parts[3]),
                "vy": float(parts[4]),
                "is_frozen": bool(int(parts[5])),
                "freeze_stopped": bool(int(parts[6])),
                "freeze_time_left": float(parts[7]),
                "ingame_timer": float(parts[8]),
                "completed": bool(int(parts[9])),
                "mask": int(parts[10]),
            }
        )
    return rows


def summarize_trace(
    trace: list[dict[str, Any]],
    level_map: LevelMap | None = None,
) -> dict[str, Any]:
    """Compute verified metrics & subsampled trajectory from a single-player trace."""
    if not trace:
        return {
            "completed": False,
            "completion_frames": None,
            "total_frames": 0,
            "frame0_seconds": 0.0,
            "ingame_timer_seconds": 0.0,
            "max_progress_pct": 0.0,
            "peak_progress_frame": 0,
            "peak_speed": 0.0,
            "freeze_count": 0,
            "trajectory": [],
            "trace": [],
        }

    if level_map is None:
        level_map = LevelMap()

    xs = np.array([r["x"] for r in trace], dtype=np.float32)
    ys = np.array([r["y"] for r in trace], dtype=np.float32)
    dists = level_map.query_dist_batch(xs, ys)
    min_dist_idx = int(np.argmin(dists))
    max_prog = level_map.progress_pct(float(dists[min_dist_idx]))

    completed = False
    completion_frames: int | None = None
    peak_speed = 0.0
    freeze_count = 0
    was_frozen = False
    for r in trace:
        spd = math.hypot(r["vx"], r["vy"])
        if spd > peak_speed:
            peak_speed = spd
        if r["is_frozen"] and not was_frozen:
            freeze_count += 1
        was_frozen = r["is_frozen"]
        if r["completed"] and not completed:
            completed = True
            completion_frames = r["frame"] + 1
            max_prog = 100.0

    # Subsample trajectory every 4 frames for compact JSON & fast dashboard rendering
    stride = max(1, len(trace) // 400) if len(trace) > 400 else 1
    trajectory = [
        [round(trace[i]["x"], 1), round(trace[i]["y"], 1), 1 if trace[i]["is_frozen"] else 0, trace[i]["frame"]]
        for i in range(0, len(trace), stride)
    ]
    if (len(trace) - 1) % stride != 0:
        last = trace[-1]
        trajectory.append([round(last["x"], 1), round(last["y"], 1), 1 if last["is_frozen"] else 0, last["frame"]])

    total_frames = len(trace)
    eff_frames = completion_frames if completed and completion_frames is not None else total_frames
    return {
        "completed": completed,
        "completion_frames": completion_frames,
        "total_frames": total_frames,
        "frame0_seconds": eff_frames / float(PHYSICS_HZ),
        "ingame_timer_seconds": float(trace[-1]["ingame_timer"]),
        "max_progress_pct": max_prog,
        "peak_progress_frame": int(trace[min_dist_idx]["frame"]),
        "peak_speed": peak_speed,
        "freeze_count": freeze_count,
        "trajectory": trajectory,
        "trace": trace,
    }


def verify_replay_single_player(
    actions: list[int] | bytes,
    level_map: LevelMap | None = None,
    max_frames: int = 0,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Run actions from frame 0 in a clean single-player headless Godot process using global Input."""
    sync_game_project(force=False)
    with tempfile.TemporaryDirectory(prefix="alttco_verify_") as td:
        tdir = Path(td)
        replay_path = tdir / "replay.json"
        trace_path = tdir / "trace.csv"
        replay_path.write_text(
            json.dumps({"inputs_rle": rle_encode(actions)}),
            encoding="utf-8",
        )
        cmd = [
            GODOT_BIN,
            "--headless",
            "--fixed-fps",
            "60",
            "--path",
            str(GAME_ML_DIR),
            "--scene",
            "res://tas/replay_harness.tscn",
            "--",
            "--replay",
            str(replay_path),
            "--trace-out",
            str(trace_path),
            "--no-hud",
            "--headless-verify",
            "--quit-on-end",
        ]
        if max_frames > 0:
            cmd.extend(["--max-frames", str(max_frames)])

        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0:
            raise RuntimeError(
                f"Single-player verification failed (rc={res.returncode}): {res.stderr[:500]}"
            )
        trace = parse_trace_csv(trace_path)
    return summarize_trace(trace, level_map=level_map)


def run_movie_maker_trace(
    actions: list[int] | bytes,
    movie_out: Path | None = None,
    timeout: float = 180.0,
) -> tuple[list[dict[str, Any]], Path | None]:
    """Run replay in real 60fps Godot --write-movie mode and return exact frame trace."""
    sync_game_project(force=False)
    with tempfile.TemporaryDirectory(prefix="alttco_movie_trace_") as td:
        tdir = Path(td)
        replay_path = tdir / "replay.json"
        trace_path = tdir / "trace.csv"
        avi_path = (movie_out if movie_out is not None else (tdir / "parity.avi")).resolve()
        avi_path.parent.mkdir(parents=True, exist_ok=True)
        replay_path.write_text(
            json.dumps({"inputs_rle": rle_encode(actions)}),
            encoding="utf-8",
        )
        cmd = [
            GODOT_BIN,
            "--windowed",
            "--resolution",
            "960x540",
            "--fixed-fps",
            "60",
            "--write-movie",
            str(avi_path),
            "--path",
            str(GAME_ML_DIR),
            "--scene",
            "res://tas/replay_harness.tscn",
            "--",
            "--replay",
            str(replay_path),
            "--trace-out",
            str(trace_path),
            "--no-hud",
            "--quit-on-end",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0:
            raise RuntimeError(
                f"Movie Maker trace failed (rc={res.returncode}): {res.stderr[:500]}"
            )
        trace = parse_trace_csv(trace_path)
    return trace, movie_out


def build_ghost_trace_compact(
    actions: list[int] | bytes,
    max_frames: int = 0,
) -> list[list[float]]:
    """Verify actions and produce compact [[x, y, facing, is_frozen], ...] for ghost rendering."""
    res = verify_replay_single_player(actions, max_frames=max_frames)
    trace = res["trace"]
    out: list[list[float]] = []
    facing = 1
    for r in trace:
        vx = r["vx"]
        if vx < -0.5:
            facing = -1
        elif vx > 0.5:
            facing = 1
        out.append([round(r["x"], 2), round(r["y"], 2), facing, 1 if r["is_frozen"] else 0])
    return out
