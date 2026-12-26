"""Central configuration and constants for ALTTCO TAS."""

from __future__ import annotations

import os
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
ALTTCO_DIR = WORKSPACE_ROOT / "ALTTCO"
WORK_DIR = WORKSPACE_ROOT / "work"
GAME_ML_DIR = WORK_DIR / "game_ml"
BASELINE_MANIFEST_PATH = WORK_DIR / "alttco_baseline.json"
LEVEL_INFO_PATH = WORK_DIR / "level_info.json"
LEVEL_MAP_PATH = WORK_DIR / "level_map.npz"
BENCHMARK_PATH = WORK_DIR / "benchmark.json"
DASHBOARD_CONFIG_PATH = WORK_DIR / "dashboard_config.json"
ARCHIVE_POINTS_PATH = WORK_DIR / "archive_points.json"
SEGMENT_SEEDS_PATH = WORK_DIR / "segment_seeds.json"

RUNS_DIR = WORKSPACE_ROOT / "runs"
RUNS_INDEX_PATH = RUNS_DIR / "index.json"
CHECKPOINTS_DIR = WORKSPACE_ROOT / "checkpoints"
METRICS_PATH = CHECKPOINTS_DIR / "metrics.jsonl"
RENDERS_DIR = WORKSPACE_ROOT / "renders"


def get_checkpoints_dir() -> Path:
    env = os.environ.get("ALTTCO_CHECKPOINTS_DIR")
    return Path(env) if env else CHECKPOINTS_DIR


def get_metrics_path() -> Path:
    env = os.environ.get("ALTTCO_METRICS_PATH")
    if env:
        return Path(env)
    return get_checkpoints_dir() / "metrics.jsonl"


def get_runs_dir() -> Path:
    env = os.environ.get("ALTTCO_RUNS_DIR")
    return Path(env) if env else RUNS_DIR


def get_runs_index_path() -> Path:
    env = os.environ.get("ALTTCO_RUNS_INDEX_PATH")
    if env:
        return Path(env)
    return get_runs_dir() / "index.json"


def get_benchmark_path() -> Path:
    env = os.environ.get("ALTTCO_BENCHMARK_PATH")
    return Path(env) if env else BENCHMARK_PATH


def get_dashboard_config_path() -> Path:
    env = os.environ.get("ALTTCO_DASHBOARD_CONFIG_PATH")
    return Path(env) if env else DASHBOARD_CONFIG_PATH


def get_archive_points_path() -> Path:
    env = os.environ.get("ALTTCO_ARCHIVE_POINTS_PATH")
    return Path(env) if env else ARCHIVE_POINTS_PATH


def get_segment_seeds_path() -> Path:
    env = os.environ.get("ALTTCO_SEGMENT_SEEDS_PATH")
    return Path(env) if env else SEGMENT_SEEDS_PATH


def get_renders_dir() -> Path:
    env = os.environ.get("ALTTCO_RENDERS_DIR")
    return Path(env) if env else RENDERS_DIR

GODOT_OVERLAY_DIR = Path(__file__).resolve().parent / "godot_overlay"

GODOT_BIN = os.environ.get("ALTTCO_GODOT_BIN", "/Applications/Godot.app/Contents/MacOS/Godot")
FFMPEG_BIN = os.environ.get("ALTTCO_FFMPEG_BIN", "/opt/homebrew/bin/ffmpeg")
FFPROBE_BIN = os.environ.get("ALTTCO_FFPROBE_BIN", "/opt/homebrew/bin/ffprobe")

CPU_COUNT = os.cpu_count() or 15
PRESETS: dict[str, int] = {
    "max": min(14, CPU_COUNT),
    "balanced": min(10, CPU_COUNT),
    "quiet": min(6, CPU_COUNT),
}
DEFAULT_PRESET = "max"
DEFAULT_MAX_RAM_GB = 16.0

# 3 binary buttons -> 8 raw combinations (SOCD left+right allowed!)
BIT_LEFT = 1
BIT_RIGHT = 2
BIT_JUMP = 4
NUM_ACTIONS = 8

# Physics constants matching ALTTCO/scripts/player.gd
PHYSICS_HZ = 60
FIXED_DT = 1.0 / PHYSICS_HZ
TILE_SIZE = 8
MOVE_SPEED = 120.0
JUMP_POWER = -300.0
GRAVITY = 1000.0
TERMINAL_VEL = 500.0
JUMP_RELEASE_FACTOR = 0.1
FREEZE_SLIDE_SPEED = 100.0
UNFROZEN_TIME = 15.0
FROZEN_TIME = 5.0
JUMP_BUFFER_TIME = 0.1
COYOTE_TIME = 0.1

# SpecialTiles scene IDs in ALTTCO/scenes/level.tscn
SPECIAL_TILE_TYPES: dict[int, str] = {
    2: "water_block",
    3: "fireplace",
    4: "freezer_block",
    5: "cloud_block",
    6: "spring",
}
MUTABLE_SPECIAL_TYPES = {"water_block", "cloud_block", "spring"}

# Specialist observation vector size
OBS_DIM = 66

# Anomaly detection thresholds
ANOMALY_VELOCITY_THRESHOLD = 460.0  # Normal max jump=-300, spring=-400, terminal=500
ANOMALY_FREEZE_MIN_FRAMES = 60  # Rapid freeze-thaw exploit or unusual chain


def resolve_num_workers(preset: str = DEFAULT_PRESET, cores: int | None = None) -> int:
    """Resolve worker core count from preset name or explicit integer override."""
    if cores is not None:
        return max(1, min(cores, CPU_COUNT))
    key = preset.lower()
    if key not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(PRESETS)}")
    return max(1, min(PRESETS[key], CPU_COUNT))


def ensure_dirs() -> None:
    """Ensure all generated directories exist (never touches ALTTCO/)."""
    for d in (WORK_DIR, RUNS_DIR, CHECKPOINTS_DIR, RENDERS_DIR):
        d.mkdir(parents=True, exist_ok=True)
