"""Unit tests for RLE replay encoding, anomaly detection, and RunCurator."""

from pathlib import Path

from alttco.curator import TAG_CAPS, RunCurator, detect_anomalies
from alttco.level_inspector import LevelMap
from alttco.replay import rle_decode, rle_encode


def test_rle_round_trip():
    actions = [0] * 10 + [2] * 5 + [6] * 3 + [3] * 1 + [7] * 4 + [0] * 2
    enc = rle_encode(actions)
    assert enc == [[0, 10], [2, 5], [6, 3], [3, 1], [7, 4], [0, 2]]
    assert rle_decode(enc) == actions
    assert rle_encode([]) == []
    assert rle_decode([]) == []


def test_anomaly_detectors():
    lm = LevelMap()
    trace = [
        # Normal start
        {"frame": 0, "x": -65.0, "y": -3.0, "vx": 0.0, "vy": 0.0, "is_frozen": False},
        # Velocity spike (upward > 460)
        {"frame": 10, "x": -65.0, "y": -20.0, "vx": 0.0, "vy": -520.0, "is_frozen": False},
        # Out-of-bounds clip
        {"frame": 20, "x": -350.0, "y": -20.0, "vx": 0.0, "vy": 0.0, "is_frozen": False},
        # Sequence break / teleport skip toward goal
        {"frame": 30, "x": 0.0, "y": -400.0, "vx": 0.0, "vy": 0.0, "is_frozen": False},
        # Rapid freeze chain (3 transitions in <180 frames)
        {"frame": 40, "x": 0.0, "y": -400.0, "vx": 0.0, "vy": 0.0, "is_frozen": True},
        {"frame": 50, "x": 0.0, "y": -400.0, "vx": 0.0, "vy": 0.0, "is_frozen": False},
        {"frame": 60, "x": 0.0, "y": -400.0, "vx": 0.0, "vy": 0.0, "is_frozen": True},
        {"frame": 70, "x": 0.0, "y": -400.0, "vx": 0.0, "vy": 0.0, "is_frozen": False},
        {"frame": 80, "x": 0.0, "y": -400.0, "vx": 0.0, "vy": 0.0, "is_frozen": True},
    ]
    anoms = detect_anomalies(trace, lm)
    tags = {a["tag"] for a in anoms}
    assert "anomaly_velocity" in tags
    assert "anomaly_clip_oob" in tags
    assert "anomaly_sequence_break" in tags
    assert "anomaly_freeze" in tags


def test_curator_saves_verified_run_and_index(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    idx_path = runs_dir / "index.json"
    curator = RunCurator(runs_dir=runs_dir, index_path=idx_path)

    actions = [2] * 30 + [6] * 25 + [2] * 30 + [0] * 10
    res = curator.evaluate_and_curate(
        actions,
        iteration=1,
        source="test",
        extra_tags=["milestone"],
        force_save=True,
    )
    assert res is not None
    assert Path(res["path"]).exists()
    assert idx_path.exists()
    ent = res["entry"]
    assert ent["verified"] is True
    assert ent["total_frames"] == len(actions)
    assert "milestone" in ent["tags"]


def test_curator_tag_caps_100(tmp_path: Path):
    assert TAG_CAPS
    assert all(cap == 100 for cap in TAG_CAPS.values())

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    idx_path = runs_dir / "index.json"
    curator = RunCurator(runs_dir=runs_dir, index_path=idx_path)

    runs = []
    for i in range(105):
        fname = f"run_{i:03d}.json"
        (runs_dir / fname).write_text("{}", encoding="utf-8")
        runs.append(
            {
                "run_id": f"r{i:03d}",
                "file": fname,
                "tags": ["milestone"],
                "completed": False,
                "completion_frames": None,
                "max_progress_pct": float(i),
                "created_at": float(i),
            }
        )
    idx = {"runs": runs}
    curator._enforce_caps(idx)
    assert len(idx["runs"]) == 100
    kept_ids = {r["run_id"] for r in idx["runs"]}
    assert "r104" in kept_ids
    assert "r000" not in kept_ids
    assert not (runs_dir / "run_000.json").exists()
    assert (runs_dir / "run_104.json").exists()
