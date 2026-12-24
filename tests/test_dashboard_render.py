"""FastAPI dashboard health & endpoint checks + 1080p60 MP4 render ffprobe checks."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from alttco.dashboard import app
from alttco.replay import rle_encode
from alttco.renderer import probe_video, render_ghosts, render_montage, render_single


def _write_temp_replay(path: Path, run_id: str, actions: list[int], source: str = "test") -> Path:
    path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "source": source,
                "label": run_id,
                "iteration": 1,
                "completed": False,
                "total_frames": len(actions),
                "frame0_seconds": len(actions) / 60.0,
                "inputs_rle": rle_encode(actions),
                "tags": ["test"],
                "meta": {"anomalies": []},
            }
        ),
        encoding="utf-8",
    )
    return path


def test_dashboard_endpoints():
    client = TestClient(app)

    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r = client.get("/api/status")
    assert r.status_code == 200
    st = r.json()
    assert st["cpu_count"] >= 1
    assert set(st["presets"].keys()) == {"max", "balanced", "quiet"}

    # Switch preset and switch back
    r = client.post("/api/preset", json={"preset": "balanced"})
    assert r.status_code == 200
    assert r.json()["preset"] == "balanced"
    assert r.json()["cores"] == st["presets"]["balanced"]

    r = client.post("/api/preset", json={"preset": "max"})
    assert r.status_code == 200

    r = client.get("/api/level")
    assert r.status_code == 200
    assert r.json()["terrain_count"] == 2699

    r = client.get("/api/metrics")
    assert r.status_code == 200
    assert "points" in r.json()

    r = client.get("/api/runs")
    assert r.status_code == 200
    assert "runs" in r.json()

    r = client.get("/api/jobs")
    assert r.status_code == 200
    assert "jobs" in r.json()

    r = client.get("/")
    assert r.status_code == 200
    assert "ALTTCO TAS" in r.text


def test_render_single_ghosts_montage_1080p60(tmp_path: Path):
    r1 = _write_temp_replay(tmp_path / "r1.json", "clip1", [2] * 30 + [6] * 30 + [2] * 30)
    r2 = _write_temp_replay(tmp_path / "r2.json", "clip2", [1] * 30 + [5] * 30 + [2] * 30, source="human")

    # Single render
    single_mp4 = tmp_path / "single.mp4"
    info_s = render_single(r1, single_mp4, hud=True, max_frames=90)
    assert info_s["width"] == 1920
    assert info_s["height"] == 1080
    assert info_s["r_frame_rate"] == "60/1"
    assert info_s["video_codec"] == "h264"
    assert info_s["has_audio"] is True
    assert info_s["audio_codec"] == "aac"
    assert info_s["duration_s"] > 1.0

    # Ghost race render (2 ghosts including human)
    ghosts_mp4 = tmp_path / "ghosts.mp4"
    info_g = render_ghosts(r1, [r1, r2], ghosts_mp4, hud=True, max_frames=60)
    assert info_g["width"] == 1920
    assert info_g["height"] == 1080
    assert info_g["r_frame_rate"] == "60/1"
    assert info_g["has_audio"] is True

    # Montage render (2 clips)
    montage_mp4 = tmp_path / "montage.mp4"
    info_m = render_montage([r1, r2], montage_mp4, hud=True, max_frames_per_clip=60)
    assert info_m["width"] == 1920
    assert info_m["height"] == 1080
    assert info_m["r_frame_rate"] == "60/1"
    assert info_m["has_audio"] is True
    assert info_m["duration_s"] > 1.5

    # Re-verify ffprobe helper directly
    reprobe = probe_video(single_mp4)
    assert reprobe["width"] == 1920 and reprobe["height"] == 1080
