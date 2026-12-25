"""Video renderer (Godot --write-movie + ffmpeg -> 1080p60 H.264/AAC MP4), watch, and record-human."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .config import FFMPEG_BIN, FFPROBE_BIN, GAME_ML_DIR, GODOT_BIN, RENDERS_DIR
from .replay import load_replay, rle_decode
from .sync import sync_game_project
from .verifier import build_ghost_trace_compact


def probe_video(path: Path) -> dict[str, Any]:
    """Run ffprobe on a rendered video and return resolution, fps, audio, and duration."""
    cmd = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    vstream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    astream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    return {
        "path": str(path),
        "width": int(vstream["width"]) if vstream else 0,
        "height": int(vstream["height"]) if vstream else 0,
        "r_frame_rate": vstream.get("r_frame_rate") if vstream else "",
        "video_codec": vstream.get("codec_name") if vstream else "",
        "has_audio": astream is not None,
        "audio_codec": astream.get("codec_name") if astream else "",
        "duration_s": float(data.get("format", {}).get("duration", 0.0)),
    }


def _build_atempo_chain(speed: float) -> str:
    """Build chained FFmpeg atempo filter expression for any speed in [0.25, 8.0]."""
    rem = float(speed)
    stages: list[str] = []
    while rem > 2.0 + 1e-6:
        stages.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5 - 1e-6:
        stages.append("atempo=0.5")
        rem /= 0.5
    stages.append(f"atempo={rem:.6f}")
    return ",".join(stages)


def _validate_playback_speed(speed: float) -> float:
    spd = float(speed)
    if not (0.25 <= spd <= 8.0):
        raise ValueError(f"playback_speed must be between 0.25 and 8.0, got {spd}")
    return spd


def _transcode_avi_to_mp4(
    avi_path: Path,
    out_mp4: Path,
    crf: int = 18,
    playback_speed: float = 1.0,
) -> None:
    """Transcode Godot Movie Maker AVI to crisp nearest-neighbor 1920x1080 @ 60fps H.264/AAC MP4."""
    spd = _validate_playback_speed(playback_speed)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Check if AVI has an audio stream; if not, fail loudly so audio sync issues are caught
    probe = probe_video(avi_path)
    if not probe["has_audio"]:
        raise RuntimeError(f"Godot Movie Maker AVI has no audio stream: {avi_path}")

    vf = "scale=1920:1080:flags=neighbor"
    af_args: list[str] = []
    if abs(spd - 1.0) > 1e-3:
        vf = f"setpts=PTS/{spd:.6f},{vf}"
        af_args = ["-af", _build_atempo_chain(spd)]

    cmd = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(avi_path),
        "-vf",
        vf,
        "-r",
        "60",
        *af_args,
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg transcode failed: {res.stderr[-1000:]}")


def _render_godot_avi(
    replay_path: Path,
    avi_path: Path,
    hud: bool = True,
    label: str = "",
    iteration: str = "",
    pb_delta: str = "",
    ghosts_path: Path | None = None,
    extra_frames: int = 0,
    max_frames: int = 0,
    timeout: float = 600.0,
) -> None:
    sync_game_project(force=False)
    cmd = [
        GODOT_BIN,
        "--windowed",
        "--resolution",
        "1920x1080",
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
        str(replay_path.resolve()),
        "--hud" if hud else "--no-hud",
        "--quit-on-end",
    ]
    if label:
        cmd.extend(["--label", label])
    if iteration:
        cmd.extend(["--iter", iteration])
    if pb_delta:
        cmd.extend(["--pb-delta", pb_delta])
    if ghosts_path is not None:
        cmd.extend(["--ghosts", str(ghosts_path.resolve())])
    if extra_frames > 0:
        cmd.extend(["--extra-frames", str(extra_frames)])
    if max_frames > 0:
        cmd.extend(["--max-frames", str(max_frames)])

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0 or not avi_path.exists():
        raise RuntimeError(
            f"Godot --write-movie failed (rc={res.returncode}): {res.stderr[-1000:]}"
        )


def render_single(
    replay_path: Path,
    output_mp4: Path | None = None,
    hud: bool = True,
    label: str = "",
    pb_delta: str = "",
    extra_frames: int = 60,
    max_frames: int = 0,
    playback_speed: float = 1.0,
) -> dict[str, Any]:
    """Render a single replay JSON to 1080p60 H.264/AAC MP4 with synced audio."""
    spd = _validate_playback_speed(playback_speed)
    rp = Path(replay_path).resolve()
    data = load_replay(rp)
    out = Path(output_mp4) if output_mp4 else (RENDERS_DIR / f"{data.get('run_id', rp.stem)}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    nice_label = label or data.get("label", data.get("run_id", rp.stem))
    iter_txt = f"IT {data['iteration']}" if data.get("iteration") else ""

    with tempfile.TemporaryDirectory(prefix="alttco_render_") as td:
        avi = Path(td) / "clip.avi"
        _render_godot_avi(
            rp,
            avi,
            hud=hud,
            label=nice_label,
            iteration=iter_txt,
            pb_delta=pb_delta,
            extra_frames=extra_frames,
            max_frames=max_frames,
        )
        _transcode_avi_to_mp4(avi, out, playback_speed=spd)

    return probe_video(out)


def render_montage(
    replay_paths: list[Path],
    output_mp4: Path,
    hud: bool = True,
    max_frames_per_clip: int = 0,
    playback_speed: float = 1.0,
) -> dict[str, Any]:
    """Render a Progression Montage concatenating multiple replays into one 1080p60 MP4."""
    spd = _validate_playback_speed(playback_speed)
    if not replay_paths:
        raise ValueError("render_montage requires at least 1 replay")
    out = Path(output_mp4).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="alttco_montage_") as td:
        tdir = Path(td)
        clip_paths: list[Path] = []
        prev_secs: float | None = None
        for idx, rp in enumerate(replay_paths):
            rp_abs = Path(rp).resolve()
            data = load_replay(rp_abs)
            cur_secs = float(data.get("frame0_seconds", 0.0))
            delta_txt = ""
            if prev_secs is not None and data.get("completed"):
                d = cur_secs - prev_secs
                delta_txt = f"{d:+.2f}s"
            if data.get("completed"):
                prev_secs = cur_secs

            avi = tdir / f"clip_{idx:02d}.avi"
            mp4 = tdir / f"clip_{idx:02d}.mp4"
            _render_godot_avi(
                rp_abs,
                avi,
                hud=hud,
                label=f"{idx + 1}/{len(replay_paths)} {data.get('label', rp_abs.stem)}",
                iteration=f"IT {data.get('iteration', 0)}",
                pb_delta=delta_txt,
                extra_frames=30,
                max_frames=max_frames_per_clip,
            )
            _transcode_avi_to_mp4(avi, mp4, playback_speed=spd)
            clip_paths.append(mp4)

        concat_txt = tdir / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in clip_paths),
            encoding="utf-8",
        )
        cmd = [
            FFMPEG_BIN,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg montage concat failed: {res.stderr[-1000:]}")

    return probe_video(out)


def _ghost_palette(n: int) -> list[list[float]]:
    base = [
        [0.35, 0.85, 1.0, 0.45],
        [1.0, 0.45, 0.65, 0.45],
        [0.55, 1.0, 0.45, 0.45],
        [1.0, 0.82, 0.25, 0.45],
        [0.78, 0.48, 1.0, 0.45],
        [1.0, 0.58, 0.28, 0.45],
    ]
    return [base[i % len(base)] for i in range(n)]


def render_ghosts(
    lead_replay: Path,
    ghost_replays: list[Path],
    output_mp4: Path,
    hud: bool = True,
    max_frames: int = 0,
    playback_speed: float = 1.0,
) -> dict[str, Any]:
    """Render a Ghost-Swarm / Race MP4 (2-50 translucent ghosts, including human replays)."""
    spd = _validate_playback_speed(playback_speed)
    lead_abs = Path(lead_replay).resolve()
    lead_data = load_replay(lead_abs)
    out = Path(output_mp4).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    capped_ghosts = list(ghost_replays)[:50]
    colors = _ghost_palette(len(capped_ghosts))

    with tempfile.TemporaryDirectory(prefix="alttco_ghosts_") as td:
        tdir = Path(td)
        manifest: list[dict[str, Any]] = []
        for idx, gp in enumerate(capped_ghosts):
            gdata = load_replay(Path(gp).resolve())
            g_actions = rle_decode(gdata["inputs_rle"])
            trace = build_ghost_trace_compact(g_actions, max_frames=max_frames)
            col = [1.0, 0.90, 0.25, 0.65] if gdata.get("source") == "human" else colors[idx]
            manifest.append(
                {
                    "run_id": gdata.get("run_id", gp.stem),
                    "source": gdata.get("source", "train"),
                    "color": col,
                    "trace": trace,
                }
            )
        ghosts_json = tdir / "ghosts.json"
        ghosts_json.write_text(json.dumps(manifest), encoding="utf-8")

        avi = tdir / "ghosts.avi"
        _render_godot_avi(
            lead_abs,
            avi,
            hud=hud,
            label=f"RACE: {lead_data.get('label', lead_abs.stem)}",
            ghosts_path=ghosts_json,
            extra_frames=60,
            max_frames=max_frames,
        )
        _transcode_avi_to_mp4(avi, out, playback_speed=spd)

    return probe_video(out)


def watch_replay(
    replay_path: Path,
    hud: bool = True,
    ghost_paths: list[Path] | None = None,
) -> subprocess.Popen:
    """Open a live playable-speed Godot window replaying a run (with optional HUD & ghosts)."""
    sync_game_project(force=False)
    rp = Path(replay_path).resolve()
    cmd = [
        GODOT_BIN,
        "--windowed",
        "--resolution",
        "1280x720",
        "--fixed-fps",
        "60",
        "--path",
        str(GAME_ML_DIR),
        "--scene",
        "res://tas/replay_harness.tscn",
        "--",
        "--replay",
        str(rp),
        "--hud" if hud else "--no-hud",
        "--no-quit",
    ]
    if ghost_paths:
        manifest = []
        colors = _ghost_palette(len(ghost_paths))
        for i, gp in enumerate(ghost_paths[:50]):
            gd = load_replay(Path(gp).resolve())
            manifest.append(
                {
                    "run_id": gd.get("run_id", gp.stem),
                    "color": colors[i],
                    "trace": build_ghost_trace_compact(rle_decode(gd["inputs_rle"])),
                }
            )
        gjson = rp.parent / f".ghosts_{rp.stem}.json"
        gjson.write_text(json.dumps(manifest), encoding="utf-8")
        cmd.extend(["--ghosts", str(gjson)])
    return subprocess.Popen(cmd)


def record_human_run(output_path: Path | None = None) -> Path:
    """Launch Godot so a human can record a run strictly for ghost-race comparisons.

    Automatically verifies and indexes the recorded run into runs/index.json with
    tag 'human' so it appears immediately in the dashboard for Ghost Races.
    """
    sync_game_project(force=False)
    from .config import get_runs_dir, get_runs_index_path
    from .replay import ReplayData, upsert_index_entry
    from .verifier import verify_replay_single_player
    import time

    out = Path(output_path).resolve() if output_path else (get_runs_dir() / f"human_{int(time.time())}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Run in real time (omit --fixed-fps so human gameplay runs at normal 1x speed)
    cmd = [
        GODOT_BIN,
        "--windowed",
        "--resolution",
        "1280x720",
        "--path",
        str(GAME_ML_DIR),
        "--scene",
        "res://tas/record_human.tscn",
        "--",
        "--out",
        str(out),
    ]
    subprocess.run(cmd, check=False)

    # Auto-verify and index recorded replay into runs/index.json
    if out.exists():
        try:
            raw = load_replay(out)
            rle = raw.get("inputs_rle", [])
            actions = rle_decode(rle)
            if actions:
                ver = verify_replay_single_player(actions)
                run_id = raw.get("run_id") or out.stem
                replay = ReplayData(
                    run_id=run_id,
                    inputs_rle=rle,
                    source="human",
                    label=raw.get("label", "Human Run"),
                    iteration=0,
                    completed=bool(ver["completed"]),
                    completion_frames=ver["completion_frames"],
                    total_frames=len(actions),
                    frame0_seconds=float(ver["frame0_seconds"]),
                    ingame_timer_seconds=float(ver["ingame_timer_seconds"]),
                    max_progress_pct=float(ver["max_progress_pct"]),
                    peak_speed=float(ver["peak_speed"]),
                    freeze_count=int(ver["freeze_count"]),
                    tags=["human"],
                    verified=True,
                    meta={
                        "note": "Recorded strictly for ghost-race benchmark comparison; never used in training.",
                        "anomalies": [],
                        "trajectory": ver["trajectory"],
                    },
                )
                out.write_text(json.dumps(replay.to_dict(), indent=2), encoding="utf-8")
                upsert_index_entry(replay.index_entry(out.name), get_runs_index_path())
        except Exception as exc:
            print(f"Warning: could not auto-index human replay {out}: {exc}")
    return out
