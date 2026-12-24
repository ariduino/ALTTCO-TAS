"""ALTTCO TAS Control Center Backend (FastAPI + managed subprocess JobManager)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .config import (
    BENCHMARK_PATH,
    CHECKPOINTS_DIR,
    CPU_COUNT,
    DASHBOARD_CONFIG_PATH,
    DEFAULT_MAX_RAM_GB,
    DEFAULT_PRESET,
    LEVEL_INFO_PATH,
    METRICS_PATH,
    PRESETS,
    RENDERS_DIR,
    RUNS_DIR,
    RUNS_INDEX_PATH,
    WORK_DIR,
)
from .job_manager import job_manager
from .level_inspector import inspect_and_save
from .replay import filter_index_runs, load_index, load_replay
from .renderer import probe_video, watch_replay
from .sync import verify_alttco_untouched

app = FastAPI(title="ALTTCO TAS Control Center", version="2.0.0")

STATIC_DIR = Path(__file__).resolve().parent / "static"
_ckpt_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_video_probe_cache: dict[str, tuple[float, int, dict[str, Any]]] = {}


class PresetRequest(BaseModel):
    preset: str | None = None
    cores: int | None = None


class AutoPolishConfig(BaseModel):
    enabled: bool = False
    generations: int = 20
    population: int = 24
    max_runtime_min: float | None = None
    patience_gens: int | None = None
    preset: str | None = None


class TrainStartRequest(BaseModel):
    preset: str = DEFAULT_PRESET
    cores: int | None = None
    agents_per_worker: int | None = None
    device: str = "auto"
    resume: str | None = None  # None | "latest" | filename in checkpoints/
    # Multi-condition "first-hit wins" stop rules
    total_steps: int | None = None  # None or 0 = unlimited
    max_iterations: int | None = None
    max_runtime_min: float | None = None
    stop_on_first_completion: bool = False
    target_pb_seconds: float | None = None
    patience_iters: int | None = None
    # Advanced hyperparameters
    rollout_len: int = 64
    episode_max_frames: int = 1800
    action_repeat: int = 2
    frontier_prob: float = 0.30
    max_ram_gb: float = DEFAULT_MAX_RAM_GB
    no_caffeinate: bool = False
    seed: int = 42
    auto_polish: AutoPolishConfig | None = None


class PolishStartRequest(BaseModel):
    seed_run_id: str | None = None  # None or "auto" -> best PB
    generations: int = 20  # 0 = unlimited
    max_runtime_min: float | None = None
    patience_gens: int | None = None
    target_seconds: float | None = None
    population: int = 24
    preset: str = DEFAULT_PRESET
    cores: int | None = None
    agents_per_worker: int = 4
    seed: int = 123


class BenchmarkStartRequest(BaseModel):
    preset: str = "balanced"
    cores: int | None = None
    workers: int | None = None


class RenderSingleRequest(BaseModel):
    run_id: str
    output_name: str | None = None
    hud: bool = True
    extra_frames: int = 60
    max_frames: int = 0


class RenderLegacyRequest(BaseModel):
    hud: bool = True
    max_frames: int = 0


class RenderMontageRequest(BaseModel):
    run_ids: list[str] = Field(default_factory=list)
    auto_progression: bool = False
    output_name: str | None = None
    hud: bool = True
    max_frames_per_clip: int = 0


class RenderGhostsRequest(BaseModel):
    lead_run_id: str
    ghost_run_ids: list[str] = Field(default_factory=list)
    output_name: str | None = None
    hud: bool = True
    max_frames: int = 0


def _load_dash_cfg() -> dict[str, Any]:
    if DASHBOARD_CONFIG_PATH.exists():
        try:
            return json.loads(DASHBOARD_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"preset": DEFAULT_PRESET, "cores": PRESETS[DEFAULT_PRESET]}


def _save_dash_cfg(cfg: dict[str, Any]) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    DASHBOARD_CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _resolve_run_file(run_id: str) -> tuple[dict[str, Any], Path]:
    idx = load_index(RUNS_INDEX_PATH)
    match = next((r for r in idx.get("runs", []) if r.get("run_id") == run_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    rpath = RUNS_DIR / Path(match["file"]).name
    if not rpath.exists():
        raise HTTPException(status_code=404, detail=f"Replay file missing: {rpath.name}")
    return match, rpath


def _safe_mp4_name(raw_name: str | None, fallback: str) -> str:
    base = (raw_name or fallback).strip()
    base = Path(base).name  # strip any directory traversal
    if not base:
        base = fallback
    if not base.lower().endswith(".mp4"):
        base += ".mp4"
    return "".join(ch for ch in base if ch.isalnum() or ch in ("-", "_", ".")) or (fallback + ".mp4")


def _start_or_409(**kwargs: Any) -> dict[str, Any]:
    try:
        return job_manager.start_job(**kwargs)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"status": "ok", "service": "alttco-tas", "version": "2.0.0", "time": time.time()}


@app.get("/api/telemetry")
def api_telemetry() -> dict[str, Any]:
    return job_manager.get_telemetry()


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    cfg = _load_dash_cfg()
    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8")) if BENCHMARK_PATH.exists() else None
    idx = load_index(RUNS_INDEX_PATH)
    runs = idx.get("runs", [])
    comps = [r for r in runs if r.get("completed")]
    best_prog = max((float(r.get("max_progress_pct", 0.0)) for r in runs), default=0.0)
    best_frames = min(
        (int(r["completion_frames"]) for r in comps if r.get("completion_frames") is not None),
        default=None,
    )
    ok_ro, diff_ro = verify_alttco_untouched()
    return {
        "cpu_count": CPU_COUNT,
        "presets": PRESETS,
        "config": cfg,
        "benchmark": bench,
        "run_count": len(runs),
        "completion_count": len(comps),
        "best_progress_pct": round(best_prog, 2),
        "best_completion_frames": best_frames,
        "alttco_readonly_ok": ok_ro,
        "alttco_file_count": diff_ro.get("file_count", 0),
        "active_job": job_manager.get_active_job(),
    }


@app.post("/api/preset")
def api_set_preset(req: PresetRequest) -> dict[str, Any]:
    cfg = _load_dash_cfg()
    if req.preset is not None:
        key = req.preset.lower()
        if key not in PRESETS:
            raise HTTPException(status_code=400, detail=f"Invalid preset '{req.preset}'")
        cfg["preset"] = key
        cfg["cores"] = PRESETS[key]
    if req.cores is not None:
        cfg["cores"] = max(1, min(int(req.cores), CPU_COUNT))
        cfg["preset"] = "custom"
    _save_dash_cfg(cfg)
    return cfg


@app.get("/api/metrics")
def api_metrics(limit: int = Query(500, ge=1, le=5000)) -> dict[str, Any]:
    if not METRICS_PATH.exists():
        return {"points": []}
    lines = METRICS_PATH.read_text(encoding="utf-8").splitlines()
    pts = []
    for line in lines[-limit:]:
        try:
            pts.append(json.loads(line))
        except Exception:
            pass
    return {"points": pts}


@app.get("/api/level")
def api_level() -> dict[str, Any]:
    if not LEVEL_INFO_PATH.exists():
        info, _ = inspect_and_save()
        return info
    return json.loads(LEVEL_INFO_PATH.read_text(encoding="utf-8"))


@app.get("/api/runs")
def api_runs(
    tag: str | None = None,
    completed: bool | None = None,
    source: str | None = None,
    q: str | None = None,
) -> dict[str, Any]:
    idx = load_index(RUNS_INDEX_PATH)
    filtered = filter_index_runs(idx, tag=tag, completed=completed, source=source, q=q)
    all_tags = sorted({t for r in idx.get("runs", []) for t in r.get("tags", [])})
    return {"runs": filtered, "total": len(filtered), "tags": all_tags}


@app.get("/api/runs/{run_id}")
def api_run_detail(run_id: str) -> dict[str, Any]:
    match, rpath = _resolve_run_file(run_id)
    full = load_replay(rpath)
    return {
        "index_entry": match,
        "run_id": full.get("run_id"),
        "label": full.get("label"),
        "source": full.get("source"),
        "completed": full.get("completed"),
        "completion_frames": full.get("completion_frames"),
        "total_frames": full.get("total_frames"),
        "frame0_seconds": full.get("frame0_seconds"),
        "ingame_timer_seconds": full.get("ingame_timer_seconds"),
        "max_progress_pct": full.get("max_progress_pct"),
        "peak_speed": full.get("peak_speed"),
        "freeze_count": full.get("freeze_count"),
        "tags": full.get("tags", []),
        "anomalies": full.get("meta", {}).get("anomalies", []),
        "trajectory": full.get("meta", {}).get("trajectory", []),
    }


@app.post("/api/runs/{run_id}/watch")
def api_watch_run(run_id: str) -> dict[str, Any]:
    _, rpath = _resolve_run_file(run_id)
    proc = watch_replay(rpath, hud=True)
    return {"started": True, "pid": proc.pid, "run_id": run_id}


@app.post("/api/runs/{run_id}/render")
def api_render_run_legacy(run_id: str, req: RenderLegacyRequest | None = None) -> dict[str, Any]:
    body = req or RenderLegacyRequest()
    return api_render_single(
        RenderSingleRequest(run_id=run_id, hud=body.hud, max_frames=body.max_frames)
    )


# ---------------------------------------------------------------------------
# Managed Compute & Studio Job Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/train/start")
def api_train_start(req: TrainStartRequest) -> dict[str, Any]:
    args = ["train", "--preset", req.preset, "--device", req.device]
    if req.cores is not None:
        args.extend(["--cores", str(int(req.cores))])
    if req.agents_per_worker is not None:
        args.extend(["--agents-per-worker", str(int(req.agents_per_worker))])

    if req.total_steps is not None and req.total_steps > 0:
        args.extend(["--total-steps", str(int(req.total_steps))])
    else:
        args.append("--until-stopped")
    if req.max_iterations is not None and req.max_iterations > 0:
        args.extend(["--max-iterations", str(int(req.max_iterations))])
    if req.max_runtime_min is not None and req.max_runtime_min > 0:
        args.extend(["--max-runtime-min", str(float(req.max_runtime_min))])
    if req.stop_on_first_completion:
        args.append("--stop-on-first-completion")
    if req.target_pb_seconds is not None and req.target_pb_seconds > 0:
        args.extend(["--target-pb-seconds", str(float(req.target_pb_seconds))])
    if req.patience_iters is not None and req.patience_iters > 0:
        args.extend(["--patience-iters", str(int(req.patience_iters))])

    args.extend(
        [
            "--rollout-len", str(int(req.rollout_len)),
            "--episode-max-frames", str(int(req.episode_max_frames)),
            "--action-repeat", str(int(req.action_repeat)),
            "--frontier-prob", str(float(req.frontier_prob)),
            "--max-ram-gb", str(float(req.max_ram_gb)),
            "--seed", str(int(req.seed)),
        ]
    )
    if req.no_caffeinate:
        args.append("--no-caffeinate")
    if req.resume:
        if req.resume == "latest":
            args.extend(["--resume", "latest"])
        else:
            ckpt_file = CHECKPOINTS_DIR / Path(req.resume).name
            if not ckpt_file.exists():
                raise HTTPException(status_code=404, detail=f"Checkpoint not found: {ckpt_file.name}")
            args.extend(["--resume", str(ckpt_file)])

    ap_cfg = None
    if req.auto_polish and req.auto_polish.enabled:
        ap_cfg = {
            "generations": req.auto_polish.generations,
            "population": req.auto_polish.population,
            "max_runtime_min": req.auto_polish.max_runtime_min,
            "patience_gens": req.auto_polish.patience_gens,
            "preset": req.auto_polish.preset or req.preset,
        }

    label = f"Train ({req.preset}{f', {req.cores}c' if req.cores else ''}{', resume' if req.resume else ''})"
    return _start_or_409(kind="train", cli_args=args, label=label, config=req.model_dump(), auto_polish=ap_cfg)


@app.post("/api/polish/start")
def api_polish_start(req: PolishStartRequest) -> dict[str, Any]:
    args = [
        "polish",
        "--generations", str(max(0, int(req.generations))),
        "--population", str(max(2, int(req.population))),
        "--preset", req.preset,
        "--agents-per-worker", str(max(1, int(req.agents_per_worker))),
        "--seed", str(int(req.seed)),
    ]
    if req.cores is not None:
        args.extend(["--cores", str(int(req.cores))])
    if req.max_runtime_min is not None and req.max_runtime_min > 0:
        args.extend(["--max-runtime-min", str(float(req.max_runtime_min))])
    if req.patience_gens is not None and req.patience_gens > 0:
        args.extend(["--patience-gens", str(int(req.patience_gens))])
    if req.target_seconds is not None and req.target_seconds > 0:
        args.extend(["--target-seconds", str(float(req.target_seconds))])

    seed_label = "auto"
    if req.seed_run_id and req.seed_run_id != "auto":
        _, rpath = _resolve_run_file(req.seed_run_id)
        args.extend(["--replay", str(rpath)])
        seed_label = req.seed_run_id

    return _start_or_409(
        kind="polish",
        cli_args=args,
        label=f"Polish ({seed_label})",
        config=req.model_dump(),
    )


@app.post("/api/benchmark/start")
def api_benchmark_start(req: BenchmarkStartRequest | None = None) -> dict[str, Any]:
    body = req or BenchmarkStartRequest()
    args = ["benchmark", "--preset", body.preset]
    if body.cores is not None:
        args.extend(["--cores", str(int(body.cores))])
    if body.workers is not None:
        args.extend(["--workers", str(int(body.workers))])
    return _start_or_409(kind="benchmark", cli_args=args, label="M5 Pro Benchmark", config=body.model_dump())


@app.post("/api/inspect/run")
def api_inspect_run() -> dict[str, Any]:
    return _start_or_409(kind="inspect", cli_args=["inspect"], label="Inspect Level & Verify Read-Only")


@app.post("/api/record-human/start")
def api_record_human_start() -> dict[str, Any]:
    # Interactive window; does not hold the compute lock
    return job_manager.start_job(
        kind="record_human",
        cli_args=["record-human"],
        label="Record Human Run (F9 to Save)",
        enforce_lock=False,
    )


@app.post("/api/render/single")
def api_render_single(req: RenderSingleRequest) -> dict[str, Any]:
    _, rpath = _resolve_run_file(req.run_id)
    out_name = _safe_mp4_name(req.output_name, req.run_id)
    out_path = RENDERS_DIR / out_name
    args = [
        "render", "single", str(rpath),
        "-o", str(out_path),
        "--hud" if req.hud else "--no-hud",
        "--extra-frames", str(max(0, int(req.extra_frames))),
    ]
    if req.max_frames > 0:
        args.extend(["--max-frames", str(int(req.max_frames))])
    return _start_or_409(
        kind="render",
        cli_args=args,
        label=f"Render Single: {req.run_id}",
        config={**req.model_dump(), "output": out_name},
    )


@app.post("/api/render/montage")
def api_render_montage(req: RenderMontageRequest) -> dict[str, Any]:
    out_name = _safe_mp4_name(req.output_name, f"montage_{int(time.time())}")
    out_path = RENDERS_DIR / out_name
    args = ["render", "montage"]
    if req.auto_progression or not req.run_ids:
        args.append("--auto-progression")
    else:
        for rid in req.run_ids:
            _, rpath = _resolve_run_file(rid)
            args.append(str(rpath))
    args.extend(["-o", str(out_path), "--hud" if req.hud else "--no-hud"])
    if req.max_frames_per_clip > 0:
        args.extend(["--max-frames-per-clip", str(int(req.max_frames_per_clip))])
    return _start_or_409(
        kind="render",
        cli_args=args,
        label=f"Render Montage: {out_name}",
        config={**req.model_dump(), "output": out_name},
    )


@app.post("/api/render/ghosts")
def api_render_ghosts(req: RenderGhostsRequest) -> dict[str, Any]:
    _, lead_path = _resolve_run_file(req.lead_run_id)
    ghost_paths: list[str] = []
    for gid in req.ghost_run_ids[:50]:
        _, gpath = _resolve_run_file(gid)
        ghost_paths.append(str(gpath))
    if not ghost_paths:
        # Default to up to 10 best runs
        idx = load_index(RUNS_INDEX_PATH)
        for r in filter_index_runs(idx)[:10]:
            p = RUNS_DIR / Path(r["file"]).name
            if p.exists():
                ghost_paths.append(str(p))
    out_name = _safe_mp4_name(req.output_name, f"ghosts_{int(time.time())}")
    out_path = RENDERS_DIR / out_name
    args = [
        "render", "ghosts", str(lead_path), *ghost_paths,
        "-o", str(out_path),
        "--hud" if req.hud else "--no-hud",
    ]
    if req.max_frames > 0:
        args.extend(["--max-frames", str(int(req.max_frames))])
    return _start_or_409(
        kind="render",
        cli_args=args,
        label=f"Render Ghosts ({len(ghost_paths)}): {out_name}",
        config={**req.model_dump(), "output": out_name},
    )


@app.get("/api/jobs")
def api_jobs() -> dict[str, Any]:
    return {"jobs": job_manager.list_jobs(), "active_job": job_manager.get_active_job()}


@app.get("/api/jobs/{job_id}/logs")
def api_job_logs(job_id: str, since: int = Query(0, ge=0)) -> dict[str, Any]:
    res = job_manager.get_logs(job_id, since=since)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return res


@app.post("/api/jobs/{job_id}/stop")
def api_job_stop(job_id: str) -> dict[str, Any]:
    try:
        return job_manager.stop_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/kill")
def api_job_kill(job_id: str) -> dict[str, Any]:
    try:
        return job_manager.kill_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Checkpoints & Rendered Videos Gallery
# ---------------------------------------------------------------------------

@app.get("/api/checkpoints")
def api_checkpoints() -> dict[str, Any]:
    if not CHECKPOINTS_DIR.exists():
        return {"checkpoints": []}
    out: list[dict[str, Any]] = []
    for p in sorted(CHECKPOINTS_DIR.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
        st = p.stat()
        key = str(p)
        cached = _ckpt_cache.get(key)
        if cached and cached[0] == st.st_mtime:
            meta = cached[1]
        else:
            meta = {}
            try:
                ckpt = torch.load(p, map_location="cpu", weights_only=False)
                meta = {
                    "global_step": int(ckpt.get("global_step", 0)),
                    "iteration": int(ckpt.get("iteration", 0)),
                    "best_progress": round(float(ckpt.get("best_progress", 0.0)), 2),
                    "best_completion_frames": ckpt.get("best_completion_frames"),
                    "preset": ckpt.get("preset", ""),
                    "workers": ckpt.get("workers"),
                }
            except Exception:
                meta = {"error": "unreadable"}
            _ckpt_cache[key] = (st.st_mtime, meta)
        out.append(
            {
                "name": p.name,
                "size_mb": round(st.st_size / (1024.0**2), 2),
                "modified_at": st.st_mtime,
                **meta,
            }
        )
    return {"checkpoints": out}


@app.get("/api/videos")
def api_videos() -> dict[str, Any]:
    if not RENDERS_DIR.exists():
        return {"videos": []}
    out: list[dict[str, Any]] = []
    for p in sorted(RENDERS_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
        st = p.stat()
        key = str(p)
        cached = _video_probe_cache.get(key)
        if cached and cached[0] == st.st_mtime and cached[1] == st.st_size:
            info = cached[2]
        else:
            try:
                info = probe_video(p)
            except Exception:
                info = {"width": 0, "height": 0, "r_frame_rate": "", "has_audio": False, "duration_s": 0.0}
            _video_probe_cache[key] = (st.st_mtime, st.st_size, info)
        out.append(
            {
                "name": p.name,
                "url": f"/api/videos/{p.name}",
                "size_mb": round(st.st_size / (1024.0**2), 2),
                "modified_at": st.st_mtime,
                "width": info.get("width", 0),
                "height": info.get("height", 0),
                "r_frame_rate": info.get("r_frame_rate", ""),
                "video_codec": info.get("video_codec", ""),
                "has_audio": bool(info.get("has_audio", False)),
                "audio_codec": info.get("audio_codec", ""),
                "duration_s": round(float(info.get("duration_s", 0.0)), 2),
            }
        )
    return {"videos": out}


def _safe_video_path(filename: str) -> Path:
    if Path(filename).name != filename or ".." in filename or not filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid video filename")
    path = (RENDERS_DIR / filename).resolve()
    if path.parent != RENDERS_DIR.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail=f"Video not found: {filename}")
    return path


@app.get("/api/videos/{filename}")
def api_video_stream(filename: str) -> FileResponse:
    path = _safe_video_path(filename)
    return FileResponse(path, media_type="video/mp4", filename=filename)


@app.delete("/api/videos/{filename}")
def api_video_delete(filename: str) -> dict[str, Any]:
    path = _safe_video_path(filename)
    _video_probe_cache.pop(str(path), None)
    path.unlink()
    return {"deleted": filename}


@app.get("/", response_class=HTMLResponse)
def dashboard_index() -> HTMLResponse:
    html_path = STATIC_DIR / "dashboard.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
