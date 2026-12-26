"""ALTTCO TAS Control Center Backend (FastAPI + managed subprocess JobManager)."""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .config import (
    CPU_COUNT,
    DEFAULT_MAX_RAM_GB,
    DEFAULT_PRESET,
    LEVEL_INFO_PATH,
    PRESETS,
    get_archive_points_path,
    get_benchmark_path,
    get_checkpoints_dir,
    get_dashboard_config_path,
    get_metrics_path,
    get_renders_dir,
    get_runs_dir,
    get_runs_index_path,
)
from .job_manager import job_manager
from .level_inspector import inspect_and_save
from .replay import filter_index_runs, load_index, load_replay
from .renderer import probe_video, watch_replay
from .sync import verify_alttco_untouched

app = FastAPI(title="ALTTCO TAS Control Center", version="12.0.0")

STATIC_DIR = Path(__file__).resolve().parent / "static"
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _detect_lan_ip() -> str | None:
    """Return local Wi-Fi/LAN IPv4 address without sending network traffic."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return str(ip)
        finally:
            s.close()
    except Exception:
        pass
    return None


@app.middleware("http")
async def lan_readonly_guard(request: Request, call_next: Any) -> Any:
    """Allow full Control Center on localhost; enforce strict read-only monitor on LAN/phone."""
    client_host = request.client.host if request.client else ""
    is_local = client_host in _LOOPBACK_HOSTS
    if not is_local:
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            return JSONResponse(
                status_code=403,
                content={"detail": "Read-only LAN monitor: controls are only available from localhost"},
            )
        if request.url.path == "/":
            mon_path = STATIC_DIR / "monitor.html"
            return HTMLResponse(content=mon_path.read_text(encoding="utf-8"))
    return await call_next(request)
_ckpt_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_archive_ckpt_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_video_probe_cache: dict[str, tuple[float, int, dict[str, Any]]] = {}
# Cache ALTTCO/ SHA-256 check for 60s so 3-second polling doesn't hash 421 files 1,200x/hr
_ro_cache: dict[str, Any] = {"ts": 0.0, "ok": True, "diff": {"file_count": 0}}
# Incremental cache for metrics.jsonl: {path_str: {"size": int, "mtime": float, "points": list}}
_metrics_cache: dict[str, dict[str, Any]] = {}


def _get_readonly_status(force: bool = False) -> tuple[bool, dict[str, Any]]:
    now = time.time()
    if force or (now - float(_ro_cache["ts"])) >= 60.0 or _ro_cache["ts"] == 0.0:
        ok_ro, diff_ro = verify_alttco_untouched()
        _ro_cache["ts"] = now
        _ro_cache["ok"] = ok_ro
        _ro_cache["diff"] = diff_ro
    return bool(_ro_cache["ok"]), dict(_ro_cache["diff"])


def _parse_metric_line(line: str) -> dict[str, Any] | None:
    if not line.strip():
        return None
    try:
        d = json.loads(line)
        if "frontier_peak_prog" not in d:
            d["frontier_peak_prog"] = round(
                max(
                    float(d.get("iter_best_prog") or 0.0),
                    float(d.get("best_progress") or 0.0),
                ),
                2,
            )
        return d
    except Exception:
        return None


def _load_metrics_cached(mpath: Path) -> list[dict[str, Any]]:
    if not mpath.exists():
        _metrics_cache.pop(str(mpath), None)
        return []
    key = str(mpath)
    st = mpath.stat()
    size = st.st_size
    mtime = st.st_mtime
    ent = _metrics_cache.get(key)
    if ent is not None and ent["size"] == size and ent["mtime"] == mtime:
        return ent["points"]
    if ent is not None and size > ent["size"]:
        # Incremental tail read for newly appended JSONL lines
        try:
            with mpath.open("rb") as f:
                f.seek(ent["size"])
                chunk = f.read(size - ent["size"]).decode("utf-8", errors="ignore")
            for ln in chunk.splitlines():
                d = _parse_metric_line(ln)
                if d is not None:
                    ent["points"].append(d)
            ent["size"] = size
            ent["mtime"] = mtime
            return ent["points"]
        except Exception:
            pass
    # Full load (first read or file truncated/replaced)
    pts: list[dict[str, Any]] = []
    for ln in mpath.read_text(encoding="utf-8", errors="ignore").splitlines():
        d = _parse_metric_line(ln)
        if d is not None:
            pts.append(d)
    _metrics_cache[key] = {"size": size, "mtime": mtime, "points": pts}
    return pts


class PresetRequest(BaseModel):
    preset: str | None = None
    cores: int | None = None


class AutoPolishConfig(BaseModel):
    enabled: bool = False
    only_if_completed: bool = True
    generations: int = 20
    population: int = 24
    max_runtime_min: float | None = None
    patience_gens: int | None = None
    preset: str | None = None
    segment_polish: bool = True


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
    episode_max_frames: int = 4800
    action_repeat: int = 2
    frontier_prob: float = 0.50
    max_ram_gb: float = DEFAULT_MAX_RAM_GB
    no_caffeinate: bool = False
    seed: int = 42
    training_mode: str = "standard"  # "standard" | "speedrun"
    speedrun_fresh_archive: bool = True
    hidden_dim: int | None = None
    cycles: int = Field(default=1, ge=1, le=24)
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
    segment_polish: bool = True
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
    playback_speed: float = Field(default=1.0, ge=0.25, le=8.0)


class RenderLegacyRequest(BaseModel):
    hud: bool = True
    max_frames: int = 0
    playback_speed: float = Field(default=1.0, ge=0.25, le=8.0)


class RenderMontageRequest(BaseModel):
    run_ids: list[str] = Field(default_factory=list)
    auto_progression: bool = False
    output_name: str | None = None
    hud: bool = True
    max_frames_per_clip: int = 0
    playback_speed: float = Field(default=1.0, ge=0.25, le=8.0)


class RenderGhostsRequest(BaseModel):
    lead_run_id: str
    ghost_run_ids: list[str] = Field(default_factory=list)
    output_name: str | None = None
    hud: bool = True
    max_frames: int = 0
    playback_speed: float = Field(default=1.0, ge=0.25, le=8.0)


def _load_dash_cfg() -> dict[str, Any]:
    cfg_path = get_dashboard_config_path()
    if cfg_path.exists():
        try:
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"preset": DEFAULT_PRESET, "cores": PRESETS[DEFAULT_PRESET]}


def _save_dash_cfg(cfg: dict[str, Any]) -> None:
    cfg_path = get_dashboard_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _resolve_run_file(run_id: str) -> tuple[dict[str, Any], Path]:
    idx = load_index(get_runs_index_path())
    match = next((r for r in idx.get("runs", []) if r.get("run_id") == run_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    rpath = get_runs_dir() / Path(match["file"]).name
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
def api_health(request: Request) -> dict[str, Any]:
    lan_ip = _detect_lan_ip()
    port = request.url.port or 8000
    return {
        "status": "ok",
        "service": "alttco-tas",
        "version": "12.0.0",
        "lan_ip": lan_ip,
        "lan_monitor_url": f"http://{lan_ip}:{port}/monitor" if lan_ip else None,
        "time": time.time(),
    }


@app.get("/api/telemetry")
def api_telemetry() -> dict[str, Any]:
    return job_manager.get_telemetry()


def _extract_archive_points_from_ckpt(ckpt_path: Path, max_points: int = 1200) -> dict[str, Any]:
    st = ckpt_path.stat()
    key = str(ckpt_path)
    cached = _archive_ckpt_cache.get(key)
    if cached and cached[0] == st.st_mtime:
        return cached[1]
    payload: dict[str, Any] = {
        "count": 0,
        "peak_prog": 0.0,
        "peak_point": None,
        "points": [],
        "source": "checkpoint",
    }
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        env_state = ckpt.get("env_state") or {}
        arch = env_state.get("archive") or []
        valid = [c for c in arch if isinstance(c.get("state"), dict) and "x" in c["state"] and "y" in c["state"]]
        if valid:
            valid.sort(key=lambda c: (float(c.get("progress_pct", 0.0)), float(c.get("score", 0.0))), reverse=True)
            peak = valid[0]
            peak_pt = [
                round(float(peak["state"]["x"]), 1),
                round(float(peak["state"]["y"]), 1),
                round(float(peak.get("progress_pct", 0.0)), 2),
                1 if peak["state"].get("on_floor") else 0,
            ]
            if len(valid) <= max_points:
                chosen = valid
            else:
                lead_k = min(200, max_points)
                lead = valid[:lead_k]
                rem = valid[lead_k:]
                need = max_points - lead_k
                step = len(rem) / float(need)
                chosen = lead + [rem[int(i * step)] for i in range(need)]
            pts = [
                [
                    round(float(c["state"]["x"]), 1),
                    round(float(c["state"]["y"]), 1),
                    round(float(c.get("progress_pct", 0.0)), 2),
                    1 if c["state"].get("on_floor") else 0,
                ]
                for c in chosen
            ]
            payload = {
                "count": len(arch),
                "peak_prog": round(float(peak.get("progress_pct", 0.0)), 2),
                "peak_point": peak_pt,
                "points": pts,
                "source": "checkpoint",
                "updated_at": st.st_mtime,
            }
    except Exception:
        pass
    _archive_ckpt_cache[key] = (st.st_mtime, payload)
    return payload


@app.get("/api/archive/points")
def api_archive_points() -> dict[str, Any]:
    """Return lightweight Go-Explore archive cell coordinates + frontier peak for the Tower Map."""
    live_path = get_archive_points_path()
    latest_ckpt = get_checkpoints_dir() / "latest.pt"
    use_live = False
    if live_path.exists():
        if not latest_ckpt.exists():
            use_live = True
        else:
            try:
                use_live = live_path.stat().st_mtime >= latest_ckpt.stat().st_mtime - 2.0
            except OSError:
                use_live = False
    if use_live:
        try:
            data = json.loads(live_path.read_text(encoding="utf-8"))
            data["source"] = "live"
            return data
        except Exception:
            pass
    if latest_ckpt.exists():
        return _extract_archive_points_from_ckpt(latest_ckpt)
    return {"count": 0, "peak_prog": 0.0, "peak_point": None, "points": [], "source": "empty"}


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    cfg = _load_dash_cfg()
    bench_path = get_benchmark_path()
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None
    idx = load_index(get_runs_index_path())
    runs = idx.get("runs", [])
    ai_runs = [r for r in runs if r.get("source") != "human" and "human" not in (r.get("tags") or [])]
    comps = [r for r in ai_runs if r.get("completed")]
    latest_m = job_manager._latest_metrics_point()
    best_prog = max(
        (float(r.get("max_progress_pct", 0.0)) for r in ai_runs),
        default=0.0,
    )
    if latest_m:
        best_prog = max(best_prog, float(latest_m.get("best_progress") or 0.0))
    best_frames = min(
        (int(r["completion_frames"]) for r in comps if r.get("completion_frames") is not None),
        default=None,
    )
    frontier_peak = best_prog
    archive_cells = 0
    if latest_m:
        frontier_peak = max(
            frontier_peak,
            float(latest_m.get("frontier_peak_prog") or latest_m.get("iter_best_prog") or 0.0),
            float(latest_m.get("archive_peak_prog") or 0.0),
        )
        archive_cells = int(latest_m.get("archive_cells") or 0)
    ok_ro, diff_ro = _get_readonly_status(force=False)
    return {
        "cpu_count": CPU_COUNT,
        "presets": PRESETS,
        "config": cfg,
        "benchmark": bench,
        "run_count": len(runs),
        "completion_count": len(comps),
        "best_progress_pct": round(best_prog, 2),
        "frontier_peak_prog": round(frontier_peak, 2),
        "archive_cells": archive_cells,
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
    cfg["revision"] = int(cfg.get("revision", 0)) + 1
    cfg["updated_at"] = time.time()
    _save_dash_cfg(cfg)
    active = job_manager.get_active_job()
    live_rescale = bool(active is not None and active.get("kind") in ("train", "polish"))
    return {**cfg, "live_rescale": live_rescale}


def _downsample_metrics(pts: list[dict[str, Any]], max_points: int) -> list[dict[str, Any]]:
    if len(pts) <= max_points:
        return pts
    # Bucket evenly while keeping first, last, and local frontier peak per bucket
    n = len(pts)
    out: list[dict[str, Any]] = [pts[0]]
    inner_slots = max(1, max_points - 2)
    step = (n - 2) / float(inner_slots)
    for i in range(inner_slots):
        lo = 1 + int(i * step)
        hi = max(lo + 1, min(n - 1, 1 + int((i + 1) * step)))
        bucket = pts[lo:hi]
        best_p = max(
            bucket,
            key=lambda p: float(p.get("frontier_peak_prog") or p.get("iter_best_prog") or p.get("best_progress") or 0.0),
        )
        out.append(best_p)
    out.append(pts[-1])
    return out


@app.get("/api/metrics")
def api_metrics(
    limit: int = Query(500, ge=1, le=5000),
    window: str | None = Query(None, description="Optional time window: 30m|2h|session|all"),
    max_points: int = Query(400, ge=10, le=5000),
) -> dict[str, Any]:
    mpath = get_metrics_path()
    all_pts = _load_metrics_cached(mpath)
    if not all_pts:
        return {"points": [], "total_points": 0, "window": window or "limit"}

    total_pts = len(all_pts)
    if window is None:
        return {"points": all_pts[-limit:], "total_points": total_pts, "window": "limit"}

    pts = all_pts
    w = window.lower()
    last_ts = float(pts[-1].get("ts", 0.0))
    if w == "30m":
        cutoff = last_ts - 1800.0
        pts = [p for p in pts if float(p.get("ts", 0.0)) >= cutoff]
    elif w == "2h":
        cutoff = last_ts - 7200.0
        pts = [p for p in pts if float(p.get("ts", 0.0)) >= cutoff]
    elif w == "session":
        start_idx = 0
        for i in range(len(pts) - 1, 0, -1):
            cur_si = pts[i].get("session_iter")
            prev_si = pts[i - 1].get("session_iter")
            gap = float(pts[i].get("ts", 0.0)) - float(pts[i - 1].get("ts", 0.0))
            if (cur_si == 1) or (cur_si is not None and prev_si is not None and cur_si < prev_si) or gap > 600.0:
                start_idx = i
                break
        pts = pts[start_idx:]
    pts = _downsample_metrics(pts, max_points)

    return {"points": pts, "total_points": total_pts, "window": window}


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
    idx = load_index(get_runs_index_path())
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

    eff_mode = "speedrun" if str(req.training_mode).lower() == "speedrun" else "standard"
    args.extend(
        [
            "--rollout-len", str(int(req.rollout_len)),
            "--episode-max-frames", str(int(req.episode_max_frames)),
            "--action-repeat", str(int(req.action_repeat)),
            "--frontier-prob", str(float(req.frontier_prob)),
            "--max-ram-gb", str(float(req.max_ram_gb)),
            "--seed", str(int(req.seed)),
            "--mode", eff_mode,
            "--speedrun-fresh-archive" if req.speedrun_fresh_archive else "--speedrun-keep-archive",
        ]
    )
    if req.no_caffeinate:
        args.append("--no-caffeinate")
    if req.hidden_dim is not None and int(req.hidden_dim) > 0:
        args.extend(["--hidden-dim", str(int(req.hidden_dim))])
    if req.resume:
        if req.resume == "latest":
            args.extend(["--resume", "latest"])
        else:
            ckpt_file = get_checkpoints_dir() / Path(req.resume).name
            if not ckpt_file.exists():
                raise HTTPException(status_code=404, detail=f"Checkpoint not found: {ckpt_file.name}")
            args.extend(["--resume", str(ckpt_file)])

    ap_cfg = None
    if req.auto_polish and req.auto_polish.enabled:
        ap_cfg = {
            "only_if_completed": bool(req.auto_polish.only_if_completed),
            "generations": req.auto_polish.generations,
            "population": req.auto_polish.population,
            "max_runtime_min": req.auto_polish.max_runtime_min,
            "patience_gens": req.auto_polish.patience_gens,
            "preset": req.auto_polish.preset or req.preset,
            "cores": req.cores,
            "no_caffeinate": req.no_caffeinate,
            "segment_polish": bool(req.auto_polish.segment_polish),
        }

    mode_tag = "Speedrun" if eff_mode == "speedrun" else "Train"
    base_label = f"{mode_tag} ({req.preset}{f', {req.cores}c' if req.cores else ''}{', resume' if req.resume else ''})"
    cycle_plan = None
    label = base_label
    if req.cycles > 1:
        cycle_plan = {
            "cycle_index": 1,
            "total_cycles": int(req.cycles),
            "base_label": base_label,
            "train_cli_args": list(args),
            "train_config": req.model_dump(),
            "auto_polish": dict(ap_cfg) if ap_cfg else None,
        }
        label = f"{base_label} [Cycle 1/{req.cycles}]"
    return _start_or_409(
        kind="train",
        cli_args=args,
        label=label,
        config=req.model_dump(),
        auto_polish=ap_cfg,
        cycle_plan=cycle_plan,
    )


@app.post("/api/polish/start")
def api_polish_start(req: PolishStartRequest) -> dict[str, Any]:
    args = [
        "polish",
        "--generations", str(max(0, int(req.generations))),
        "--population", str(max(2, int(req.population))),
        "--preset", req.preset,
        "--agents-per-worker", str(max(1, int(req.agents_per_worker))),
        "--segment-polish" if req.segment_polish else "--no-segment-polish",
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
    _ro_cache["ts"] = 0.0  # force fresh read-only check on next status poll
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
    out_path = get_renders_dir() / out_name
    args = [
        "render", "single", str(rpath),
        "-o", str(out_path),
        "--hud" if req.hud else "--no-hud",
        "--extra-frames", str(max(0, int(req.extra_frames))),
        "--speed", str(float(req.playback_speed)),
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
    out_path = get_renders_dir() / out_name
    args = ["render", "montage"]
    if req.auto_progression or not req.run_ids:
        args.append("--auto-progression")
    else:
        for rid in req.run_ids:
            _, rpath = _resolve_run_file(rid)
            args.append(str(rpath))
    args.extend([
        "-o", str(out_path),
        "--hud" if req.hud else "--no-hud",
        "--speed", str(float(req.playback_speed)),
    ])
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
        idx = load_index(get_runs_index_path())
        for r in filter_index_runs(idx)[:10]:
            p = get_runs_dir() / Path(r["file"]).name
            if p.exists():
                ghost_paths.append(str(p))
    out_name = _safe_mp4_name(req.output_name, f"ghosts_{int(time.time())}")
    out_path = get_renders_dir() / out_name
    args = [
        "render", "ghosts", str(lead_path), *ghost_paths,
        "-o", str(out_path),
        "--hud" if req.hud else "--no-hud",
        "--speed", str(float(req.playback_speed)),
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
    ckpt_dir = get_checkpoints_dir()
    if not ckpt_dir.exists():
        return {"checkpoints": []}
    out: list[dict[str, Any]] = []
    for p in sorted(ckpt_dir.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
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
                    "frontier_peak_prog": round(float(ckpt.get("frontier_peak_prog", 0.0)), 2),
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
    renders_dir = get_renders_dir()
    if not renders_dir.exists():
        return {"videos": []}
    out: list[dict[str, Any]] = []
    for p in sorted(renders_dir.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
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
    renders_dir = get_renders_dir()
    if Path(filename).name != filename or ".." in filename or not filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid video filename")
    path = (renders_dir / filename).resolve()
    if path.parent != renders_dir.resolve() or not path.exists():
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


@app.get("/monitor", response_class=HTMLResponse)
def monitor_index() -> HTMLResponse:
    html_path = STATIC_DIR / "monitor.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/", response_class=HTMLResponse)
def dashboard_index() -> HTMLResponse:
    html_path = STATIC_DIR / "dashboard.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
