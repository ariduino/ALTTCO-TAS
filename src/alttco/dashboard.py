"""Lightweight local FastAPI Web Dashboard for ALTTCO TAS (http://localhost:8000)."""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .config import (
    BENCHMARK_PATH,
    CPU_COUNT,
    DASHBOARD_CONFIG_PATH,
    DEFAULT_PRESET,
    LEVEL_INFO_PATH,
    METRICS_PATH,
    PRESETS,
    RENDERS_DIR,
    RUNS_DIR,
    RUNS_INDEX_PATH,
    WORK_DIR,
)
from .level_inspector import inspect_and_save
from .replay import filter_index_runs, load_index, load_replay
from .renderer import render_single, watch_replay

app = FastAPI(title="ALTTCO TAS Dashboard", version="0.1.0")

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


class PresetRequest(BaseModel):
    preset: str | None = None
    cores: int | None = None


class RenderRequest(BaseModel):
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


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"status": "ok", "service": "alttco-tas", "time": time.time()}


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    cfg = _load_dash_cfg()
    bench = json.loads(BENCHMARK_PATH.read_text()) if BENCHMARK_PATH.exists() else None
    idx = load_index(RUNS_INDEX_PATH)
    runs = idx.get("runs", [])
    comps = [r for r in runs if r.get("completed")]
    best_prog = max((float(r.get("max_progress_pct", 0.0)) for r in runs), default=0.0)
    best_frames = min((int(r["completion_frames"]) for r in comps if r.get("completion_frames") is not None), default=None)
    return {
        "cpu_count": CPU_COUNT,
        "presets": PRESETS,
        "config": cfg,
        "benchmark": bench,
        "run_count": len(runs),
        "completion_count": len(comps),
        "best_progress_pct": round(best_prog, 2),
        "best_completion_frames": best_frames,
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
    idx = load_index(RUNS_INDEX_PATH)
    match = next((r for r in idx.get("runs", []) if r.get("run_id") == run_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    rpath = RUNS_DIR / Path(match["file"]).name
    if not rpath.exists():
        raise HTTPException(status_code=404, detail=f"Replay file missing: {rpath.name}")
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
    idx = load_index(RUNS_INDEX_PATH)
    match = next((r for r in idx.get("runs", []) if r.get("run_id") == run_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    rpath = RUNS_DIR / Path(match["file"]).name
    proc = watch_replay(rpath, hud=True)
    return {"started": True, "pid": proc.pid, "run_id": run_id}


@app.post("/api/runs/{run_id}/render")
def api_render_run(run_id: str, req: RenderRequest | None = None) -> dict[str, Any]:
    idx = load_index(RUNS_INDEX_PATH)
    match = next((r for r in idx.get("runs", []) if r.get("run_id") == run_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    rpath = RUNS_DIR / Path(match["file"]).name
    body = req or RenderRequest()
    job_id = str(uuid.uuid4())[:8]
    out_mp4 = RENDERS_DIR / f"{run_id}.mp4"
    job = {
        "job_id": job_id,
        "run_id": run_id,
        "output": str(out_mp4),
        "status": "running",
        "created_at": time.time(),
        "result": None,
        "error": None,
    }
    with _jobs_lock:
        _jobs[job_id] = job

    def _worker() -> None:
        try:
            res = render_single(rpath, out_mp4, hud=body.hud, max_frames=body.max_frames)
            with _jobs_lock:
                _jobs[job_id]["status"] = "done"
                _jobs[job_id]["result"] = res
        except Exception as exc:
            with _jobs_lock:
                _jobs[job_id]["status"] = "error"
                _jobs[job_id]["error"] = str(exc)

    threading.Thread(target=_worker, daemon=True).start()
    return job


@app.get("/api/jobs")
def api_jobs() -> dict[str, Any]:
    with _jobs_lock:
        return {"jobs": sorted(_jobs.values(), key=lambda j: -j["created_at"])}


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ALTTCO TAS Dashboard</title>
<style>
  :root {
    --bg: #0b1020; --panel: #131b31; --border: #27345a; --text: #e6eefc;
    --muted: #8ea0c6; --accent: #38bdf8; --good: #34d399; --warn: #fbbf24; --bad: #fb7185;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; justify-content: space-between; align-items: center; padding: 14px 20px; border-bottom: 1px solid var(--border); background: #0f1629; }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.5px; }
  .preset-bar button { background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 12px; margin-left: 6px; cursor: pointer; }
  .preset-bar button.active { background: var(--accent); color: #051120; border-color: var(--accent); font-weight: 600; }
  main { display: grid; grid-template-columns: 340px 1fr 380px; gap: 14px; padding: 14px; height: calc(100vh - 58px); }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; overflow: hidden; display: flex; flex-direction: column; }
  .card h2 { margin: 0 0 10px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); }
  .stats { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 12px; }
  .stat { background: #0d1426; border: 1px solid var(--border); border-radius: 8px; padding: 8px; }
  .stat .v { font-size: 18px; font-weight: 700; color: var(--accent); }
  .stat .k { font-size: 11px; color: var(--muted); }
  .filters { display: flex; gap: 6px; margin-bottom: 8px; flex-wrap: wrap; }
  input, select { background: #0d1426; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; font-size: 12px; }
  .run-list { overflow-y: auto; flex: 1; }
  .run-item { border: 1px solid var(--border); border-radius: 8px; padding: 8px; margin-bottom: 6px; cursor: pointer; background: #0f172b; }
  .run-item:hover, .run-item.sel { border-color: var(--accent); background: #142240; }
  .badge { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10px; margin-right: 4px; background: #1f2d52; color: var(--muted); }
  .badge.done { background: rgba(52,211,153,0.18); color: var(--good); }
  .badge.anom { background: rgba(251,113,133,0.2); color: var(--bad); }
  canvas { width: 100%; background: #080d1a; border: 1px solid var(--border); border-radius: 8px; }
  .actions { display: flex; gap: 8px; margin: 10px 0; }
  .btn { flex: 1; padding: 8px; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; }
  .btn-watch { background: var(--accent); color: #04101f; }
  .btn-render { background: var(--good); color: #041f14; }
  .anoms { overflow-y: auto; flex: 1; font-size: 12px; }
  .anom-row { padding: 6px; border-bottom: 1px solid var(--border); }
</style>
</head>
<body>
<header>
  <h1>ALTTCO TAS — ML Speedrunner &amp; Glitch Hunter</h1>
  <div class="preset-bar" id="presets">
    <span style="font-size:12px;color:var(--muted);margin-right:6px;">Core Preset:</span>
    <button data-preset="max">Max (14)</button>
    <button data-preset="balanced">Balanced (10)</button>
    <button data-preset="quiet">Quiet (6)</button>
  </div>
</header>
<main>
  <section class="card">
    <h2>Live Metrics &amp; Status</h2>
    <div class="stats" id="stats"></div>
    <h2>Progress &amp; Reward Curve</h2>
    <canvas id="chartCanvas" width="310" height="220"></canvas>
    <div style="font-size:11px;color:var(--muted);margin-top:8px;" id="benchInfo"></div>
  </section>

  <section class="card">
    <h2>Level Map &amp; Trajectory Overlay</h2>
    <canvas id="mapCanvas" width="560" height="620" style="flex:1;min-height:360px;"></canvas>
  </section>

  <section class="card">
    <h2>Curated Runs Browser</h2>
    <div class="filters">
      <input id="searchQ" placeholder="Search run / tag..." style="flex:1;" />
      <select id="tagFilter"><option value="">All tags</option></select>
    </div>
    <div class="run-list" id="runList"></div>
    <div class="actions">
      <button class="btn btn-watch" id="btnWatch" disabled>Watch in Godot</button>
      <button class="btn btn-render" id="btnRender" disabled>Render 1080p60</button>
    </div>
    <h2>Selected Run Anomalies</h2>
    <div class="anoms" id="anomList"></div>
  </section>
</main>
<script>
let levelData = null;
let selectedRun = null;

async function fetchJSON(url, opts) {
  const r = await fetch(url, opts);
  return await r.json();
}

async function refreshStatus() {
  const st = await fetchJSON('/api/status');
  document.getElementById('stats').innerHTML = `
    <div class="stat"><div class="v">${st.best_progress_pct}%</div><div class="k">Best Progress</div></div>
    <div class="stat"><div class="v">${st.best_completion_frames ? (st.best_completion_frames/60).toFixed(2)+'s' : '—'}</div><div class="k">Fastest PB</div></div>
    <div class="stat"><div class="v">${st.run_count}</div><div class="k">Curated Runs</div></div>
    <div class="stat"><div class="v">${st.config.cores}/${st.cpu_count}</div><div class="k">Active Cores (${st.config.preset})</div></div>
  `;
  document.querySelectorAll('#presets button').forEach(b => {
    b.classList.toggle('active', b.dataset.preset === st.config.preset);
  });
  if (st.benchmark) {
    document.getElementById('benchInfo').textContent =
      `Auto-Benchmark: ${st.benchmark.best_mode.toUpperCase()} (${st.benchmark.best_agents_per_worker} agents/worker) @ ${st.benchmark.best_fps} physics FPS`;
  }
}

async function refreshChart() {
  const data = await fetchJSON('/api/metrics?limit=300');
  const cv = document.getElementById('chartCanvas');
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  const pts = data.points || [];
  if (!pts.length) {
    ctx.fillStyle = '#8ea0c6';
    ctx.font = '12px sans-serif';
    ctx.fillText('No training metrics yet.', 14, 28);
    return;
  }
  const pad = 24, w = cv.width - pad*2, h = cv.height - pad*2;
  ctx.strokeStyle = '#27345a'; ctx.strokeRect(pad, pad, w, h);
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2; ctx.beginPath();
  pts.forEach((p, i) => {
    const x = pad + (pts.length === 1 ? w/2 : i/(pts.length-1)*w);
    const y = pad + h - Math.min(100, Math.max(0, p.best_progress || 0))/100*h;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = '#38bdf8'; ctx.font = '11px sans-serif';
  ctx.fillText(`Best % (${pts[pts.length-1].best_progress}%)`, pad+4, pad+14);
}

function drawLevel(traj, anomalies) {
  const cv = document.getElementById('mapCanvas');
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!levelData) return;
  const xMin = -320, xMax = 240, yMin = -3020, yMax = 120;
  const sx = x => 20 + (x - xMin)/(xMax - xMin)*(cv.width - 40);
  const sy = y => 16 + (y - yMin)/(yMax - yMin)*(cv.height - 32);

  // Terrain cells
  ctx.fillStyle = '#334155';
  for (const [cx, cy] of (levelData.terrain_cells || [])) {
    ctx.fillRect(sx(cx*8), sy(cy*8), Math.max(2, 8*(cv.width-40)/(xMax-xMin)), Math.max(1.5, 8*(cv.height-32)/(yMax-yMin)));
  }
  // Special tiles
  const cols = {water_block:'#38bdf8', fireplace:'#fb923c', freezer_block:'#a5f3fc', cloud_block:'#e2e8f0', spring:'#4ade80'};
  for (const t of (levelData.special_tiles || [])) {
    ctx.fillStyle = cols[t.type] || '#fff';
    ctx.fillRect(sx(t.x)-2, sy(t.y)-1, 4, 2);
  }
  // Spawn & Goal
  ctx.fillStyle = '#facc15'; ctx.beginPath(); ctx.arc(sx(levelData.spawn.x), sy(levelData.spawn.y), 5, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = '#34d399'; ctx.beginPath(); ctx.arc(sx(levelData.goal.cx), sy(levelData.goal.cy), 6, 0, Math.PI*2); ctx.fill();

  // Trajectory overlay
  if (traj && traj.length) {
    ctx.lineWidth = 2;
    for (let i = 1; i < traj.length; i++) {
      ctx.strokeStyle = traj[i][2] ? '#38bdf8' : '#f472b6';
      ctx.beginPath();
      ctx.moveTo(sx(traj[i-1][0]), sy(traj[i-1][1]));
      ctx.lineTo(sx(traj[i][0]), sy(traj[i][1]));
      ctx.stroke();
    }
  }
  // Anomaly markers
  for (const a of (anomalies || [])) {
    ctx.fillStyle = '#fb7185';
    ctx.beginPath(); ctx.arc(sx(a.x), sy(a.y), 5, 0, Math.PI*2); ctx.fill();
  }
}

async function refreshRuns() {
  const q = encodeURIComponent(document.getElementById('searchQ').value);
  const tag = encodeURIComponent(document.getElementById('tagFilter').value);
  const data = await fetchJSON(`/api/runs?q=${q}&tag=${tag}`);
  const sel = document.getElementById('tagFilter');
  const curTag = sel.value;
  sel.innerHTML = '<option value="">All tags</option>' + data.tags.map(t => `<option value="${t}" ${t===curTag?'selected':''}>${t}</option>`).join('');

  const list = document.getElementById('runList');
  list.innerHTML = data.runs.map(r => {
    const badges = r.tags.slice(0,4).map(t => `<span class="badge ${t.startsWith('anomaly_')?'anom':(t==='first_completion'||t==='pb_fastest'?'done':'')}">${t}</span>`).join('');
    const tstr = r.completed ? `${(r.completion_frames/60).toFixed(2)}s (${r.completion_frames}f)` : `${r.max_progress_pct}%`;
    return `<div class="run-item ${selectedRun===r.run_id?'sel':''}" data-id="${r.run_id}">
      <div style="display:flex;justify-content:space-between;font-size:12px;font-weight:600;">
        <span>${r.label}</span><span style="color:var(--accent)">${tstr}</span>
      </div>
      <div style="margin-top:4px;">${badges}</div>
    </div>`;
  }).join('');
  list.querySelectorAll('.run-item').forEach(el => {
    el.onclick = () => selectRun(el.dataset.id);
  });
}

async function selectRun(id) {
  selectedRun = id;
  document.getElementById('btnWatch').disabled = false;
  document.getElementById('btnRender').disabled = false;
  const d = await fetchJSON(`/api/runs/${id}`);
  drawLevel(d.trajectory, d.anomalies);
  const al = document.getElementById('anomList');
  al.innerHTML = (d.anomalies || []).length
    ? d.anomalies.map(a => `<div class="anom-row"><strong style="color:var(--bad)">${a.tag}</strong> @ f${a.frame} (${a.time_s}s): ${a.detail}</div>`).join('')
    : '<div style="color:var(--muted);padding:6px;">No anomalies flagged in this run.</div>';
  refreshRuns();
}

document.querySelectorAll('#presets button').forEach(b => {
  b.onclick = async () => {
    await fetchJSON('/api/preset', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({preset: b.dataset.preset})});
    refreshStatus();
  };
});
document.getElementById('searchQ').oninput = refreshRuns;
document.getElementById('tagFilter').onchange = refreshRuns;
document.getElementById('btnWatch').onclick = () => selectedRun && fetchJSON(`/api/runs/${selectedRun}/watch`, {method:'POST'});
document.getElementById('btnRender').onclick = async () => {
  if (!selectedRun) return;
  const job = await fetchJSON(`/api/runs/${selectedRun}/render`, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({hud:true})});
  alert(`Render started (job ${job.job_id}) -> ${job.output}`);
};

(async () => {
  levelData = await fetchJSON('/api/level');
  drawLevel([], []);
  await Promise.all([refreshStatus(), refreshChart(), refreshRuns()]);
  setInterval(() => { refreshStatus(); refreshChart(); refreshRuns(); }, 3000);
})();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard_index() -> HTMLResponse:
    return HTMLResponse(content=DASHBOARD_HTML)
