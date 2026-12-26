"""Managed background subprocess job orchestrator for ALTTCO TAS Dashboard v2.

Runs train, polish, benchmark, inspect, and render jobs as isolated subprocesses
(`python -m alttco.cli ...`) in their own process group with:
- Single active compute/render lock (one heavy job at a time)
- Live stdout/stderr ring buffer (for real-time streaming log drawer)
- Graceful Stop (SIGINT to main Python PID so checkpoints / PBs save cleanly)
- Force Kill (SIGKILL to entire process group so zero orphan Godot workers remain)
- Optional Auto-Polish chaining after Training exits cleanly
- Live CPU core, RAM, and Physics FPS telemetry
"""

from __future__ import annotations

import atexit
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import psutil

from .config import (
    CPU_COUNT,
    DEFAULT_MAX_RAM_GB,
    WORKSPACE_ROOT,
    get_metrics_path,
    get_runs_index_path,
)
from .replay import load_index

MAX_LOG_LINES = 2000
ACTIVE_STATUSES = {"starting", "running", "stopping"}
_RE_POLISH_GEN = re.compile(r"\bgen\s+(\d+)\b", re.IGNORECASE)
_RE_POLISH_PAT = re.compile(r"patience\s+(\d+)", re.IGNORECASE)


def _fmt_dur(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def compute_goal_progress(
    job: dict[str, Any] | None,
    latest_m: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute live Stop-Goal progress bar percentage & ETA for an active Train or Polish job."""
    if job is None:
        return None
    kind = job.get("kind", "")
    created_at = float(job.get("created_at", time.time()))
    ended_at = job.get("ended_at")
    now = float(ended_at) if ended_at is not None else time.time()
    elapsed_s = max(0.0, now - created_at)
    cfg: dict[str, Any] = job.get("config") or {}

    if kind not in ("train", "polish"):
        return {
            "mode": "indeterminate",
            "pct": None,
            "elapsed_s": round(elapsed_s, 1),
            "eta_s": None,
            "summary": f"{job.get('label', kind.upper())} • {_fmt_dur(elapsed_s)}",
            "rules": [],
        }

    # Only use latest_m if it belongs to this session
    session_m = (
        latest_m
        if (latest_m is not None and float(latest_m.get("ts", 0.0)) >= created_at - 2.0)
        else None
    )

    rules: list[dict[str, Any]] = []

    max_min = cfg.get("max_runtime_min")
    if max_min is not None and float(max_min) > 0:
        limit_s = float(max_min) * 60.0
        pct = min(100.0, (elapsed_s / limit_s) * 100.0)
        eta_s = max(0.0, limit_s - elapsed_s)
        lim_lbl = f"{max_min:g}m"
        rules.append(
            {
                "kind": "max_runtime",
                "pct": round(pct, 1),
                "eta_s": round(eta_s, 1),
                "summary": f"{_fmt_dur(elapsed_s)} / {lim_lbl} ({pct:.0f}%) • ~{_fmt_dur(eta_s)} left",
            }
        )

    if kind == "train":
        max_iters = cfg.get("max_iterations")
        if max_iters is not None and int(max_iters) > 0:
            lim = int(max_iters)
            cur = int(session_m.get("session_iter", 0)) if session_m else 0
            pct = min(100.0, (cur / float(lim)) * 100.0)
            eta_s = ((lim - cur) * (elapsed_s / cur)) if cur > 0 and lim > cur else None
            eta_txt = f" • ~{_fmt_dur(eta_s)} left" if eta_s is not None else ""
            rules.append(
                {
                    "kind": "max_iterations",
                    "pct": round(pct, 1),
                    "eta_s": round(eta_s, 1) if eta_s is not None else None,
                    "summary": f"Iter {cur} / {lim} ({pct:.0f}%){eta_txt}",
                }
            )

        total_steps = cfg.get("total_steps")
        if total_steps is not None and int(total_steps) > 0:
            lim = int(total_steps)
            cur = int(session_m.get("global_step", 0)) if session_m else 0
            pct = min(100.0, (cur / float(lim)) * 100.0)
            fps = float(session_m.get("fps", 0.0)) if session_m else 0.0
            eta_s = ((lim - cur) / fps) if fps > 1.0 and lim > cur else None
            eta_txt = f" • ~{_fmt_dur(eta_s)} left" if eta_s is not None else ""
            rules.append(
                {
                    "kind": "total_steps",
                    "pct": round(pct, 1),
                    "eta_s": round(eta_s, 1) if eta_s is not None else None,
                    "summary": f"Steps {cur:,} / {lim:,} ({pct:.0f}%){eta_txt}",
                }
            )

        pat_iters = cfg.get("patience_iters")
        if pat_iters is not None and int(pat_iters) > 0:
            lim = int(pat_iters)
            cur = int(session_m.get("no_improve_iters", 0)) if session_m else 0
            pct = min(100.0, (cur / float(lim)) * 100.0)
            rules.append(
                {
                    "kind": "patience_iters",
                    "pct": round(pct, 1),
                    "eta_s": None,
                    "summary": f"Patience {cur} / {lim} iters ({pct:.0f}%)",
                }
            )

        target_pb = cfg.get("target_pb_seconds")
        if target_pb is not None and float(target_pb) > 0:
            bcf = session_m.get("best_completion_frames") if session_m else None
            cur_txt = f" (now {bcf / 60.0:.2f}s)" if bcf is not None else ""
            rules.append(
                {
                    "kind": "target_pb",
                    "pct": None,
                    "eta_s": None,
                    "summary": f"Target PB ≤ {float(target_pb):g}s{cur_txt}",
                }
            )

        if cfg.get("stop_on_first_completion"):
            rules.append(
                {
                    "kind": "first_completion",
                    "pct": None,
                    "eta_s": None,
                    "summary": "Stop on 1st Completion",
                }
            )

    elif kind == "polish":
        pp = job.get("polish_progress") or {}
        gens = cfg.get("generations")
        if gens is not None and int(gens) > 0:
            lim = int(gens)
            cur = int(pp.get("gen", 0))
            pct = min(100.0, (cur / float(lim)) * 100.0)
            eta_s = ((lim - cur) * (elapsed_s / cur)) if cur > 0 and lim > cur else None
            eta_txt = f" • ~{_fmt_dur(eta_s)} left" if eta_s is not None else ""
            rules.append(
                {
                    "kind": "generations",
                    "pct": round(pct, 1),
                    "eta_s": round(eta_s, 1) if eta_s is not None else None,
                    "summary": f"Gen {cur} / {lim} ({pct:.0f}%){eta_txt}",
                }
            )

        pat_gens = cfg.get("patience_gens")
        if pat_gens is not None and int(pat_gens) > 0:
            lim = int(pat_gens)
            cur = int(pp.get("no_improve_gens", 0))
            pct = min(100.0, (cur / float(lim)) * 100.0)
            rules.append(
                {
                    "kind": "patience_gens",
                    "pct": round(pct, 1),
                    "eta_s": None,
                    "summary": f"Patience {cur} / {lim} gens ({pct:.0f}%)",
                }
            )

        target_sec = cfg.get("target_seconds")
        if target_sec is not None and float(target_sec) > 0:
            rules.append(
                {
                    "kind": "target_seconds",
                    "pct": None,
                    "eta_s": None,
                    "summary": f"Target PB ≤ {float(target_sec):g}s",
                }
            )

    numeric = [r for r in rules if r["pct"] is not None]
    if numeric:
        primary = max(numeric, key=lambda r: float(r["pct"]))
        return {
            "mode": "progress",
            "pct": primary["pct"],
            "elapsed_s": round(elapsed_s, 1),
            "eta_s": primary["eta_s"],
            "summary": primary["summary"],
            "rules": rules,
        }
    if rules:
        return {
            "mode": "goal",
            "pct": None,
            "elapsed_s": round(elapsed_s, 1),
            "eta_s": None,
            "summary": " • ".join(r["summary"] for r in rules),
            "rules": rules,
        }
    return {
        "mode": "until_stopped",
        "pct": None,
        "elapsed_s": round(elapsed_s, 1),
        "eta_s": None,
        "summary": "Until Manually Stopped",
        "rules": [],
    }


def _resume_cli_args_for_next_cycle(cli_args: list[str]) -> list[str]:
    """Rewrite train CLI args for subsequent cyclic iterations: keep archive & resume latest."""
    out: list[str] = []
    i = 0
    saw_resume = False
    while i < len(cli_args):
        tok = cli_args[i]
        if tok == "--speedrun-fresh-archive":
            out.append("--speedrun-keep-archive")
            i += 1
        elif tok == "--resume":
            out.extend(["--resume", "latest"])
            saw_resume = True
            i += 2 if (i + 1) < len(cli_args) else 1
        else:
            out.append(tok)
            i += 1
    if not saw_resume:
        out.extend(["--resume", "latest"])
    return out


class JobManager:
    """Singleton orchestrator for background CLI jobs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._logs: dict[str, deque[str]] = {}
        self._log_totals: dict[str, int] = {}
        self._active_job_id: str | None = None
        self._last_fps: float = 0.0
        self._last_metrics_mtime: float = 0.0
        # Cached psutil.Process handles keyed by pid -> (create_time, Process)
        # so cpu_percent(interval=None) measures true cumulative deltas instead of 0.0
        self._proc_cache: dict[int, tuple[float, psutil.Process]] = {}
        # Prime host cpu_percent once
        psutil.cpu_percent(interval=None)
        atexit.register(self.shutdown_all)

    def _active_job_locked(self) -> dict[str, Any] | None:
        if self._active_job_id is None:
            return None
        j = self._jobs.get(self._active_job_id)
        if j is not None and j["status"] in ACTIVE_STATUSES:
            return j
        self._active_job_id = None
        return None

    def get_active_job(self) -> dict[str, Any] | None:
        with self._lock:
            j = self._active_job_locked()
            if j is None:
                return None
            d = dict(j)
            d["elapsed_s"] = round(
                (d["ended_at"] if d["ended_at"] is not None else time.time()) - d["created_at"], 1
            )
            return d

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: -j["created_at"])[:limit]
            out = []
            for j in items:
                d = dict(j)
                if d["ended_at"] is None:
                    d["elapsed_s"] = round(time.time() - d["created_at"], 1)
                else:
                    d["elapsed_s"] = round(d["ended_at"] - d["created_at"], 1)
                out.append(d)
            return out

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return None
            d = dict(j)
            d["elapsed_s"] = round(
                (d["ended_at"] if d["ended_at"] is not None else time.time()) - d["created_at"], 1
            )
            return d

    def get_logs(self, job_id: str, since: int = 0) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return None
            buf = self._logs.get(job_id)
            total = self._log_totals.get(job_id, 0)
            if buf is None:
                return {"job_id": job_id, "status": j["status"], "lines": [], "next_index": total}
            base_idx = total - len(buf)
            start = max(0, since - base_idx)
            lines = list(buf)[start:]
            return {
                "job_id": job_id,
                "status": j["status"],
                "lines": lines,
                "next_index": total,
            }

    def start_job(
        self,
        kind: str,
        cli_args: list[str],
        label: str = "",
        config: dict[str, Any] | None = None,
        auto_polish: dict[str, Any] | None = None,
        cycle_plan: dict[str, Any] | None = None,
        enforce_lock: bool = True,
    ) -> dict[str, Any]:
        """Launch `python -m alttco.cli <cli_args>` in its own process group."""
        with self._lock:
            if enforce_lock:
                cur = self._active_job_locked()
                if cur is not None:
                    raise RuntimeError(
                        f"Another job is already active: {cur['kind']} ({cur['job_id']}). Stop it first."
                    )

            job_id = f"{kind}_{str(uuid.uuid4())[:6]}"
            cmd = [sys.executable, "-m", "alttco.cli", *cli_args]
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["TERM"] = "dumb"

            proc = subprocess.Popen(
                cmd,
                cwd=str(WORKSPACE_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )

            job: dict[str, Any] = {
                "job_id": job_id,
                "kind": kind,
                "label": label or kind.upper(),
                "cmd": "alttco " + " ".join(cli_args),
                "pid": proc.pid,
                "status": "running",
                "returncode": None,
                "created_at": time.time(),
                "ended_at": None,
                "config": config or {},
                "auto_polish": auto_polish,
                "cycle_plan": cycle_plan,
                "auto_polish_skipped_reason": None,
                "manual_stop": False,
                "polish_progress": {},
                "chained_job_id": None,
                "error": None,
            }
            self._jobs[job_id] = job
            self._procs[job_id] = proc
            self._logs[job_id] = deque(maxlen=MAX_LOG_LINES)
            self._log_totals[job_id] = 0
            if enforce_lock:
                self._active_job_id = job_id

        threading.Thread(
            target=self._watch_proc,
            args=(job_id, proc, enforce_lock),
            daemon=True,
        ).start()

        return self.get_job(job_id) or job

    def _append_log(self, job_id: str, line: str) -> None:
        clean = line.rstrip("\r\n")
        with self._lock:
            buf = self._logs.get(job_id)
            if buf is not None:
                buf.append(clean)
                self._log_totals[job_id] = self._log_totals.get(job_id, 0) + 1
            j = self._jobs.get(job_id)
            if j is not None and j.get("kind") == "polish":
                mg = _RE_POLISH_GEN.search(clean)
                if mg:
                    pp = j.setdefault("polish_progress", {})
                    pp["gen"] = int(mg.group(1))
                    if "NEW PB" in clean:
                        pp["no_improve_gens"] = 0
                mp = _RE_POLISH_PAT.search(clean)
                if mp:
                    pp = j.setdefault("polish_progress", {})
                    pp["no_improve_gens"] = int(mp.group(1))

    @staticmethod
    def _has_verified_completion() -> bool:
        idx = load_index(get_runs_index_path())
        return any(
            bool(r.get("completed"))
            and r.get("source") != "human"
            and "human" not in (r.get("tags") or [])
            for r in idx.get("runs", [])
        )

    def _watch_proc(self, job_id: str, proc: subprocess.Popen, enforce_lock: bool) -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    self._append_log(job_id, line)
        except Exception as exc:
            self._append_log(job_id, f"[log reader error: {exc}]")

        rc = proc.wait()
        chain_polish: dict[str, Any] | None = None
        cycle_plan: dict[str, Any] | None = None
        job_kind = ""
        job_status = ""
        manual_stopped = False
        skip_reason: str | None = None
        with self._lock:
            j = self._jobs.get(job_id)
            if j is not None:
                j["returncode"] = rc
                j["ended_at"] = time.time()
                if j["status"] == "killed":
                    pass
                elif j["status"] == "stopping" or j.get("manual_stop"):
                    j["status"] = "stopped" if rc == 0 else "error"
                elif rc == 0:
                    j["status"] = "done"
                else:
                    j["status"] = "error"
                    j["error"] = f"Process exited with code {rc}"

                job_kind = str(j["kind"])
                job_status = str(j["status"])
                manual_stopped = bool(j.get("manual_stop") or job_status in ("stopped", "killed"))
                if j.get("cycle_plan"):
                    cycle_plan = dict(j["cycle_plan"])

                if job_kind == "train" and j["auto_polish"]:
                    if manual_stopped:
                        skip_reason = "manual_stop"
                        j["auto_polish_skipped_reason"] = skip_reason
                    elif job_status == "done" and rc == 0:
                        chain_polish = dict(j["auto_polish"])

            self._procs.pop(job_id, None)
            if enforce_lock and self._active_job_id == job_id:
                self._active_job_id = None
            self._proc_cache.clear()

        if skip_reason == "manual_stop":
            self._append_log(job_id, "[Auto-Polish skipped: training was manually stopped]")

        def _launch_next_train_cycle(plan: dict[str, Any]) -> None:
            ci = int(plan.get("cycle_index", 1))
            tc = int(plan.get("total_cycles", 1))
            if ci >= tc:
                return
            next_ci = ci + 1
            base_label = str(plan.get("base_label") or "Train")
            next_plan = dict(plan)
            next_plan["cycle_index"] = next_ci
            next_args = _resume_cli_args_for_next_cycle(list(plan["train_cli_args"]))
            next_ap = dict(plan["auto_polish"]) if plan.get("auto_polish") else None
            next_cfg = dict(plan["train_config"]) if plan.get("train_config") else None
            try:
                chained_tr = self.start_job(
                    kind="train",
                    cli_args=next_args,
                    label=f"{base_label} [Cycle {next_ci}/{tc}]",
                    config=next_cfg,
                    auto_polish=next_ap,
                    cycle_plan=next_plan,
                )
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id]["chained_job_id"] = chained_tr["job_id"]
                self._append_log(
                    job_id,
                    f"[Cycle {next_ci}/{tc} launched: {chained_tr['job_id']}]",
                )
            except Exception as exc:
                self._append_log(job_id, f"[Cycle {next_ci}/{tc} failed to launch: {exc}]")

        total_cycles = int(cycle_plan.get("total_cycles", 1)) if cycle_plan else 1
        cycle_index = int(cycle_plan.get("cycle_index", 1)) if cycle_plan else 1
        if cycle_plan and total_cycles > 1 and (manual_stopped or job_status != "done" or rc != 0):
            self._append_log(job_id, "[Cycle sequence stopped]")
            return

        # Chain Stage 2 polish ONLY on natural training completion + gating check
        if chain_polish:
            only_if_completed = bool(chain_polish.get("only_if_completed", True))
            if only_if_completed and not self._has_verified_completion():
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id]["auto_polish_skipped_reason"] = "no_completion"
                self._append_log(
                    job_id,
                    "[Auto-Polish skipped: no verified 100% completion exists yet (only_if_completed=true)]",
                )
                if cycle_plan and cycle_index < total_cycles:
                    _launch_next_train_cycle(cycle_plan)
            else:
                try:
                    args = ["polish"]
                    if chain_polish.get("generations") is not None:
                        args.extend(["--generations", str(int(chain_polish["generations"]))])
                    if chain_polish.get("population") is not None:
                        args.extend(["--population", str(int(chain_polish["population"]))])
                    if chain_polish.get("max_runtime_min"):
                        args.extend(["--max-runtime-min", str(float(chain_polish["max_runtime_min"]))])
                    if chain_polish.get("patience_gens"):
                        args.extend(["--patience-gens", str(int(chain_polish["patience_gens"]))])
                    if chain_polish.get("preset"):
                        args.extend(["--preset", str(chain_polish["preset"])])
                    if chain_polish.get("cores") is not None:
                        args.extend(["--cores", str(int(chain_polish["cores"]))])
                    args.append("--segment-polish" if chain_polish.get("segment_polish", True) else "--no-segment-polish")
                    if chain_polish.get("no_caffeinate"):
                        args.append("--no-caffeinate")
                    pol_label = (
                        f"Auto-Polish (Cycle {cycle_index}/{total_cycles})"
                        if total_cycles > 1
                        else f"Auto-Polish (after {job_id})"
                    )
                    chained = self.start_job(
                        kind="polish",
                        cli_args=args,
                        label=pol_label,
                        config=chain_polish,
                        cycle_plan=cycle_plan,
                    )
                    with self._lock:
                        if job_id in self._jobs:
                            self._jobs[job_id]["chained_job_id"] = chained["job_id"]
                    self._append_log(job_id, f"[Auto-Polish launched: {chained['job_id']}]")
                except Exception as exc:
                    self._append_log(job_id, f"[Auto-Polish failed to launch: {exc}]")
        elif (
            cycle_plan
            and job_status == "done"
            and rc == 0
            and not manual_stopped
            and cycle_index < total_cycles
            and job_kind in ("train", "polish")
        ):
            _launch_next_train_cycle(cycle_plan)

    def stop_job(self, job_id: str) -> dict[str, Any]:
        """Graceful stop: send SIGINT ONLY to the main Python PID so checkpoints/PBs save."""
        with self._lock:
            j = self._jobs.get(job_id)
            proc = self._procs.get(job_id)
            if j is None:
                raise KeyError(f"Job not found: {job_id}")
            if proc is None or j["status"] not in ACTIVE_STATUSES:
                return dict(j)
            j["manual_stop"] = True
            j["status"] = "stopping"
            self._logs[job_id].append("[Dashboard] Sending graceful SIGINT stop signal...")
            self._log_totals[job_id] += 1
            try:
                proc.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
            return dict(j)

    def kill_job(self, job_id: str) -> dict[str, Any]:
        """Force kill entire process group (Python + all child Godot workers + caffeinate)."""
        with self._lock:
            j = self._jobs.get(job_id)
            proc = self._procs.get(job_id)
            if j is None:
                raise KeyError(f"Job not found: {job_id}")
            if proc is None or j["status"] not in ACTIVE_STATUSES:
                return dict(j)
            j["manual_stop"] = True
            j["status"] = "killed"
            self._logs[job_id].append("[Dashboard] Force killing process group (SIGKILL)...")
            self._log_totals[job_id] += 1
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return dict(j)

    def shutdown_all(self) -> None:
        with self._lock:
            procs = list(self._procs.items())
        for job_id, proc in procs:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id]["status"] = "killed"
                        self._jobs[job_id]["ended_at"] = time.time()

    def _latest_metrics_point(self) -> dict[str, Any] | None:
        mpath = get_metrics_path()
        if not mpath.exists():
            return None
        try:
            st = mpath.stat()
            if st.st_size == 0:
                return None
            with mpath.open("rb") as f:
                f.seek(max(0, st.st_size - 4096))
                tail = f.read().decode("utf-8", errors="ignore").splitlines()
            for line in reversed(tail):
                if line.strip():
                    return json.loads(line)
        except Exception:
            return None
        return None

    def _sample_job_resources(self, root_pid: int) -> tuple[float, float]:
        """Sample cumulative (rss_gb, cpu_cores) using cached psutil.Process handles."""
        rss_total = 0
        cpu_cores = 0.0
        live_pids: set[int] = set()
        with self._lock:
            try:
                cached_root = self._proc_cache.get(root_pid)
                if cached_root is not None:
                    root = cached_root[1]
                    if not root.is_running():
                        raise psutil.NoSuchProcess(root_pid)
                else:
                    root = psutil.Process(root_pid)
                    ct = root.create_time()
                    root.cpu_percent(interval=None)  # prime baseline
                    self._proc_cache[root_pid] = (ct, root)

                children = root.children(recursive=True)
                all_procs = [root] + children
                for p in all_procs:
                    try:
                        pid = p.pid
                        ct = p.create_time()
                        live_pids.add(pid)
                        cached = self._proc_cache.get(pid)
                        if cached is not None and cached[0] == ct:
                            handle = cached[1]
                            cpu_cores += handle.cpu_percent(interval=None) / 100.0
                        else:
                            p.cpu_percent(interval=None)  # prime baseline for new child
                            self._proc_cache[pid] = (ct, p)
                            handle = p
                        rss_total += handle.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            # Prune exited child PIDs from cache
            for dead_pid in list(self._proc_cache):
                if dead_pid not in live_pids:
                    self._proc_cache.pop(dead_pid, None)
        return rss_total / (1024.0**3), cpu_cores

    def get_telemetry(self) -> dict[str, Any]:
        """Return live CPU cores, RAM usage, latest physics FPS, goal progress, and active job info."""
        vm = psutil.virtual_memory()
        host_cpu_pct = psutil.cpu_percent(interval=None)
        host_cores_active = round((host_cpu_pct / 100.0) * CPU_COUNT, 2)

        active = self.get_active_job()
        job_rss_gb = 0.0
        job_cpu_cores = 0.0
        if active is not None and active.get("pid"):
            job_rss_gb, job_cpu_cores = self._sample_job_resources(int(active["pid"]))
        else:
            with self._lock:
                self._proc_cache.clear()

        latest_m = self._latest_metrics_point()
        goal_progress = compute_goal_progress(active, latest_m)
        if active is not None:
            active["goal_progress"] = goal_progress

        return {
            "cpu_count": CPU_COUNT,
            "host_cpu_pct": round(host_cpu_pct, 1),
            "host_cores_active": host_cores_active,
            "ram_used_gb": round(vm.used / (1024.0**3), 2),
            "ram_total_gb": round(vm.total / (1024.0**3), 2),
            "ram_cap_gb": DEFAULT_MAX_RAM_GB,
            "job_rss_gb": round(job_rss_gb, 2),
            "job_cpu_cores": round(job_cpu_cores, 2),
            "latest_fps": float(latest_m.get("fps", 0.0)) if latest_m else 0.0,
            "latest_metric": latest_m,
            "goal_progress": goal_progress,
            "active_job": active,
            "time": time.time(),
        }


# Global dashboard orchestrator instance
job_manager = JobManager()
