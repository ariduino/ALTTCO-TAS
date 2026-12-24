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
import os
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

from .config import CPU_COUNT, DEFAULT_MAX_RAM_GB, METRICS_PATH, WORKSPACE_ROOT

MAX_LOG_LINES = 2000
ACTIVE_STATUSES = {"starting", "running", "stopping"}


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
        with self._lock:
            buf = self._logs.get(job_id)
            if buf is not None:
                buf.append(line.rstrip("\r\n"))
                self._log_totals[job_id] = self._log_totals.get(job_id, 0) + 1

    def _watch_proc(self, job_id: str, proc: subprocess.Popen, enforce_lock: bool) -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    self._append_log(job_id, line)
        except Exception as exc:
            self._append_log(job_id, f"[log reader error: {exc}]")

        rc = proc.wait()
        chain_polish: dict[str, Any] | None = None
        with self._lock:
            j = self._jobs.get(job_id)
            if j is not None:
                j["returncode"] = rc
                j["ended_at"] = time.time()
                if j["status"] == "killed":
                    pass
                elif j["status"] == "stopping":
                    j["status"] = "stopped" if rc == 0 else "error"
                elif rc == 0:
                    j["status"] = "done"
                else:
                    j["status"] = "error"
                    j["error"] = f"Process exited with code {rc}"

                if (
                    j["kind"] == "train"
                    and j["auto_polish"]
                    and j["status"] in ("done", "stopped")
                    and rc == 0
                ):
                    chain_polish = dict(j["auto_polish"])

            self._procs.pop(job_id, None)
            if enforce_lock and self._active_job_id == job_id:
                self._active_job_id = None

        # Chain Stage 2 polish automatically after clean Training exit
        if chain_polish:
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
                chained = self.start_job(
                    kind="polish",
                    cli_args=args,
                    label=f"Auto-Polish (after {job_id})",
                    config=chain_polish,
                )
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id]["chained_job_id"] = chained["job_id"]
                self._append_log(job_id, f"[Auto-Polish launched: {chained['job_id']}]")
            except Exception as exc:
                self._append_log(job_id, f"[Auto-Polish failed to launch: {exc}]")

    def stop_job(self, job_id: str) -> dict[str, Any]:
        """Graceful stop: send SIGINT ONLY to the main Python PID so checkpoints/PBs save."""
        with self._lock:
            j = self._jobs.get(job_id)
            proc = self._procs.get(job_id)
            if j is None:
                raise KeyError(f"Job not found: {job_id}")
            if proc is None or j["status"] not in ACTIVE_STATUSES:
                return dict(j)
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
        if not METRICS_PATH.exists():
            return None
        try:
            st = METRICS_PATH.stat()
            if st.st_size == 0:
                return None
            with METRICS_PATH.open("rb") as f:
                f.seek(max(0, st.st_size - 4096))
                tail = f.read().decode("utf-8", errors="ignore").splitlines()
            for line in reversed(tail):
                if line.strip():
                    import json

                    return json.loads(line)
        except Exception:
            return None
        return None

    def get_telemetry(self) -> dict[str, Any]:
        """Return live CPU cores, RAM usage, latest physics FPS, and active job info."""
        vm = psutil.virtual_memory()
        host_cpu_pct = psutil.cpu_percent(interval=None)
        host_cores_active = round((host_cpu_pct / 100.0) * CPU_COUNT, 2)

        active = self.get_active_job()
        job_rss_gb = 0.0
        job_cpu_cores = 0.0
        if active is not None and active.get("pid"):
            try:
                root = psutil.Process(int(active["pid"]))
                procs = [root] + root.children(recursive=True)
                rss_total = 0
                for p in procs:
                    try:
                        rss_total += p.memory_info().rss
                        job_cpu_cores += p.cpu_percent(interval=None) / 100.0
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                job_rss_gb = rss_total / (1024.0**3)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        latest_m = self._latest_metrics_point()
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
            "active_job": active,
            "time": time.time(),
        }


# Global dashboard orchestrator instance
job_manager = JobManager()
