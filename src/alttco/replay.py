"""Deterministic JSON replay serialization, RLE compression, and runs/index.json management."""

from __future__ import annotations

import fcntl
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .config import PHYSICS_HZ, get_runs_dir, get_runs_index_path
from .sync import compute_level_hash


def rle_encode(actions: list[int] | bytes) -> list[list[int]]:
    """Compact run-length encoding: [0,0,0,4,4] -> [[0,3],[4,2]]."""
    if not actions:
        return []
    out: list[list[int]] = []
    cur = int(actions[0]) & 7
    cnt = 1
    for a in actions[1:]:
        v = int(a) & 7
        if v == cur:
            cnt += 1
        else:
            out.append([cur, cnt])
            cur = v
            cnt = 1
    out.append([cur, cnt])
    return out


def rle_decode(rle: list[list[int]]) -> list[int]:
    """Expand RLE pairs [[mask, count], ...] into per-frame action bitmasks."""
    out: list[int] = []
    for pair in rle:
        mask = int(pair[0]) & 7
        cnt = int(pair[1])
        if cnt > 0:
            out.extend([mask] * cnt)
    return out


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
    )
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


@contextmanager
def index_lock(index_path: Path | None = None) -> Iterator[None]:
    """Acquire an exclusive cross-process + cross-thread fcntl.flock lock for runs/index.json."""
    eff_path = Path(index_path) if index_path is not None else get_runs_index_path()
    eff_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = eff_path.with_name(eff_path.name + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


@dataclass
class ReplayData:
    run_id: str
    inputs_rle: list[list[int]]
    source: str = "train"  # train | polish | human | test
    label: str = ""
    iteration: int = 0
    completed: bool = False
    completion_frames: int | None = None
    total_frames: int = 0
    frame0_seconds: float = 0.0
    ingame_timer_seconds: float = 0.0
    max_progress_pct: float = 0.0
    peak_speed: float = 0.0
    freeze_count: int = 0
    level_hash: str = ""
    tags: list[str] = field(default_factory=list)
    verified: bool = False
    created_at: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "source": self.source,
            "label": self.label or self.run_id,
            "iteration": self.iteration,
            "completed": self.completed,
            "completion_frames": self.completion_frames,
            "total_frames": self.total_frames,
            "frame0_seconds": round(self.frame0_seconds, 4),
            "ingame_timer_seconds": round(self.ingame_timer_seconds, 4),
            "max_progress_pct": round(self.max_progress_pct, 2),
            "peak_speed": round(self.peak_speed, 2),
            "freeze_count": self.freeze_count,
            "level_hash": self.level_hash or compute_level_hash(),
            "tags": sorted(set(self.tags)),
            "verified": self.verified,
            "created_at": self.created_at,
            "inputs_rle": self.inputs_rle,
            "meta": self.meta,
        }

    def index_entry(self, rel_path: str) -> dict[str, Any]:
        """Compact metadata row for runs/index.json (omits full RLE/trajectory)."""
        anomalies = self.meta.get("anomalies", [])
        return {
            "run_id": self.run_id,
            "file": rel_path,
            "source": self.source,
            "label": self.label or self.run_id,
            "iteration": self.iteration,
            "completed": self.completed,
            "completion_frames": self.completion_frames,
            "total_frames": self.total_frames,
            "frame0_seconds": round(self.frame0_seconds, 4),
            "ingame_timer_seconds": round(self.ingame_timer_seconds, 4),
            "max_progress_pct": round(self.max_progress_pct, 2),
            "peak_speed": round(self.peak_speed, 2),
            "freeze_count": self.freeze_count,
            "level_hash": self.level_hash or compute_level_hash(),
            "tags": sorted(set(self.tags)),
            "verified": self.verified,
            "created_at": self.created_at,
            "anomaly_count": len(anomalies),
            "anomalies": anomalies[:10],
        }


def save_replay(replay: ReplayData, runs_dir: Path | None = None) -> Path:
    eff_dir = Path(runs_dir) if runs_dir is not None else get_runs_dir()
    eff_dir.mkdir(parents=True, exist_ok=True)
    path = eff_dir / f"{replay.run_id}.json"
    _atomic_write_json(path, replay.to_dict())
    return path


def load_replay(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_index(index_path: Path | None = None) -> dict[str, Any]:
    eff_path = Path(index_path) if index_path is not None else get_runs_index_path()
    if not eff_path.exists():
        return {"version": 1, "level_hash": compute_level_hash(), "updated_at": time.time(), "runs": []}
    try:
        return json.loads(eff_path.read_text(encoding="utf-8"))
    except Exception:
        return {"version": 1, "level_hash": compute_level_hash(), "updated_at": time.time(), "runs": []}


def save_index(index_data: dict[str, Any], index_path: Path | None = None) -> None:
    eff_path = Path(index_path) if index_path is not None else get_runs_index_path()
    index_data["updated_at"] = time.time()
    _atomic_write_json(eff_path, index_data)


def upsert_index_entry(entry: dict[str, Any], index_path: Path | None = None) -> dict[str, Any]:
    eff_path = Path(index_path) if index_path is not None else get_runs_index_path()
    with index_lock(eff_path):
        idx = load_index(eff_path)
        runs: list[dict[str, Any]] = idx.get("runs", [])
        runs = [r for r in runs if r.get("run_id") != entry["run_id"]]
        runs.append(entry)
        idx["runs"] = runs
        save_index(idx, eff_path)
        return idx


def filter_index_runs(
    index_data: dict[str, Any],
    tag: str | None = None,
    completed: bool | None = None,
    source: str | None = None,
    q: str | None = None,
) -> list[dict[str, Any]]:
    runs = list(index_data.get("runs", []))
    if tag:
        runs = [r for r in runs if tag in r.get("tags", [])]
    if completed is not None:
        runs = [r for r in runs if bool(r.get("completed")) == completed]
    if source:
        runs = [r for r in runs if r.get("source") == source]
    if q:
        ql = q.lower()
        runs = [
            r
            for r in runs
            if ql in r.get("run_id", "").lower()
            or ql in r.get("label", "").lower()
            or any(ql in t.lower() for t in r.get("tags", []))
        ]
    # Sort: fastest completions first, then highest progress
    runs.sort(
        key=lambda r: (
            0 if r.get("completed") else 1,
            r.get("completion_frames") if r.get("completed") and r.get("completion_frames") is not None else 10**9,
            -float(r.get("max_progress_pct", 0.0)),
            -float(r.get("created_at", 0.0)),
        )
    )
    return runs


def make_replay_from_actions(
    run_id: str,
    actions: list[int] | bytes,
    **kwargs: Any,
) -> ReplayData:
    total = len(actions)
    return ReplayData(
        run_id=run_id,
        inputs_rle=rle_encode(actions),
        total_frames=total,
        frame0_seconds=total / float(PHYSICS_HZ),
        **kwargs,
    )
