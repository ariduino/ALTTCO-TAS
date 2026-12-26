"""ALTTCO TAS v12 tests: unfrozen lead protection, cyclic Train<->Polish chaining, Dashboard v12."""

from __future__ import annotations

import threading
import time
from typing import Any

from fastapi.testclient import TestClient

from alttco.dashboard import app
from alttco.env import ArchiveCell, GoExploreArchive
from alttco.job_manager import JobManager, _resume_cli_args_for_next_cycle
from alttco.sync import verify_alttco_untouched


def _mk_cell(
    idx: int,
    progress_pct: float,
    prefix_sec: float,
    *,
    is_frozen: bool,
    visits: int,
    on_floor: bool = True,
) -> ArchiveCell:
    return ArchiveCell(
        key=(idx, 0, 1 if is_frozen else 0, 0, 1),
        blob=b"b",
        action_prefix=b"\x00" * int(round(prefix_sec * 60.0)),
        best_dist_px=max(0.0, 1000.0 - progress_pct * 10.0),
        progress_pct=progress_pct,
        visits=visits,
        score=1.0,
        state={"on_floor": on_floor, "is_frozen": is_frozen},
        verified_frame0=True,
    )


def test_v12_unfrozen_lead_protection_escapes_frozen_dead_end() -> None:
    arch = GoExploreArchive(max_cells=256, seed=7)
    # 4 frozen cliff-slider lead cells at 28.15-28.65% with heavy visits (6000)
    frozen_leads = [
        _mk_cell(1, 28.65, 15.05, is_frozen=True, visits=6000),
        _mk_cell(2, 28.48, 15.20, is_frozen=True, visits=6000),
        _mk_cell(3, 28.31, 15.35, is_frozen=True, visits=6000),
        _mk_cell(4, 28.15, 15.48, is_frozen=True, visits=6000),
    ]
    # Add additional fast-pace frozen cells so by_pace[:8] gets crowded with frozen states
    extra_frozen = [
        _mk_cell(10 + i, 26.8 - i * 0.25, 13.0 + i * 0.05, is_frozen=True, visits=1200)
        for i in range(6)
    ]
    # Two unfrozen shelf states slightly behind the cliff sliders
    unfrozen_cells = [
        _mk_cell(20, 27.92, 14.02, is_frozen=False, visits=1),
        _mk_cell(21, 27.18, 13.78, is_frozen=False, visits=100),
    ]
    for c in frozen_leads + extra_frozen + unfrozen_cells:
        arch.cells[c.key] = c

    unfrozen_hits = 0
    total = 400
    for _ in range(total):
        picked = arch.sample(
            speedrun_mode=True,
            wavefront_band=2,
            runner_up_band=None,
            wavefront_stagnant_iters=500,
            fast_cohort_margin_sec=8.0,
            wavefront_gap_sec=10.0,
        )
        assert picked is not None
        if not picked.state.get("is_frozen"):
            unfrozen_hits += 1

    ratio = unfrozen_hits / float(total)
    assert ratio >= 0.65, f"Expected >=65% unfrozen restores under frozen stagnation, got {ratio:.1%}"


class _FakeProc:
    def __init__(self, rc: int = 0) -> None:
        self.stdout = iter([])
        self._rc = rc
        self.pid = 99999

    def wait(self) -> int:
        return self._rc

    def poll(self) -> int | None:
        return self._rc

    def send_signal(self, sig: int) -> None:
        pass


def test_v12_cyclic_train_polish_helper_and_chaining(monkeypatch: Any) -> None:
    rewritten = _resume_cli_args_for_next_cycle(
        ["train", "--preset", "max", "--speedrun-fresh-archive", "--mode", "speedrun"]
    )
    assert "--speedrun-fresh-archive" not in rewritten
    assert "--speedrun-keep-archive" in rewritten
    assert rewritten[-2:] == ["--resume", "latest"]

    rewritten2 = _resume_cli_args_for_next_cycle(
        ["train", "--resume", "checkpoints/foo.pt", "--speedrun-keep-archive"]
    )
    assert rewritten2.count("--resume") == 1
    idx = rewritten2.index("--resume")
    assert rewritten2[idx + 1] == "latest"

    # Full 2-cycle mock: train 1/2 -> polish 1/2 -> train 2/2 -> polish 2/2 (stops cleanly)
    jm = JobManager()
    launched: list[dict[str, Any]] = []
    done_ev = threading.Event()

    monkeypatch.setattr(jm, "_has_verified_completion", lambda: True)

    def _fake_start(
        kind: str,
        cli_args: list[str],
        label: str = "",
        config: dict[str, Any] | None = None,
        auto_polish: dict[str, Any] | None = None,
        cycle_plan: dict[str, Any] | None = None,
        enforce_lock: bool = True,
    ) -> dict[str, Any]:
        jid = f"{kind}_{len(launched) + 1}"
        job = {
            "job_id": jid,
            "kind": kind,
            "label": label,
            "cli_args": list(cli_args),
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
        with jm._lock:
            jm._jobs[jid] = job
            jm._logs[jid] = jm._logs.get(jid) or __import__("collections").deque(maxlen=200)
            jm._log_totals[jid] = 0
        launched.append(job)
        return dict(job)

    monkeypatch.setattr(jm, "start_job", _fake_start)

    plan1 = {
        "cycle_index": 1,
        "total_cycles": 2,
        "base_label": "Speedrun (max, 14c)",
        "train_cli_args": ["train", "--preset", "max", "--speedrun-fresh-archive"],
        "train_config": {"cycles": 2},
        "auto_polish": {"only_if_completed": True, "generations": 10, "population": 8, "segment_polish": True},
    }
    j1 = _fake_start(
        "train",
        plan1["train_cli_args"],
        label="Speedrun (max, 14c) [Cycle 1/2]",
        auto_polish=plan1["auto_polish"],
        cycle_plan=plan1,
    )
    jm._watch_proc(j1["job_id"], _FakeProc(rc=0), enforce_lock=False)  # type: ignore[arg-type]
    assert len(launched) == 2
    assert launched[1]["kind"] == "polish"
    assert launched[1]["label"] == "Auto-Polish (Cycle 1/2)"
    assert launched[0]["chained_job_id"] == launched[1]["job_id"]

    # Finish polish 1/2 -> triggers train 2/2 with --speedrun-keep-archive & --resume latest
    jm._watch_proc(launched[1]["job_id"], _FakeProc(rc=0), enforce_lock=False)  # type: ignore[arg-type]
    assert len(launched) == 3
    assert launched[2]["kind"] == "train"
    assert launched[2]["label"] == "Speedrun (max, 14c) [Cycle 2/2]"
    assert "--speedrun-keep-archive" in launched[2]["cli_args"]
    assert "--resume" in launched[2]["cli_args"] and "latest" in launched[2]["cli_args"]

    # Finish train 2/2 -> polish 2/2 -> stops cleanly (no cycle 3)
    jm._watch_proc(launched[2]["job_id"], _FakeProc(rc=0), enforce_lock=False)  # type: ignore[arg-type]
    assert len(launched) == 4
    assert launched[3]["label"] == "Auto-Polish (Cycle 2/2)"
    jm._watch_proc(launched[3]["job_id"], _FakeProc(rc=0), enforce_lock=False)  # type: ignore[arg-type]
    assert len(launched) == 4

    # Manual stop must cancel chaining and log "[Cycle sequence stopped]"
    j_stop = _fake_start(
        "train",
        plan1["train_cli_args"],
        label="Speedrun (max, 14c) [Cycle 1/2]",
        auto_polish=plan1["auto_polish"],
        cycle_plan=dict(plan1),
    )
    with jm._lock:
        jm._jobs[j_stop["job_id"]]["manual_stop"] = True
        jm._jobs[j_stop["job_id"]]["status"] = "stopping"
    jm._watch_proc(j_stop["job_id"], _FakeProc(rc=0), enforce_lock=False)  # type: ignore[arg-type]
    assert len(launched) == 5  # no polish or cycle 2 launched
    stop_logs = list(jm._logs[j_stop["job_id"]])
    assert any("[Cycle sequence stopped]" in ln for ln in stop_logs)
    done_ev.set()


def test_v12_dashboard_v12_cycles_and_ro() -> None:
    client = TestClient(app)
    health = client.get("/api/health").json()
    assert health["version"] == "12.0.0"

    dash_html = client.get("/").text
    assert "ALTTCO TAS Control Center v12" in dash_html
    assert "trCycles" in dash_html

    # LAN read-only guard must still block writes
    lan_client = TestClient(app, client=("192.168.1.55", 50000))
    resp = lan_client.post("/api/train/start", json={"cycles": 2})
    assert resp.status_code == 403

    ok_ro, diff = verify_alttco_untouched()
    assert ok_ro, f"ALTTCO/ modified: {diff}"
    assert diff["file_count"] == 421
