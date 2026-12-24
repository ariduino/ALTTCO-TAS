# ALTTCO TAS v3 — Implementation Plan

## 1. Goals & Core Philosophy

- **Strictly 100% pure from-scratch AI:** RL training never consumes human gameplay data. Recorded human runs (`alttco record-human`) remain strictly for Ghost Race videos, protected benchmarks (`tag: "human"`), and optional manual polishing in Stage 2.
- **Strict read-only constraint on `ALTTCO/`:** All patches, harness overlays, and generated artifacts stay inside `work/game_ml/`. All `421` files in `ALTTCO/` must continue passing SHA-256 baseline verification via `verify_alttco_untouched()`.
- **Full checkpoint backwards compatibility:** v3 must resume seamlessly from today's v2 checkpoint (`checkpoints/latest.pt` from `train_6b1e3d`), including `model`, `rnd`, `rnd_rms`, optimizer states, `bfs_version`, and Go-Explore archive/visit counts.
- **Execution timing:** Build, test, and verify v3 **after** active training run `train_6b1e3d` finishes naturally (~2:31 PM CST on 2026-12-24).

---

## 2. Workstream 1 — Training Core & Zero-Drift Go-Explore

### Problem Observed in v2
- Chained Go-Explore frontier climbs reached **62.43%+**, while clean Frame-0 replay verification stopped around **30.4%** (`42.04%` curated PB) due to tiny restore drift (e.g., `FreezeTimer` / `CharacterBody2D` / `AnimationPlayer` phase quantization).
- Top archive cells hit the **`7,200`-frame** (`2 × episode_max_frames`) snapshot cap around **58.9%** (`prefix = 7,174–7,198`), blocking new frontier snapshots above ~59% unless a shorter path happened to arrive first.
- Auto-Polish previously chained even when training was manually stopped, and ran even when no 100% completion existed yet.

### Planned Changes

1. **Save-state restore fidelity — `src/alttco/godot_overlay/train_harness.gd`**
   - Tighten snapshot/restore parity for `FreezeTimer` (exact remaining wait/tick alignment), `CharacterBody2D` floor/wall state, and `AnimationPlayer` tick phase on active `water_block`, `cloud_block`, and `spring` nodes.
   - Keep `replay_harness.gd` untouched and verify zero regression on the 3,600-frame determinism parity test (`tests/test_determinism.py`).

2. **Raise archive snapshot prefix cap — `src/alttco/env.py`**
   - Raise the Go-Explore snapshot cap from `max_episode_frames * 2` (`7,200` frames) to **`max_archive_prefix_frames = 36_000`** (`10 min` at 60 Hz; ~36 KB max per cell with `bytes` prefixes).
   - Keep existing replacement rules: prefer `on_floor=True` over mid-air in the same cell key, and shorter `action_prefix` over longer when `on_floor` matches.
   - Expose live frontier peak progress (`archive_peak_prog`) alongside `archive_cells`.

3. **Periodic Frame-0 re-snap & policy evaluation — `src/alttco/trainer.py`**
   - Add periodic Frame-0 verification/re-snapping and clean Frame-0 policy evaluation so chained Go-Explore climbs (`62%+ → 100%`) lock in **100% verified Frame-0 routes** as training progresses.
   - Record `frontier_peak_prog` (in addition to `best_progress` / Verified Frame-0 PB) in `checkpoints/metrics.jsonl`.
   - Maintain seamless resume from existing v2 `checkpoints/latest.pt`.

4. **Smart Auto-Polish gating — `src/alttco/job_manager.py` & `src/alttco/dashboard.py`**
   - Never trigger Auto-Polish on manual **Stop** (`SIGINT`) or **Force Kill** (`SIGKILL`); only allow chaining on natural training completion.
   - Add `only_if_completed: bool = True` default so Auto-Polish only runs when a verified **100% completion** exists (with an opt-in checkbox in the Train tab to allow polishing partial PBs).

---

## 3. Workstream 2 — Dashboard v3 UI & Telemetry

### Problems Observed in v2
- Canvas charts (`320×165`, `320×145`) were stretched via `width: 100%` without HiDPI/Retina scaling or fixed height bounds, making them blurry and oversized.
- Form controls (`Explicit Cores`, `Checkpoint / Resume`) overflowed their grid card due to missing `min-width: 0` and unbounded `<input>`/`<select>` widths.
- No live progress bar or ETA toward the configured stop goal (runtime, iterations, steps, patience, target PB).
- Dashboard displayed only Verified Frame-0 PB (`42.04%`), hiding live Go-Explore Frontier Peak (`62%+`).
- Live `job_cpu_cores` readout in `/api/telemetry` stayed at `0.0`.

### Planned Changes

1. **Compact 2×2 crisp inline SVG chart grid — `src/alttco/static/dashboard.html`**
   - Fully offline, zero CDN dependencies, Retina-sharp vector SVG with bounded fixed height (`~170px`), proper X/Y axis ticks, hover crosshair tooltips, and a time-window selector (`30m / 2h / Session / All`):
     1. **Progress %:** Dual series — **Verified Frame-0 PB** + **Go-Explore Frontier Peak**
     2. **Physics FPS**
     3. **Archive Cells**
     4. **Entropy & Job RAM** *(independent left/right Y-axes)*

2. **Live Tower Map upgrade — `src/alttco/static/dashboard.html` + `src/alttco/dashboard.py`**
   - Upgrade `mapCanvas` to `devicePixelRatio` HiDPI scaling via `ResizeObserver`.
   - Overlay live Go-Explore archive cell dots and a highlighted frontier peak marker on top of the level geometry via a lightweight `/api/archive/points` endpoint (or compact payload in `/api/telemetry`).

3. **Live Stop-Goal progress bar & ETA — `src/alttco/static/dashboard.html` + `src/alttco/job_manager.py`**
   - Render a live progress bar + elapsed time + remaining ETA in both the **persistent top telemetry bar** and the active **Train / Polish** panels for every configured stop rule:
     - `max_runtime_min` (e.g. `34m 12s / 110m (31%) • ~1h 16m left`)
     - `max_iterations` / `generations`
     - `total_steps`
     - `patience_iters` / `patience_gens`
     - `target_pb_seconds` / `stop_on_first_completion`
     - Fallback pill: `Until Manually Stopped` when no numeric limit is set.

4. **Form layout overflow fix & missing Train controls — `src/alttco/static/dashboard.html`**
   - Add `min-width: 0` on all 2-column grid/flex form containers and `width: 100%; max-width: 100%; box-sizing: border-box; text-overflow: ellipsis` on `<input>` and `<select>` across all tabs.
   - Expose an **Agents-per-Worker** selector (`Auto / 4 / 6 / 8 / 10`) in the Train tab.
   - Display both **Verified Frame-0 PB** and **Frontier Peak %** in Overview/Train stat cards and the Recent Iterations table.
   - Add the Auto-Polish `"Only if 100% completion exists"` checkbox (default checked).

5. **Fix live `job_cpu_cores` readout — `src/alttco/job_manager.py`**
   - Cache `psutil.Process` handles for the active job PID and its child Godot worker PIDs so `cpu_percent(interval=None)` reports accurate cumulative cores instead of resetting to `0.0`.

---

## 4. Workstream 3 — Reliability, Diagnostics & Test Isolation

1. **Cross-process file lock on `runs/index.json` — `src/alttco/replay.py` & `src/alttco/curator.py`**
   - Wrap read/modify/write cycles on `runs/index.json` with `fcntl.flock` on a sibling lock file plus atomic temp-file replacement so `record-human`, rendering, and training curation never race.

2. **Godot worker respawn diagnostics — `src/alttco/ipc.py` & `src/alttco/env.py`**
   - Capture and log Godot worker stderr tail, exit code, last IPC command, and elapsed runtime whenever `_respawn_worker()` triggers so rare IPC hangs can be root-caused quickly.

3. **Pytest temp-dir isolation — `tests/`**
   - Isolate `test_dashboard_v2.py`, `test_training_polish.py`, `test_replay_curator.py`, and new `test_v3.py` using `tmp_path` / `monkeypatch` fixtures so running `pytest` never overwrites live `checkpoints/`, `work/benchmark.json`, or `runs/index.json`.

---

## 5. Verification & Acceptance Criteria

- [ ] **Read-only integrity:** `verify_alttco_untouched()` reports `True` (`421` files, 0 added/removed/modified).
- [ ] **Test suite & isolation:** All existing + new v3 pytest tests pass, and live `checkpoints/`, `work/benchmark.json`, and `runs/index.json` are completely untouched before/after running `pytest`.
- [ ] **Determinism parity:** `tests/test_determinism.py` (3,600-frame headless vs Movie Maker) passes, including tightened snapshot/restore parity checks.
- [ ] **Backwards-compatible resume:** Resuming from today's v2 `checkpoints/latest.pt` loads cleanly, restores archive/visit counts/RND stats, and logs both `best_progress` and `frontier_peak_prog`.
- [ ] **Auto-Polish gating:** Manual Stop never spawns Auto-Polish; natural completion skips Auto-Polish when `only_if_completed=true` and 0 completions exist, and chains when a completion exists (or when opted in for partial PBs).
- [ ] **Concurrency safety:** Concurrent updates to `runs/index.json` lose zero entries under lock contention test.
- [ ] **Dashboard v3 visual check:** Browser check confirms crisp compact 2×2 SVG charts with tooltips & time-window toggle, HiDPI Tower Map with live archive dots, zero overflowing inputs across tabs, accurate non-zero `job_cpu_cores`, and live Stop-Goal progress bar + ETA.
