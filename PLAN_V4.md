# ALTTCO TAS v4 — Implementation Plan

## 1. Goals & Core Philosophy

- **Strictly 100% pure from-scratch AI:** RL training never consumes human gameplay data. Recorded human runs (`alttco record-human`, real-time 1x speed) remain strictly for Ghost Race videos, protected benchmarks (`tag: "human"`), and optional manual polishing in Stage 2.
- **Strict read-only constraint on `ALTTCO/`:** All patches, harness overlays, and generated artifacts stay inside `work/game_ml/`. All `421` files in `ALTTCO/` must continue passing SHA-256 baseline verification via `verify_alttco_untouched()`.
- **Full checkpoint backwards compatibility:** v4 must resume seamlessly from v3 checkpoints (`checkpoints/latest.pt`, `snapshot_version = 3`, `bfs_version = 3`) without discarding the zero-drift Go-Explore archive, visit counts, RND stats, or optimizer states.
- **Execution timing:** Implement, test, and verify v4 **after** active 4-hour training run `train_eb73a8` completes naturally (never disrupting an active run).

---

## 2. Workstream 1 — Live Mid-Training Core Rescaling (Zero Restart)

### Problem Observed in v3
- Switching the topbar core preset (`Max (14)` / `Balanced (10)` / `Quiet (6)`) or explicit core count while training or polishing is running only applies to the *next* job — the user must manually stop and resume to dial down fan noise/CPU or scale back up.

### Planned Changes

1. **Dynamic worker pool resizing — `src/alttco/env.py`**
   - Add `GodotVecEnv.resize_workers(new_num_workers: int, current_obs: np.ndarray | None = None) -> np.ndarray`:
     - **Scale down (e.g. `14 → 6`):** Cleanly closes Godot workers `[new_num_workers:]`, trims per-env tracking arrays (`ep_actions`, `ep_best_dist`, `ep_best_prog`, `ep_frames`, `ep_steps_since_reset`, `ep_frames_since_progress`, `ep_from_frontier`, `ep_max_speed`, `ep_had_anomaly_hint`), and recreates the `ThreadPoolExecutor` while keeping workers `0..new_num_workers-1` (their live episodes, the full Go-Explore archive, visit counts, and RND/PPO state) 100% intact.
     - **Scale up (e.g. `6 → 14`):** Spawns the delta `GodotWorker` processes in parallel (~0.5s), resets their slots (optionally seeding `frontier_prob` of new slots directly onto the Go-Explore frontier), appends their tracking slots, and returns the updated observation array.
   - Guard against invalid values (`1 <= new_num_workers <= CPU_COUNT`) and respawn/IPC errors cleanly.

2. **Iteration-boundary live config watcher — `src/alttco/trainer.py`**
   - Watch `work/dashboard_config.json` `mtime` (and monotonic `updated_at` / `revision` field written by `POST /api/preset`) at the end of each PPO iteration (~every 1.5–3s, negligible overhead).
   - Only trigger a live rescale when `dashboard_config.json` is explicitly modified *after* training started (so an initial explicit `--cores` CLI override isn't clobbered at startup).
   - Call `obs = env.resize_workers(target_workers)` and update `n_workers`, `n_envs`, checkpoint metadata, and `metrics.jsonl` (`workers` field).
   - Log a clear event to stdout / Live Logs: `[Live Rescale] workers 14 -> 6 (112 -> 48 agents)`.

3. **Generation-boundary live core rescaling in Stage 2 — `src/alttco/polisher.py`**
   - Between evolutionary generations, check `work/dashboard_config.json` for live preset/core updates and scale the polisher's `GodotWorker` pool up/down cleanly without losing the current best sequence or generation counter.

4. **Dashboard topbar live-rescale feedback — `src/alttco/dashboard.py` & `src/alttco/static/dashboard.html`**
   - Record `updated_at` timestamp and incrementing `revision` inside `work/dashboard_config.json` whenever `POST /api/preset` is called.
   - Show a crisp toast when switching presets mid-run (e.g., `Switching active training to Quiet (6 cores) on next iteration...`) and sync `trPreset`/`plPreset` + active worker count readout.

---

## 3. Workstream 2 — Live CPU Usage Telemetry & Inline SVG Chart

### Problem Observed in v3
- The topbar shows instantaneous `job_cpu_cores` (`11.6 job / 15`), but `checkpoints/metrics.jsonl` does not persist CPU usage over time, making it impossible to see thermal throttling, worker stalls, or mid-run core rescales on historical charts.

### Planned Changes

1. **Persist live CPU metrics per iteration — `src/alttco/trainer.py`**
   - Track cached `psutil.Process` handles (trainer PID + recursive child Godot worker PIDs, keyed by `(pid, create_time)`) inside `train_stage1` so each iteration records:
     - `job_cpu_cores` (cumulative active CPU cores used by trainer + Godot workers)
     - `host_cpu_pct` (overall host CPU utilization %)
   - Write both fields into every row of `checkpoints/metrics.jsonl` (legacy v2/v3 rows gracefully omit/default without breaking charts).

2. **Crisp inline SVG CPU Usage chart — `src/alttco/static/dashboard.html`**
   - Add a Retina-sharp inline SVG **CPU Usage** chart alongside the existing telemetry charts (offline, zero CDN, bounded height, interactive hover crosshair tooltip, and `30m / 2h / Session / All` window toggle):
     - Primary series: **Job CPU Cores** (`job_cpu_cores`, left Y-axis `0..cpu_count`)
     - Secondary reference line: **Target Workers** (`workers`, subtle dashed step line so mid-run `14 → 6` core rescales are immediately visible!)
     - Optional right Y-axis or tooltip readout: **Host CPU %** (`host_cpu_pct`).
   - Arrange the Overview chart grid cleanly (e.g. compact 3×2 or 2×2 + full-width System Telemetry strip for **CPU Usage & Job RAM**) with zero layout overflow across desktop and narrower viewports.

---

## 4. Workstream 3 — Dashboard v4 Polish & Testing

1. **Topbar & UI polish — `src/alttco/static/dashboard.html`**
   - Keep `min-width` + `tabular-nums` anti-jitter telemetry pills and high-contrast Stop-Goal progress bar tracks.
   - Optionally expose a compact explicit core count control right next to `Max / Balanced / Quiet` in the topbar for fine-grained live scaling (e.g., `1..15` cores).

2. **Comprehensive isolated tests — `tests/test_v4.py`**
   - **Live scale-down & scale-up test:** Start `GodotVecEnv` at `3` workers → resize down to `1` worker → step → resize up to `2` workers → step; verify zero orphan Godot PIDs, intact Go-Explore archive & visit counts, exact action alignment, and clean worker shutdown.
   - **Trainer mid-run rescale test:** Run isolated `train_stage1` and update `dashboard_config.json` mid-run; verify `workers` changes dynamically in `metrics.jsonl` without stopping the run.
   - **CPU metrics persistence & chart API test:** Verify `job_cpu_cores` and `host_cpu_pct` are recorded in isolated `metrics.jsonl` and served cleanly by `/api/metrics?window=...`.
   - **Read-only & live-file isolation:** Verify `verify_alttco_untouched()` (`421` files) and zero modification to live `checkpoints/`, `work/benchmark.json`, or `runs/index.json`.

---

## 5. Verification & Acceptance Criteria

- [ ] **Read-only integrity:** `verify_alttco_untouched()` reports `True` (`421` files, 0 added/removed/modified).
- [ ] **Zero-restart live core rescale:** Switching `Max (14) ↔ Balanced (10) ↔ Quiet (6)` mid-training rescales active Godot workers at the next iteration boundary with zero orphan processes and zero lost archive/optimizer state.
- [ ] **CPU Usage chart:** Live & historical `job_cpu_cores` + `workers` step line render crisply in inline SVG with hover tooltips and `30m / 2h / Session / All` window toggle.
- [ ] **Backwards compatibility:** Resumes seamlessly from v3 `checkpoints/latest.pt` (`snapshot_version = 3`) and renders legacy v2/v3 `metrics.jsonl` rows cleanly alongside new v4 rows.
- [ ] **Full test suite & browser visual check:** All pytest suites (including 3,600-frame determinism parity and new `tests/test_v4.py`) pass with 100% `tmp_path` isolation, and Dashboard v4 passes visual browser QA.
