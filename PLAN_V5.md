# ALTTCO TAS v5 — Implementation Plan

## 1. Goals & Core Philosophy

- **Strictly 100% pure from-scratch AI** & **strict read-only `ALTTCO/`** (`421` files passing `verify_alttco_untouched()`).
- **Full checkpoint backwards compatibility** from v3/v4 `checkpoints/latest.pt` (`snapshot_version = 3`, `bfs_version = 3` → auto-rescored to `bfs_version = 4` on resume with zero lost archive cells).
- **Eliminate the 84.90% vertical `cloud_block` BFS trap**, **unlock 3× faster physics FPS with true linear CPU-core scaling**, and **keep `runs/index.json` clean during plateaus**.

---

## 2. Workstream 1 — True CPU-Proportional Scaling & Contention Elimination

### Root Cause Observed in v4
- Live-rescaling `14 → 6` workers cut RAM cleanly in half (`4.65 GB → 2.18 GB`), but `job_cpu_cores` stayed pinned at `~9.4–11.4c`.
- Profiling with `ps -M` revealed that each headless Godot 4.7.2 worker spawns **15 unbounded `WorkerThreadPool` threads** (`22` threads/process × `14` workers = `~300` OS threads), burning `~4.27` CPU cores per worker mostly in macOS kernel futex contention (`STIME`) at only `~7,089` FPS/worker.
- Additionally, PyTorch's intra-op CPU thread pool (`torch.set_num_threads`) stayed fixed regardless of the live core target.

### Changes

1. **Bound Godot `WorkerThreadPool` per worker — `src/alttco/sync.py`**
   - Patch `work/game_ml/project.godot` (never `ALTTCO/`) with `[threading]\nworker_pool/max_threads=1` and bump `PROJECT_PATCH_VERSION = 2` in `.tas_sync_meta.json` so existing `work/game_ml/` auto-upgrades cleanly.
   - Micro-benchmark verified: drops per-worker CPU from **`4.27c → 0.94c`** (`~1.0` core/worker = true linear scaling across `1..14` cores) while **increasing single-worker physics throughput 3.3× (`7,089 → 23,447 FPS`)**.

2. **Dynamic PyTorch CPU thread cap — `src/alttco/trainer.py`**
   - Add `compute_torch_num_threads(target_cores: int) -> int` and `_apply_cpu_thread_budget(target_cores: int)` called both at training startup and immediately after every live `resize_workers()` event:
     - `1` thread when `target_cores <= 2`
     - `2` threads when `3 <= target_cores <= 6`
     - `4` threads when `7 <= target_cores <= 10`
     - `min(6, target_cores)` when `target_cores >= 11`

---

## 3. Workstream 2 — BFS v4: Non-Climbable Vertical `cloud_block` Walls

### Root Cause Observed in Overnight Run (`train_74e4cf`)
- In BFS v3 (`src/alttco/level_inspector.py`), `launch_pad[:-1, :] = (standable[1:, :] == 1) & (solid[:-1, :] == 0)` treated every tile of a vertical `cloud_block` wall (`scene_id=5`) as a climbable jump-off ladder.
- The tower has 4 vertical `cloud_block` barrier walls (including 8-tile walls at `x=-80, y=-2328..-2384` and `x=-40, y=-2592..-2640`). BFS v3 scored jumping into the dead-end left wall at `84.90%` — outscoring the real right-side staircase (`y=-2280 → -2344 → -2376 → -2400`) by `+1.7%–2.6%`, causing a 6.5-hour plateau even after the AI had already reached the real right-side `y=-2376 CCC` platform!

### Changes

1. **Exclude vertical `cloud_block` walls from `standable` / `launch_pad` — `src/alttco/level_inspector.py`**
   - Identify vertical `cloud_block` wall tiles (`cloud` cells with a vertical `cloud` neighbor above or below and no horizontal `cloud` neighbor).
   - Remove vertical `cloud_block` wall tiles from `standable` and require `cloud[:-1, :] == 0` for `launch_pad` (while keeping horizontal `cloud_block` ledges and stacked `water_block` pools standable/climbable).
   - Bump `BFS_VERSION = 4`.
   - Verified: spawn remains 100% reachable, existing BFS regressions #1 & #2 pass, and all landmarks from `80% → 100%` become strictly monotonic — immediately promoting the existing grounded right-side `y=-2382` cells to `#1` on resume!

2. **Clean `frontier_peak_prog` reset on BFS upgrade — `src/alttco/trainer.py`**
   - When `bfs_upgraded` is True during checkpoint resume, reset `frontier_peak_prog = env.archive_peak_prog` alongside `best_progress` so stale BFS v3 peak numbers don't linger on the Dashboard.

---

## 4. Workstream 3 — Curator Same-Progress Plateau Deduplication & Dashboard v5

1. **Meaningful improvement threshold for same-progress non-completion replays — `src/alttco/curator.py`**
   - Add `MIN_SAME_PROG_IMPROVE_FRAMES = 30` (0.5 s): for non-PB, non-completion replays sharing the same `(round(progress, 1), route_sig)`, require `eff_len <= prev_best_len - 30` before saving another copy (prevents 10 nearly identical `84.90%` replays differing by 2–10 frames during plateaus).
   - Completions, PBs, first completions, and `force_save=True` (`final_run`) remain completely exempt.

2. **Dashboard v5 version bump — `src/alttco/dashboard.py`, `src/alttco/static/dashboard.html`**
   - Bump service version to `"5.0.0"` and UI title/badge to `v5`.

---

## 5. Verification & Acceptance Criteria

- [ ] **Read-only integrity:** `verify_alttco_untouched()` reports `True` (`421` files).
- [ ] **BFS v4 correctness:** `BFS_VERSION == 4`, spawn reachable, regressions #1, #2, and new #3 (`84.9%` vertical cloud wall vs right-side route) + #4 (`91%` vertical cloud wall) all pass.
- [ ] **True CPU-proportional scaling:** `worker_pool/max_threads=1` present in `work/game_ml/project.godot`, `torch.get_num_threads()` scales with `target_cores` at startup & on live rescale, and live-rescaling `4 → 1` measurably reduces `job_cpu_cores`.
- [ ] **Curator dedup threshold:** Same-progress non-completion run faster by `< 30` frames is deduplicated; faster by `>= 30` frames is kept.
- [ ] **Zero determinism regression:** 3,600-frame determinism parity test and full isolated `pytest` suite pass with zero live-state mutation.
