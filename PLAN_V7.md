# ALTTCO TAS v7 — Implementation Plan

## 1. Goals & Core Philosophy

- **Strictly 100% pure from-scratch AI** & **strict read-only `ALTTCO/`** (`421` files passing `verify_alttco_untouched()`).
- **Zero regression to Standard From-Scratch Training:** Keep the proven v1–v6 exploration pipeline completely intact as `training_mode="standard"` (the default) so any fresh model trained from scratch follows the exact same exploration → first-completion workflow.
- **Add a Dedicated `Speedrun` Training Mode (`training_mode="speedrun"`)** built specifically to take a completed model (e.g., `~178s` chained exploration win) and systematically strip out legacy wandering across the entire `0% → 100%` tower down toward true TAS / sub-60s times.
- **Reclaim the remaining Godot IPC parallelism gap** identified in v6 (`Godot 90%`, `7.8/15` cores) by parallelizing `snapshot()` / `restore()` / `reset()` across workers.

---

## 2. Workstream 1 — Dedicated `Speedrun` Training Mode (Preserving `Standard` Mode)

### Why This Is Needed (Observed After First Completion at `178.45s`)
- Once the AI beat the tower (`180.05s → 178.45s` in 11 min), inspecting `checkpoints/latest.pt` revealed:
  - `95–100%` archive cells carried `173.4–178.4s` prefixes inherited from slow pre-completion exploration.
  - `85–95%` already had a `131.9s` cell (`-41s` faster!), and `60–75%` had a `90.2s` cell, while `0–60%` cells were pruned out of checkpoint exports by high-progress-first retention.
  - Sampling mostly near `95–100%` shaves 1–10 frames off the final 5 seconds, whereas replacing the early/mid-tower `0% → 85%` prefix unlocks **30–120+ second** cliff drops.

### Planned Changes

1. **Explicit `training_mode` selector (`"standard"` | `"speedrun"`)**
   - **`src/alttco/trainer.py`**: Add `training_mode: str = "standard"` parameter to `train_stage1(...)`, persisted in checkpoints and `metrics.jsonl`.
   - **`src/alttco/cli.py`**: Add `--mode standard|speedrun` option to `alttco train`.
   - **`src/alttco/dashboard.py` & `src/alttco/static/dashboard.html`**: Add a `Training Mode` selector in the Train tab (`Standard — Explore to 100% (Recommended for new models)` vs `Speedrun — Dedicated Route & Time Optimization`) and show the active mode badge on Dashboard & `/monitor`.
   - **`training_mode="standard"`**: Keeps 100% of current v6 behavior unchanged for fresh models.

2. **Speedrun-Mode Clean Split Rebuilding & Band-Balanced Archive (`src/alttco/env.py`)**
   - **Fresh Frame-0 Split Rebuild vs Fastest-AI Seed Toggle (`speedrun_fresh_archive: bool = True`):**
     - When starting `training_mode="speedrun"` from a completed checkpoint, keep the trained policy weights, RND network, and `best_completion_frames` PB target, and default to clearing legacy slow exploration blobs so the archive is immediately rebuilt from **fast, direct Frame-0 climbs** (`0% → 10% → ... → 100%`) instead of dragging along legacy stalls (like the `88.4 s` spent across 8 stalls in the `178.13 s` first win).
     - Also provide an optional toggle to seed clean split checkpoints from the fastest verified AI run (still 100% pure AI, zero human data).
   - **10-Band Slow-Split-Weighted Pace Sampling (Relay Optimization):**
     - Partition the tower into 10 equal progress bands (`0–10%`, `10–20%`, …, `90–100%`).
     - In Speedrun Mode, `GoExploreArchive.sample()` selects across **all populated bands** prioritizing each band's **fastest-prefix grounded cells**, with extra sampling weight automatically allocated to the **slowest bands** (highest current segment duration `split[b] - split[b-1]`, e.g., `40–50%` at `27.9 s`, `60–70%` at `24.6 s`, `90–100%` at `26.0 s` vs already-fast `0–10%` at `4.2 s`), combined with `~45–50%` pure Frame-0 Spawn starts so early-tower shortcuts continuously cascade up the relay.
   - **Band-Preserving Checkpoint Export (`export_state`):**
     - In Speedrun Mode, reserve checkpoint archive slots evenly across all 10 progress bands (fastest prefix per band) so fast `0–60%` splits are never evicted by `90–100%` cells on save/resume.

3. **5% Split PB Tracking, Sharp Policy (`ent_coef = 0.002`), & Velocity/Action Shaping (`src/alttco/env.py`, `src/alttco/trainer.py`)**
   - Maintain `best_split_frames` at every `5%` tower milestone (`5%, 10%, …, 95%, 100%`).
   - In Speedrun Mode (`action_repeat = 1` from iter 0):
     - Lower `ent_coef` from `0.004 → 0.002` (and `rnd_coef = 0.03`) to eliminate the `17.4%` wasted `L+R` / `L+R+J` SOCD jitter and `12.6 s` of idle hesitation observed in the `178.13 s` win.
     - Award a **Split PB bonus** whenever an agent crosses a `5%` milestone strictly faster than `best_split_frames[band]` (`+2.0 + 0.15 * frames_saved`, capped cleanly for stability).
     - Add subtle **downhill BFS velocity alignment** (`+w_vel * max(0, (vx * grad_x + vy * grad_y) / 120.0)`) and mild idle/SOCD friction to reward crisp, continuous forward movement.
     - Keep balanced per-frame time pressure (`w_time = 0.006–0.008`) and sharp PB-beating completion bonuses (`+200 + 2.0 * frames_saved`), with episode early-cutoff at `best_completion_frames + 60`.

4. **Speedrun-Mode Frame-0 Full-Run Eval & Seed Chaining (`src/alttco/trainer.py`)**
   - Run Frame-0 policy evaluation (`greedy` + `T=0.35`) every `15` iters with horizon `best_completion_frames` so end-to-end Frame-0 climbs immediately seed fast clean split chains into the archive and curate new PBs automatically.

---

## 3. Workstream 2 — Parallelized `snapshot()` / `restore()` / `reset()` Across Workers

### Root Cause Observed in v6 Live Profiling
- Live v6 profiling (`14×16` agents) showed `Godot 88–90% · Py 10–12% · PPO 0%` at only `~7.8 / 15` CPU cores because while `step()` runs in parallel across `self._executor`, Go-Explore `snapshot()`, `restore()`, and `reset()` run sequentially one worker at a time in `src/alttco/env.py`.

### Planned Changes (`src/alttco/env.py`)
- Group `snap_candidates` by `worker_id` and dispatch per-worker snapshot capture concurrently via `self._executor`.
- Dispatch `to_reset_by_worker` (`restore()` + `reset()` per worker) concurrently across `self._executor` (each worker thread handles its own `aids` independently, with deterministic pre-sampled cells/RNG drawn on the main thread before fan-out so reproducibility and thread-safety stay 100% intact!).
- Expected impact: lift steady-state CPU utilization from `~7.8c → ~11–13c` and push steady-state FPS up `+30–50%` at `14×16` agents.

---

## 4. Workstream 3 — Dashboard & Phone Monitor Speedrun Split Telemetry

- Expose `training_mode` and `best_split_frames` (`25% / 50% / 75% / 100%` fastest split times in seconds) in `metrics.jsonl` / `/api/status`.
- Display active mode badge (`STANDARD` vs `SPEEDRUN`) and compact live Split PB chips in the Overview panel ([dashboard.html](file:///Users/ari/Documents/Team%20Diode/TAS/ALTTCO%20TAS/src/alttco/static/dashboard.html)) and Phone Monitor ([monitor.html](file:///Users/ari/Documents/Team%20Diode/TAS/ALTTCO%20TAS/src/alttco/static/monitor.html)).
- Bump Dashboard service version to `"7.0.0"` / `v7`.

---

## 5. Workstream 4 — Video Export Playback Speed Option (`0.25× – 8×`)

- **`src/alttco/renderer.py`:**
  - Add `playback_speed: float = 1.0` (validated in `[0.25, 8.0]`) to `_transcode_avi_to_mp4()`, `render_single()`, `render_ghosts()`, and `render_montage()`.
  - Apply FFmpeg `setpts=PTS/<speed>` with `-r 60` for smooth 60fps output at any speed (slow-motion `0.25×`/`0.5×` for inspecting pixel-perfect jumps/glitches, or fast-forward `1.5×`/`2×`/`3×`/`4×` for long 3-minute runs!).
  - Chain FFmpeg `atempo` audio filter stages (`0.5..2.0` per stage) so audio stays synchronized and pitch-preserved across the entire `0.25×–8×` range.
- **`src/alttco/cli.py`, `src/alttco/dashboard.py`, `src/alttco/static/dashboard.html`:**
  - Add `--speed` flag to `alttco render` / `alttco render-ghosts` / `alttco render-montage`, `playback_speed` field to render API requests, and a clean **Playback Speed** selector (`0.25×`, `0.5×`, `1×`, `1.5×`, `2×`, `3×`, `4×`) in the Dashboard **Render & Videos** tab.

---

## 6. Verification & Acceptance Criteria

- [ ] **Read-only integrity:** `verify_alttco_untouched()` reports `True` (`421` files).
- [ ] **Standard Mode preserved:** `training_mode="standard"` behaves identically to v6 for fresh from-scratch models; existing v3/v4/v5/v6 tests pass unchanged.
- [ ] **Dedicated Speedrun Mode verified:** `training_mode="speedrun"` starts at `action_repeat=1`, `ent_coef=0.002`, rebuilds/samples across all 10 progress bands with slow-band weighting, awards 5% Split PB bonuses + velocity shaping, preserves early-band splits in `export_state()`, and never drops `ckpt_first_completion.pt` / `ckpt_best_pb.pt`.
- [ ] **Parallel `snapshot()`/`restore()`/`reset()` verified:** Zero race conditions, deterministic RNG pre-sampling, clean worker respawn handling, and measurable steady-state FPS gain.
- [ ] **Video playback speed verified:** Exporting a replay at `2.0×` (and `0.5×`) produces a valid 1080p60 MP4 with proportional duration (`~0.5×` / `~2.0×` of `1.0×` duration) and intact audio track.
- [ ] **Zero determinism regression:** 3,600-frame determinism parity test and full isolated `pytest` suite pass with zero live-state mutation.
