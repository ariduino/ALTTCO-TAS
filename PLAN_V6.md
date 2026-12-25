# ALTTCO TAS v6 — Implementation Plan

## 1. Goals & Core Philosophy

- **Strictly 100% pure from-scratch AI** & **strict read-only `ALTTCO/`** (`421` files passing `verify_alttco_untouched()`).
- **Full checkpoint backwards compatibility** from v3/v4/v5 `checkpoints/latest.pt` (`snapshot_version = 3`, `bfs_version = 4`).
- **Break the lockstep ping-pong throughput ceiling** (pushing CPU utilization from `~5.5/15` cores to `~10–12/15` cores and FPS from `~21k` toward `35k–50k+ FPS`) while upgrading **Speedrun Optimization Mode**, **Stage 2 Polisher speed**, **milestone checkpoint safety**, and **live bottleneck observability**.

---

## 2. Workstream 1 — Vectorized `GodotVecEnv.step()`, Higher Agents/Worker & Expanded Benchmark

### Root Cause Observed in v5
- After v5's `worker_pool/max_threads=1` made each Godot worker 3.3× faster, profiling live training (`14×8` agents) showed Python spending `44%` of 1 core serially while all 14 Godot workers averaged only `37%` CPU each (`63%` idle waiting on Python & PPO updates) and RAM sat at `4.15 / 16 GB`.

### Changes

1. **Vectorized `GodotVecEnv.step()` — `src/alttco/env.py`**
   - Replace per-agent scalar BFS (`query_dist_and_grad`), `is_solid`, speed, anomaly, progress %, and high-water-mark updates with single-pass NumPy array operations (`query_dist_batch`, vectorized `solid` lookup, vectorized `hypot`/`maximum`/`minimum`).
   - Track exact per-step Godot IPC wall time (`self.last_godot_ipc_s`) separately from Python overhead for live bottleneck telemetry.

2. **Auto-scaled PPO minibatch size — `src/alttco/trainer.py`**
   - Add `compute_minibatch_size(batch_n: int) -> int` (`512` up to `7,168`, `1024` for `7,169..16,384`, `2048` above `16,384`, clamped to `batch_n`) so scaling `agents_per_worker` from `8 → 16` or `24` keeps gradient update density balanced without over-fragmenting minibatches.

3. **Expanded Auto-Benchmark & UI Selector — `src/alttco/benchmark.py`, `src/alttco/static/dashboard.html`**
   - Expand `run_benchmark()` candidates to test `agents_per_worker` in `[8, 12, 16, 24]` on `cpu` and `hybrid` (CPU rollout + Apple Silicon MPS training).
   - Expand Dashboard `Agents / Worker` dropdown (`trApw`) to include `4, 6, 8, 12, 16, 24`.

---

## 3. Workstream 2 — 1-Iteration Async PPO + Rollout Pipeline

### Design (`src/alttco/trainer.py`)
- Always keep distinct `model_roll` (rollout policy) and `model_train` (optimizer target) instances when `async_ppo=True` (default `True`).
- At the end of rollout `k`, submit RND intrinsic error + GAE + 3-epoch clipped PPO + RND predictor backprop to a dedicated single-worker `ppo_exec = ThreadPoolExecutor(max_workers=1)`.
- Immediately begin collecting rollout `k+1` on `model_roll` while `ppo_exec` updates `model_train` in parallel (standard PPO clipped importance ratio `exp(new_logp - old_logp)` handles 1-iteration policy lag cleanly).
- At the end of rollout `k+1` (and before checkpointing, live worker rescale, or exit), join `pending_ppo_fut`, sync `model_roll.load_state_dict(model_train.state_dict())`, and record exact blocked wait time (`t_ppo_wait_s`).

---

## 4. Workstream 3 — Upgraded Speedrun Mode & Fast Early-Abort Stage 2 Polisher

1. **Balanced Speedrun Mode RL Rewards — `src/alttco/env.py`**
   - When `best_completion_frames is not None` (post-100% Speedrun Optimization Mode):
     - Increase per-frame time pressure moderately (`0.001 → 0.004` per simulated frame) so faster routes are clearly preferred without hurting completion reliability.
     - Award a split-pace bonus (`+0.35`) whenever an agent reaches an archived cell at least `15` frames faster than the archived prefix length.
     - Preserve strong PB-beating completion bonuses (`+200 + 2.0 * frames_saved`) and `best_completion_frames + 60` early episode termination.

2. **Fast Early-Abort Stage 2 Evolutionary Polisher — `src/alttco/polisher.py`**
   - Build a per-frame `seed_prog_curve` during seed baseline evaluation.
   - In `_eval_batch_on_worker()`, pass `abort_after_frames` (immediately stop evaluating candidates at `f >= best_completion_frames` when polishing a completed run) and `seed_prog_curve` (every `120` frames, early-abort any candidate trailing the seed progress curve by `> 8.0%`).
   - Cuts wasted simulation frames on dead/falling mutations by **3×–10×** with zero risk of pruning faster shortcuts.

---

## 5. Workstream 4 — Protected Milestone Checkpoints

- In `src/alttco/trainer.py`:
  - Auto-save `checkpoints/ckpt_first_completion.pt` once on the first verified 100% completion.
  - Auto-save `checkpoints/ckpt_best_pb.pt` whenever verified PB progress improves by `>= 2.0%` (pre-completion) or `best_completion_frames` improves (post-completion).
  - `_prune_checkpoints()` strictly prunes only `ckpt_it*.pt`, guaranteeing milestone checkpoints are never deleted.

---

## 6. Workstream 5 — Live Bottleneck Breakdown Telemetry & Dashboard v6

- Persist `godot_pct`, `py_pct`, `ppo_pct`, and `agents_per_worker` in `checkpoints/metrics.jsonl` every iteration.
- Display compact live timing breakdown directly in the **Physics FPS chart legend** (e.g., `FPS 38,420 · Godot 74% · Py 16% · PPO 10%`) and topbar FPS pill tooltip, preserving the clean 2×3 6-chart Overview grid.
- Bump Dashboard service version to `"6.0.0"` and UI badge to `v6`.

---

## 7. Workstream 6 — Read-Only Phone / LAN Monitor (`/monitor`)

- Host the Dashboard on `0.0.0.0:8000` so any phone/tablet on the same Wi-Fi network can view live progress at `http://<mac-lan-ip>:8000/monitor` (or `http://<mac-lan-ip>:8000/`).
- **Strict LAN read-only enforcement (`src/alttco/dashboard.py`):**
  - Middleware inspects `request.client.host`: loopback clients (`127.0.0.1`, `::1`, `localhost`, `testclient`) retain full Control Center access.
  - Non-loopback LAN clients are **blocked (`403 Forbidden`)** on all non-GET/HEAD endpoints (`POST`, `PUT`, `PATCH`, `DELETE`) and automatically served the read-only `/monitor` page at `/`.
  - `/api/health` includes `lan_monitor_url` so the Mac Dashboard can display the exact Wi-Fi URL.
- **Mobile-first read-only page (`src/alttco/static/monitor.html`):**
  - Zero control buttons (cannot start, stop, kill, rescale, delete, or render).
  - Refreshes automatically every **60 seconds** (with countdown + manual Refresh button) to stay lightweight on phone battery.
  - Shows active job status, Stop-Goal progress bar & ETA, Verified PB, Frontier Peak, Fastest Win, FPS + Godot/Py/PPO breakdown, Archive Cells, Entropy, CPU, RAM, inline SVG charts, HiDPI Tower Map, and top runs.

---

## 8. Verification & Acceptance Criteria

- [ ] **Read-only integrity:** `verify_alttco_untouched()` reports `True` (`421` files).
- [ ] **Vectorized `env.step()` parity & timing:** `env.last_godot_ipc_s > 0`, vectorized BFS/solid/reward math matches scalar behavior, and Speedrun Mode split-pace bonus triggers cleanly.
- [ ] **Async PPO pipeline & minibatch scaling:** `async_ppo=True` runs end-to-end with live rescale, clean shutdown, exact `godot_pct`/`py_pct`/`ppo_pct` summing to `~100%`, and `compute_minibatch_size()` scales cleanly.
- [ ] **Protected milestone checkpoints:** `ckpt_first_completion.pt` and `ckpt_best_pb.pt` survive `_prune_checkpoints()`.
- [ ] **Stage 2 Polisher early-abort:** Candidates trailing the seed progress curve or exceeding `abort_after_frames` terminate early (`frames_evaluated < max_len`).
- [ ] **LAN read-only monitor:** `/monitor` renders cleanly with 60s refresh and zero controls; non-loopback `POST`/`DELETE` requests return `403 Forbidden` and non-loopback `GET /` serves the read-only monitor.
- [ ] **Zero determinism regression:** 3,600-frame determinism parity test and full isolated `pytest` suite pass with zero live-state mutation.
