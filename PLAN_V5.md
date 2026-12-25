# ALTTCO TAS v5 — Implementation Plan

## 1. Goals & Core Philosophy

- **Strictly 100% pure from-scratch AI** & **strict read-only `ALTTCO/`** (`421` files passing `verify_alttco_untouched()`).
- **Full checkpoint backwards compatibility** from v3/v4 `checkpoints/latest.pt` (`snapshot_version = 3`, `bfs_version = 3`).
- **Execution timing:** Implement and verify after the active 8-hour overnight session (`train_74e4cf`) finishes.

---

## 2. Workstream 1 — True CPU-Proportional Scaling on Live Core Rescale & Quiet Mode

### Problem Observed in v4
- Live-rescaling `14 → 6` workers cut RAM cleanly in half (`4.65 GB → 2.18 GB`) and lowered FPS (`~9,500 → ~6,700`), but `job_cpu_cores` remained `~9.4–11.4c` because:
  1. PyTorch's CPU thread pool (`torch.set_num_threads`) stayed uncapped across all host cores during PPO/RND updates and inference.
  2. Each headless Godot worker process spawns multiple internal engine/worker threads, so 6 busy Godot workers + uncapped PyTorch threads still saturated ~10 cores.

### Planned Changes

1. **Dynamic PyTorch CPU thread cap — `src/alttco/trainer.py`**
   - Add a helper `_apply_cpu_thread_budget(target_cores: int)` called both at training startup and immediately after every live `resize_workers()` event:
     - Dynamically set `torch.set_num_threads(...)` proportionally to `target_cores` (e.g., `1` thread when `target_cores <= 2`, `2` threads for `3–6` cores, `4` threads for `7–10` cores, `min(6, target_cores)` for `11+` cores) so PyTorch matmuls don't spike across all 15 cores when scaled down.

2. **Bound per-worker Godot threads — `src/alttco/ipc.py`**
   - Limit headless Godot worker internal threading (e.g. via Godot CLI / thread-pool cap where supported without hurting determinism parity) so `N` Godot workers stay tightly bounded near `~N` total CPU cores.
   - Verify zero regression on the 3,600-frame determinism parity test (`tests/test_determinism.py`) and confirm `Quiet (6)` drops `job_cpu_cores` cleanly to `~5–6c` (and `1–2` cores drops to `~1–2c`) on the Dashboard CPU Usage chart.

---

## 3. Verification & Acceptance Criteria

- [ ] **Read-only integrity:** `verify_alttco_untouched()` reports `True` (`421` files).
- [ ] **True CPU core drop on live rescale:** Switching `14 → 6` (or `14 → 2`) mid-training measurably reduces BOTH `job_cpu_cores` and `rss_gb` in `metrics.jsonl` and on the Dashboard CPU Usage SVG chart.
- [ ] **Zero determinism regression:** 3,600-frame determinism parity test and all pytest suites pass with 100% `tmp_path` isolation.
