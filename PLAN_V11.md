# ALTTCO TAS v11 — Implementation Plan

## 1. Goals & Core Philosophy

- **Strictly 100% pure from-scratch AI** & **strict read-only `ALTTCO/`** (`421` files passing `verify_alttco_untouched()`).
- **Zero regression to Standard Mode (`training_mode="standard"`):** Fresh from-scratch models continue using the exact proven exploration pipeline.
- **Preserve all 1.16B+ steps of learned policy & archive knowledge in `checkpoints/latest.pt` (zero reset!)** while unlocking the high-leverage TAS/RL upgrades needed to drive from `~1m 20s–2m 00s` down toward **sub-1-minute (`< 60.0 s`)**:
  1. **Per-Segment Stage 2 TAS Polisher** (~10× faster local optimization + freeze-phase-safe archive prefix injection).
  2. **Net2Net Function-Preserving `256 → 512` Policy Widening** (`4×` MLP capacity with zero policy regression on resume).

---

## 2. Deep Bottleneck Analysis (What Holds the Model Back from `< 60.0 s`)

1. **Global Freeze-Timer Phase Lock:**
   - ALTTCO has **no manual freeze button** — [player.gd](ALTTCO/scripts/player.gd) only reads `left`, `right`, and `jump`. Freezing happens automatically via the global `15 s unfrozen / 5 s frozen` `FreezeTimer` or by touching one of the `180` `freezer_block` tiles.
   - Deleting a large stall (such as the `13.10 s` loop at `41.9–55.0 s` / `46.8%`, where `freeze_time_left` moves `3.8 s → 1.9 s`) shifts the global `FreezeTimer` phase by `1.9 s` for the **entire remaining run**, causing downstream jumps to desync unless a `fireplace` resets the timer or the RL policy takes over from the cut point.
2. **Whole-Run Stage 2 Polishing Overhead (`src/alttco/polisher.py`):**
   - Currently every Stage 2 candidate replays up to `7,600+` frames from Frame 0 (`~127 s`), and a 1-frame mutation early in the run desyncs the entire remaining suffix.
   - Restoring directly to a segment start snapshot (`~600` frames / `10 s`) takes **~10× less compute** per candidate and isolates local jump, ice-slide, and spring timings cleanly.
3. **Compact `2×256` MLP Capacity (`src/alttco/models.py`):**
   - `ActorCritic` is currently a compact `2×256` MLP (`~110k` params) sharing weights across all 10 tower bands. Memorizing frame-exact 60 Hz timings for 10 distinct tower puzzles simultaneously causes cross-band interference.
   - Widening `256 → 512` quadruples hidden capacity (`~330k` params), and **Net2Net** widening mathematically preserves the exact `1.16B+`-step policy output on iteration 0 of resume.
4. **Narrow Local Perception (`src/alttco/level_inspector.py`):**
   - The `66`-dim observation vector encodes only a `5×5` (`40×40 px`) solid tile grid and the **1 single nearest** tile per special type. At `(-50, -707)` near `26%`, a `freezer_block` through the ceiling (`(-52, -764)`) is closer in Euclidean distance than the reachable `freezer_block`s over the water bridge (`(-116, -692)`), partially occluding optimal early-freeze routing. *(Noted as a future Net2Net zero-padded input expansion candidate if needed after v11.)*

---

## 3. Workstream 1 — Per-Segment Stage 2 Polisher + Freeze-Phase-Safe Archive Injection (`src/alttco/polisher.py`, `src/alttco/trainer.py`, `src/alttco/cli.py`, `src/alttco/dashboard.py`)

1. **Segment Decomposition (`extract_segments()`):**
   - Replay the seed run once from Frame 0, recording Godot save-state blobs at 10% progress boundaries (`0%, 10%, 20%, ..., 90%, 100%`) along with exact boundary states `(x, y, vx, vy, on_floor, is_frozen, freeze_time_left)` and per-segment frame budgets (`seg_frames = f_end - f_start`).
2. **Local Save-State Segment Polishing (`polish_segments()`):**
   - Prioritize the **slowest 3–4 segments** (longest `seg_frames`, e.g., `20→30%`, `40→50%`, `50→60%`, `70→80%`).
   - Restore parallel Godot workers directly to `seg_start_blob` (skipping the entire prefix — **~10× faster evaluation**!), mutate only the local segment actions (`trim`, `shift_edge`, `window_reroll`, `socd_micro`, `dup_frame`, `stall_excision`), and score candidates that reach the target exit zone (`progress >= target_pct` and compatible exit state `(x, y, on_floor, is_frozen)` within tolerance) in strictly fewer frames than `seg_frames`.
3. **Dual Payoff (Solves Freeze-Timer Phase Lock!):**
   - **Path A (Full-Run Stitch):** Splice the faster segment back into `base_actions[:f_start] + faster_seg + base_actions[f_end + d:]` across small seam offsets `d ∈ {-4..+4}` and verify **100% from Frame 0** in single-player Godot via `RunCurator` — immediately producing a new Frame-0 verified PB.
   - **Path B (Archive Prefix Injection / Policy-Assisted Rollout):** Whenever a big-loop excision (like `13.10 s` at `46.8%`) or faster segment breaks the downstream suffix *solely* due to `FreezeTimer` phase shift, persist the faster Frame-0 prefix into `work/segment_seeds.json` so Stage 1's Go-Explore archive immediately ingests it on resume (and/or runs a short PPO policy rollout from the cut point to finish the tower under the new freeze phase).
4. **CLI & Dashboard Hook:**
   - Expose optional `--segment-polish` / Dashboard Polisher toggle (enabled by default in Auto-Polish when the seed run is completed).

---

## 4. Workstream 2 — Net2Net Function-Preserving `256 → 512` Policy Widening (`src/alttco/models.py`, `src/alttco/trainer.py`)

1. **Configurable `hidden_dim` & Checkpoint Metadata:**
   - Save `"hidden_dim": int(model.hidden)` in checkpoints (defaulting to `256` when absent in legacy checkpoints) and support `hidden_dim: int = 512` (or `--hidden-dim 512`).
2. **Exact Net2Net Widening (`widen_actor_critic(old_state_dict, new_hidden=512, noise_std=1e-4)`):**
   - `shared.0` (`Linear(obs_dim, 256) → Linear(obs_dim, 512)`): duplicate rows with tiny symmetry-breaking noise (`noise_std=1e-4`).
   - `shared.2` (`Linear(256, 256) → Linear(512, 512)`): duplicate columns scaled by `0.5` (preserving exact pre-activation sums) and duplicate rows with tiny noise.
   - `actor` & `critic` heads (`Linear(256, act_dim/1) → Linear(512, act_dim/1)`): duplicate columns scaled by `0.5` so `forward(obs)` matches the original `256`-unit network to `< 1e-3` max logit/value error before a single gradient step.
   - Cleanly re-initialize Adam optimizer state (`opt_ppo`) when widening while keeping `rnd`, `rnd_rms`, `global_step`, `iteration`, and full Go-Explore archive intact (`RNDModule` stays `256` so curiosity normalization has zero disruption).
3. **Backward Compatibility:**
   - Resuming a `256` checkpoint with `hidden_dim=256` loads identically with optimizer state preserved; resuming with `hidden_dim=512` triggers Net2Net widening automatically and logs exact output parity (`max|Δlogits|`, `max|Δvalue|`).

---

## 5. Dashboard v11 & Controls (`src/alttco/dashboard.py`, `src/alttco/static/dashboard.html`)

- Add a `Policy Width` (`256 (Fast)` / `512 (Net2Net High-Capacity)`) selector in Training Controls and a `Segment Polish` checkbox in Stage 2 Polisher Controls.
- Bump Dashboard service version to `"11.0.0"` / `v11`.

---

## 6. Post-Session Findings from `train_d242ca` + v10 Auto-Polish *(To Be Updated After ~21:27)*

- [ ] Final `train_d242ca` splits, PB, and whether Band 7→8 / Band 5→6 / Band 2→3 broke through.
- [ ] First live results of v10's unfrozen `detect_stall_loops()` + 21-offset Gen-0 Big-Loop Sweep on the `127.32 s` run.
- [ ] Any additional tweaks requested before implementing v11.

---

## 7. Verification & Acceptance Criteria

- [ ] **Read-only integrity:** `verify_alttco_untouched()` reports `True` (`421` files).
- [ ] **Net2Net mathematical parity:** Unit test proving `widen_actor_critic(sd_256, 512, noise_std=0.0)` produces `max|Δlogits| < 1e-5` and `max|Δvalue| < 1e-5` across random observations, and with `noise_std=1e-4` preserves identical `argmax` actions with broken symmetry.
- [ ] **Seamless checkpoint resume:** Unit test verifying a `256`-hidden checkpoint resumes into `512`-hidden `ActorCritic` cleanly while keeping `global_step`, `iteration`, `rnd`, and archive cells intact.
- [ ] **Per-segment Stage 2 polisher & archive injection:** Unit test verifying `extract_segments()` splits a run cleanly, local save-state evaluation runs strictly over segment length (not full run), seam splicing verifies from Frame 0, and unstitchable faster prefixes serialize into `work/segment_seeds.json`.
- [ ] **Dashboard v11 & full isolated pytest suite:** `/api/health` returns `"11.0.0"`, LAN read-only 403 guard intact, 3,600-frame determinism parity and full isolated `pytest` suite pass with zero live-state mutation.
