# ALTTCO TAS v9 — Implementation Plan

## 1. Goals & Core Philosophy

- **Strictly 100% pure from-scratch AI** & **strict read-only `ALTTCO/`** (`421` files passing `verify_alttco_untouched()`).
- **Zero regression to Standard Mode (`training_mode="standard"`):** Fresh from-scratch models continue using the exact proven exploration pipeline.
- **Unblock intra-band wavefront stalls and switchback jumps** uncovered during the 2-hour `v8` Wavefront Relay session (`train_e4793b`), cascading the archive's fast sub-2m splits (`25% 11.98s`, `50% 47.95s`, `88.44% 111.73s`) all the way to `100%` and pushing toward low-1-minute times.

---

## 2. Live Mid-Session Diagnosis from `v8` (`train_e4793b`, at 1h 37m / `it=60,164`, `~1B` steps)

### What v8 Validated
- **Wavefront concentration worked immediately:** `50%` split dropped `50.22 s → 47.95 s`, and Band 8 (`80→90%`) pushed the `105.25 s` fast wavefront from `80.15% → 88.02% (111.50 s) → 88.44% (111.73 s)` (`y = -2534`), even reaching `y = -2575.4` (`112.15 s`) — the exact vertical height of the `90.19% @ 150.53 s` platform (`y = -2574.1`).
- **Healthy exploration & pacing:** Wavefront stagnation entropy boost (`ent_coef 0.005 → 0.012`, `entropy ~0.73–0.79`) kept exploration healthy at `~16k FPS` (`7.7c` CPU, `5.0 GB` RAM), with `21` session completions so far.

### The 3 Exact Bottlenecks Uncovered

1. **Legacy-Cell Visit Theft in `by_lead[:4]` (`src/alttco/env.py` — `GoExploreArchive.sample`):**
   - `prune_obsolete_legacy(15.0)` only prunes band `b` cells slower than `fastest[b+1] + 15 s`, so legacy cells sitting just below `fastest[b+1]` survive until `b+1` drops.
   - Inside `sample(speedrun_mode=True)`, `by_lead[:4]` sorts `cand_pool` by `(progress_pct, _pace)` with **no time ceiling**, so all 4 `by_lead` slots go to slow legacy cells at the top of the band across **all three major gaps**:
     - **Band 8 (`80→90%`, `+45.28 s` gap):** `63/172` legacy cells; `by_lead[:4]` wastes roughly half of Band 8 visits (`~1,290–1,404+` each) on 4 legacy `150.07–150.38 s` cells (`89.48%–89.96%`) instead of driving `fast_lead = 88.44% @ 111.73 s`.
     - **Band 5 (`50→60%`, `+37.27 s` gap):** `95/103` legacy cells; `by_lead[:4]` locks onto `59.96% @ 87.80 s` instead of driving `fast_lead = 50.83% @ 49.90 s`.
     - **Band 2 (`20→30%`, `+19.58 s` gap):** `59/186` legacy cells; `by_lead[:4]` locks onto `29.74% @ 28.15 s` instead of driving `fast_lead = 28.65% @ 15.13 s`.
2. **Direction-Blind `cell_key` Traps Switchback Ledges (`src/alttco/env.py` — `GoExploreArchive.cell_key` & `maybe_add`):**
   - `cell_key = (gx, gy, fr, spd_b)` hashes speed magnitude (`hypot(vx, vy) // 150`) without horizontal velocity/facing direction, and `maybe_add` only replaces if `len(action_prefix)` is shorter.
   - On the `88.44%` switchback cloud ledge (`x = -199` to `-209`, `y = -2534`), every fast cell arrived sprinting **left** (`vx = -100` to `-120`). Because turning around to jump **up-right** onto `(-158..-112, -2574)` takes a few extra frames, any stopped/rightward state (`vx >= 0`) on that ledge is rejected as "slower" in the same `(gx, gy, fr, spd_b)` bucket — causing agents restoring at `vx = -120` to repeatedly jump up-left (`x = -239, y = -2575`) away from the platform.
3. **No Stagnation Approach-Backoff or Heavy-Visit Decay:**
   - When a single wavefront cell stalls (`1,500–1,730+` visits at `88.44%`), `1 / sqrt(visits)` still concentrates restores on the exact stalled high-momentum snapshot instead of backing off `1%–4%` earlier (`85%–88.0%`) to practice entering the switchback with different approach velocity/timing.

---

## 3. Workstream 1 — Fast-Cohort Wavefront Sampling (`src/alttco/env.py`)

1. **Fast-Cohort Filter in `GoExploreArchive.sample(speedrun_mode=True)`:**
   - Before computing `by_pace` and `by_lead`, filter `cand_pool` to the **Fast Cohort**:
     `len(action_prefix) / PHYSICS_HZ <= band_fastest_sec + fast_cohort_margin_sec` (default `18.0 s`, falling back to full `cand_pool` only if empty).
   - Ensures 100% of `by_pace[:8]` and `by_lead[:4]` restore slots push the true fast wavefront (`88.44% @ 111.73 s`, `50.83% @ 49.90 s`, `28.65% @ 15.13 s`) across every gap instead of feeding obsolete `+20 s..+45 s` legacy cells.
2. **Helper `wavefront_fast_lead(band, margin_sec=18.0)`:**
   - Returns `(lead_prog_pct, lead_time_sec)` for the active band's fast cohort, shared by both sampling logic and live telemetry.

---

## 4. Workstream 2 — Directional Switchback Keys & Stagnation Approach-Backoff (`src/alttco/env.py`, `src/alttco/trainer.py`)

1. **Direction-Aware `cell_key()` (5-tuple, backward-compatible resume):**
   - Extend `cell_key(st)` from `(gx, gy, fr, spd_b)` to `(gx, gy, fr, spd_b, vx_dir)`, where `vx_dir` encodes horizontal motion sign (`-1` if `vx < -15`, `+1` if `vx > 15`, `0` if stopped/turning).
   - Allows left-sprinting, turning/stopped, and right-moving states to coexist on switchback ledges so turning around to jump up-right is never overwritten or rejected as "slower" by an incoming sprint state.
   - On resume from 4-tuple legacy checkpoints (`checkpoints/latest.pt`), seamlessly re-key loaded cells from their stored `cell.state` with zero data loss.
2. **Stagnation Approach-Backoff & Steep Visit Decay:**
   - Pass `wavefront_stagnant_iters` into `GoExploreArchive.sample()`.
   - When `wavefront_stagnant_iters >= 400` in the active wavefront band, allocate **25% of restores** to **approach-backoff cells** (`1.0%–4.0%` behind `fast_lead_prog` inside the same fast cohort) so agents re-enter stalled switchbacks with varied momentum and turnaround timing.
   - For cells with `visits > 500` during stagnation, steepen visit weighting from `1 / sqrt(visits)` to `1 / visits` so fresh turnaround and nearby cells get immediate attempts.

---

## 5. Workstream 3 — Dashboard & Phone Monitor UI Polish + Live Wavefront Telemetry (`src/alttco/trainer.py`, `src/alttco/dashboard.py`, `src/alttco/static/dashboard.html`, `src/alttco/static/monitor.html`)

- **Tower Map Peak Label (`dashboard.html` `drawLevel`, `monitor.html` `drawMap`):**
  - When a verified `100%` completion exists, display `100% Cleared` (or `Peak 100%`) anchored cleanly at/near the goal instead of `Peak 99.1%` (which reflects only the highest non-terminal archive cell before goal touch).
  - Draw the Peak label **after** Spawn & Goal markers and smart-offset it away from the green Goal circle (`#34d399`) so the goal dot never overlaps or obscures the badge text.
  - Add a compact 1-line legend below the Tower Map explaining dot colors (indigo `0–25%`, cyan `25–55%`, gold `55%+`; bright = grounded, dim = mid-air; yellow = spawn, green = goal).
- **Clean Render Playback Speed Dropdown (`dashboard.html` `#rnSpeed`):**
  - Strip all parenthesized captions (`(Ultra Slow-Mo)`, `(Slow-Mo)`, `(Real-Time)`, `(Fast)`, `(2× Speed)`, etc.) so options cleanly read `0.25×`, `0.5×`, `1×`, `1.5×`, `2×`, `3×`, `4×`.
- Log `wavefront_fast_lead_pct` and `wavefront_fast_lead_sec` in `metrics.jsonl`.
- Display intra-band fast-wavefront progress in Dashboard Overview and Phone Monitor (e.g., `Wavefront: 80→90% (+45.3s) · lead 88.4% @ 111.7s`) so real progress inside a band is visible before the `10%` cliff-drop hits.
- Bump Dashboard service version to `"9.0.0"` / `v9`.

---

## 5.5 Workstream 4 — Stage 2 Polisher Big-Loop Optimization (`src/alttco/polisher.py`)

1. **Furthest-Match Loop Detection (`detect_stall_loops()`):**
   - Scan all 9 neighbor buckets (`dbx, dby ∈ {-1, 0, 1}`) and select the **earliest** matching `f1` (longest `f2 - f1` loop) instead of stopping at the first neighbor match.
   - Store up to `12` spaced anchors (`>= 16` frames apart) per bucket so stalls never crowd out later revisits (ensuring falls like the `~13 s` drop at `26–28%` are captured as one clean loop instead of truncated `2 s` fragments).
2. **Duration-Squared Weighting in `_mutate_actions()`:**
   - Weight `stall_excision` loop selection by `(f2 - f1)^2` and widen seam jitter to `d1, d2 ∈ [-8, +8]` so `10+ s` stalls/falls are prioritized ahead of `2 s` micro-loops.
3. **Deterministic Big-Loop Sweep (`build_big_loop_sweep_candidates()` + Gen-0 sweep in `polish_replay()`):**
   - Before random evolution begins, run up to 2 parallel deterministic sweep passes testing the top 6 longest loops (`>= 90` frames) across small seam offset pairs `(d1, d2) ∈ {(0,0), (-3,0), (3,0), (0,-3), (0,3), (-3,-3), (3,3), (-3,3), (3,-3)}`.
   - Verify any winning candidate from Frame 0 via `RunCurator` and refresh `seed_prog_curve` & `loop_candidates` before continuing into the next sweep pass or random evolution.

---

## 6. Post-Session Findings from `train_e4793b` + `polish_03eb3b` (Final)

- [x] **Stage 1 (`train_e4793b`, 120.0 min):** `it 53,425 → 61,561` (`+8,136` iters, `+116.6M` steps → `1.023B` total), `16,096` median FPS, `7.67c` median CPU, `4.56–6.31 GB` RAM, `35` completions. `50%` split dropped `50.22 s → 47.95 s`; Band 8 fast lead reached `88.44% @ 111.73 s` (`64/173` legacy cells in B8, `91/100` in B5, `59/186` in B2).
- [x] **Stage 2 (`polish_03eb3b`, 60 gens / `237.7 s`):** **`161.20 s → 142.63 s`** (`8,558f`, **`-18.57 s`**) via Gen 09 `-16.77 s` (`1,006f` excised at `38.32 s..55.08 s`), Gen 46 `-1.18 s` (`71f` at `115.72 s..116.90 s`), and `-0.62 s` micro-trimming. Resuming automatically drops the Band 6 (`60%`) baseline `86.98 s → 69.92 s` and Band 9 (`90%`) baseline `150.53 s → 131.90 s`.
- [x] **Remaining loops still inside `142.63 s`:** `13.13 s` stall (`46.8%`), `11.93 s` stall (`68.5%`), `11.17 s` loop (`49.7%`), and `~13 s` fall (`26–28%`) — targeted directly by Workstream 4.

---

## 7. Verification & Acceptance Criteria

- [ ] **Read-only integrity:** `verify_alttco_untouched()` reports `True` (`421` files).
- [ ] **Fast-cohort sampling:** Unit test proving slow legacy cells (e.g., `150.3 s` in Band 8) receive `0%` of `by_lead` samples when a fast cohort exists (`88.44% @ 111.73 s`).
- [ ] **Directional switchback `cell_key` & backward-compatible resume:** Unit test verifying `-1 / 0 / +1` `vx_dir` buckets coexist on the same tile ledge, and loading a legacy 4-tuple archive seamlessly re-keys all cells from `cell.state` with zero loss.
- [ ] **Stagnation approach-backoff & visit decay:** Unit test verifying `>= 400` stagnant iters shifts ~25% of restores to `1%–4%` behind `fast_lead_prog` and steepens weighting for cells with `visits > 500`.
- [ ] **Dashboard v9 & Phone Monitor telemetry:** `/api/health` returns `"9.0.0"`, `metrics.jsonl` records `wavefront_fast_lead_pct` / `wavefront_fast_lead_sec`, and both Overview and `/monitor` render the intra-band lead readout (with LAN read-only 403 guard intact).
- [ ] **Tower Map & Render Speed UI polish:** Tower Map shows `100%` cleanly when cleared with zero overlap against the green goal circle plus a compact dot legend; `#rnSpeed` dropdown displays clean numeric labels (`0.25×`–`4×`) without parenthesized captions.
- [ ] **Stage 2 big-loop polisher:** Furthest-match `detect_stall_loops()` captures long overlapping loops instead of truncating at the first neighbor hit, `_mutate_actions()` weights loops by `duration^2`, and `build_big_loop_sweep_candidates()` produces deduplicated Gen-0 sweep candidates across seam offsets.
- [ ] **Zero determinism regression:** 3,600-frame determinism parity test and full isolated `pytest` suite pass with zero live-state mutation.
