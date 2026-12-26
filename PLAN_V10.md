# ALTTCO TAS v10 — Implementation Plan

## 1. Goals & Core Philosophy

- **Strictly 100% pure from-scratch AI** & **strict read-only `ALTTCO/`** (`421` files passing `verify_alttco_untouched()`).
- **Zero regression to Standard Mode (`training_mode="standard"`):** Fresh from-scratch models continue using the exact proven exploration pipeline.
- **Eliminate cohort leakage when a fast wavefront lands inside a band whose older track is `< 18 s` slower** (such as Band 9's `90.19% @ 117.02 s` vs legacy `91.34% @ 133.28 s`), unlocking immediate `~127 s` (`2m 07s`) and sub-2-minute PB cascades.

---

## 2. Live Mid-Session Diagnosis from `v9` (`train_4aa6e1`, at 1h 35m / `it=67,659`, `1.11B` steps)

### What v9 Nailed Immediately
- **Broke straight through the `88.44% → 90%` switchback in 15 minutes (`it=62,514`):** Fast-cohort filtering + 5-tuple directional keys landed Band 9 at **`116.45 s`** (`90.19%` grounded @ **`117.02 s`**) — **`-33.5 s` faster** than v8's `150.53 s` and **`-16.3 s` faster** than the `142.63 s` PB's `90%` split.
- **Broad mid-tower speedups:** Band 7 (`70%`) dropped `96.30 s → 83.40 s` (`-12.9 s`), Band 5 (`50→60%`) surged `50.8% → 58.31% @ 65.93 s`, `75%` split broke under 100s (`100.30 s → 99.07 s`), and Stage 1 already logged **`7,806` wins** with a new verified PB of **`141.68 s` (`8,501f`)**.

### Exact Bottleneck Uncovered in Band 9
1. **Static `18.0 s` `fast_cohort_margin_sec` is too wide for tighter gaps:**
   - With Band 9's fastest grounded cell at `117.02 s` and the old `142.63 s` PB's Band 9 cells at `132.48–133.63 s` (`+15.5 s` to `+16.6 s` slower), `117.02 + 18.0 = 135.02 s` let all those slower `133.3 s` cells slip right inside the fast cohort.
   - Once the single grounded fast cell (`90.19% @ 117.02 s`, `is_frozen=True`) hit `1,802` visits, stagnation visit decay (`1 / visits`) shifted Band 9's restores back to the `133.3 s` cells — producing thousands of `141.68 s` wins instead of pushing `117.02 s` across `90% → 100%` for a `~127.7 s` PB.
2. **Isolated single-cell frozen landings & intra-band backoff limit:**
   - When the fastest landing in band `b` is a single frozen cell (`is_frozen=True`), `1 / visits` decay without a fast-tier floor starves it against slower peers.
   - Approach-backoff currently only searches inside band `b` (`lead_prog - 4.0% .. -1.0%`) instead of reaching across the `b - 1` band boundary (e.g., `86.2%–89.9% @ 110–116.8 s`) so agents can re-jump the boundary unfrozen and with varied timing.

---

## 3. Workstream 1 — Adaptive Tight Fast-Cohort Margin & Cross-Boundary Backoff (`src/alttco/env.py`)

1. **Adaptive Tight Cohort Margin:**
   - Replace fixed `fast_cohort_margin_sec = 18.0` with a tight default **`10.0 s`**, or adaptive `max(6.0, min(10.0, gap_sec * 0.40))` when `gap_sec > 0` — matching real single-band sprint durations (`5–10 s`) while cleanly excluding `15–18 s` slower legacy tracks like `133.3 s` vs `117.0 s`.
   - Apply the same tight cohort margin in both `GoExploreArchive.sample(speedrun_mode=True)` and `GoExploreArchive.wavefront_fast_lead()`.
2. **Cross-Boundary Approach-Backoff:**
   - When `wavefront_stagnant_iters >= 400` and the active band's fast cohort has `< 3` grounded cells (or `lead_prog - b * 10 < 2.0%`, e.g., right at `90.19%`), allow the 25% approach-backoff pool to reach into the **top of band `b - 1`'s fast cohort** (`lead_prog - 4.0% .. lead_prog - 0.5%`, e.g., `86.2%–89.9% @ 110–116.8 s`) so agents can re-jump the band boundary unfrozen and with varied entry timing.

---

## 4. Workstream 2 — Housekeeping & Version Bump (`src/alttco/trainer.py`, `src/alttco/dashboard.py`, `src/alttco/static/dashboard.html`)

- Update startup console banner string in `trainer.py` (`Dedicated Speedrun Mode (v10 Wavefront)` instead of stale `v8 Wavefront`).
- Bump Dashboard service version to `"10.0.0"` / `v10`.

---

## 4.5 Workstream 3 — Stage 2 Polisher Unfrozen Loop Detection & Denser Big-Loop Sweep (`src/alttco/polisher.py`)

1. **Relax `freeze_time_left` check when unfrozen (`detect_stall_loops()`):**
   - Only enforce `abs(ft1 - ft2) <= 2.0` when `is_frozen` is `True`; when `not is_frozen`, match any revisit within `pos_tol` regardless of freeze countdown delta — uncovering previously hidden loops (`8.07 s` at `16.7–24.8 s`, `5.03 s`, `3.23 s`, `3.13 s`, `2.57 s`, `2.27 s`) in the `127.33 s` PB.
2. **Denser Seam Grid in `build_big_loop_sweep_candidates()`:**
   - Focus the Gen-0 Big-Loop Sweep on the top 3 longest loops (`>= 90` frames) with a denser 21-offset seam grid (`0, ±2, ±4, ±6` and diagonals, capped at `max_candidates=60`) so seams requiring `±4..6` frames (like Gen 28's `-11.82 s` cut) get excised reliably on Gen 0.

---

## 5. Post-Session Findings from `train_4aa6e1` + `polish_823bbd` (Final)

- [x] **Stage 1 (`train_4aa6e1`, 120.0 min):** `it 61,562 → 69,108` (`+7,546` iters, `+108.2M` steps → `1.131B` total), `15,087` median FPS, `7.11c` median CPU, `3.01–6.54 GB` RAM, `10,655` completions. Stage 1 PB reached `141.63 s` (`8,498f`), `90%→100%` cut to `9.63 s`, `75%` broke under 100s (`99.07 s`), Band 9 fastest `116.45 s`.
- [x] **Stage 2 (`polish_823bbd`, 60 gens / `227.9 s`, `21` PB improvements):** **`141.63 s → 127.33 s`** (`2m 07.33s`, `7,640f`, **`-14.30 s`** in polish / **`-15.30 s`** total session) via Gen 28 `-11.82 s` (`709f`, `68.5%` stall), Gen 48 `-1.97 s` (`118f`), and `-1.51 s` micro-trim.
- [x] **Remaining gaps toward sub-1-minute:** `25→30%` (`+16.1 s`, archive already at `28.65% @ 15.05 s`), `46.8%→60%` (`13.10 s` stall + `+20.0 s` Band 5→6 gap), and `70→80%` (`+21.5 s` segment).

---

## 6. Verification & Acceptance Criteria

- [ ] **Read-only integrity:** `verify_alttco_untouched()` reports `True` (`421` files).
- [ ] **Tight adaptive cohort blocks `+15 s` legacy leaks:** Unit test replicating Band 9 (`90.19% @ 117.0 s` vs `91.34% @ 133.3 s`) verifying `0%` of samples leak to `133.3 s` even when `117.0 s` has `2,000` visits, and `wavefront_fast_lead(9)` reports `90.19% @ 117.0 s`.
- [ ] **Cross-boundary approach-backoff:** Unit test verifying a stalled Band 9 entry (`90.19% @ 117.0 s`) backs off into Band 8's fast top (`87%–89.9% @ 111–116.8 s`) during stagnation.
- [ ] **Unfrozen loop detection & dense sweep:** Unit test verifying an unfrozen revisit loop with `|Δfreeze_time_left| = 6.0` is detected while a frozen revisit with `|Δft| = 6.0` is still rejected, and `build_big_loop_sweep_candidates()` generates `>= 15` deduplicated offset candidates for a long loop.
- [ ] **Dashboard v10 & full isolated pytest suite:** `/api/health` returns `"10.0.0"`, 3,600-frame determinism parity and full isolated `pytest` suite pass with zero live-state mutation.
