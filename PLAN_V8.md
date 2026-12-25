# ALTTCO TAS v8 — Implementation Plan

## 1. Goals & Core Philosophy

- **Strictly 100% pure from-scratch AI** & **strict read-only `ALTTCO/`** (`421` files passing `verify_alttco_untouched()`).
- **Zero regression to Standard Mode (`training_mode="standard"`):** Fresh from-scratch models continue using the exact proven exploration pipeline.
- **Break the `2m 41s → ~1m 00s–1m 15s` speedrun barrier** by solving the exact relay-bridging bottleneck uncovered in the 2-hour `v7.1` Speedrun session (`train_3e75a1` + `polish_e6d236`).

---

## 2. Data Diagnosis from `v7.1` 2-Hour Speedrun Session (`train_3e75a1` + `polish_e6d236`)

### What Worked Great
- **Clean execution:** Full 120.0 min (`8,007` iters, `it 45,418 → 53,424`, `+114.8M` steps → `906.1M` total), `666` session wins, `23` verified Stage 1 PBs (`178.13 s → 162.72 s`), followed by clean Auto-Polish (`polish_e6d236`, `60` gens in `256.6 s` → **`161.20 s`** / `2m 41.20s`, `9,672` frames, **`-16.93 s` total**).
- **Stable resources:** `15,493` median 60 Hz FPS (`G82 / P18 / U0%`), `7.8c` median CPU, flat `4.91–7.12 GB` RAM, healthy median entropy `0.466` (low-entropy guard prevented collapse).
- **Huge mid-tower split breakthroughs ALREADY achieved in `checkpoints/latest.pt` (`1,340` cells):**
  - `25%`: `13.03 s → 11.98 s` (`-1.05 s`)
  - `50%`: `77.77 s → 50.22 s` (`-27.55 s`)
  - `75%`: `122.97 s → 100.30 s` (`-22.67 s`)
  - `80–90%` fastest grounded cell in archive: **`105.25 s`** (`xy=(-44, -2294)`, **`-45.2 s` faster** than the winning run's `150.40 s`!)
  - `90% → 100%` segment: crushed from `26.03 s → 10.70 s` (`-15.33 s`).

### The Core Bottleneck Uncovered
- Comparing `checkpoints/latest.pt`'s archive against `polish_pb_fast_it0058_23de1f.json` (`161.20 s`) revealed that **100% of the Stage 1 PB gain came solely from `90% → 100%` (`26.03 s → 10.70 s`)** — **none** of the `-27 s` to `-45 s` early/mid-tower archive improvements bridged across the 4 band discontinuities into `100%`:
  - `20–30%` (`9.53 s`) → `30–40%` (`29.00 s`, **+19.5 s gap**)
  - `40–50%` (`36.90 s`) → `50–60%` (`65.52 s`, **+28.6 s gap**)
  - `50–60%` (`65.52 s`) → `60–70%` (`87.83 s`, **+22.3 s gap**)
  - `80–90%` (`105.25 s`) → `90–100%` (`150.53 s`, **+45.3 s gap**)
- Meanwhile, `polish_pb_fast_it0058_23de1f.json` (`161.20 s`) still contains **2 major falls (`13.2 s` at `27.9%` + `11.4 s` at `50.0%` = `24.6 s`)** and **2 long stalls (`16.6 s` at `68.7%` + `16.5 s` at `44.1%` = `33.1 s`)** because Stage 2's `trim` operator only deletes `1–5` frames at a time.

---

## 3. Workstream 1 — Wavefront Relay Speedrun Mode (`src/alttco/env.py`, `src/alttco/trainer.py`)

1. **Automatic Wavefront Gap Detection (`find_wavefront_band()`):**
   - Compute the fastest grounded prefix time `fastest[b]` in each 10% band (`b = 0..9`) and identify the **active wavefront bottleneck**: the band `b*` with the largest forward time gap `fastest[b+1] - fastest[b]` (e.g., `80→90%` `+45.3 s`, then `40→50%` `+28.6 s`, then `20→30%` `+19.5 s`).
2. **Concentrated Wavefront Sampling (`GoExploreArchive.sample`):**
   - In Dedicated Speedrun Mode, replace flat 10-band dispersion (`~10%` of agents per band) with **Wavefront Relay allocation**:
     - **55% of frontier restores** concentrated directly on the active wavefront band `b*` (pushing its fastest grounded cells—such as `80.15% @ 105.25 s`—straight across the gap into `b*+1`, immediately collapsing `+45 s` jumps one by one).
     - **25% of restores** on the runner-up slowest band / adjacent bridge band.
     - **20% broad 10-band pace sampling** (combined with `~40%` pure Frame-0 Spawn starts so `0→30%` stays sharp).
3. **Generous Speedrun Runway & Obsolete Legacy Pruning:**
   - Raise `frontier_budget_frames` in Speedrun Mode from `2,400` (`40 s`) → `3,600` (`60 s`) so fast `80%` prefixes have plenty of runway to finish `80% → 100%`.
   - Automatically prune stale cells in band `b` whose prefix is `> 15 s` slower than the fastest grounded cell already established in band `b+1` (eliminating obsolete `150 s` legacy cells once a `105 s` wavefront arrives).
4. **Clean Freeze-Puzzle Shaping (`src/alttco/env.py`):**
   - Restrict `w_idle_socd` strictly to **unfrozen SOCD jitter (`act in (3, 7)` and `not is_frozen`)** so Speedrun Mode never penalizes pausing briefly to time a freeze/water/spring puzzle.
5. **Wavefront Stagnation Boost (`src/alttco/trainer.py`):**
   - If the active wavefront gap hasn't shrunk for `300` iters, smoothly boost `ent_coef` (`0.005 → 0.012`) to help the policy explore alternate jump/freeze timings across that specific bridge.

---

## 4. Workstream 2 — Stage 2 Polisher Loop/Stall Excision (`src/alttco/polisher.py`)

1. **Automatic State-Revisit Loop Detection (`detect_stall_loops()`):**
   - During seed baseline evaluation in `polish_replay()`, record lightweight per-frame state tuples `(x, y, on_floor, is_frozen, freeze_time_left)` and detect revisit loop pairs `(f1, f2)` (`f2 - f1 >= 30` frames where `|x1-x2| <= 12 px`, `|y1-y2| <= 12 px`, same `on_floor` & `is_frozen`, and compatible freeze timer — capturing falls like `27.9% → 24.5% → 27.9%` and stalls like `44.1%` & `68.7%`).
2. **`stall_excision` Mutation Operator (`_mutate_actions()`):**
   - Alongside existing 1-frame micro-mutations (`trim`, `shift_edge`, `window_reroll`, `socd_micro`, `dup_frame`), add a `stall_excision` mutation that excises a detected loop `[f1 + d1 : f2 + d2]` (`d1, d2 in [-8, +8]`) in a single mutation, with optional small seam alignment, verified 100% from Frame 0 in single-player Godot.
   - Capable of chopping **`20–50+ seconds`** of falls/stalls out of a winning replay in minutes—and because v7.1+ Speedrun Mode seeds from the fastest verified AI run, those excised times immediately feed back into Stage 1.

---

## 5. Workstream 3 — Dashboard & Phone Monitor Polish-Sync + Wavefront Display

- **Finish PB Sync (`monitor.html`, `dashboard.html`):** Pull the true fastest verified AI completion from `/api/status` (covering BOTH Stage 1 RL and Stage 2 Polished wins) so the `100% Finish` LiveSplit row always reflects Auto-Polish improvements (e.g., `161.20 s` instead of lagging at Stage 1's `162.72 s`).
- **Live Wavefront Indicator:** Log `wavefront_band` and `wavefront_gap_sec` in `metrics.jsonl` and show the active target bridge (e.g., `Wavefront: 80→90% (+45.3s)`) in Dashboard Overview and Phone Monitor.
- Bump Dashboard service version to `"8.0.0"` / `v8`.

---

## 6. Verification & Acceptance Criteria

- [ ] **Read-only integrity:** `verify_alttco_untouched()` reports `True` (`421` files).
- [ ] **Wavefront detection & sampling:** `find_wavefront_band()` accurately identifies the largest inter-band gap, focuses `>= 50%` of frontier samples on it, and logs `wavefront_band`/`wavefront_gap_sec` in `metrics.jsonl`.
- [ ] **Obsolete legacy pruning & clean SOCD shaping:** Stale cells `> 15 s` slower than band `b+1` are pruned cleanly; frozen agents are never penalized by `w_idle_socd`.
- [ ] **Stage 2 `stall_excision` verified:** Synthetic replay containing a 90-frame revisit loop is detected by `detect_stall_loops()` and excised by `_mutate_actions(..., loop_candidates=...)` in a single mutation.
- [ ] **Phone Monitor Polish-Sync & Dashboard v8:** `/api/health` returns `"8.0.0"`, `/monitor` syncs `100% Finish` with fastest verified AI win from `/api/status`, and LAN read-only 403 guard stays intact.
- [ ] **Zero determinism regression:** 3,600-frame determinism parity test and full isolated `pytest` suite pass with zero live-state mutation.
