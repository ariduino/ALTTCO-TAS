# ALTTCO TAS v12 Plan

## Context & Overnight Results (`v11.1`)

- **Overnight session:** `train_8bf49f` (`8h 52m`, `+490.1M` steps → `1.819B` total, `hidden_dim=512`, `15,274` med FPS, `7.5c` CPU, `4.52–6.40 GB` RAM) followed by auto-polish `polish_34fdc7` (`3m 24s`, `60` gens).
- **Verified PB progression:** `123.88 s → 114.57 s` (Stage 1 broke 2 min at minute 11, `it=83,633`) → **`103.17 s` (`6,190f`, `runs/polish_pb_fast_it0058_09413b.json`)** after Stage 2 per-segment polish (`B3` & `B9` seeds injected to `work/segment_seeds.json`) + loop excision (`-2.18 s`, `-7.60 s`) + micro-trim.
- **Band 5 breakthrough:** `50→60%` improved from `69.45 s → 58.42 s` (`68.15% @ 63.88 s`).
- **Remaining stall loops in `103.17 s` PB:** `8.17 s` (`26.5%`), `3.80 s` (`49.5%`), `3.23 s` (`58.4%`), `2.07 s` (`77.7%`), `2.00 s` (`46.6%`), `2.00 s` (`91.3%`).

## Root Cause of the 4.5-Hour Band 2 Stall (`28.65% @ 15.05 s`)

- Frame-0 verification confirmed `0.0 px` drift: all 4 top-progress cells in Band 2 (`28.65%..28.15%`, `x=+85..+129, y=-750.1`) are **`is_frozen = True` (`ft = 4.1–4.6 s`)** sliding right at `vx = +100` off the `y = -744` shelf (`~24,000` wasted restores).
- Immediately behind them sit **unfrozen** cells (`27.92% @ 14.02 s, fr=False, vis=1` and `27.18% @ 13.78 s, fr=False, vis=991`) that were starved by frozen cliff-sliders. Jumping up-left from the unfrozen shelf bypasses the `8.17 s` water freeze wait (`~-12.5 s` potential).
- Furthermore, running one 8.5h marathon delayed Stage 2 loop excision until the end, even though Stage 1 hit `114.57 s` at minute 11 and Stage 2 cut `-11.4 s` in 3.5 minutes.

## Workstream 1 — Unfrozen Lead Protection & Frozen Dead-End Escape (`src/alttco/env.py`)

Inside `GoExploreArchive.sample(..., speedrun_mode=True)`:

1. **Wider unfrozen-first stagnation approach-backoff:** When `wavefront_stagnant_iters >= 400`, `chosen_band == wavefront_band`, and `rng.random() < 0.25`:
   - Widen intra-band backoff window from `[lead - 4.0, lead - 1.0]` to **`[lead - 5.0, lead - 0.5]`**.
   - If any unfrozen cell exists in `backoff`, sort with `(0 if not c.state.get("is_frozen") else 1, -c.progress_pct, c.visits)` so unfrozen approach states come first.
2. **Dedicated unfrozen lead slots:** Replace `by_lead[:4]` with:
   - `unfrozen_lead[:3]` from non-frozen cells in `active_pool` (excluding `seen_k`).
   - `by_lead[:2]` from all cells in `active_pool` (excluding `seen_k`).
   - `top_k = by_pace + unfrozen_lead + by_lead`.
3. **Aggressive frozen-stagnation penalty:** When `wavefront_stagnant_iters >= 400`, `c.state.get("is_frozen")`, and `c.visits > 300`, multiply `base *= 0.1` (compounding with the existing `1/visits` decay above `500` visits).

## Workstream 2 — Automatic Cyclic Train ↔ Polish Mode

Allow launching `N` consecutive Train → Polish cycles (`1–24`) that feed Stage 2's excisions and segment seeds back into Stage 1 automatically:

1. **`src/alttco/job_manager.py`:**
   - `_resume_cli_args_for_next_cycle(cli_args)` swaps `--speedrun-fresh-archive → --speedrun-keep-archive` and ensures `--resume latest`.
   - `start_job(..., cycle_plan=None)` stores `cycle_plan` on each job.
   - `_watch_proc()` chains `train [i/N] → polish (Cycle i/N) → train [i+1/N]` on natural `rc == 0` exits (or skips straight to `train [i+1/N]` if polish is gated off by `only_if_completed` with no completion yet).
   - Manual stop, force kill, or non-zero exit logs `"[Cycle sequence stopped]"` and halts chaining immediately.
2. **`src/alttco/dashboard.py`:**
   - Bump `version` to `"12.0.0"`.
   - Add `cycles: int = Field(default=1, ge=1, le=24)` to `TrainStartRequest` and construct `cycle_plan` with `[Cycle 1/N]` labeling when `cycles > 1`.
3. **`src/alttco/static/dashboard.html`:**
   - Bump title & brand badge to `v12`.
   - Add `#trCycles` (`Train ↔ Polish Cycles`, `1–24`, default `1`) and pass `cycles` in `btnTrainStart`.
4. **`src/alttco/trainer.py`:**
   - Update Speedrun Mode startup banner to `v12 Wavefront`.

## Acceptance Criteria

- [ ] `PLAN_V12.md` documents the Band 2 frozen dead end and v12 design.
- [ ] Unit test verifies unfrozen cells receive `>= 65%` of restores when Band 2 lead cells are frozen & stagnant (`vis=6000`).
- [ ] Unit test verifies `_resume_cli_args_for_next_cycle`, `train 1/2 → polish 1/2 → train 2/2` chaining, and cancellation on manual stop.
- [ ] Dashboard serves `version == "12.0.0"`, `v12`, `#trCycles`, and keeps LAN read-only (`403` on writes).
- [ ] Full `pytest` suite passes and `ALTTCO/` remains strictly untouched (`421` files).
- [ ] Committed & pushed to `origin/main`; Dashboard v12 restarted; `4 × 1h` cyclic v12 Speedrun session launched and verified live.
