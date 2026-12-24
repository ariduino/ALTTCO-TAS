# ALTTCO TAS — ML Speedrunner, Glitch Hunter & Video Renderer Plan

> **Target environment**: Godot **4.7.2** (`/Applications/Godot.app/Contents/MacOS/Godot`) on **Apple M5 Pro (15 cores, 24 GB RAM)** with Homebrew (`/opt/homebrew/bin/brew`) & `uv` (`~/.local/bin/uv`).
> **Read-only rule**: `ALTTCO/` is treated as **100% read-only**. Sync `ALTTCO/` into a generated working directory (`work/game_ml/`) and apply all harness overlays there so original game files are never modified.

---

## 1. Agreed Requirements & Rules

| Area | Decision |
|---|---|
| **Target Game** | Godot 4.7.2 2D platformer (`ALTTCO/scenes/level.tscn`), single continuous vertical level, no scene transitions; static terrain + 5 active special tile types. |
| **Core Mechanics** | Temporary freeze timer (`15s` warm → `5s` frozen, thaws on timer or fireplace; no permanent death—worst penalty is falling); frozen player slides continuously at `100 px/s` bouncing off walls; water blocks freeze solid for `4s`, cloud blocks poof non-solid for `1.5s`, freezer blocks freeze instantly, springs launch at `-400 px/s` with `1s` cooldown. |
| **Input & TAS Rules** | **Full TAS rules**: 3 binary buttons (`"left"`, `"right"`, `"jump"` with variable jump height) → all **8 raw combinations** allowed (including simultaneous `left + right` for potential SOCD glitches), up to **1-frame (60 Hz)** precision, all glitches/skips legal. |
| **Training Purity** | **100% from scratch** (zero human gameplay used in training). Optional human-run recorder (`alttco record-human`) strictly for benchmark / ghost-race comparisons in videos. |
| **Specialization** | **Level-specific specialist** observing normalized `(x, y)` coordinates, velocity, freeze/warmth timers, nearby special tiles, and local collision/BFS features for maximum speed and glitch discovery. |
| **Compute & Execution** | **100% local** on Apple M5 Pro: Godot 4 C++ physics + Python 3.12 / PyTorch / NumPy (`uv`); multiprocessing defaulting to **14/15 cores** with presets (`Max: 14`, `Balanced: 10`, `Quiet: 6`); multi-agent per Godot worker via isolated `SubViewport(own_world_2d=true)` + clean 1-player replay verification; auto-benchmarked CPU vs. Hybrid vs. M5 GPU (`mps`); `caffeinate -i` sleep guard & ~16 GB RAM ceiling. |
| **Video & UI** | Godot `--write-movie` + Homebrew `ffmpeg` → **1080p @ 60fps H.264/AAC MP4** with synced in-game audio (Single, Progression Montage, Ghost-Swarm Race + toggleable AI/TAS HUD); Fast CLI (`alttco`) + lightweight local FastAPI Web Dashboard; pause/resume checkpointing. |

---

## 2. Inspected Godot Project Details (`ALTTCO/`)

### 2.1 Verified Scene, Display & Input Map
- **Project**: `ALTTCO/project.godot` (Godot 4.6 compatibility; runs on `/Applications/Godot.app/Contents/MacOS/Godot` v4.7.2).
- **Playable level**: `res://scenes/level.tscn` (bypass `res://scenes/main_menu.tscn` in train/replay/record modes).
- **Viewport**: `960×540`, `canvas_items` stretch, `default_texture_filter=0` (crisp nearest-neighbor pixel art — scales cleanly **2×** to **1920×1080 @ 60fps**).
- **Input actions**: `"left"`, `"right"`, `"jump"` (plus `"pause"` — never press `"pause"` during TAS).
- **Player spawn**: `Player` (`CharacterBody2D`, `res://scenes/player.tscn`) at `Vector2(-65, -3)`. `Camera2D` limits: `left=-304, right=224, bottom=200`, `zoom=Vector2(3, 3)`.
- **Goal**: `GameEnd` (`Area2D`, `scripts/game_end.gd`) at `Vector2(0.988007, -2941.56)`, collision box local `(9.01199, -23.438)` size `20×58` (world `y ≈ -2965`, ~3,000px vertical climb). Entering calls `player.game_over()` (`can_move = false`), `SpeedrunTimer.game_end()`, plays 7s `"flag"` animation, then changes scene to `main_menu.tscn`.

### 2.2 Exact Player Physics (`ALTTCO/scripts/player.gd`)
- `MOVE_SPEED = 120.0`, `JUMP_POWER = -300.0`, `GRAVITY = 1000.0`, `TERMINAL_VEL = 500.0`, `JUMP_RELEASE_FACTOR = 0.1`
- `FREEZE_SLIDE_SPEED = 100.0` (while frozen, bounces off walls via `is_on_wall() -> slide_dir *= -1`)
- `UNFROZEN_TIME = 15.0` s, `FROZEN_TIME = 5.0` s (driven by `$FreezeTimer`)
- `JUMP_BUFFER_TIME = 0.1` s, `COYOTE_TIME = 0.1` s
- **Speedrun Timer Nuance (`scripts/speedrun_timer.gd`)**: The in-game `SpeedrunTimer` only starts once `Input.is_anything_pressed()` is true. To prevent the AI from exploiting idle waiting before the first button press, TAS speed optimization minimizes **total physics frames from frame 0** (while also logging the in-game `SpeedrunTimer` value in replay metadata).

### 2.3 Active Special Tiles (`level.tscn` → `SpecialTiles` `TileMapLayer`, 8×8 grid)
(`spike.tscn` and `moving_platform.tscn` exist in `scenes/` but are unused in `level.tscn`.)
1. **`water_block.tscn` (scene 2)**: Starts non-solid (`StaticBody2D.collision_layer = 0`). Touching its 20×20 `Area2D` while `player.is_frozen` plays `"freeze"` (4.0s), setting `collision_layer = 1` on its 8×8 `StaticBody2D` (stays solid for 4s even after player thaws).
2. **`fireplace.tscn` (scene 3)**: 48×48 `Area2D`. Entering calls `fireplace_entered()` (thaws immediately + stops `FreezeTimer`); exiting calls `fireplace_left()` (starts `15.0s` `UNFROZEN_TIME`).
3. **`freezer_block.tscn` (scene 4)**: 3.75px-radius circle `Area2D`. Instantly calls `player.freeze()` if unfrozen.
4. **`cloud_block.tscn` (scene 5)**: Starts solid (`collision_layer = 1`). Touching its 20×20 `Area2D` while `player.is_frozen` plays `"poof"`, turning it non-solid for 1.5s.
5. **`spring.tscn` (scene 6)**: 8×8 `Area2D`. Sets `body.velocity.y = -400` (`SPRING_POWER`) and sets `collision_mask = 0` for 1.0s via `"bjoing"` animation. Works even while frozen.

### 2.4 Critical Determinism & Multi-Agent Isolation Design
1. **Per-Agent `World2D` Isolation**: Because `WaterBlock`, `CloudBlock`, and `Spring` mutate their own `StaticBody2D.collision_layer` / `Area2D.collision_mask` via `AnimationPlayer`, training agents must not share a single `level.tscn` instance.
   - Inside each headless Godot worker process, pack 4–8 agents into separate `SubViewport` nodes with `own_world_2d = true` and `render_target_update_mode = UPDATE_DISABLED` (each holding its own `level.tscn` clone), driven by a clean per-agent input hook in `work/game_ml/scripts/player.gd` (falling back to global `Input` in replay/verification/human mode).
   - Every saved PB, completion, or anomaly run is **automatically re-verified from frame 0 in a clean single-player Godot run using global `Input`** before being written to `runs/`.
2. **Locked 60 Hz Determinism**: `FreezeTimer` and tile `AnimationPlayer` nodes default to idle-process (`_process`) stepping in Godot 4. Running both headless training/verification and Movie Maker rendering at strict fixed `1/60s` stepping (`--fixed-fps 60` + synchronized `process` & `physics_process` ticks) guarantees bit-for-bit replay parity. Automated tests must assert exact `(x, y, vx, vy, is_frozen)` parity across 3,600 frames between fast headless training mode and 60fps `--write-movie` replay mode.

---

## 3. Component Design

### 3.1 Level Inspector & Auto BFS Distance-to-Goal Map
- Parse `TileMapLayer` + all 5 `SpecialTiles` types + spawn/goal from `level.tscn`.
- Compute a 2D BFS distance-to-goal field backward from `GameEnd` (treating `WaterBlock` and `CloudBlock` as traversable) with smooth Euclidean fallback for out-of-bounds/wall cells so wall-clips or huge skips immediately earn full progress credit with zero missed-checkpoint penalty.
- **Specialist Observation Vector**: normalized `(x, y)`, `(vx, vy)`, facing/slide direction, on-floor/on-wall flags, `is_frozen`, `freeze_timer_remaining`, `coyote_timer`, `jump_buffer_timer`, relative vectors to nearest fires / water blocks / freezer blocks / cloud blocks / springs (with active/cooldown states), BFS gradient, and compact local collision/tile grid or radial raycasts.

### 3.2 Two-Stage Learning Pipeline
- **Stage 1 — Parallel PPO + Curiosity + Go-Explore Archive**:
  - **Rewards**: one-time high-water-mark BFS progress delta `w_prog * (best_dist - cur_dist)`, per-tick time penalty `-w_time`, large speed-scaled completion bonus `base + speed_bonus / seconds`, and curiosity/novelty bonus (count-based `(grid_x, grid_y, is_frozen, speed_bucket)` visitation + RND prediction error).
  - **Go-Explore Frontier Archive**: saves interesting reached states (furthest cells, frozen-on-water landings, extreme velocity spikes, active tile timers); ~70% of workers start from frame 0 at spawn, ~30% reset to sampled frontier states.
  - **Action Granularity Curriculum**: starts at 2–3 frame action repeat, unlocks 1-frame (60 Hz) control once completions begin.
- **Stage 2 — 1-Frame Evolutionary TAS Polisher**:
  - Mutates top winning JSON input timelines directly at 1-frame resolution (segment trims, jump-hold / freeze-timing shifts ±1–5 ticks, local window re-roll around springs/ledges/water blocks) across parallel headless workers, verifying every new PB from frame 0 in single-player mode.

### 3.3 Deterministic JSON Replays & Notable Run / Glitch Curator
- Save replays under `runs/` with compact RLE inputs `[[action_bitmask, frame_count], ...]` plus rich metadata (completion frames, frame-0 seconds, in-game `SpeedrunTimer`, max progress %, peak velocity, freeze count, engine/level hash, tags & anomaly frame timestamps) indexed in `runs/index.json`.
- Auto-curate (deduplicated + capped): `pb_progress`, `first_completion`, `pb_fastest`, `milestone` (spaced iterations), `final_run`, `anomaly_velocity`, `anomaly_clip_oob`, `anomaly_sequence_break`, `anomaly_freeze`, and `novel_route`.

### 3.4 Compute & Long-Run Safeguards (Apple M5 Pro)
- Configurable CPU core count defaulting to **14 / 15 cores** with presets (`max: 14`, `balanced: 10`, `quiet: 6`) selectable via CLI and Web Dashboard.
- Built-in 5-second `alttco benchmark` testing **CPU-only**, **Hybrid** (CPU rollout inference + M5 Metal GPU `mps` PPO updates), and **Full MPS** + optimal agents-per-worker, picking the fastest automatically (`--device auto|cpu|hybrid|mps`).
- Automatically runs `caffeinate -i` during active training, bounds RAM safely under ~16 GB, and auto-prunes old intermediate model checkpoints while preserving all JSON replays.

### 3.5 Video Renderer & Web Dashboard
- **Video Renderer (`alttco render single|montage|ghosts ... [--hud/--no-hud]`)**: Godot 4 `--write-movie` + Homebrew `ffmpeg` → **1080p @ 60fps H.264/AAC MP4** with synced in-game audio.
  - Supports Single-run replay, Progression Montage, and Ghost-Swarm / Race mode (2–50 translucent ghosts, including AI vs. human PB!).
  - Toggleable AI/TAS HUD overlay: live speedrun timer + frame count, run label / iteration # / PB delta, real-time input display (`◄` `►` `JUMP`), speedometer & freeze/warmth bar, and synced Glitch/Anomaly callout badges.
- **CLI (`alttco`)**: `inspect`, `benchmark`, `train`, `polish`, `record-human`, `watch`, `render`, `dashboard`.
- **Local Web Dashboard (`http://localhost:8000`)**: Live training curves, preset/core selector, filterable run browser (`runs/index.json`) with anomaly timestamps & trajectory overlay on the level map, and 1-click Watch / Render buttons.

---

## 4. Implementation & Verification Checklist

1. Install `ffmpeg` via Homebrew and create `uv` Python 3.12 environment (`torch`, `numpy`, `fastapi`, `uvicorn`, `typer`, `rich`, `pytest`, etc.) with installable `alttco` CLI.
2. Build read-only project sync (`ALTTCO/` → `work/game_ml/`) and verify `ALTTCO/` remains completely unmodified.
3. Build Godot training/replay/record harness (`SubViewport(own_world_2d=true)` multi-agent + binary IPC + Go-Explore state snapshot/restore + global-`Input` single-player replayer & `record-human`) and pass a **3,600-frame determinism parity test** between fast headless mode and 60fps Movie Maker mode.
4. Build level inspector & BFS distance-to-goal map generator (`alttco inspect`).
5. Build `alttco benchmark`, Stage 1 parallel PPO + curiosity + Go-Explore trainer (`alttco train`), checkpoint pause/resume, `caffeinate -i` guard, and Notable Run / Glitch Curator (`runs/index.json`).
6. Build Stage 2 1-frame Evolutionary TAS Polisher (`alttco polish`).
7. Build Godot `--write-movie` + `ffmpeg` 1080p60 MP4 renderer (Single, Montage, Ghost Swarm + toggleable HUD) and local FastAPI Web Dashboard (`alttco dashboard`).
8. Run end-to-end verification: determinism test passes, `alttco benchmark` runs, smoke-test Stage 1 training + anomaly detection + Stage 2 polish pass cleanly, dashboard endpoints pass health checks, and a test 1080p60 MP4 with synced audio renders and verifies via `ffprobe`.
