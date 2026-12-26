"""ALTTCO TAS command-line interface (`alttco`)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from .benchmark import run_benchmark
from .config import DEFAULT_MAX_RAM_GB, DEFAULT_PRESET, RENDERS_DIR
from .level_inspector import inspect_and_save
from .polisher import polish_replay
from .renderer import record_human_run, render_ghosts, render_montage, render_single, watch_replay
from .sync import sync_game_project, verify_alttco_untouched
from .trainer import train_stage1

app = typer.Typer(name="alttco", help="ALTTCO TAS — ML Speedrunner, Glitch Hunter & Video Renderer.")
render_app = typer.Typer(help="Render 1080p60 MP4 videos with synced audio via Godot + ffmpeg.")
app.add_typer(render_app, name="render")

console = Console()


@app.command("inspect")
def cmd_inspect() -> None:
    """Parse ALTTCO level geometry, all 5 SpecialTiles, and build 2D BFS distance-to-goal map."""
    sync_game_project(force=False)
    info, _ = inspect_and_save()
    t = Table(title="ALTTCO Level Inspection")
    t.add_column("Property", style="cyan")
    t.add_column("Value", style="green")
    t.add_row("Terrain solid cells", str(info["terrain_count"]))
    t.add_row("Total SpecialTiles", str(info["special_count"]))
    for k, v in info["special_counts"].items():
        t.add_row(f"  • {k}", str(v))
    t.add_row("Spawn", f"({info['spawn']['x']}, {info['spawn']['y']})")
    t.add_row("Goal center", f"({info['goal']['cx']:.1f}, {info['goal']['cy']:.1f})")
    t.add_row("Grid size", f"{info['grid']['width']}×{info['grid']['height']} cells")
    t.add_row("Reachable cells", str(info["grid"]["reachable_cells"]))
    t.add_row("Spawn BFS distance", f"{info['grid']['spawn_dist_px']:.1f} px")
    console.print(t)
    ok, diff = verify_alttco_untouched()
    if ok:
        console.print(f"[green]Read-only check passed:[/] ALTTCO/ untouched ({diff['file_count']} files).")
    else:
        console.print(f"[red]Read-only check failed:[/] {diff}")
        raise typer.Exit(1)


@app.command("benchmark")
def cmd_benchmark(
    preset: str = typer.Option(DEFAULT_PRESET, help="Core preset: max|balanced|quiet"),
    cores: Optional[int] = typer.Option(None, help="Explicit CPU core override"),
    workers: Optional[int] = typer.Option(None, help="Workers to spawn during benchmark"),
) -> None:
    """Run ~5s M5 Pro benchmark comparing CPU vs Hybrid vs Full MPS."""
    run_benchmark(preset=preset, cores=cores, workers_override=workers)


@app.command("train")
def cmd_train(
    preset: str = typer.Option(DEFAULT_PRESET, help="Core preset: max(14)|balanced(10)|quiet(6)"),
    cores: Optional[int] = typer.Option(None, help="Explicit CPU core count"),
    agents_per_worker: Optional[int] = typer.Option(None, help="SubViewport agents per Godot worker"),
    device: str = typer.Option("auto", help="Compute mode: auto|cpu|hybrid|mps"),
    total_steps: int = typer.Option(50_000, help="Total physics frames (0 = unlimited)"),
    max_iterations: Optional[int] = typer.Option(None, help="Max PPO iterations this session"),
    max_runtime_min: Optional[float] = typer.Option(None, help="Max wall-clock runtime in minutes"),
    stop_on_first_completion: bool = typer.Option(False, help="Stop on first verified completion"),
    target_pb_seconds: Optional[float] = typer.Option(None, help="Stop once completion <= target seconds"),
    patience_iters: Optional[int] = typer.Option(None, help="Stop after N iterations with no PB gain"),
    until_stopped: bool = typer.Option(False, help="Ignore default step cap (run until stop condition or Ctrl+C)"),
    rollout_len: int = typer.Option(64, help="Rollout steps per PPO iteration"),
    episode_max_frames: int = typer.Option(4800, help="Max physics frames per Frame-0 episode (80s)"),
    action_repeat: int = typer.Option(2, help="Initial action repeat (unlocks 1 on completion)"),
    frontier_prob: float = typer.Option(0.50, help="Go-Explore frontier reset probability"),
    max_ram_gb: float = typer.Option(DEFAULT_MAX_RAM_GB, help="Soft RAM ceiling in GB"),
    resume: Optional[str] = typer.Option(None, help="Resume checkpoint path or 'latest'"),
    mode: str = typer.Option("standard", "--mode", help="Training mode: standard|speedrun"),
    speedrun_fresh_archive: bool = typer.Option(
        True,
        "--speedrun-fresh-archive/--speedrun-keep-archive",
        help="In speedrun mode, rebuild archive cleanly from Frame-0 climbs",
    ),
    hidden_dim: Optional[int] = typer.Option(
        None,
        "--hidden-dim",
        help="Policy MLP hidden width (256 or 512 via Net2Net widening)",
    ),
    no_caffeinate: bool = typer.Option(False, help="Disable caffeinate -i sleep guard"),
    seed: int = typer.Option(42, help="RNG seed"),
) -> None:
    """Run Stage 1 parallel PPO + RND curiosity + Go-Explore training."""
    eff_steps: int | None = None if (until_stopped or total_steps <= 0) else total_steps
    summary = train_stage1(
        preset=preset,
        cores=cores,
        agents_per_worker=agents_per_worker,
        device=device,
        total_steps=eff_steps,
        max_iterations=max_iterations,
        max_runtime_min=max_runtime_min,
        stop_on_first_completion=stop_on_first_completion,
        target_pb_seconds=target_pb_seconds,
        patience_iters=patience_iters,
        rollout_len=rollout_len,
        episode_max_frames=episode_max_frames,
        action_repeat=action_repeat,
        frontier_prob=frontier_prob,
        max_ram_gb=max_ram_gb,
        resume=resume,
        no_caffeinate=no_caffeinate,
        seed=seed,
        training_mode=mode,
        speedrun_fresh_archive=speedrun_fresh_archive,
        hidden_dim=hidden_dim,
    )
    console.print("[bold green]Training complete:[/]", summary)


@app.command("polish")
def cmd_polish(
    replay: Optional[Path] = typer.Option(None, help="Seed replay JSON (defaults to best in runs/index.json)"),
    generations: int = typer.Option(20, help="Max evolutionary generations (0 = unlimited)"),
    max_runtime_min: Optional[float] = typer.Option(None, help="Max wall-clock runtime in minutes"),
    patience_gens: Optional[int] = typer.Option(None, help="Stop after N generations with no improvement"),
    target_seconds: Optional[float] = typer.Option(None, help="Stop once completion <= target seconds"),
    population: int = typer.Option(24, help="Mutated candidates per generation"),
    preset: str = typer.Option(DEFAULT_PRESET, help="Core preset: max|balanced|quiet"),
    cores: Optional[int] = typer.Option(None, help="Explicit CPU core override"),
    agents_per_worker: int = typer.Option(4, help="SubViewport agents per Godot worker"),
    segment_polish: bool = typer.Option(
        True,
        "--segment-polish/--no-segment-polish",
        help="Run save-state per-segment TAS polishing + archive prefix injection",
    ),
    no_caffeinate: bool = typer.Option(False, help="Disable caffeinate -i sleep guard"),
    seed: int = typer.Option(123, help="RNG seed"),
) -> None:
    """Run Stage 2 1-frame Evolutionary TAS Polisher with clean 1-player verification."""
    summary = polish_replay(
        replay_path=replay,
        generations=generations,
        max_runtime_min=max_runtime_min,
        patience_gens=patience_gens,
        target_seconds=target_seconds,
        population=population,
        preset=preset,
        cores=cores,
        agents_per_worker=agents_per_worker,
        no_caffeinate=no_caffeinate,
        seed=seed,
        segment_polish=segment_polish,
    )
    console.print("[bold green]Polish complete:[/]", summary)


@app.command("record-human")
def cmd_record_human(
    out: Optional[Path] = typer.Option(None, "-o", "--out", help="Output replay JSON path"),
) -> None:
    """Record a human run strictly for ghost-race comparison (never used in training)."""
    saved = record_human_run(output_path=out)
    console.print(f"[green]Human recorder exited. Replay path:[/] {saved}")


@app.command("watch")
def cmd_watch(
    replay: Path = typer.Argument(..., help="Replay JSON file to watch in Godot"),
    hud: bool = typer.Option(True, "--hud/--no-hud", help="Show/hide AI/TAS HUD overlay"),
    ghost: list[Path] = typer.Option([], "--ghost", help="Optional ghost replay JSON(s)"),
) -> None:
    """Watch a replay live in Godot (with optional HUD and translucent ghosts)."""
    proc = watch_replay(replay, hud=hud, ghost_paths=ghost or None)
    console.print(f"[cyan]Launched Godot viewer (pid={proc.pid})[/]")


@render_app.command("single")
def cmd_render_single(
    replay: Path = typer.Argument(..., help="Replay JSON file"),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output MP4 path"),
    hud: bool = typer.Option(True, "--hud/--no-hud", help="Toggle AI/TAS HUD overlay"),
    label: str = typer.Option("", help="HUD label override"),
    extra_frames: int = typer.Option(60, help="Frames to hold after completion"),
    max_frames: int = typer.Option(0, help="Optional cap on rendered frames (0 = full)"),
    speed: float = typer.Option(1.0, "--speed", help="Playback speed multiplier (0.25 to 8.0)"),
) -> None:
    """Render a single replay to 1080p60 MP4 with synced audio."""
    info = render_single(
        replay_path=replay,
        output_mp4=output,
        hud=hud,
        label=label,
        extra_frames=extra_frames,
        max_frames=max_frames,
        playback_speed=speed,
    )
    console.print("[bold green]Rendered single MP4:[/]", info)


@render_app.command("montage")
def cmd_render_montage(
    replays: Optional[list[Path]] = typer.Argument(None, help="Replay JSON files in progression order"),
    output: Path = typer.Option(RENDERS_DIR / "montage.mp4", "-o", "--output", help="Output MP4 path"),
    hud: bool = typer.Option(True, "--hud/--no-hud", help="Toggle AI/TAS HUD overlay"),
    max_frames_per_clip: int = typer.Option(0, help="Optional cap per clip"),
    auto_progression: bool = typer.Option(False, help="Auto-select chronological PB progression from runs/index.json"),
    speed: float = typer.Option(1.0, "--speed", help="Playback speed multiplier (0.25 to 8.0)"),
) -> None:
    """Render a Progression Montage concatenating multiple replays to 1080p60 MP4."""
    from .config import RUNS_DIR, RUNS_INDEX_PATH
    from .replay import load_index

    chosen: list[Path] = list(replays or [])
    if auto_progression or not chosen:
        idx = load_index(RUNS_INDEX_PATH)
        all_runs = sorted(idx.get("runs", []), key=lambda r: float(r.get("created_at", 0.0)))
        prio_tags = {"pb_progress", "first_completion", "pb_fastest", "polished", "final_run"}
        picks = [r for r in all_runs if set(r.get("tags", [])) & prio_tags]
        if not picks:
            picks = all_runs
        # Sample up to 8 evenly spaced chronological progression clips
        if len(picks) > 8:
            step = (len(picks) - 1) / 7.0
            picks = [picks[round(i * step)] for i in range(8)]
        chosen = [RUNS_DIR / Path(r["file"]).name for r in picks if (RUNS_DIR / Path(r["file"]).name).exists()]
        console.print(f"[cyan]Auto-selected {len(chosen)} progression clips for montage.[/]")

    if not chosen:
        console.print("[red]No replays available to build montage.[/]")
        raise typer.Exit(1)

    console.print(f"[cyan]Rendering montage ({len(chosen)} clips) -> {output}...[/]")
    info = render_montage(
        replay_paths=chosen,
        output_mp4=output,
        hud=hud,
        max_frames_per_clip=max_frames_per_clip,
        playback_speed=speed,
    )
    console.print("[bold green]Rendered montage MP4:[/]", info)


@render_app.command("ghosts")
def cmd_render_ghosts(
    lead: Path = typer.Argument(..., help="Lead replay JSON (camera + audio)"),
    ghosts: list[Path] = typer.Argument(..., help="2-50 ghost replay JSONs"),
    output: Path = typer.Option(RENDERS_DIR / "ghost_race.mp4", "-o", "--output", help="Output MP4 path"),
    hud: bool = typer.Option(True, "--hud/--no-hud", help="Toggle AI/TAS HUD overlay"),
    max_frames: int = typer.Option(0, help="Optional cap on rendered frames"),
    speed: float = typer.Option(1.0, "--speed", help="Playback speed multiplier (0.25 to 8.0)"),
) -> None:
    """Render a Ghost-Swarm / Race 1080p60 MP4 with synced audio."""
    info = render_ghosts(
        lead_replay=lead,
        ghost_replays=ghosts,
        output_mp4=output,
        hud=hud,
        max_frames=max_frames,
        playback_speed=speed,
    )
    console.print("[bold green]Rendered ghost race MP4:[/]", info)


@app.command("dashboard")
def cmd_dashboard(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Launch the local FastAPI Web Dashboard."""
    console.print(f"[bold cyan]Starting ALTTCO TAS Dashboard at http://{host}:{port}[/]")
    uvicorn.run("alttco.dashboard:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
