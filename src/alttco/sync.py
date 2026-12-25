"""Read-only sync from ALTTCO/ into work/game_ml/ with harness overlays.

ALTTCO/ is strictly read-only: this module only reads from ALTTCO/ and writes
all patched scripts, project overrides, and Godot TAS scenes into work/game_ml/.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from .config import (
    ALTTCO_DIR,
    BASELINE_MANIFEST_PATH,
    GAME_ML_DIR,
    GODOT_OVERLAY_DIR,
    WORK_DIR,
)

OVERLAY_META_PATH = GAME_ML_DIR / ".tas_sync_meta.json"
PROJECT_PATCH_VERSION = 2


def compute_dir_manifest(root: Path) -> dict[str, str]:
    """Compute recursive SHA-256 checksums for every file under root."""
    manifest: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            manifest[rel] = h.hexdigest()
    return manifest


def compute_level_hash() -> str:
    """Hash core game files that define physics and level layout."""
    h = hashlib.sha256()
    for rel in ("scenes/level.tscn", "scripts/player.gd", "scripts/game_end.gd", "scripts/speedrun_timer.gd"):
        p = ALTTCO_DIR / rel
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def verify_alttco_untouched(baseline_path: Path = BASELINE_MANIFEST_PATH) -> tuple[bool, dict]:
    """Compare current ALTTCO/ checksums against recorded baseline."""
    current = compute_dir_manifest(ALTTCO_DIR)
    if not baseline_path.exists():
        return False, {"error": f"Baseline manifest not found: {baseline_path}"}
    baseline: dict[str, str] = json.loads(baseline_path.read_text())
    added = sorted(set(current) - set(baseline))
    removed = sorted(set(baseline) - set(current))
    modified = sorted(k for k in (set(current) & set(baseline)) if current[k] != baseline[k])
    ok = not (added or removed or modified)
    return ok, {"added": added, "removed": removed, "modified": modified, "file_count": len(current)}


def _patch_project_godot(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    # Ensure windowed mode (mode=0) instead of fullscreen/maximized (mode=3)
    text = re.sub(r"^window/size/mode=\d+", "window/size/mode=0", text, flags=re.MULTILINE)
    # Disable HiDPI scaling so --resolution 1920x1080 yields exact 1920x1080 framebuffer
    if "window/dpi/allow_hidpi=" in text:
        text = re.sub(
            r"^window/dpi/allow_hidpi=\w+", "window/dpi/allow_hidpi=false", text, flags=re.MULTILINE
        )
    else:
        text = text.replace(
            'window/stretch/mode="canvas_items"',
            'window/stretch/mode="canvas_items"\nwindow/dpi/allow_hidpi=false',
        )
    # Cap Godot's internal WorkerThreadPool to 1 thread per process so N parallel workers
    # scale linearly (~1 CPU core/worker) instead of spawning 15*N contending kernel threads.
    if "worker_pool/max_threads=" in text:
        text = re.sub(
            r"^worker_pool/max_threads=\d+",
            "worker_pool/max_threads=1",
            text,
            flags=re.MULTILINE,
        )
    elif "[threading]" in text:
        text = text.replace("[threading]", "[threading]\nworker_pool/max_threads=1", 1)
    else:
        text = text.rstrip() + "\n\n[threading]\n\nworker_pool/max_threads=1\n"
    path.write_text(text, encoding="utf-8")


def _patch_player_gd(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    if "tas_use_virtual_input" in src:
        return

    # Replace Input.* calls in original player logic FIRST so the helper fallback
    # functions inserted below keep calling the real global Input.* API.
    replacements = [
        ('Input.is_action_just_pressed("jump")', "_tas_just_pressed_jump()"),
        ('Input.is_action_just_released("jump")', "_tas_just_released_jump()"),
        ('Input.get_axis("left", "right")', "_tas_get_axis_lr()"),
    ]
    for old, new in replacements:
        assert old in src, f"Expected `{old}` in player.gd"
        src = src.replace(old, new)

    # Inject virtual input hooks right after `var can_move = true`
    hook_vars = """var can_move = true

# --- TAS overlay hooks (virtual input for multi-agent training only) ---
var tas_use_virtual_input: bool = false
var tas_mask: int = 0
var tas_prev_mask: int = 0
var tas_in_fireplace: bool = false

func _tas_just_pressed_jump() -> bool:
\tif tas_use_virtual_input:
\t\treturn ((tas_mask & 4) != 0) and ((tas_prev_mask & 4) == 0)
\treturn Input.is_action_just_pressed("jump")

func _tas_just_released_jump() -> bool:
\tif tas_use_virtual_input:
\t\treturn ((tas_mask & 4) == 0) and ((tas_prev_mask & 4) != 0)
\treturn Input.is_action_just_released("jump")

func _tas_get_axis_lr() -> float:
\tif tas_use_virtual_input:
\t\tvar l := 1.0 if (tas_mask & 1) != 0 else 0.0
\t\tvar r := 1.0 if (tas_mask & 2) != 0 else 0.0
\t\treturn r - l
\treturn Input.get_axis("left", "right")
# --- end TAS overlay hooks ---"""

    assert "var can_move = true" in src, "Expected `var can_move = true` in player.gd"
    src = src.replace("var can_move = true", hook_vars, 1)

    # Track fireplace state for observation features and guard shutdown timer start
    src = src.replace(
        "func fireplace_entered():\n\tif is_frozen:",
        "func fireplace_entered():\n\ttas_in_fireplace = true\n\tif is_frozen:",
        1,
    )
    src = src.replace(
        "func fireplace_left():\n\tfreeze_timer.start(UNFROZEN_TIME)",
        "func fireplace_left():\n\ttas_in_fireplace = false\n\tif is_inside_tree():\n\t\tfreeze_timer.start(UNFROZEN_TIME)",
        1,
    )

    path.write_text(src, encoding="utf-8")


def _patch_game_end_gd(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    if "tas_completed" in src:
        return
    src = src.replace(
        "@export var timer:Control",
        "@export var timer:Control\nvar tas_completed: bool = false",
        1,
    )
    src = src.replace(
        "\tif body.has_method(\"game_over\"):\n",
        "\tif body.has_method(\"game_over\"):\n\t\ttas_completed = true\n",
        1,
    )
    src = src.replace(
        '\tget_tree().change_scene_to_file("res://scenes/main_menu.tscn")',
        '\tif not get_tree().has_meta("tas_disable_scene_change"):\n\t\tget_tree().change_scene_to_file("res://scenes/main_menu.tscn")',
        1,
    )
    path.write_text(src, encoding="utf-8")


def sync_overlay_only() -> Path:
    """Copy only the Godot TAS overlay scripts/scenes into work/game_ml/tas/."""
    tas_dir = GAME_ML_DIR / "tas"
    tas_dir.mkdir(parents=True, exist_ok=True)
    if GODOT_OVERLAY_DIR.exists():
        for src in sorted(GODOT_OVERLAY_DIR.iterdir()):
            if src.is_file():
                shutil.copy2(src, tas_dir / src.name)
    return tas_dir


def sync_game_project(force: bool = False) -> Path:
    """Mirror ALTTCO/ -> work/game_ml/ (read-only on ALTTCO/) and apply overlays."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    level_hash = compute_level_hash()

    need_full_copy = force or not (GAME_ML_DIR / "project.godot").exists()
    if not need_full_copy and OVERLAY_META_PATH.exists():
        try:
            meta = json.loads(OVERLAY_META_PATH.read_text())
            if meta.get("level_hash") != level_hash or int(meta.get("patch_version", 1)) < PROJECT_PATCH_VERSION:
                need_full_copy = True
        except Exception:
            need_full_copy = True

    if need_full_copy:
        if GAME_ML_DIR.exists():
            shutil.rmtree(GAME_ML_DIR)

        def _ignore(_dir: str, names: list[str]) -> set[str]:
            return {n for n in names if n == ".DS_Store"}

        shutil.copytree(ALTTCO_DIR, GAME_ML_DIR, ignore=_ignore, symlinks=False)
        _patch_project_godot(GAME_ML_DIR / "project.godot")
        _patch_player_gd(GAME_ML_DIR / "scripts" / "player.gd")
        _patch_game_end_gd(GAME_ML_DIR / "scripts" / "game_end.gd")

        OVERLAY_META_PATH.write_text(
            json.dumps(
                {
                    "level_hash": level_hash,
                    "patch_version": PROJECT_PATCH_VERSION,
                    "source": str(ALTTCO_DIR),
                },
                indent=2,
            )
        )

    sync_overlay_only()
    return GAME_ML_DIR
