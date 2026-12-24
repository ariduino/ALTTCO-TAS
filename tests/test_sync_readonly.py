"""Verify ALTTCO/ stays 100% read-only across sync and overlay operations."""

from alttco.config import GAME_ML_DIR
from alttco.sync import sync_game_project, verify_alttco_untouched


def test_sync_creates_game_ml_without_touching_alttco():
    game_ml = sync_game_project(force=False)
    assert game_ml == GAME_ML_DIR
    assert (game_ml / "project.godot").exists()
    assert (game_ml / "tas" / "train_harness.gd").exists()
    assert (game_ml / "tas" / "replay_harness.gd").exists()
    assert (game_ml / "tas" / "record_human.gd").exists()
    assert (game_ml / "tas" / "hud_overlay.gd").exists()

    # Check patched hooks exist ONLY in work/game_ml
    p_gd = (game_ml / "scripts" / "player.gd").read_text(encoding="utf-8")
    assert "tas_use_virtual_input" in p_gd
    ge_gd = (game_ml / "scripts" / "game_end.gd").read_text(encoding="utf-8")
    assert "tas_completed" in ge_gd

    ok, diff = verify_alttco_untouched()
    assert ok, f"ALTTCO/ was modified! {diff}"
    assert diff["file_count"] > 100
