"""Level inspector & 2D BFS/Dijkstra distance-to-goal map generator.

Parses ALTTCO/scenes/level.tscn strictly read-only, extracts solid terrain,
all 5 active SpecialTiles types, player spawn, and GameEnd goal rect, and
computes a smooth distance-to-goal field with Euclidean fallback for OOB/wall
cells so wall-clips and skips earn immediate progress credit.
"""

from __future__ import annotations

import base64
import heapq
import json
import math
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    ALTTCO_DIR,
    LEVEL_INFO_PATH,
    LEVEL_MAP_PATH,
    OBS_DIM,
    SPECIAL_TILE_TYPES,
    TILE_SIZE,
    WORK_DIR,
)

# Scene ID -> canonical ordering used in observation vector
SPECIAL_TYPE_ORDER = [
    "water_block",
    "fireplace",
    "freezer_block",
    "cloud_block",
    "spring",
]
SPECIAL_TYPE_TO_IDX = {name: i for i, name in enumerate(SPECIAL_TYPE_ORDER)}


def _decode_tilemap_data(b64_str: str) -> list[tuple[int, int, int, int]]:
    """Decode Godot 4 TileMapLayer PackedByteArray into (cx, cy, source_id, alt_id)."""
    raw = base64.b64decode(b64_str)
    if len(raw) < 2:
        return []
    _ver = struct.unpack_from("<H", raw, 0)[0]
    count = (len(raw) - 2) // 12
    cells: list[tuple[int, int, int, int]] = []
    for i in range(count):
        cx, cy, src_id, _atlas_x, _atlas_y, alt_id = struct.unpack_from("<hhHHHH", raw, 2 + i * 12)
        cells.append((cx, cy, src_id, alt_id))
    return cells


def _parse_vec2(text: str, pattern: str, default: tuple[float, float]) -> tuple[float, float]:
    m = re.search(pattern, text, re.S)
    if not m:
        return default
    return float(m.group(1)), float(m.group(2))


def parse_level_tscn(level_path: Path | None = None) -> dict[str, Any]:
    """Parse ALTTCO/scenes/level.tscn read-only into structured level data."""
    path = level_path or (ALTTCO_DIR / "scenes" / "level.tscn")
    text = path.read_text(encoding="utf-8")

    # Terrain TileMapLayer
    m_terrain = re.search(
        r'\[node name="TileMapLayer".*?tile_map_data = PackedByteArray\("([^"]+)"\)',
        text,
        re.S,
    )
    if not m_terrain:
        raise ValueError("Could not find TileMapLayer tile_map_data in level.tscn")
    terrain_raw = _decode_tilemap_data(m_terrain.group(1))
    terrain_cells = sorted([(cx, cy) for cx, cy, _src, _alt in terrain_raw])

    # SpecialTiles TileMapLayer
    m_special = re.search(
        r'\[node name="SpecialTiles".*?tile_map_data = PackedByteArray\("([^"]+)"\)',
        text,
        re.S,
    )
    if not m_special:
        raise ValueError("Could not find SpecialTiles tile_map_data in level.tscn")
    special_raw = _decode_tilemap_data(m_special.group(1))

    special_tiles: list[dict[str, Any]] = []
    special_counts: dict[str, int] = {t: 0 for t in SPECIAL_TYPE_ORDER}
    for cx, cy, _src, alt_id in special_raw:
        tname = SPECIAL_TILE_TYPES.get(alt_id)
        if tname is None:
            continue
        wx = (cx + 0.5) * TILE_SIZE
        wy = (cy + 0.5) * TILE_SIZE
        special_tiles.append(
            {
                "type": tname,
                "scene_id": alt_id,
                "cx": cx,
                "cy": cy,
                "x": wx,
                "y": wy,
            }
        )
        special_counts[tname] += 1

    # Deterministic ordering matching Godot's SpecialTiles indexing
    special_tiles.sort(key=lambda t: (t["cx"], t["cy"], t["scene_id"]))
    for idx, t in enumerate(special_tiles):
        t["id"] = idx

    # Player spawn
    spawn_x, spawn_y = _parse_vec2(
        text,
        r'\[node name="Player"[^\]]*\]\s*position = Vector2\(([^,]+),\s*([^)]+)\)',
        (-65.0, -3.0),
    )

    # GameEnd position and CollisionShape2D rect
    ge_x, ge_y = _parse_vec2(
        text,
        r'\[node name="GameEnd"[^\]]*\].*?position = Vector2\(([^,]+),\s*([^)]+)\)',
        (0.988007, -2941.56),
    )
    ge_off_x, ge_off_y = _parse_vec2(
        text,
        r'\[node name="CollisionShape2D" type="CollisionShape2D" parent="GameEnd"\]\s*position = Vector2\(([^,]+),\s*([^)]+)\)',
        (9.01199, -23.438),
    )
    ge_w, ge_h = _parse_vec2(
        text,
        r'\[sub_resource type="RectangleShape2D" id="RectangleShape2D_cuoqd"\]\s*size = Vector2\(([^,]+),\s*([^)]+)\)',
        (20.0, 58.0),
    )
    goal_cx = ge_x + ge_off_x
    goal_cy = ge_y + ge_off_y
    goal_rect = {
        "x_min": goal_cx - ge_w * 0.5,
        "x_max": goal_cx + ge_w * 0.5,
        "y_min": goal_cy - ge_h * 0.5,
        "y_max": goal_cy + ge_h * 0.5,
        "cx": goal_cx,
        "cy": goal_cy,
    }

    # WorldBounds
    wb_left = -304.0
    wb_right = 224.0
    m_wb1 = re.search(
        r'\[node name="CollisionShape2D" type="CollisionShape2D" parent="WorldBounds"\]\s*position = Vector2\(([^,]+),',
        text,
    )
    if m_wb1:
        wb_left = float(m_wb1.group(1))
    m_wb2 = re.search(
        r'\[node name="CollisionShape2D2" type="CollisionShape2D" parent="WorldBounds"\]\s*position = Vector2\(([^,]+),',
        text,
    )
    if m_wb2:
        wb_right = float(m_wb2.group(1))

    return {
        "tile_size": TILE_SIZE,
        "spawn": {"x": spawn_x, "y": spawn_y},
        "goal": goal_rect,
        "world_bounds": {"left": wb_left, "right": wb_right, "bottom": 200.0},
        "terrain_count": len(terrain_cells),
        "terrain_cells": terrain_cells,
        "special_counts": special_counts,
        "special_count": len(special_tiles),
        "special_tiles": special_tiles,
    }


def build_bfs_distance_map(level_data: dict[str, Any]) -> dict[str, Any]:
    """Compute 2D 8-connected Dijkstra distance-to-goal map with Euclidean fallback.

    WaterBlock and CloudBlock (and all other SpecialTiles) remain traversable.
    Solid terrain, unreachable pockets, and OOB regions receive a smooth
    nearest-reachable BFS + Euclidean distance fallback.
    """
    terrain = level_data["terrain_cells"]
    goal = level_data["goal"]
    spawn = level_data["spawn"]

    goal_cxmin = math.floor(goal["x_min"] / TILE_SIZE)
    goal_cxmax = math.floor(goal["x_max"] / TILE_SIZE)
    goal_cymin = math.floor(goal["y_min"] / TILE_SIZE)
    goal_cymax = math.floor(goal["y_max"] / TILE_SIZE)
    spawn_cx = math.floor(spawn["x"] / TILE_SIZE)
    spawn_cy = math.floor(spawn["y"] / TILE_SIZE)

    xs = [c[0] for c in terrain] + [goal_cxmin, goal_cxmax, spawn_cx]
    ys = [c[1] for c in terrain] + [goal_cymin, goal_cymax, spawn_cy]

    pad_x = 2
    pad_y = 6
    min_cx = min(xs) - pad_x
    max_cx = max(xs) + pad_x
    min_cy = min(ys) - pad_y
    max_cy = max(ys) + pad_y

    width = max_cx - min_cx + 1
    height = max_cy - min_cy + 1

    solid = np.zeros((height, width), dtype=np.uint8)
    for cx, cy in terrain:
        solid[cy - min_cy, cx - min_cx] = 1

    # Goal cells are always marked traversable seeds (cost = 0)
    dist = np.full((height, width), np.inf, dtype=np.float32)
    pq: list[tuple[float, int, int]] = []
    for cy in range(goal_cymin, goal_cymax + 1):
        for cx in range(goal_cxmin, goal_cxmax + 1):
            gx, gy = cx - min_cx, cy - min_cy
            if 0 <= gx < width and 0 <= gy < height:
                dist[gy, gx] = 0.0
                heapq.heappush(pq, (0.0, gx, gy))

    # 8-connected Dijkstra backward from GameEnd (no corner-cutting through two solids)
    sqrt2 = math.sqrt(2.0)
    neighbors = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, sqrt2),
        (-1, 1, sqrt2),
        (1, -1, sqrt2),
        (-1, -1, sqrt2),
    ]
    while pq:
        d, x, y = heapq.heappop(pq)
        if d > dist[y, x]:
            continue
        for dx, dy, w in neighbors:
            nx, ny = x + dx, y + dy
            if nx < 0 or nx >= width or ny < 0 or ny >= height:
                continue
            if solid[ny, nx]:
                continue
            if dx != 0 and dy != 0:
                if solid[y, nx] and solid[ny, x]:
                    continue
            nd = d + w
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                heapq.heappush(pq, (nd, nx, ny))

    reachable_mask = np.isfinite(dist)

    # Smooth Euclidean fallback for solid / unreachable cells:
    # nearest reachable cell (in pixel distance / TILE_SIZE) + that cell's BFS dist
    nearest_bfs = np.full((height, width), np.inf, dtype=np.float32)
    src_x = np.full((height, width), -1, dtype=np.int32)
    src_y = np.full((height, width), -1, dtype=np.int32)

    ry, rx = np.nonzero(reachable_mask)
    if len(rx) > 0:
        nearest_bfs[ry, rx] = dist[ry, rx]
        src_x[ry, rx] = rx
        src_y[ry, rx] = ry
        # Fast multi-source chamfer/BFS propagation for nearest reachable coords
        fb_pq: list[tuple[float, int, int]] = []
        # Seed only boundary reachable cells (adjacent to unreachable) for speed
        unreach_pad = np.pad(~reachable_mask, 1, mode="constant", constant_values=True)
        boundary = reachable_mask & (
            unreach_pad[:-2, 1:-1]
            | unreach_pad[2:, 1:-1]
            | unreach_pad[1:-1, :-2]
            | unreach_pad[1:-1, 2:]
        )
        by, bx = np.nonzero(boundary)
        for y0, x0 in zip(by.tolist(), bx.tolist()):
            heapq.heappush(fb_pq, (float(dist[y0, x0]), x0, y0))

        # Propagate total smooth cost (bfs_at_source + euclidean_to_source)
        # Keep separate best euclidean distance to guarantee smoothness
        best_euc = np.full((height, width), np.inf, dtype=np.float32)
        best_euc[ry, rx] = 0.0
        fb_pq2: list[tuple[float, int, int]] = []
        for y0, x0 in zip(by.tolist(), bx.tolist()):
            heapq.heappush(fb_pq2, (0.0, x0, y0))

        while fb_pq2:
            ed, x, y = heapq.heappop(fb_pq2)
            if ed > best_euc[y, x]:
                continue
            sx0 = src_x[y, x]
            sy0 = src_y[y, x]
            for dx, dy, _w in neighbors:
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= width or ny < 0 or ny >= height:
                    continue
                if reachable_mask[ny, nx]:
                    continue
                ne = math.hypot(nx - sx0, ny - sy0)
                if ne < best_euc[ny, nx]:
                    best_euc[ny, nx] = ne
                    src_x[ny, nx] = sx0
                    src_y[ny, nx] = sy0
                    nearest_bfs[ny, nx] = dist[sy0, sx0] + ne
                    heapq.heappush(fb_pq2, (ne, nx, ny))

    # Replace inf with smooth fallback (in tile units)
    full_dist = np.where(reachable_mask, dist, nearest_bfs).astype(np.float32)

    # Convert tile distance to pixel distance for intuitive rewards & physics scaling
    dist_px = full_dist * float(TILE_SIZE)

    # Compute normalized downhill gradient (-grad dist) pointing toward goal
    gy_arr, gx_arr = np.gradient(dist_px)
    dir_x = -gx_arr
    dir_y = -gy_arr
    mag = np.hypot(dir_x, dir_y)
    safe_mag = np.where(mag > 1e-6, mag, 1.0)
    grad_x = (dir_x / safe_mag).astype(np.float32)
    grad_y = (dir_y / safe_mag).astype(np.float32)

    s_gx = max(0, min(width - 1, spawn_cx - min_cx))
    s_gy = max(0, min(height - 1, spawn_cy - min_cy))
    spawn_dist_px = float(dist_px[s_gy, s_gx])

    # Precompute special tile coordinate arrays by type for fast vectorized obs
    special_arrays: dict[str, np.ndarray] = {}
    special_ids: dict[str, np.ndarray] = {}
    for tname in SPECIAL_TYPE_ORDER:
        pts = [(t["x"], t["y"]) for t in level_data["special_tiles"] if t["type"] == tname]
        ids = [t["id"] for t in level_data["special_tiles"] if t["type"] == tname]
        special_arrays[tname] = np.array(pts, dtype=np.float32) if pts else np.zeros((0, 2), dtype=np.float32)
        special_ids[tname] = np.array(ids, dtype=np.int32) if ids else np.zeros((0,), dtype=np.int32)

    return {
        "min_cx": min_cx,
        "max_cx": max_cx,
        "min_cy": min_cy,
        "max_cy": max_cy,
        "width": width,
        "height": height,
        "solid": solid,
        "reachable": reachable_mask.astype(np.uint8),
        "dist_px": dist_px,
        "grad_x": grad_x,
        "grad_y": grad_y,
        "spawn_dist_px": spawn_dist_px,
        "spawn_x": float(spawn["x"]),
        "spawn_y": float(spawn["y"]),
        "goal_cx": float(goal["cx"]),
        "goal_cy": float(goal["cy"]),
        "wb_left": float(level_data["world_bounds"]["left"]),
        "wb_right": float(level_data["world_bounds"]["right"]),
        "wb_bottom": float(level_data["world_bounds"]["bottom"]),
        "special_arrays": special_arrays,
        "special_ids": special_ids,
        "total_special": len(level_data["special_tiles"]),
    }


def inspect_and_save(
    info_path: Path = LEVEL_INFO_PATH,
    map_path: Path = LEVEL_MAP_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse level.tscn, compute BFS map, and save work/level_info.json + level_map.npz."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    level_data = parse_level_tscn()
    bfs = build_bfs_distance_map(level_data)

    info_out = {
        **level_data,
        "grid": {
            "min_cx": bfs["min_cx"],
            "max_cx": bfs["max_cx"],
            "min_cy": bfs["min_cy"],
            "max_cy": bfs["max_cy"],
            "width": bfs["width"],
            "height": bfs["height"],
            "spawn_dist_px": bfs["spawn_dist_px"],
            "reachable_cells": int(bfs["reachable"].sum()),
        },
    }
    info_path.write_text(json.dumps(info_out, indent=2), encoding="utf-8")

    save_kwargs: dict[str, Any] = {
        "min_cx": np.int32(bfs["min_cx"]),
        "max_cx": np.int32(bfs["max_cx"]),
        "min_cy": np.int32(bfs["min_cy"]),
        "max_cy": np.int32(bfs["max_cy"]),
        "width": np.int32(bfs["width"]),
        "height": np.int32(bfs["height"]),
        "solid": bfs["solid"],
        "reachable": bfs["reachable"],
        "dist_px": bfs["dist_px"],
        "grad_x": bfs["grad_x"],
        "grad_y": bfs["grad_y"],
        "spawn_dist_px": np.float32(bfs["spawn_dist_px"]),
        "spawn_x": np.float32(bfs["spawn_x"]),
        "spawn_y": np.float32(bfs["spawn_y"]),
        "goal_cx": np.float32(bfs["goal_cx"]),
        "goal_cy": np.float32(bfs["goal_cy"]),
        "wb_left": np.float32(bfs["wb_left"]),
        "wb_right": np.float32(bfs["wb_right"]),
        "wb_bottom": np.float32(bfs["wb_bottom"]),
        "total_special": np.int32(bfs["total_special"]),
    }
    for tname in SPECIAL_TYPE_ORDER:
        save_kwargs[f"sp_{tname}_xy"] = bfs["special_arrays"][tname]
        save_kwargs[f"sp_{tname}_id"] = bfs["special_ids"][tname]

    np.savez_compressed(map_path, **save_kwargs)
    return info_out, bfs


class LevelMap:
    """Fast vectorized lookup for BFS distance, gradients, solid queries, and observations."""

    # 8 radial raycast unit directions
    RAY_DIRS = np.array(
        [
            [1.0, 0.0],
            [0.70710678, -0.70710678],
            [0.0, -1.0],
            [-0.70710678, -0.70710678],
            [-1.0, 0.0],
            [-0.70710678, 0.70710678],
            [0.0, 1.0],
            [0.70710678, 0.70710678],
        ],
        dtype=np.float32,
    )

    def __init__(self, map_path: Path = LEVEL_MAP_PATH) -> None:
        if not map_path.exists():
            inspect_and_save()
        data = np.load(map_path)
        self.min_cx = int(data["min_cx"])
        self.max_cx = int(data["max_cx"])
        self.min_cy = int(data["min_cy"])
        self.max_cy = int(data["max_cy"])
        self.width = int(data["width"])
        self.height = int(data["height"])
        self.solid: np.ndarray = data["solid"]
        self.reachable: np.ndarray = data["reachable"]
        self.dist_px: np.ndarray = data["dist_px"]
        self.grad_x: np.ndarray = data["grad_x"]
        self.grad_y: np.ndarray = data["grad_y"]
        self.spawn_dist_px = float(data["spawn_dist_px"])
        self.spawn_x = float(data["spawn_x"])
        self.spawn_y = float(data["spawn_y"])
        self.goal_cx = float(data["goal_cx"])
        self.goal_cy = float(data["goal_cy"])
        self.wb_left = float(data["wb_left"])
        self.wb_right = float(data["wb_right"])
        self.wb_bottom = float(data["wb_bottom"])
        self.total_special = int(data["total_special"])
        self.special_xy: dict[str, np.ndarray] = {
            t: data[f"sp_{t}_xy"] for t in SPECIAL_TYPE_ORDER
        }
        self.special_id: dict[str, np.ndarray] = {
            t: data[f"sp_{t}_id"] for t in SPECIAL_TYPE_ORDER
        }
        # Precompute 5x5 local tile offsets
        oy, ox = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), indexing="ij")
        self._patch_ox = ox.ravel().astype(np.int32)
        self._patch_oy = oy.ravel().astype(np.int32)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        cx = math.floor(x / TILE_SIZE)
        cy = math.floor(y / TILE_SIZE)
        return cx - self.min_cx, cy - self.min_cy

    def query_dist_and_grad(self, x: float, y: float) -> tuple[float, float, float]:
        """Return (dist_px, grad_x, grad_y) with smooth Euclidean fallback outside grid."""
        gx, gy = self.world_to_grid(x, y)
        cgx = max(0, min(self.width - 1, gx))
        cgy = max(0, min(self.height - 1, gy))
        base = float(self.dist_px[cgy, cgx])
        if gx == cgx and gy == cgy:
            return base, float(self.grad_x[cgy, cgx]), float(self.grad_y[cgy, cgx])
        # Out-of-bounds Euclidean fallback to nearest grid boundary cell
        clamped_wx = (cgx + self.min_cx + 0.5) * TILE_SIZE
        clamped_wy = (cgy + self.min_cy + 0.5) * TILE_SIZE
        dx = clamped_wx - x
        dy = clamped_wy - y
        extra = math.hypot(dx, dy)
        if extra > 1e-6:
            return base + extra, dx / extra, dy / extra
        return base, float(self.grad_x[cgy, cgx]), float(self.grad_y[cgy, cgx])

    def query_dist_batch(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        gx = np.floor(xs / TILE_SIZE).astype(np.int32) - self.min_cx
        gy = np.floor(ys / TILE_SIZE).astype(np.int32) - self.min_cy
        cgx = np.clip(gx, 0, self.width - 1)
        cgy = np.clip(gy, 0, self.height - 1)
        base = self.dist_px[cgy, cgx].copy()
        oob = (gx != cgx) | (gy != cgy)
        if np.any(oob):
            clamped_wx = (cgx[oob] + self.min_cx + 0.5) * TILE_SIZE
            clamped_wy = (cgy[oob] + self.min_cy + 0.5) * TILE_SIZE
            base[oob] += np.hypot(clamped_wx - xs[oob], clamped_wy - ys[oob]).astype(np.float32)
        return base

    def is_solid(self, x: float, y: float) -> bool:
        gx, gy = self.world_to_grid(x, y)
        if gx < 0 or gx >= self.width or gy < 0 or gy >= self.height:
            return False
        return bool(self.solid[gy, gx])

    def progress_pct(self, dist_px: float) -> float:
        if self.spawn_dist_px <= 1e-6:
            return 0.0
        return float(max(0.0, min(100.0, (1.0 - dist_px / self.spawn_dist_px) * 100.0)))

    def build_observations(
        self,
        states: list[dict[str, Any]],
        active_tile_maps: list[dict[int, float]] | None = None,
    ) -> np.ndarray:
        """Build (N, 66) float32 specialist observation vectors for N agents.

        Layout (66 floats):
          0..1  : normalized (x, y)
          2..3  : normalized (vx, vy)
          4..10 : facing_dir, slide_dir, on_floor, on_wall, is_frozen, can_release_jump, in_fireplace
          11..13: freeze_time_left_norm, coyote_norm, jump_buffer_norm
          14..17: bfs_dist_norm, grad_x, grad_y, progress_norm
          18..32: nearest special tile (dx_norm, dy_norm, active_state) x 5 types
          33..57: 5x5 local solid tile grid around player
          58..65: 8 radial raycast distances (normalized to max 64px)
        """
        n = len(states)
        obs = np.zeros((n, OBS_DIM), dtype=np.float32)

        x_span = max(1.0, self.wb_right - self.wb_left)
        x_mid = 0.5 * (self.wb_left + self.wb_right)
        y_span = 3200.0

        for i, st in enumerate(states):
            x = float(st["x"])
            y = float(st["y"])
            vx = float(st["vx"])
            vy = float(st["vy"])
            is_frozen = bool(st["is_frozen"])
            ft_left = float(st.get("freeze_time_left", 0.0))
            ft_norm = ft_left / (5.0 if is_frozen else 15.0)

            dpx, gdx, gdy = self.query_dist_and_grad(x, y)
            prog = self.progress_pct(dpx) / 100.0

            obs[i, 0] = (x - x_mid) / (x_span * 0.5)
            obs[i, 1] = (y - (-1500.0)) / (y_span * 0.5)
            obs[i, 2] = vx / 200.0
            obs[i, 3] = vy / 500.0
            obs[i, 4] = float(st.get("facing_dir", 1))
            obs[i, 5] = float(st.get("slide_dir", 1))
            obs[i, 6] = 1.0 if st.get("on_floor", False) else 0.0
            obs[i, 7] = 1.0 if st.get("on_wall", False) else 0.0
            obs[i, 8] = 1.0 if is_frozen else 0.0
            obs[i, 9] = 1.0 if st.get("can_release_jump", False) else 0.0
            obs[i, 10] = 1.0 if st.get("in_fireplace", False) else 0.0
            obs[i, 11] = max(0.0, min(1.0, ft_norm))
            obs[i, 12] = max(0.0, min(1.0, float(st.get("coyote_timer", 0.0)) / 0.1))
            obs[i, 13] = max(0.0, min(1.0, float(st.get("jump_buffer_timer", 0.0)) / 0.1))
            obs[i, 14] = dpx / max(1.0, self.spawn_dist_px)
            obs[i, 15] = gdx
            obs[i, 16] = gdy
            obs[i, 17] = prog

            tile_map = active_tile_maps[i] if active_tile_maps is not None else st.get("active_tiles", {})
            base = 18
            for tname in SPECIAL_TYPE_ORDER:
                xy = self.special_xy[tname]
                if len(xy) > 0:
                    dx_arr = xy[:, 0] - x
                    dy_arr = xy[:, 1] - y
                    d2 = dx_arr * dx_arr + dy_arr * dy_arr
                    j = int(np.argmin(d2))
                    obs[i, base] = float(np.clip(dx_arr[j] / 128.0, -1.0, 1.0))
                    obs[i, base + 1] = float(np.clip(dy_arr[j] / 128.0, -1.0, 1.0))
                    tid = int(self.special_id[tname][j])
                    # Active state: normalized remaining timer/progress if animating, else 0
                    obs[i, base + 2] = float(tile_map.get(tid, 0.0)) if isinstance(tile_map, dict) else 0.0
                base += 3

            # 5x5 local solid neighborhood
            gx, gy = self.world_to_grid(x, y)
            px = gx + self._patch_ox
            py = gy + self._patch_oy
            valid = (px >= 0) & (px < self.width) & (py >= 0) & (py < self.height)
            patch = np.zeros(25, dtype=np.float32)
            patch[valid] = self.solid[py[valid], px[valid]].astype(np.float32)
            obs[i, 33:58] = patch

            # 8 radial raycasts (step 4px up to 64px)
            max_steps = 16
            step_px = 4.0
            for r in range(8):
                rdx = float(self.RAY_DIRS[r, 0])
                rdy = float(self.RAY_DIRS[r, 1])
                hit = float(max_steps)
                for s in range(1, max_steps + 1):
                    wx = x + rdx * s * step_px
                    wy = y + rdy * s * step_px
                    if wx <= self.wb_left or wx >= self.wb_right:
                        hit = float(s)
                        break
                    cgx = math.floor(wx / TILE_SIZE) - self.min_cx
                    cgy = math.floor(wy / TILE_SIZE) - self.min_cy
                    if 0 <= cgx < self.width and 0 <= cgy < self.height and self.solid[cgy, cgx]:
                        hit = float(s)
                        break
                obs[i, 58 + r] = hit / float(max_steps)

        return obs
