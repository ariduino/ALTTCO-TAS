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

BFS_VERSION = 4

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
    """Compute jump-reachability-aware 2D 8-connected Dijkstra distance-to-goal map.

    Models ALTTCO's physical jump envelope (45 px max jump height = 5.625 tiles,
    with margin -> 6 tiles) and spring boost (80 px = 10 tiles, with margin -> 11 tiles),
    allowing upward traversal only from cells within jump/spring reach of standable
    terrain, water_block, or cloud_block surfaces. Falls back to unconstrained 8-connected
    Dijkstra if spawn is somehow unreachable. Solid terrain, unreachable pockets, and OOB
    regions receive a smooth nearest-reachable BFS + Euclidean distance fallback.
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

    # Build standable surface mask (terrain + freezable water_block + horizontal cloud_block) and spring mask
    standable = solid.copy()
    cloud_mask = np.zeros((height, width), dtype=np.uint8)
    spring_mask = np.zeros((height, width), dtype=np.uint8)
    for st in level_data.get("special_tiles", []):
        sgx, sgy = st["cx"] - min_cx, st["cy"] - min_cy
        if 0 <= sgx < width and 0 <= sgy < height:
            if st["scene_id"] == 2:
                standable[sgy, sgx] = 1
            elif st["scene_id"] == 5:
                cloud_mask[sgy, sgx] = 1
                standable[sgy, sgx] = 1
            elif st["scene_id"] == 6:
                spring_mask[sgy, sgx] = 1

    # BFS v4: 1-tile-wide vertical cloud_block barrier walls (stacked vertically with no
    # horizontal cloud ledge neighbor) cannot be climbed like ladders — remove them from
    # standable surfaces, and never create a launch pad inside a stacked cloud tile.
    cloud_up = np.zeros_like(cloud_mask)
    cloud_dn = np.zeros_like(cloud_mask)
    cloud_lt = np.zeros_like(cloud_mask)
    cloud_rt = np.zeros_like(cloud_mask)
    cloud_up[1:, :] = cloud_mask[:-1, :]
    cloud_dn[:-1, :] = cloud_mask[1:, :]
    cloud_lt[:, 1:] = cloud_mask[:, :-1]
    cloud_rt[:, :-1] = cloud_mask[:, 1:]
    vertical_cloud_wall = (cloud_mask == 1) & ((cloud_up == 1) | (cloud_dn == 1)) & (cloud_lt == 0) & (cloud_rt == 0)
    standable[vertical_cloud_wall] = 0

    # Exact launch-pad jump envelopes: a player can only jump upward from air cells
    # directly above standable surfaces (terrain, water_block, horizontal cloud_block),
    # never from inside solid terrain or stacked cloud_block walls.
    launch_pad = np.zeros((height, width), dtype=np.uint8)
    launch_pad[:-1, :] = (standable[1:, :] == 1) & (solid[:-1, :] == 0) & (cloud_mask[:-1, :] == 0)

    # Spring boost envelope: 80 px spring = 10 tiles (+1 margin)
    spring_boost = np.zeros((height, width), dtype=np.uint8)
    sy_arr, sx_arr = np.nonzero(spring_mask)
    for sy, sx in zip(sy_arr.tolist(), sx_arr.tolist()):
        spring_boost[max(0, sy - 11) : min(height, sy + 1), max(0, sx - 5) : min(width, sx + 6)] = 1

    # Normal max jump height is 45 px; allow up to 5 tiles (40 px) climb per launch pad,
    # blocked by solid ceilings/walls so gaps like 56 px properly route via stepping stones.
    can_climb = (spring_boost > 0).copy()
    lp_y, lp_x = np.nonzero(launch_pad)
    for ly, lx in zip(lp_y.tolist(), lp_x.tolist()):
        for up in range(5):
            y = ly - up
            if y < 0 or solid[y, lx]:
                break
            can_climb[y, lx] = True
            for step_dir in (-1, 1):
                for dx in range(1, 5):
                    xx = lx + step_dir * dx
                    if xx < 0 or xx >= width or solid[y, xx]:
                        break
                    can_climb[y, xx] = True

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

    def _run_dijkstra(enforce_jump: bool) -> np.ndarray:
        d_arr = np.full((height, width), np.inf, dtype=np.float32)
        pq: list[tuple[float, int, int]] = []
        for cy in range(goal_cymin, goal_cymax + 1):
            for cx in range(goal_cxmin, goal_cxmax + 1):
                gx, gy = cx - min_cx, cy - min_cy
                if 0 <= gx < width and 0 <= gy < height:
                    d_arr[gy, gx] = 0.0
                    heapq.heappush(pq, (0.0, gx, gy))
        while pq:
            d, x, y = heapq.heappop(pq)
            if d > d_arr[y, x]:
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
                # Backward edge (x, y) -> (nx, ny) means forward player moves (nx, ny) -> (x, y).
                # dy > 0 => ny > y => forward player moves upward, requiring jump/spring reach.
                if enforce_jump and dy > 0 and not can_climb[ny, nx]:
                    continue
                nd = d + w
                if nd < d_arr[ny, nx]:
                    d_arr[ny, nx] = nd
                    heapq.heappush(pq, (nd, nx, ny))
        return d_arr

    dist = _run_dijkstra(enforce_jump=True)

    s_gx = max(0, min(width - 1, spawn_cx - min_cx))
    s_gy = max(0, min(height - 1, spawn_cy - min_cy))
    if not np.isfinite(dist[s_gy, s_gx]):
        dist = _run_dijkstra(enforce_jump=False)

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
        "bfs_version": BFS_VERSION,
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
            "bfs_version": bfs["bfs_version"],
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
        "bfs_version": np.int32(bfs["bfs_version"]),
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
        need_rebuild = not map_path.exists()
        if not need_rebuild:
            with np.load(map_path) as probe:
                ver = int(probe["bfs_version"]) if "bfs_version" in probe.files else 1
                if ver < BFS_VERSION:
                    need_rebuild = True
        if need_rebuild:
            inspect_and_save(map_path=map_path)
        data = np.load(map_path)
        self.bfs_version = int(data["bfs_version"]) if "bfs_version" in data.files else 1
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
        # Precompute float32 solid grid and (8, 16) raycast step offsets for vectorized obs
        self._solid_f32 = self.solid.astype(np.float32)
        steps = np.arange(1, 17, dtype=np.float32) * 4.0  # (16,)
        self._ray_ox = self.RAY_DIRS[:, 0:1] * steps[None, :]  # (8, 16)
        self._ray_oy = self.RAY_DIRS[:, 1:2] * steps[None, :]  # (8, 16)
        self._inv_tile_size = np.float32(1.0 / TILE_SIZE)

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

    def query_dist_and_grad_batch(
        self, xs: np.ndarray, ys: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized (dist_px, grad_x, grad_y) with smooth Euclidean fallback for OOB."""
        gx = np.floor(xs * self._inv_tile_size).astype(np.int32) - self.min_cx
        gy = np.floor(ys * self._inv_tile_size).astype(np.int32) - self.min_cy
        cgx = np.clip(gx, 0, self.width - 1)
        cgy = np.clip(gy, 0, self.height - 1)
        dist = self.dist_px[cgy, cgx].copy()
        gdx = self.grad_x[cgy, cgx].copy()
        gdy = self.grad_y[cgy, cgx].copy()
        oob = (gx != cgx) | (gy != cgy)
        if np.any(oob):
            clamped_wx = (cgx[oob] + self.min_cx + 0.5) * TILE_SIZE
            clamped_wy = (cgy[oob] + self.min_cy + 0.5) * TILE_SIZE
            dx = clamped_wx - xs[oob]
            dy = clamped_wy - ys[oob]
            extra = np.hypot(dx, dy).astype(np.float32)
            dist[oob] += extra
            nz = extra > 1e-6
            if np.any(nz):
                idx = np.nonzero(oob)[0][nz]
                gdx[idx] = dx[nz] / extra[nz]
                gdy[idx] = dy[nz] / extra[nz]
        return dist, gdx, gdy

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
        """Vectorized (N, 66) float32 specialist observation builder for N agents.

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
        if n == 0:
            return obs

        x_span_half = max(0.5, 0.5 * (self.wb_right - self.wb_left))
        x_mid = 0.5 * (self.wb_left + self.wb_right)
        inv_spawn_dist = 1.0 / max(1.0, self.spawn_dist_px)

        xs = np.fromiter((st["x"] for st in states), dtype=np.float32, count=n)
        ys = np.fromiter((st["y"] for st in states), dtype=np.float32, count=n)
        vxs = np.fromiter((st["vx"] for st in states), dtype=np.float32, count=n)
        vys = np.fromiter((st["vy"] for st in states), dtype=np.float32, count=n)
        is_frozen = np.fromiter((1.0 if st["is_frozen"] else 0.0 for st in states), dtype=np.float32, count=n)
        ft_left = np.fromiter((st.get("freeze_time_left", 0.0) for st in states), dtype=np.float32, count=n)
        ft_denom = np.where(is_frozen > 0.5, 5.0, 15.0).astype(np.float32)

        obs[:, 0] = (xs - x_mid) / x_span_half
        obs[:, 1] = (ys + 1500.0) / 1600.0
        obs[:, 2] = vxs * (1.0 / 200.0)
        obs[:, 3] = vys * (1.0 / 500.0)
        obs[:, 4] = np.fromiter((st.get("facing_dir", 1) for st in states), dtype=np.float32, count=n)
        obs[:, 5] = np.fromiter((st.get("slide_dir", 1) for st in states), dtype=np.float32, count=n)
        obs[:, 6] = np.fromiter((1.0 if st.get("on_floor", False) else 0.0 for st in states), dtype=np.float32, count=n)
        obs[:, 7] = np.fromiter((1.0 if st.get("on_wall", False) else 0.0 for st in states), dtype=np.float32, count=n)
        obs[:, 8] = is_frozen
        obs[:, 9] = np.fromiter((1.0 if st.get("can_release_jump", False) else 0.0 for st in states), dtype=np.float32, count=n)
        obs[:, 10] = np.fromiter((1.0 if st.get("in_fireplace", False) else 0.0 for st in states), dtype=np.float32, count=n)
        obs[:, 11] = np.clip(ft_left / ft_denom, 0.0, 1.0)
        obs[:, 12] = np.clip(
            np.fromiter((st.get("coyote_timer", 0.0) for st in states), dtype=np.float32, count=n) * 10.0,
            0.0,
            1.0,
        )
        obs[:, 13] = np.clip(
            np.fromiter((st.get("jump_buffer_timer", 0.0) for st in states), dtype=np.float32, count=n) * 10.0,
            0.0,
            1.0,
        )

        dpx, gdx, gdy = self.query_dist_and_grad_batch(xs, ys)
        obs[:, 14] = dpx * inv_spawn_dist
        obs[:, 15] = gdx
        obs[:, 16] = gdy
        obs[:, 17] = np.clip(1.0 - dpx * inv_spawn_dist, 0.0, 1.0)

        # Nearest special tiles x 5 types (vectorized across all N agents)
        tile_maps = (
            active_tile_maps
            if active_tile_maps is not None
            else [st.get("active_tiles", {}) for st in states]
        )
        any_active = any(bool(tm) for tm in tile_maps)
        base = 18
        for tname in SPECIAL_TYPE_ORDER:
            xy = self.special_xy[tname]
            if len(xy) > 0:
                dx_mat = xy[None, :, 0] - xs[:, None]
                dy_mat = xy[None, :, 1] - ys[:, None]
                j = np.argmin(dx_mat * dx_mat + dy_mat * dy_mat, axis=1)
                row_idx = np.arange(n)
                obs[:, base] = np.clip(dx_mat[row_idx, j] * (1.0 / 128.0), -1.0, 1.0)
                obs[:, base + 1] = np.clip(dy_mat[row_idx, j] * (1.0 / 128.0), -1.0, 1.0)
                if any_active:
                    ids = self.special_id[tname]
                    for i in range(n):
                        tm = tile_maps[i]
                        if tm:
                            tid = int(ids[j[i]])
                            if tid in tm:
                                obs[i, base + 2] = float(tm[tid])
            base += 3

        # 5x5 local solid neighborhood (N, 25)
        gx = np.floor(xs * self._inv_tile_size).astype(np.int32) - self.min_cx
        gy = np.floor(ys * self._inv_tile_size).astype(np.int32) - self.min_cy
        px = gx[:, None] + self._patch_ox[None, :]
        py = gy[:, None] + self._patch_oy[None, :]
        valid = (px >= 0) & (px < self.width) & (py >= 0) & (py < self.height)
        cpx = np.clip(px, 0, self.width - 1)
        cpy = np.clip(py, 0, self.height - 1)
        obs[:, 33:58] = np.where(valid, self._solid_f32[cpy, cpx], 0.0)

        # 8 radial raycasts x 16 steps (N, 8, 16)
        wx = xs[:, None, None] + self._ray_ox[None, :, :]
        wy = ys[:, None, None] + self._ray_oy[None, :, :]
        oob_x = (wx <= self.wb_left) | (wx >= self.wb_right)
        rgx = np.floor(wx * self._inv_tile_size).astype(np.int32) - self.min_cx
        rgy = np.floor(wy * self._inv_tile_size).astype(np.int32) - self.min_cy
        in_grid = (rgx >= 0) & (rgx < self.width) & (rgy >= 0) & (rgy < self.height)
        crgx = np.clip(rgx, 0, self.width - 1)
        crgy = np.clip(rgy, 0, self.height - 1)
        hit = oob_x | (in_grid & (self.solid[crgy, crgx] != 0))
        any_hit = np.any(hit, axis=2)
        first_step = np.where(any_hit, np.argmax(hit, axis=2) + 1, 16)
        obs[:, 58:66] = first_step.astype(np.float32) * (1.0 / 16.0)

        return obs
