"""Vectorized parallel Godot environment with BFS reward shaping, count novelty & Go-Explore."""

from __future__ import annotations

import concurrent.futures
import heapq
import logging
import math
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import CPU_COUNT, PHYSICS_HZ
from .ipc import GodotWorker
from .level_inspector import LevelMap

logger = logging.getLogger(__name__)

DEFAULT_MAX_ARCHIVE_PREFIX_FRAMES = 36_000


_STATE_KEEP_KEYS = (
    "x",
    "y",
    "vx",
    "vy",
    "on_floor",
    "on_wall",
    "is_frozen",
    "can_release_jump",
    "in_fireplace",
    "facing_dir",
    "slide_dir",
    "freeze_time_left",
    "coyote_timer",
    "jump_buffer_timer",
    "frame",
    "active_tiles",
)


def _compact_state(st: dict[str, Any]) -> dict[str, Any]:
    out = {k: st[k] for k in _STATE_KEEP_KEYS if k in st}
    if "active_tiles" in out and isinstance(out["active_tiles"], dict):
        out["active_tiles"] = dict(out["active_tiles"])
    return out


@dataclass
class ArchiveCell:
    key: tuple[int, int, int, int, int]
    blob: bytes
    action_prefix: bytes
    best_dist_px: float
    progress_pct: float
    visits: int = 1
    score: float = 1.0
    state: dict[str, Any] = field(default_factory=dict)
    verified_frame0: bool = False


class GoExploreArchive:
    """Frontier archive storing interesting states (furthest cells, frozen water, high velocity).

    Action prefixes are stored as compact `bytes` (~1 byte/frame, ~9x smaller than Python list[int]).
    Eviction strictly drops the lowest `(score, progress_pct)` cell so heavily-sampled frontier cells
    are never evicted in favor of fresh low-progress cells near spawn.
    """

    def __init__(self, max_cells: int = 8192, seed: int = 0) -> None:
        self.max_cells = max_cells
        self.cells: dict[tuple[int, int, int, int, int], ArchiveCell] = {}
        self.rng = random.Random(seed)

    @property
    def peak_progress_pct(self) -> float:
        if not self.cells:
            return 0.0
        return max(float(c.progress_pct) for c in self.cells.values())

    @staticmethod
    def cell_key(st: dict[str, Any]) -> tuple[int, int, int, int, int]:
        gx = int(math.floor(st["x"] / 16.0))
        gy = int(math.floor(st["y"] / 16.0))
        fr = 1 if st["is_frozen"] else 0
        vx = float(st.get("vx", 0.0))
        vy = float(st.get("vy", 0.0))
        spd_b = min(3, int(math.hypot(vx, vy) / 150.0))
        vx_dir = -1 if vx < -15.0 else (1 if vx > 15.0 else 0)
        return (gx, gy, fr, spd_b, vx_dir)

    def maybe_add(
        self,
        st: dict[str, Any],
        blob: bytes,
        action_prefix: bytes | bytearray | list[int],
        dist_px: float,
        progress_pct: float,
        interesting: bool = False,
        best_completion_frames: int | None = None,
    ) -> bool:
        if best_completion_frames is not None and len(action_prefix) >= best_completion_frames:
            return False
        key = self.cell_key(st)
        on_floor = bool(st.get("on_floor", False))
        # Bonus priority for furthest progress, grounded landings, frozen-on-water / velocity spikes
        prio = (
            progress_pct
            + (8.0 if on_floor else 0.0)
            + (15.0 if interesting else 0.0)
            + (5.0 if st.get("active_tiles") else 0.0)
        )
        existing = self.cells.get(key)
        if existing is not None:
            ex_floor = bool(existing.state.get("on_floor", False))
            should_replace = (on_floor and not ex_floor) or (
                on_floor == ex_floor and len(action_prefix) < len(existing.action_prefix)
            )
            if should_replace:
                existing.blob = blob
                existing.action_prefix = bytes(action_prefix)
                existing.best_dist_px = min(existing.best_dist_px, dist_px)
                existing.progress_pct = max(existing.progress_pct, progress_pct)
                existing.score = max(existing.score, prio)
                existing.state = _compact_state(st)
                existing.verified_frame0 = False
                return True
            return False

        self.cells[key] = ArchiveCell(
            key=key,
            blob=blob,
            action_prefix=bytes(action_prefix),
            best_dist_px=dist_px,
            progress_pct=progress_pct,
            visits=1,
            score=prio,
            state=_compact_state(st),
        )
        if len(self.cells) > self.max_cells:
            # Never divide by visits — keep high-progress frontier cells alive!
            worst_key = min(
                self.cells,
                key=lambda k: (self.cells[k].score, self.cells[k].progress_pct),
            )
            self.cells.pop(worst_key, None)
        return True

    def prune_slower_than(self, max_prefix_frames: int) -> int:
        """Drop archive cells whose prefix is already >= current fastest completion."""
        to_drop = [k for k, c in self.cells.items() if len(c.action_prefix) >= max_prefix_frames]
        for k in to_drop:
            self.cells.pop(k, None)
        return len(to_drop)

    @staticmethod
    def _diversified_top(items: list[ArchiveCell], k: int) -> list[ArchiveCell]:
        """Select up to k leading-edge cells with at most 2 per 32x32px spatial region."""
        ranked = sorted(
            items,
            key=lambda c: (
                c.progress_pct,
                1 if c.state.get("on_floor") else 0,
                0 if c.state.get("is_frozen") else 1,
                c.score,
                -len(c.action_prefix),
            ),
            reverse=True,
        )
        pool: list[ArchiveCell] = []
        region_counts: dict[tuple[int, int], int] = {}
        for c in ranked:
            reg = (c.key[0] // 2, c.key[1] // 2)
            rc = region_counts.get(reg, 0)
            if rc < 2:
                pool.append(c)
                region_counts[reg] = rc + 1
                if len(pool) >= k:
                    break
        if len(pool) < k:
            seen = {c.key for c in pool}
            for c in ranked:
                if c.key not in seen:
                    pool.append(c)
                    if len(pool) >= k:
                        break
        return pool

    def _band_fastest_sec(self) -> dict[int, float]:
        """Return fastest prefix time (sec) per 10% band, preferring grounded cells."""
        gnd_min: dict[int, int] = {}
        any_min: dict[int, int] = {}
        for c in self.cells.values():
            b = max(0, min(9, int(c.progress_pct // 10.0)))
            plen = len(c.action_prefix)
            if b not in any_min or plen < any_min[b]:
                any_min[b] = plen
            if c.state.get("on_floor"):
                if b not in gnd_min or plen < gnd_min[b]:
                    gnd_min[b] = plen
        out: dict[int, float] = {}
        for b in range(10):
            if b in gnd_min:
                out[b] = gnd_min[b] / float(PHYSICS_HZ)
            elif b in any_min:
                out[b] = any_min[b] / float(PHYSICS_HZ)
        return out

    def find_wavefront_band(
        self, best_completion_frames: int | None = None
    ) -> tuple[int | None, float, int | None]:
        """Identify the active wavefront bottleneck band with the largest forward time gap.

        Returns (primary_band, primary_gap_sec, runner_up_band).
        """
        fastest = self._band_fastest_sec()
        pop = sorted(fastest.keys())
        gaps: list[tuple[float, int]] = []
        for idx in range(len(pop) - 1):
            b1, b2 = pop[idx], pop[idx + 1]
            gap = max(0.0, fastest[b2] - fastest[b1])
            gaps.append((gap, b1))
        if 9 in fastest and best_completion_frames is not None and best_completion_frames > 0:
            gap9 = max(0.0, (best_completion_frames / float(PHYSICS_HZ)) - fastest[9])
            gaps.append((gap9, 9))
        if not gaps:
            return None, 0.0, None
        gaps.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        primary_gap, primary_band = gaps[0]
        runner_up_band = gaps[1][1] if len(gaps) > 1 else None
        return primary_band, float(primary_gap), runner_up_band

    def prune_obsolete_legacy(self, margin_sec: float = 15.0) -> int:
        """Prune stale cells in band b that are > margin_sec slower than band b+1's fastest cell."""
        fastest = self._band_fastest_sec()
        bands: dict[int, list[ArchiveCell]] = {}
        for c in self.cells.values():
            b = max(0, min(9, int(c.progress_pct // 10.0)))
            bands.setdefault(b, []).append(c)
        pruned = 0
        for b, b_cells in bands.items():
            if (b + 1) not in fastest or len(b_cells) <= 5:
                continue
            cutoff_frames = (fastest[b + 1] + margin_sec) * float(PHYSICS_HZ)
            b_cells_sorted = sorted(
                b_cells,
                key=lambda c: (0 if c.state.get("on_floor") else 1, len(c.action_prefix)),
            )
            # Always keep at least the top 5 cells in the band
            for c in b_cells_sorted[5:]:
                if len(c.action_prefix) > cutoff_frames:
                    if self.cells.pop(c.key, None) is not None:
                        pruned += 1
        return pruned

    @staticmethod
    def _effective_cohort_margin(gap_sec: float | None, default_margin_sec: float = 10.0) -> float:
        """Compute tight adaptive fast-cohort time margin (6-10s) to block slower legacy tracks."""
        if gap_sec is not None and gap_sec > 0.0:
            return max(6.0, min(float(default_margin_sec), float(gap_sec) * 0.40))
        return float(default_margin_sec)

    def wavefront_fast_lead(
        self, band: int | None, margin_sec: float = 10.0, gap_sec: float | None = None
    ) -> tuple[float, float]:
        """Return (progress_pct, prefix_sec) of the furthest cell inside the band's fast cohort."""
        if band is None:
            return 0.0, 0.0
        band_cells = [
            c for c in self.cells.values()
            if max(0, min(9, int(c.progress_pct // 10.0))) == band
        ]
        if not band_cells:
            return 0.0, 0.0
        gnd = [c for c in band_cells if c.state.get("on_floor")]
        cand_pool = gnd if gnd else band_cells
        band_min_sec = min(len(c.action_prefix) / float(PHYSICS_HZ) for c in cand_pool)
        eff_margin = self._effective_cohort_margin(gap_sec, default_margin_sec=margin_sec)
        cohort = [
            c for c in cand_pool
            if (len(c.action_prefix) / float(PHYSICS_HZ)) <= band_min_sec + eff_margin
        ]
        active = cohort if cohort else cand_pool
        lead = max(active, key=lambda c: (c.progress_pct, -len(c.action_prefix)))
        return round(float(lead.progress_pct), 2), round(len(lead.action_prefix) / float(PHYSICS_HZ), 2)

    def sample(
        self,
        best_completion_frames: int | None = None,
        speedrun_mode: bool = False,
        band_weights: list[float] | None = None,
        wavefront_band: int | None = None,
        runner_up_band: int | None = None,
        wavefront_stagnant_iters: int = 0,
        fast_cohort_margin_sec: float = 10.0,
        wavefront_gap_sec: float | None = None,
    ) -> ArchiveCell | None:
        if not self.cells:
            return None
        items = list(self.cells.values())

        # Dedicated Speedrun Mode (v12 Tight Adaptive Fast-Cohort + Unfrozen Lead Protection):
        # 55% concentrated on active wavefront gap band, 25% runner-up, 20% broad 10-band pace sampling
        if speedrun_mode:
            if best_completion_frames is not None:
                fast_items = [c for c in items if len(c.action_prefix) < best_completion_frames]
                if fast_items:
                    items = fast_items
            bands: dict[int, list[ArchiveCell]] = {}
            for c in items:
                b = max(0, min(9, int(c.progress_pct // 10.0)))
                bands.setdefault(b, []).append(c)
            pop_bands = sorted(bands.keys())
            if wavefront_band is not None and wavefront_band in bands:
                r_wf = self.rng.random()
                if r_wf < 0.55:
                    chosen_band = wavefront_band
                elif r_wf < 0.80 and runner_up_band is not None and runner_up_band in bands:
                    chosen_band = runner_up_band
                else:
                    b_weights = [
                        max(0.25, float(band_weights[b])) if (band_weights and b < len(band_weights)) else 1.0
                        for b in pop_bands
                    ]
                    chosen_band = self.rng.choices(pop_bands, weights=b_weights, k=1)[0]
            else:
                b_weights = [
                    max(0.25, float(band_weights[b])) if (band_weights and b < len(band_weights)) else 1.0
                    for b in pop_bands
                ]
                chosen_band = self.rng.choices(pop_bands, weights=b_weights, k=1)[0]
            band_items = bands[chosen_band]
            gnd = [c for c in band_items if c.state.get("on_floor")]
            cand_pool = gnd if gnd else band_items

            # Filter to the Tight Adaptive Fast Cohort so slower legacy tracks never leak in!
            band_min_sec = min(len(c.action_prefix) / float(PHYSICS_HZ) for c in cand_pool)
            eff_margin = self._effective_cohort_margin(
                wavefront_gap_sec if chosen_band == wavefront_band else None,
                default_margin_sec=fast_cohort_margin_sec,
            )
            fast_cohort = [
                c for c in cand_pool
                if (len(c.action_prefix) / float(PHYSICS_HZ)) <= band_min_sec + eff_margin
            ]
            active_pool = fast_cohort if fast_cohort else cand_pool

            def _pace(c: ArchiveCell) -> float:
                return c.progress_pct / max(0.5, len(c.action_prefix) / float(PHYSICS_HZ))

            top_k: list[ArchiveCell] = []
            if (
                wavefront_stagnant_iters >= 400
                and chosen_band == wavefront_band
                and self.rng.random() < 0.25
            ):
                lead_prog = max(c.progress_pct for c in active_pool)
                backoff = [
                    c for c in active_pool
                    if (lead_prog - 5.0) <= c.progress_pct <= (lead_prog - 0.5)
                ]
                # Cross-boundary backoff: if band entry is thin or right on the boundary, reach back into band b-1!
                if chosen_band > 0 and (
                    len(active_pool) < 3
                    or (lead_prog - chosen_band * 10.0) < 2.0
                    or not backoff
                ):
                    prev_cells = bands.get(chosen_band - 1, [])
                    prev_gnd = [c for c in prev_cells if c.state.get("on_floor")]
                    prev_pool = prev_gnd if prev_gnd else prev_cells
                    if prev_pool:
                        prev_min_sec = min(len(c.action_prefix) / float(PHYSICS_HZ) for c in prev_pool)
                        seen_bo = {c.key for c in backoff}
                        for c in prev_pool:
                            t_c = len(c.action_prefix) / float(PHYSICS_HZ)
                            if (
                                c.key not in seen_bo
                                and t_c <= prev_min_sec + fast_cohort_margin_sec
                                and t_c <= band_min_sec + 2.0
                                and (lead_prog - 4.0) <= c.progress_pct <= (lead_prog - 0.25)
                            ):
                                backoff.append(c)
                                seen_bo.add(c.key)
                if backoff:
                    if any(not c.state.get("is_frozen") for c in backoff):
                        top_k = sorted(
                            backoff,
                            key=lambda c: (0 if not c.state.get("is_frozen") else 1, -c.progress_pct, c.visits),
                        )[:12]
                    else:
                        top_k = sorted(backoff, key=lambda c: (c.progress_pct, -c.visits), reverse=True)[:12]

            if not top_k:
                # Rank strictly within active_pool (fast cohort) with dedicated unfrozen lead slots
                by_pace = sorted(active_pool, key=lambda c: (_pace(c), c.progress_pct), reverse=True)[:8]
                seen_k = {c.key for c in by_pace}
                unfrozen_lead = [
                    c
                    for c in sorted(
                        (x for x in active_pool if not x.state.get("is_frozen")),
                        key=lambda c: (c.progress_pct, _pace(c)),
                        reverse=True,
                    )
                    if c.key not in seen_k
                ][:3]
                seen_k.update(c.key for c in unfrozen_lead)
                by_lead = [
                    c
                    for c in sorted(active_pool, key=lambda c: (c.progress_pct, _pace(c)), reverse=True)
                    if c.key not in seen_k
                ][:2]
                top_k = by_pace + unfrozen_lead + by_lead

            weights = []
            for c in top_k:
                base = 1.4 if not c.state.get("is_frozen") else 0.75
                if wavefront_stagnant_iters >= 400 and c.state.get("is_frozen") and c.visits > 300:
                    base *= 0.1
                if wavefront_stagnant_iters >= 400 and c.visits > 500:
                    weights.append(max(0.002, base / float(c.visits)))
                else:
                    weights.append(max(0.05, base / math.sqrt(float(c.visits))))
            chosen = self.rng.choices(top_k, weights=weights, k=1)[0]
            chosen.visits += 1
            return chosen

        # Post-completion Auto-Speedrun inside Standard Mode: prioritize fastest-pace split points
        if best_completion_frames is not None:
            fast_items = [c for c in items if len(c.action_prefix) < best_completion_frames]
            if fast_items:
                items = fast_items
            if len(items) > 40 and self.rng.random() < 0.70:
                def _pace_key(c: ArchiveCell) -> tuple[float, float]:
                    secs = max(0.5, len(c.action_prefix) / float(PHYSICS_HZ))
                    pace = c.progress_pct / secs
                    return (pace * (1.0 + 0.015 * c.progress_pct), 1.0 if c.state.get("on_floor") else 0.0)

                pool = heapq.nlargest(40, items, key=_pace_key)
                weights = [
                    max(0.05, (2.2 if c.state.get("on_floor") else 0.7) / math.sqrt(c.visits))
                    for c in pool
                ]
                chosen = self.rng.choices(pool, weights=weights, k=1)[0]
                chosen.visits += 1
                return chosen

        # Pre-completion Grounded-First Split Frontier Mode:
        #   50% top-30 strictly grounded (on_floor=True) frontier platforms
        #   20% top-20 overall frontier (includes aerial/spring/frozen-water states)
        #   30% broad archive exploration
        r = self.rng.random()
        grounded = [c for c in items if c.state.get("on_floor")]
        if r < 0.50 and grounded:
            pool = self._diversified_top(grounded, min(30, len(grounded)))
            weights = [
                max(0.05, (1.35 if not c.state.get("is_frozen") else 0.75) / math.sqrt(c.visits))
                for c in pool
            ]
            chosen = self.rng.choices(pool, weights=weights, k=1)[0]
        elif r < 0.70 and len(items) > 20:
            pool = self._diversified_top(items, 20)
            weights = [
                max(0.05, (2.2 if c.state.get("on_floor") else 0.65) / math.sqrt(c.visits))
                for c in pool
            ]
            chosen = self.rng.choices(pool, weights=weights, k=1)[0]
        else:
            weights = [
                max(
                    0.05,
                    (2.5 if c.state.get("on_floor") else 0.5)
                    * (1.0 + (c.progress_pct ** 1.35) * 0.2)
                    / math.sqrt(c.visits),
                )
                for c in items
            ]
            chosen = self.rng.choices(items, weights=weights, k=1)[0]
        chosen.visits += 1
        return chosen

    def rescore(self, level_map: LevelMap) -> int:
        """Recompute archive distances, progress percentages, and scores against level_map."""
        rescored = 0
        for c in self.cells.values():
            st = c.state
            if st and "x" in st and "y" in st:
                dpx, _, _ = level_map.query_dist_and_grad(float(st["x"]), float(st["y"]))
                prog = level_map.progress_pct(dpx)
                c.best_dist_px = float(dpx)
                c.progress_pct = float(prog)
                c.score = (
                    float(prog)
                    + (8.0 if st.get("on_floor") else 0.0)
                    + (5.0 if st.get("active_tiles") else 0.0)
                )
                rescored += 1
        return rescored

    def export_points(self, max_points: int = 1200) -> dict[str, Any]:
        """Export lightweight [x, y, progress_pct, on_floor] points for live Tower Map rendering."""
        values = [c for c in self.cells.values() if c.state and "x" in c.state and "y" in c.state]
        if not values:
            return {"count": 0, "peak_prog": 0.0, "peak_point": None, "points": []}
        values.sort(key=lambda c: (c.progress_pct, c.score), reverse=True)
        peak = values[0]
        peak_pt = [
            round(float(peak.state["x"]), 1),
            round(float(peak.state["y"]), 1),
            round(float(peak.progress_pct), 2),
            1 if peak.state.get("on_floor") else 0,
        ]
        if len(values) <= max_points:
            chosen = values
        else:
            lead_k = min(200, max_points)
            lead = values[:lead_k]
            rem = values[lead_k:]
            need = max_points - lead_k
            step = len(rem) / float(need)
            chosen = lead + [rem[int(i * step)] for i in range(need)]
        pts = [
            [
                round(float(c.state["x"]), 1),
                round(float(c.state["y"]), 1),
                round(float(c.progress_pct), 2),
                1 if c.state.get("on_floor") else 0,
            ]
            for c in chosen
        ]
        return {
            "count": len(self.cells),
            "peak_prog": round(float(peak.progress_pct), 2),
            "peak_point": peak_pt,
            "points": pts,
        }

    def export_state(self, max_save: int = 2048, speedrun_mode: bool = False) -> list[dict[str, Any]]:
        """Serialize top archive cells with compact `bytes` action prefixes.

        In Dedicated Speedrun Mode, reserves slots evenly across all 10 progress bands
        (fastest-prefix grounded cells first) so fast 0-60% splits are never evicted.
        In Standard Mode, reserves leading-edge grounded frontier cells first.
        """
        values = list(self.cells.values())
        if speedrun_mode and values:
            bands: dict[int, list[ArchiveCell]] = {}
            for c in values:
                b = max(0, min(9, int(c.progress_pct // 10.0)))
                bands.setdefault(b, []).append(c)
            per_band = max(1, max_save // 10)
            chosen: list[ArchiveCell] = []
            seen: set[tuple[int, int, int, int, int]] = set()
            for b in range(10):
                b_items = bands.get(b, [])
                if not b_items:
                    continue
                b_items.sort(
                    key=lambda c: (
                        0 if c.state.get("on_floor") else 1,
                        -(c.progress_pct / max(0.5, len(c.action_prefix) / float(PHYSICS_HZ))),
                        -c.progress_pct,
                    )
                )
                for c in b_items[:per_band]:
                    if c.key not in seen:
                        chosen.append(c)
                        seen.add(c.key)
            rem = max(0, max_save - len(chosen))
            if rem > 0:
                rest = sorted(
                    (c for c in values if c.key not in seen),
                    key=lambda c: (len(c.action_prefix), -c.progress_pct),
                )[:rem]
                chosen.extend(rest)
            items = chosen[:max_save]
        else:
            grounded = [c for c in values if c.state.get("on_floor")]
            lead_gnd_k = min(192, max_save // 2, len(grounded))
            lead_gnd = sorted(grounded, key=lambda c: (c.progress_pct, c.score), reverse=True)[:lead_gnd_k]
            seen = {c.key for c in lead_gnd}
            lead_all_k = min(128, max(0, max_save - len(lead_gnd)))
            lead_all = sorted(
                (c for c in values if c.key not in seen),
                key=lambda c: (c.progress_pct, c.score),
                reverse=True,
            )[:lead_all_k]
            seen.update(c.key for c in lead_all)
            rem = max(0, max_save - len(lead_gnd) - len(lead_all))
            rest = (
                sorted(
                    (c for c in values if c.key not in seen),
                    key=lambda c: (c.score, c.progress_pct),
                    reverse=True,
                )[:rem]
                if rem > 0
                else []
            )
            items = lead_gnd + lead_all + rest
        return [
            {
                "key": c.key,
                "blob": c.blob,
                "action_prefix": c.action_prefix,
                "best_dist_px": float(c.best_dist_px),
                "progress_pct": float(c.progress_pct),
                "visits": int(c.visits),
                "score": float(c.score),
                "state": _compact_state(c.state) if c.state else {},
                "verified_frame0": bool(c.verified_frame0),
            }
            for c in items
        ]

    def load_state(self, items: list[dict[str, Any]]) -> None:
        """Restore archive cells saved inside a checkpoint (supports bytes or legacy 4-tuple keys)."""
        self.cells.clear()
        for d in items[: self.max_cells]:
            raw_key = tuple(int(v) for v in d["key"])
            st = dict(d.get("state") or {})
            if len(raw_key) == 4:
                if "x" in st and "y" in st:
                    key = self.cell_key(st)
                else:
                    key = (raw_key[0], raw_key[1], raw_key[2], raw_key[3], 0)
            elif len(raw_key) >= 5:
                key = (raw_key[0], raw_key[1], raw_key[2], raw_key[3], raw_key[4])
            else:
                key = self.cell_key(st) if ("x" in st and "y" in st) else (0, 0, 0, 0, 0)
            cand = ArchiveCell(
                key=key,
                blob=bytes(d["blob"]),
                action_prefix=bytes(d["action_prefix"]),
                best_dist_px=float(d["best_dist_px"]),
                progress_pct=float(d["progress_pct"]),
                visits=max(1, int(d.get("visits", 1))),
                score=float(d.get("score", 1.0)),
                state=st,
                verified_frame0=bool(d.get("verified_frame0", False)),
            )
            existing = self.cells.get(key)
            if existing is None:
                self.cells[key] = cand
            else:
                ex_floor = bool(existing.state.get("on_floor", False))
                c_floor = bool(cand.state.get("on_floor", False))
                if (c_floor and not ex_floor) or (
                    c_floor == ex_floor and len(cand.action_prefix) < len(existing.action_prefix)
                ):
                    self.cells[key] = cand


class GodotVecEnv:
    """Runs num_workers Godot processes x agents_per_worker isolated SubViewports."""

    def __init__(
        self,
        num_workers: int = 4,
        agents_per_worker: int = 4,
        max_episode_frames: int = 4800,
        frontier_prob: float = 0.50,
        action_repeat: int = 2,
        seed: int = 0,
        level_map: LevelMap | None = None,
        max_archive_prefix_frames: int = DEFAULT_MAX_ARCHIVE_PREFIX_FRAMES,
        no_progress_frames: int = 1200,
        training_mode: str = "standard",
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self.agents_per_worker = max(1, int(agents_per_worker))
        self.num_envs = self.num_workers * self.agents_per_worker
        self.max_episode_frames = max_episode_frames
        self.max_archive_prefix_frames = max(1, int(max_archive_prefix_frames))
        self.training_mode: str = "speedrun" if str(training_mode).lower() == "speedrun" else "standard"
        self.frontier_budget_frames = min(max_episode_frames, 3600 if self.training_mode == "speedrun" else 2400)
        self.no_progress_frames = max(120, min(max_episode_frames, int(no_progress_frames)))
        self.best_completion_frames: int | None = None
        self.best_split_frames: dict[int, int] = {}
        self.last_wavefront_band: int | None = None
        self.last_wavefront_gap_sec: float = 0.0
        self.last_wavefront_fast_lead_pct: float = 0.0
        self.last_wavefront_fast_lead_sec: float = 0.0
        self.wavefront_stagnant_iters: int = 0
        self.last_godot_ipc_s: float = 0.0
        self.frontier_prob = frontier_prob
        self.action_repeat = 1 if self.training_mode == "speedrun" else max(1, int(action_repeat))
        self.level_map = level_map or LevelMap()
        self.rng = random.Random(seed)

        self.archive = GoExploreArchive(max_cells=8192, seed=seed)
        self.visit_counts: dict[tuple[int, int, int, int, int], int] = {}

        # Launch workers in parallel for fast startup
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers)
        futs = [
            self._executor.submit(GodotWorker, self.agents_per_worker, wid)
            for wid in range(self.num_workers)
        ]
        self.workers: list[GodotWorker] = [f.result() for f in futs]

        # Per-env episode tracking (compact bytearrays for action histories)
        self.ep_actions: list[bytearray] = [bytearray() for _ in range(self.num_envs)]
        self.ep_best_dist: np.ndarray = np.full(self.num_envs, self.level_map.spawn_dist_px, dtype=np.float32)
        self.ep_best_prog: np.ndarray = np.zeros(self.num_envs, dtype=np.float32)
        self.ep_frames: np.ndarray = np.zeros(self.num_envs, dtype=np.int32)
        self.ep_steps_since_reset: np.ndarray = np.zeros(self.num_envs, dtype=np.int32)
        self.ep_frames_since_progress: np.ndarray = np.zeros(self.num_envs, dtype=np.int32)
        self.ep_from_frontier: np.ndarray = np.zeros(self.num_envs, dtype=bool)
        self.ep_max_speed: np.ndarray = np.zeros(self.num_envs, dtype=np.float32)
        self.ep_had_anomaly_hint: list[bool] = [False] * self.num_envs
        self.global_best_dist: float = self.level_map.spawn_dist_px
        self.respawn_count: int = 0
        self.respawn_events: list[dict[str, Any]] = []

        # Reward weights (dynamically sharpened in Speedrun Mode)
        self.w_prog = 0.05
        self.w_time = 0.007 if self.training_mode == "speedrun" else 0.002
        self.w_count_novelty = 0.03 if self.training_mode == "speedrun" else 0.15
        self.w_vel = 0.015 if self.training_mode == "speedrun" else 0.0
        self.w_idle_socd = 0.004 if self.training_mode == "speedrun" else 0.0
        self.completion_base = 50.0
        self.completion_speed_bonus = 500.0

    def band_sampling_weights(self) -> list[float]:
        """Compute per-10%-band sampling weights emphasizing slow tower segments."""
        weights: list[float] = []
        for b in range(10):
            hi_pct = (b + 1) * 10
            lo_pct = b * 10
            f_hi = self.best_split_frames.get(hi_pct)
            f_lo = 0 if lo_pct == 0 else self.best_split_frames.get(lo_pct)
            if f_hi is not None and f_lo is not None and f_hi > f_lo:
                seg_sec = (f_hi - f_lo) / float(PHYSICS_HZ)
                # Slow 25s bands get ~4x weight vs fast 5s bands; floor 1.0 keeps every band active
                weights.append(max(1.0, min(6.0, seg_sec / 5.0)))
            else:
                weights.append(2.0)
        return weights

    def split_summary_sec(self) -> dict[str, float | None]:
        """Return compact 25/50/75/100% fastest split arrival times in seconds."""
        out: dict[str, float | None] = {}
        for m in (25, 50, 75, 100):
            f = self.best_split_frames.get(m)
            out[str(m)] = round(f / float(PHYSICS_HZ), 2) if f is not None else None
        return out

    def wavefront_info(self) -> tuple[int | None, float]:
        """Return (wavefront_band, wavefront_gap_sec) for live telemetry & stagnation detection."""
        wf_band, wf_gap, _ru = self.archive.find_wavefront_band(self.best_completion_frames)
        self.last_wavefront_band = wf_band
        self.last_wavefront_gap_sec = round(wf_gap, 2)
        lead_pct, lead_sec = self.archive.wavefront_fast_lead(wf_band, gap_sec=wf_gap)
        self.last_wavefront_fast_lead_pct = lead_pct
        self.last_wavefront_fast_lead_sec = lead_sec
        return wf_band, float(wf_gap)

    def set_speedrun_target(self, best_completion_frames: int | None) -> int:
        """Activate/update post-completion speedrun optimization mode.

        Prunes archive cells slower than current PB and sharpens time/speed incentives.
        Returns number of slow archive cells pruned.
        """
        if best_completion_frames is None or best_completion_frames <= 0:
            return 0
        self.best_completion_frames = int(best_completion_frames)
        prev_100 = self.best_split_frames.get(100)
        if prev_100 is None or self.best_completion_frames < prev_100:
            self.best_split_frames[100] = self.best_completion_frames
        self.w_time = 0.007 if self.training_mode == "speedrun" else 0.006
        self.w_count_novelty = 0.03 if self.training_mode == "speedrun" else 0.04
        return self.archive.prune_slower_than(self.best_completion_frames)

    @property
    def archive_peak_prog(self) -> float:
        """Live Go-Explore frontier peak progress (%) across archived cells."""
        return self.archive.peak_progress_pct

    def _split_idx(self, env_idx: int) -> tuple[int, int]:
        return divmod(env_idx, self.agents_per_worker)

    def _clear_env_slot(self, env_i: int) -> None:
        self.ep_actions[env_i].clear()
        self.ep_best_dist[env_i] = self.level_map.spawn_dist_px
        self.ep_best_prog[env_i] = 0.0
        self.ep_frames[env_i] = 0
        self.ep_steps_since_reset[env_i] = 0
        self.ep_frames_since_progress[env_i] = 0
        self.ep_from_frontier[env_i] = False
        self.ep_max_speed[env_i] = 0.0
        self.ep_had_anomaly_hint[env_i] = False

    def _respawn_worker(self, wid: int, reason: Exception | str | None = None) -> list[dict[str, Any]]:
        """Replace a hung/disconnected Godot worker, log diagnostics, and cleanly reset its slots."""
        self.respawn_count += 1
        old = self.workers[wid]
        diag: dict[str, Any] = {}
        try:
            diag = old.diagnostics()
        except Exception:
            diag = {"worker_id": wid, "exit_code": None, "last_cmd": "unknown", "elapsed_s": 0.0, "stderr_tail": ""}
        event = {
            "ts": time.time(),
            "respawn_num": self.respawn_count,
            "reason": repr(reason) if isinstance(reason, Exception) else str(reason or ""),
            **diag,
        }
        self.respawn_events.append(event)
        if len(self.respawn_events) > 100:
            self.respawn_events = self.respawn_events[-100:]
        stderr_preview = (event.get("stderr_tail") or "").replace("\n", " | ")[:400]
        msg = (
            f"[GodotWorker respawn #{self.respawn_count}] wid={wid} pid={event.get('pid')} "
            f"exit_code={event.get('exit_code')} last_cmd={event.get('last_cmd')} "
            f"(age={event.get('last_cmd_age_s')}s) elapsed={event.get('elapsed_s')}s "
            f"reason={event['reason']}"
            + (f" stderr={stderr_preview}" if stderr_preview else "")
        )
        logger.warning(msg)
        print(msg, file=sys.stderr, flush=True)
        try:
            old.close()
        except Exception:
            pass
        new_w = GodotWorker(self.agents_per_worker, wid)
        self.workers[wid] = new_w
        r_states = new_w.reset(None)
        base = wid * self.agents_per_worker
        for aid in range(self.agents_per_worker):
            self._clear_env_slot(base + aid)
        return r_states

    def _safe_step_worker(self, wid: int, act_bytes: bytes, rep: int) -> list[dict[str, Any]]:
        try:
            return self.workers[wid].step(act_bytes, rep)
        except (TimeoutError, ConnectionError, OSError) as exc:
            return self._respawn_worker(wid, reason=exc)

    def reset_all(self) -> np.ndarray:
        def _reset_one(wid: int) -> list[dict[str, Any]]:
            try:
                return self.workers[wid].reset(None)
            except (TimeoutError, ConnectionError, OSError) as exc:
                return self._respawn_worker(wid, reason=exc)

        futs = [self._executor.submit(_reset_one, wid) for wid in range(self.num_workers)]
        worker_states = [f.result() for f in futs]
        states = [s for ws in worker_states for s in ws]
        for i in range(self.num_envs):
            self._clear_env_slot(i)
        return self.level_map.build_observations(states)

    def resize_workers(
        self,
        new_num_workers: int,
        current_obs: np.ndarray | None = None,
    ) -> np.ndarray:
        """Dynamically scale Godot worker count up or down mid-training with zero lost archive/state."""
        target = max(1, min(int(new_num_workers), CPU_COUNT))
        if target == self.num_workers:
            return current_obs if current_obs is not None else self.reset_all()

        old_workers = self.num_workers
        new_n_envs = target * self.agents_per_worker

        if target < old_workers:
            # Scale down: gracefully close excess workers and slice tracking arrays
            for w in self.workers[target:]:
                try:
                    w.close()
                except Exception:
                    pass
            self.workers = self.workers[:target]
            self._executor.shutdown(wait=False)
            self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=target)

            self.ep_actions = self.ep_actions[:new_n_envs]
            self.ep_best_dist = self.ep_best_dist[:new_n_envs].copy()
            self.ep_best_prog = self.ep_best_prog[:new_n_envs].copy()
            self.ep_frames = self.ep_frames[:new_n_envs].copy()
            self.ep_steps_since_reset = self.ep_steps_since_reset[:new_n_envs].copy()
            self.ep_frames_since_progress = self.ep_frames_since_progress[:new_n_envs].copy()
            self.ep_from_frontier = self.ep_from_frontier[:new_n_envs].copy()
            self.ep_max_speed = self.ep_max_speed[:new_n_envs].copy()
            self.ep_had_anomaly_hint = self.ep_had_anomaly_hint[:new_n_envs]
            self.num_workers = target
            self.num_envs = new_n_envs
            if current_obs is not None and len(current_obs) >= new_n_envs:
                return current_obs[:new_n_envs].copy()
            return self.reset_all()

        # Scale up: spawn additional workers in parallel and append their slots
        delta_workers = target - old_workers
        delta_envs = delta_workers * self.agents_per_worker
        self._executor.shutdown(wait=False)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=target)

        futs = [
            self._executor.submit(GodotWorker, self.agents_per_worker, wid)
            for wid in range(old_workers, target)
        ]
        spawned: list[GodotWorker] = [f.result() for f in futs]
        self.workers.extend(spawned)

        self.ep_actions.extend(bytearray() for _ in range(delta_envs))
        self.ep_best_dist = np.concatenate(
            [self.ep_best_dist, np.full(delta_envs, self.level_map.spawn_dist_px, dtype=np.float32)]
        )
        self.ep_best_prog = np.concatenate([self.ep_best_prog, np.zeros(delta_envs, dtype=np.float32)])
        self.ep_frames = np.concatenate([self.ep_frames, np.zeros(delta_envs, dtype=np.int32)])
        self.ep_steps_since_reset = np.concatenate(
            [self.ep_steps_since_reset, np.zeros(delta_envs, dtype=np.int32)]
        )
        self.ep_frames_since_progress = np.concatenate(
            [self.ep_frames_since_progress, np.zeros(delta_envs, dtype=np.int32)]
        )
        self.ep_from_frontier = np.concatenate([self.ep_from_frontier, np.zeros(delta_envs, dtype=bool)])
        self.ep_max_speed = np.concatenate([self.ep_max_speed, np.zeros(delta_envs, dtype=np.float32)])
        self.ep_had_anomaly_hint.extend([False] * delta_envs)
        self.num_workers = target
        self.num_envs = new_n_envs

        # Reset newly spawned workers and optionally seed frontier_prob of them onto Go-Explore frontier
        rfuts = [self._executor.submit(self.workers[wid].reset, None) for wid in range(old_workers, target)]
        new_states: list[dict[str, Any]] = []
        for offset_w, fut in enumerate(rfuts):
            wid = old_workers + offset_w
            w_states = fut.result()
            for aid, st in enumerate(w_states):
                env_i = wid * self.agents_per_worker + aid
                self._clear_env_slot(env_i)
                use_frontier = (
                    self.frontier_prob > 0.0
                    and len(self.archive.cells) >= 4
                    and self.rng.random() < self.frontier_prob
                )
                if use_frontier:
                    cell = self.archive.sample(best_completion_frames=self.best_completion_frames)
                    if cell is not None:
                        try:
                            if self.workers[wid].restore(aid, cell.blob):
                                self.ep_actions[env_i] = bytearray(cell.action_prefix)
                                self.ep_frames[env_i] = len(cell.action_prefix)
                                self.ep_best_dist[env_i] = cell.best_dist_px
                                self.ep_best_prog[env_i] = cell.progress_pct
                                self.ep_from_frontier[env_i] = True
                                if cell.state:
                                    st = _compact_state(cell.state)
                                    st["frame"] = len(cell.action_prefix)
                                    st["completed"] = False
                                    st["just_completed"] = False
                        except Exception:
                            pass
                new_states.append(st)

        new_obs = self.level_map.build_observations(new_states)
        if current_obs is not None and len(current_obs) == old_workers * self.agents_per_worker:
            return np.concatenate([current_obs, new_obs], axis=0)
        return self.reset_all()

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Step all envs by self.action_repeat physics frames.

        Returns (obs, rewards, dones, finished_episodes).
        """
        rep = self.action_repeat
        t_ipc_total = 0.0
        t_ipc0 = time.perf_counter()
        chunks = [
            actions[wid * self.agents_per_worker : (wid + 1) * self.agents_per_worker]
            for wid in range(self.num_workers)
        ]
        futs = [
            self._executor.submit(
                self._safe_step_worker,
                wid,
                bytes(int(a) & 7 for a in chunks[wid]),
                rep,
            )
            for wid in range(self.num_workers)
        ]
        worker_states = [f.result() for f in futs]
        t_ipc_total += time.perf_counter() - t_ipc0
        states = [s for ws in worker_states for s in ws]

        n = self.num_envs
        lm = self.level_map
        xs = np.fromiter((s["x"] for s in states), dtype=np.float32, count=n)
        ys = np.fromiter((s["y"] for s in states), dtype=np.float32, count=n)
        vxs = np.fromiter((s["vx"] for s in states), dtype=np.float32, count=n)
        vys = np.fromiter((s["vy"] for s in states), dtype=np.float32, count=n)
        completed_arr = np.fromiter((bool(s["completed"]) for s in states), dtype=bool, count=n)

        # Vectorized BFS distance (and downhill gradient in Dedicated Speedrun Mode)
        dedicated_sr = self.training_mode == "speedrun"
        if dedicated_sr:
            dpx_arr, gdx_arr, gdy_arr = lm.query_dist_and_grad_batch(xs, ys)
        else:
            dpx_arr = lm.query_dist_batch(xs, ys)
            gdx_arr = gdy_arr = None
        if lm.spawn_dist_px > 1e-6:
            prog_arr = np.clip((1.0 - dpx_arr / float(lm.spawn_dist_px)) * 100.0, 0.0, 100.0).astype(np.float32)
        else:
            prog_arr = np.zeros(n, dtype=np.float32)
        prog_arr = np.where(completed_arr, np.float32(100.0), prog_arr)

        spd_arr = np.hypot(vxs, vys)
        self.ep_max_speed = np.maximum(self.ep_max_speed, spd_arr)

        gx_arr = np.floor(xs * lm._inv_tile_size).astype(np.int32) - lm.min_cx
        gy_arr = np.floor(ys * lm._inv_tile_size).astype(np.int32) - lm.min_cy
        in_grid = (gx_arr >= 0) & (gx_arr < lm.width) & (gy_arr >= 0) & (gy_arr < lm.height)
        solid_arr = np.zeros(n, dtype=bool)
        if np.any(in_grid):
            solid_arr[in_grid] = lm.solid[gy_arr[in_grid], gx_arr[in_grid]] != 0

        anomaly_arr = (
            ((spd_arr > 460.0) & (vys < -10.0))
            | (np.abs(vxs) > 160.0)
            | solid_arr
            | (xs < lm.wb_left - 2.0)
            | (xs > lm.wb_right + 2.0)
        )

        # Vectorized high-water-mark BFS progress & Speedrun Mode velocity/action shaping
        speedrun_active = dedicated_sr or (self.best_completion_frames is not None)
        rewards = np.full(n, -self.w_time * rep, dtype=np.float32)
        improved_mask = dpx_arr < self.ep_best_dist
        gain_px_arr = np.where(improved_mask, self.ep_best_dist - dpx_arr, np.float32(0.0))
        rewards += np.float32(self.w_prog) * gain_px_arr
        if dedicated_sr and gdx_arr is not None and gdy_arr is not None:
            # Reward continuous downhill momentum along BFS path & discourage L+R SOCD / idle hesitation
            vel_align = np.maximum(np.float32(0.0), (vxs * gdx_arr + vys * gdy_arr) * np.float32(1.0 / 120.0))
            rewards += np.float32(self.w_vel * rep) * np.minimum(vel_align, np.float32(2.5))
            acts_u8 = np.asarray(actions, dtype=np.uint8) & np.uint8(7)
            is_frozen_arr = np.fromiter((bool(s["is_frozen"]) for s in states), dtype=bool, count=n)
            socd_jitter = (~is_frozen_arr) & ((acts_u8 == 3) | (acts_u8 == 7))
            rewards -= np.where(socd_jitter, np.float32(self.w_idle_socd * rep), np.float32(0.0))
        self.ep_best_dist = np.where(improved_mask, dpx_arr, self.ep_best_dist)
        self.ep_best_prog = np.maximum(self.ep_best_prog, prog_arr)

        dones = np.zeros(n, dtype=bool)
        finished_episodes: list[dict[str, Any]] = []
        to_reset_by_worker: dict[int, list[int]] = {}
        snap_candidates: list[tuple[int, dict[str, Any], float, float, bool]] = []
        eff_prefix_cap = (
            min(self.max_archive_prefix_frames, self.best_completion_frames - 1)
            if self.best_completion_frames is not None
            else self.max_archive_prefix_frames
        )

        for i, st in enumerate(states):
            act = int(actions[i]) & 7
            prev_frame = int(self.ep_frames[i])
            cur_frame = int(st["frame"])
            delta_frames = max(0, cur_frame - prev_frame)
            if delta_frames > 0:
                self.ep_actions[i].extend([act] * delta_frames)
                self.ep_steps_since_reset[i] += delta_frames
            self.ep_frames[i] = cur_frame

            if gain_px_arr[i] >= 4.0:
                self.ep_frames_since_progress[i] = 0
            else:
                self.ep_frames_since_progress[i] += delta_frames

            dpx = float(dpx_arr[i])
            prog = float(prog_arr[i])
            anomaly_hint = bool(anomaly_arr[i])
            if anomaly_hint:
                self.ep_had_anomaly_hint[i] = True

            # Count-based visitation novelty bonus
            ckey = GoExploreArchive.cell_key(st)
            cnt = self.visit_counts.get(ckey, 0) + 1
            self.visit_counts[ckey] = cnt
            rew_extra = self.w_count_novelty / math.sqrt(float(cnt))

            # Go-Explore archive candidate + Speedrun split-pace bonus
            interesting = (
                anomaly_hint
                or (st["is_frozen"] and st["on_floor"])
                or (bool(st.get("active_tiles")) and st["on_floor"])
                or (dpx < self.global_best_dist - 12.0)
            )
            if dpx < self.global_best_dist:
                self.global_best_dist = dpx
            existing_cell = self.archive.cells.get(ckey)
            wants_faster_replace = bool(
                speedrun_active
                and existing_cell is not None
                and len(self.ep_actions[i]) < len(existing_cell.action_prefix)
            )
            if (
                speedrun_active
                and existing_cell is not None
                and len(self.ep_actions[i]) + 15 < len(existing_cell.action_prefix)
            ):
                rew_extra += 0.35
                interesting = True
            wants_floor_upgrade = bool(
                st["on_floor"]
                and existing_cell is not None
                and not bool(existing_cell.state.get("on_floor", False))
            )
            completed = bool(completed_arr[i])
            if not completed and (existing_cell is None or interesting or wants_floor_upgrade or wants_faster_replace):
                if len(self.ep_actions[i]) <= eff_prefix_cap:
                    if interesting or cnt == 1 or wants_floor_upgrade or wants_faster_replace:
                        snap_candidates.append((i, st, dpx, prog, interesting))

            # 5% Split PB tracking & bonus in Dedicated Speedrun Mode (100% only via verified Frame-0 curator)
            if dedicated_sr and prog >= 5.0 and cur_frame > 0:
                m_band = min(95, int(prog // 5.0) * 5)
                prev_sf = self.best_split_frames.get(m_band)
                if prev_sf is None or cur_frame < prev_sf:
                    saved_f = (prev_sf - cur_frame) if prev_sf is not None else 0
                    self.best_split_frames[m_band] = cur_frame
                    if prev_sf is not None and saved_f > 0:
                        rew_extra += min(8.0, 2.0 + 0.15 * float(saved_f))

            # Completion bonus (with extra PB-beating reward in Speedrun Mode)
            if completed:
                cur_f = int(self.ep_frames[i])
                secs = max(0.5, cur_f / float(PHYSICS_HZ))
                rew_extra += self.completion_base + self.completion_speed_bonus / secs
                if self.best_completion_frames is not None and cur_f < self.best_completion_frames:
                    rew_extra += 200.0 + 2.0 * float(self.best_completion_frames - cur_f)

            rewards[i] += np.float32(rew_extra)

            pb_cutoff = (
                self.best_completion_frames is not None
                and self.ep_frames[i] >= self.best_completion_frames + 60
            )
            stagnated = self.ep_frames_since_progress[i] >= self.no_progress_frames
            if self.ep_from_frontier[i]:
                timeout = (
                    self.ep_steps_since_reset[i] >= self.frontier_budget_frames
                    or stagnated
                    or pb_cutoff
                )
            else:
                timeout = (
                    self.ep_frames[i] >= self.max_episode_frames
                    or stagnated
                    or pb_cutoff
                )

            if completed or timeout:
                dones[i] = True
                finished_episodes.append(
                    {
                        "env_idx": i,
                        "actions": bytes(self.ep_actions[i]),
                        "completed": completed,
                        "frames": int(self.ep_frames[i]),
                        "max_progress_pct": float(self.ep_best_prog[i]),
                        "peak_speed": float(self.ep_max_speed[i]),
                        "anomaly_hint": bool(self.ep_had_anomaly_hint[i]),
                        "from_frontier": bool(self.ep_from_frontier[i]),
                    }
                )
                wid, aid = self._split_idx(i)
                to_reset_by_worker.setdefault(wid, []).append(aid)

        # Capture top-6 highest-progress Go-Explore snapshots in PARALLEL across workers (v7)
        if len(snap_candidates) > 6:
            snap_candidates.sort(
                key=lambda item: (
                    -item[3],  # highest progress_pct first
                    0 if item[1].get("on_floor") else 1,
                    0 if item[4] else 1,
                )
            )
            snap_candidates = snap_candidates[:6]

        snaps_by_worker: dict[int, list[tuple[int, int, dict[str, Any], float, float, bool]]] = {}
        for env_i, st, dpx, prog, interesting in snap_candidates:
            if dones[env_i]:
                continue
            wid, aid = self._split_idx(env_i)
            snaps_by_worker.setdefault(wid, []).append((env_i, aid, st, dpx, prog, interesting))

        if snaps_by_worker:
            def _snap_worker(w_id: int, items_w: list[tuple[int, int, dict[str, Any], float, float, bool]]):
                out_w: list[tuple[int, bytes, dict[str, Any], float, float, bool]] = []
                for e_i, a_id, st_w, dpx_w, prog_w, intr_w in items_w:
                    blob_w = self.workers[w_id].snapshot(a_id)
                    out_w.append((e_i, blob_w, st_w, dpx_w, prog_w, intr_w))
                return out_w

            t_s0 = time.perf_counter()
            if len(snaps_by_worker) == 1:
                wid_only, items_only = next(iter(snaps_by_worker.items()))
                snap_futs = [(wid_only, None, items_only)]
            else:
                snap_futs = [
                    (w_id, self._executor.submit(_snap_worker, w_id, items_w), items_w)
                    for w_id, items_w in snaps_by_worker.items()
                ]
            for w_id, fut, items_w in snap_futs:
                try:
                    res_w = _snap_worker(w_id, items_w) if fut is None else fut.result()
                    for e_i, blob_w, st_w, dpx_w, prog_w, intr_w in res_w:
                        self.archive.maybe_add(
                            st_w,
                            blob_w,
                            self.ep_actions[e_i],
                            dpx_w,
                            prog_w,
                            intr_w,
                            best_completion_frames=self.best_completion_frames,
                        )
                except (TimeoutError, ConnectionError, OSError) as exc:
                    r_states = self._respawn_worker(w_id, reason=exc)
                    base = w_id * self.agents_per_worker
                    for r_aid in range(self.agents_per_worker):
                        states[base + r_aid] = r_states[r_aid]
                    to_reset_by_worker.pop(w_id, None)
                except Exception:
                    pass
            t_ipc_total += time.perf_counter() - t_s0

        # Reset finished envs in PARALLEL across workers (v7):
        # Pre-sample cells deterministically on main thread, then fan out restore/reset IPC concurrently.
        if to_reset_by_worker:
            b_weights = self.band_sampling_weights() if dedicated_sr else None
            wf_band: int | None = None
            wf_gap: float | None = None
            ru_band: int | None = None
            if dedicated_sr:
                wf_band, wf_gap, ru_band = self.archive.find_wavefront_band(self.best_completion_frames)
                self.last_wavefront_band = wf_band
                self.last_wavefront_gap_sec = round(wf_gap, 2)
            reset_plans: dict[int, tuple[list[tuple[int, int, ArchiveCell]], list[int]]] = {}
            for wid, aids in to_reset_by_worker.items():
                restores_w: list[tuple[int, int, ArchiveCell]] = []
                spawns_w: list[int] = []
                for aid in aids:
                    env_i = wid * self.agents_per_worker + aid
                    use_frontier = (
                        self.frontier_prob > 0.0
                        and len(self.archive.cells) >= 4
                        and self.rng.random() < self.frontier_prob
                    )
                    if use_frontier:
                        cell = self.archive.sample(
                            best_completion_frames=self.best_completion_frames,
                            speedrun_mode=dedicated_sr,
                            band_weights=b_weights,
                            wavefront_band=wf_band,
                            runner_up_band=ru_band,
                            wavefront_stagnant_iters=self.wavefront_stagnant_iters,
                            wavefront_gap_sec=wf_gap,
                        )
                        if cell is not None:
                            restores_w.append((aid, env_i, cell))
                            continue
                    spawns_w.append(aid)
                reset_plans[wid] = (restores_w, spawns_w)

            def _exec_reset_worker(
                w_id: int,
                restores_w: list[tuple[int, int, ArchiveCell]],
                spawns_w: list[int],
            ) -> tuple[list[tuple[int, int, ArchiveCell]], list[int], list[dict[str, Any]] | None]:
                ok_restores: list[tuple[int, int, ArchiveCell]] = []
                final_spawns = list(spawns_w)
                for a_id, e_i, cell_w in restores_w:
                    ok = self.workers[w_id].restore(a_id, cell_w.blob)
                    if ok:
                        ok_restores.append((a_id, e_i, cell_w))
                    else:
                        final_spawns.append(a_id)
                r_states_w = self.workers[w_id].reset(final_spawns) if final_spawns else None
                return ok_restores, final_spawns, r_states_w

            t_r0 = time.perf_counter()
            if len(reset_plans) == 1:
                wid_only, (rest_only, sp_only) = next(iter(reset_plans.items()))
                reset_futs = [(wid_only, None, rest_only, sp_only)]
            else:
                reset_futs = [
                    (w_id, self._executor.submit(_exec_reset_worker, w_id, rest_w, sp_w), rest_w, sp_w)
                    for w_id, (rest_w, sp_w) in reset_plans.items()
                ]
            for w_id, fut, rest_w, sp_w in reset_futs:
                try:
                    ok_restores, final_spawns, r_states_w = (
                        _exec_reset_worker(w_id, rest_w, sp_w) if fut is None else fut.result()
                    )
                except (TimeoutError, ConnectionError, OSError) as exc:
                    r_states = self._respawn_worker(w_id, reason=exc)
                    base = w_id * self.agents_per_worker
                    for r_aid in range(self.agents_per_worker):
                        states[base + r_aid] = r_states[r_aid]
                    continue

                for _a_id, env_i, cell in ok_restores:
                    self.ep_actions[env_i] = bytearray(cell.action_prefix)
                    self.ep_frames[env_i] = len(cell.action_prefix)
                    self.ep_steps_since_reset[env_i] = 0
                    self.ep_frames_since_progress[env_i] = 0
                    self.ep_best_dist[env_i] = cell.best_dist_px
                    self.ep_best_prog[env_i] = cell.progress_pct
                    self.ep_from_frontier[env_i] = True
                    self.ep_max_speed[env_i] = 0.0
                    self.ep_had_anomaly_hint[env_i] = False
                    if cell.state:
                        restored_st = _compact_state(cell.state)
                        restored_st["frame"] = len(cell.action_prefix)
                        restored_st["completed"] = False
                        restored_st["just_completed"] = False
                        states[env_i] = restored_st

                if final_spawns and r_states_w is not None:
                    for aid in final_spawns:
                        env_i = w_id * self.agents_per_worker + aid
                        self._clear_env_slot(env_i)
                        states[env_i] = r_states_w[aid]
            t_ipc_total += time.perf_counter() - t_r0

        self.last_godot_ipc_s = t_ipc_total
        obs = self.level_map.build_observations(states)
        return obs, rewards, dones, finished_episodes

    def export_resume_state(self, max_archive_cells: int = 2048, max_visit_entries: int = 100_000) -> dict[str, Any]:
        """Export Go-Explore archive + visitation counts for seamless checkpoint resume."""
        vc = self.visit_counts
        if len(vc) > max_visit_entries:
            top_vc = sorted(vc.items(), key=lambda kv: kv[1], reverse=True)[:max_visit_entries]
            vc = dict(top_vc)
        else:
            vc = dict(vc)
        return {
            "archive": self.archive.export_state(
                max_save=max_archive_cells,
                speedrun_mode=(self.training_mode == "speedrun"),
            ),
            "visit_counts": vc,
            "global_best_dist": float(self.global_best_dist),
            "best_split_frames": {str(k): int(v) for k, v in self.best_split_frames.items()},
        }

    def load_resume_state(self, state: dict[str, Any] | None, rescore_bfs: bool = False) -> int:
        """Restore Go-Explore archive + visitation counts from checkpoint.

        When rescore_bfs=True, recomputes every archived cell's distance, progress,
        and score against the upgraded level map and resets global_best_dist.
        Returns the number of rescored archive cells.
        """
        if not state:
            return 0
        if state.get("archive"):
            self.archive.load_state(state["archive"])
        if state.get("visit_counts"):
            vc_norm: dict[tuple[int, int, int, int, int], int] = {}
            for k, c in state["visit_counts"].items():
                tk = tuple(int(v) for v in k)
                if len(tk) == 4:
                    key5 = (tk[0], tk[1], tk[2], tk[3], 0)
                elif len(tk) >= 5:
                    key5 = (tk[0], tk[1], tk[2], tk[3], tk[4])
                else:
                    continue
                vc_norm[key5] = vc_norm.get(key5, 0) + int(c)
            self.visit_counts = vc_norm
        if state.get("best_split_frames"):
            self.best_split_frames = {int(k): int(v) for k, v in state["best_split_frames"].items()}
        if rescore_bfs:
            n_rescored = self.archive.rescore(self.level_map)
            self.global_best_dist = min(
                [self.level_map.spawn_dist_px]
                + [c.best_dist_px for c in self.archive.cells.values()]
            )
            return n_rescored
        if state.get("global_best_dist") is not None:
            self.global_best_dist = min(float(self.global_best_dist), float(state["global_best_dist"]))
        return 0

    def trim_memory(self) -> None:
        if len(self.archive.cells) > 4096:
            sorted_cells = sorted(
                self.archive.cells.items(),
                key=lambda kv: (kv[1].score, kv[1].progress_pct),
                reverse=True,
            )[:4096]
            self.archive.cells = dict(sorted_cells)
        if len(self.visit_counts) > 200_000:
            self.visit_counts = {k: v for k, v in self.visit_counts.items() if v >= 2}

    def close(self) -> None:
        for w in self.workers:
            try:
                w.close()
            except Exception:
                pass
        self._executor.shutdown(wait=False)

    def __enter__(self) -> "GodotVecEnv":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
