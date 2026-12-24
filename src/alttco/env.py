"""Vectorized parallel Godot environment with BFS reward shaping, count novelty & Go-Explore."""

from __future__ import annotations

import concurrent.futures
import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import PHYSICS_HZ
from .ipc import GodotWorker
from .level_inspector import LevelMap


@dataclass
class ArchiveCell:
    key: tuple[int, int, int, int]
    blob: bytes
    action_prefix: list[int]
    best_dist_px: float
    progress_pct: float
    visits: int = 1
    score: float = 1.0


class GoExploreArchive:
    """Frontier archive storing interesting states (furthest cells, frozen water, high velocity)."""

    def __init__(self, max_cells: int = 2048, seed: int = 0) -> None:
        self.max_cells = max_cells
        self.cells: dict[tuple[int, int, int, int], ArchiveCell] = {}
        self.rng = random.Random(seed)

    @staticmethod
    def cell_key(st: dict[str, Any]) -> tuple[int, int, int, int]:
        gx = int(math.floor(st["x"] / 16.0))
        gy = int(math.floor(st["y"] / 16.0))
        fr = 1 if st["is_frozen"] else 0
        spd_b = min(3, int(math.hypot(st["vx"], st["vy"]) / 150.0))
        return (gx, gy, fr, spd_b)

    def maybe_add(
        self,
        st: dict[str, Any],
        blob: bytes,
        action_prefix: list[int],
        dist_px: float,
        progress_pct: float,
        interesting: bool = False,
    ) -> bool:
        key = self.cell_key(st)
        existing = self.cells.get(key)
        if existing is not None:
            if len(action_prefix) < len(existing.action_prefix):
                existing.blob = blob
                existing.action_prefix = list(action_prefix)
                existing.best_dist_px = min(existing.best_dist_px, dist_px)
                existing.progress_pct = max(existing.progress_pct, progress_pct)
                return True
            return False

        # Bonus priority for furthest progress / frozen-on-water / velocity spikes
        prio = progress_pct + (15.0 if interesting else 0.0) + (5.0 if st["active_tiles"] else 0.0)
        self.cells[key] = ArchiveCell(
            key=key,
            blob=blob,
            action_prefix=list(action_prefix),
            best_dist_px=dist_px,
            progress_pct=progress_pct,
            visits=1,
            score=prio,
        )
        if len(self.cells) > self.max_cells:
            # Drop lowest-priority / most-visited cell
            worst_key = min(
                self.cells,
                key=lambda k: self.cells[k].score / math.sqrt(self.cells[k].visits),
            )
            self.cells.pop(worst_key, None)
        return True

    def sample(self) -> ArchiveCell | None:
        if not self.cells:
            return None
        items = list(self.cells.values())
        weights = [max(0.1, (1.0 + (c.progress_pct ** 1.35) * 0.2) / math.sqrt(c.visits)) for c in items]
        chosen = self.rng.choices(items, weights=weights, k=1)[0]
        chosen.visits += 1
        return chosen


class GodotVecEnv:
    """Runs num_workers Godot processes x agents_per_worker isolated SubViewports."""

    def __init__(
        self,
        num_workers: int = 4,
        agents_per_worker: int = 4,
        max_episode_frames: int = 2400,
        frontier_prob: float = 0.30,
        action_repeat: int = 2,
        seed: int = 0,
        level_map: LevelMap | None = None,
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self.agents_per_worker = max(1, int(agents_per_worker))
        self.num_envs = self.num_workers * self.agents_per_worker
        self.max_episode_frames = max_episode_frames
        self.frontier_prob = frontier_prob
        self.action_repeat = max(1, int(action_repeat))
        self.level_map = level_map or LevelMap()
        self.rng = random.Random(seed)

        self.archive = GoExploreArchive(max_cells=2048, seed=seed)
        self.visit_counts: dict[tuple[int, int, int, int], int] = {}

        # Launch workers in parallel for fast startup
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers)
        futs = [
            self._executor.submit(GodotWorker, self.agents_per_worker, wid)
            for wid in range(self.num_workers)
        ]
        self.workers: list[GodotWorker] = [f.result() for f in futs]

        # Per-env episode tracking
        self.ep_actions: list[list[int]] = [[] for _ in range(self.num_envs)]
        self.ep_best_dist: np.ndarray = np.full(self.num_envs, self.level_map.spawn_dist_px, dtype=np.float32)
        self.ep_best_prog: np.ndarray = np.zeros(self.num_envs, dtype=np.float32)
        self.ep_frames: np.ndarray = np.zeros(self.num_envs, dtype=np.int32)
        self.ep_from_frontier: np.ndarray = np.zeros(self.num_envs, dtype=bool)
        self.ep_max_speed: np.ndarray = np.zeros(self.num_envs, dtype=np.float32)
        self.ep_had_anomaly_hint: list[bool] = [False] * self.num_envs
        self.global_best_dist: float = self.level_map.spawn_dist_px

        # Reward weights
        self.w_prog = 0.05
        self.w_time = 0.002
        self.w_count_novelty = 0.15
        self.completion_base = 50.0
        self.completion_speed_bonus = 500.0

    def _split_idx(self, env_idx: int) -> tuple[int, int]:
        return divmod(env_idx, self.agents_per_worker)

    def reset_all(self) -> np.ndarray:
        futs = [self._executor.submit(w.reset, None) for w in self.workers]
        worker_states = [f.result() for f in futs]
        states = [s for ws in worker_states for s in ws]
        for i in range(self.num_envs):
            self.ep_actions[i] = []
            self.ep_best_dist[i] = self.level_map.spawn_dist_px
            self.ep_best_prog[i] = 0.0
            self.ep_frames[i] = 0
            self.ep_from_frontier[i] = False
            self.ep_max_speed[i] = 0.0
            self.ep_had_anomaly_hint[i] = False
        return self.level_map.build_observations(states)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Step all envs by self.action_repeat physics frames.

        Returns (obs, rewards, dones, finished_episodes).
        """
        rep = self.action_repeat
        chunks = [
            actions[wid * self.agents_per_worker : (wid + 1) * self.agents_per_worker]
            for wid in range(self.num_workers)
        ]
        futs = [
            self._executor.submit(self.workers[wid].step, bytes(int(a) & 7 for a in chunks[wid]), rep)
            for wid in range(self.num_workers)
        ]
        worker_states = [f.result() for f in futs]
        states = [s for ws in worker_states for s in ws]

        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        finished_episodes: list[dict[str, Any]] = []
        to_reset_by_worker: dict[int, list[int]] = {}
        snap_candidates: list[tuple[int, dict[str, Any], float, float, bool]] = []

        for i, st in enumerate(states):
            act = int(actions[i]) & 7
            if not st["completed"]:
                self.ep_actions[i].extend([act] * rep)
            self.ep_frames[i] = int(st["frame"])

            dpx, _, _ = self.level_map.query_dist_and_grad(st["x"], st["y"])
            prog = 100.0 if st["completed"] else self.level_map.progress_pct(dpx)
            spd = math.hypot(st["vx"], st["vy"])
            if spd > self.ep_max_speed[i]:
                self.ep_max_speed[i] = spd

            # One-time high-water-mark BFS progress reward
            rew = -self.w_time * rep
            if dpx < self.ep_best_dist[i]:
                rew += self.w_prog * float(self.ep_best_dist[i] - dpx)
                self.ep_best_dist[i] = dpx
            if prog > self.ep_best_prog[i]:
                self.ep_best_prog[i] = prog

            # Count-based visitation novelty bonus
            ckey = GoExploreArchive.cell_key(st)
            cnt = self.visit_counts.get(ckey, 0) + 1
            self.visit_counts[ckey] = cnt
            rew += self.w_count_novelty / math.sqrt(float(cnt))

            # Anomaly hint check for snapshot/curation priority
            anomaly_hint = (
                (spd > 460.0 and st["vy"] < -10.0)
                or abs(st["vx"]) > 160.0
                or self.level_map.is_solid(st["x"], st["y"])
                or st["x"] < self.level_map.wb_left - 2.0
                or st["x"] > self.level_map.wb_right + 2.0
            )
            if anomaly_hint:
                self.ep_had_anomaly_hint[i] = True

            # Go-Explore archive candidate
            interesting = anomaly_hint or (st["is_frozen"] and st["on_floor"]) or (dpx < self.global_best_dist - 12.0)
            if dpx < self.global_best_dist:
                self.global_best_dist = dpx
            if not st["completed"] and (
                ckey not in self.archive.cells or interesting
            ):
                if len(self.ep_actions[i]) <= self.max_episode_frames:
                    if len(snap_candidates) < 6 and (interesting or cnt == 1):
                        snap_candidates.append((i, st, dpx, prog, interesting))

            # Completion bonus
            completed = bool(st["completed"])
            if completed:
                secs = max(0.5, self.ep_frames[i] / float(PHYSICS_HZ))
                rew += self.completion_base + self.completion_speed_bonus / secs

            rewards[i] = rew

            timeout = self.ep_frames[i] >= self.max_episode_frames
            if completed or timeout:
                dones[i] = True
                finished_episodes.append(
                    {
                        "env_idx": i,
                        "actions": list(self.ep_actions[i]),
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

        # Capture Go-Explore snapshots before resetting
        for env_i, st, dpx, prog, interesting in snap_candidates:
            if dones[env_i]:
                continue
            wid, aid = self._split_idx(env_i)
            try:
                blob = self.workers[wid].snapshot(aid)
                self.archive.maybe_add(st, blob, self.ep_actions[env_i], dpx, prog, interesting)
            except Exception:
                pass

        # Reset finished envs (~70% spawn, ~30% sampled Go-Explore frontier)
        if to_reset_by_worker:
            for wid, aids in to_reset_by_worker.items():
                spawn_aids: list[int] = []
                for aid in aids:
                    env_i = wid * self.agents_per_worker + aid
                    use_frontier = (
                        self.frontier_prob > 0.0
                        and len(self.archive.cells) >= 4
                        and self.rng.random() < self.frontier_prob
                    )
                    if use_frontier:
                        cell = self.archive.sample()
                        if cell is not None and self.workers[wid].restore(aid, cell.blob):
                            self.ep_actions[env_i] = list(cell.action_prefix)
                            self.ep_best_dist[env_i] = cell.best_dist_px
                            self.ep_best_prog[env_i] = cell.progress_pct
                            self.ep_from_frontier[env_i] = True
                            self.ep_max_speed[env_i] = 0.0
                            self.ep_had_anomaly_hint[env_i] = False
                            continue
                    spawn_aids.append(aid)

                if spawn_aids:
                    r_states = self.workers[wid].reset(spawn_aids)
                    for aid in spawn_aids:
                        env_i = wid * self.agents_per_worker + aid
                        self.ep_actions[env_i] = []
                        self.ep_best_dist[env_i] = self.level_map.spawn_dist_px
                        self.ep_best_prog[env_i] = 0.0
                        self.ep_frames[env_i] = 0
                        self.ep_from_frontier[env_i] = False
                        self.ep_max_speed[env_i] = 0.0
                        self.ep_had_anomaly_hint[env_i] = False
                    # Replace returned state entries for spawn resets
                    for aid in spawn_aids:
                        states[wid * self.agents_per_worker + aid] = r_states[aid]

        obs = self.level_map.build_observations(states)
        return obs, rewards, dones, finished_episodes

    def trim_memory(self) -> None:
        if len(self.archive.cells) > 1024:
            sorted_cells = sorted(
                self.archive.cells.items(),
                key=lambda kv: kv[1].score,
                reverse=True,
            )[:1024]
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
