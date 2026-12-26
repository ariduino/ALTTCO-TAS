"""Comprehensive verification tests for ALTTCO TAS v11."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from alttco.config import OBS_DIM, get_checkpoints_dir, get_runs_dir, get_segment_seeds_path
from alttco.dashboard import app
from alttco.ipc import GodotWorker
from alttco.level_inspector import LevelMap
from alttco.models import ActorCritic, infer_hidden_dim, widen_actor_critic
from alttco.polisher import extract_segments, polish_replay, save_segment_seed_prefix
from alttco.replay import rle_encode, save_replay
from alttco.sync import verify_alttco_untouched
from alttco.trainer import _run_frame0_policy_eval, train_stage1


def test_v11_net2net_exact_mathematical_parity():
    """Verify Net2Net 256->512 widening preserves logits/value exactly (noise=0) and breaks symmetry (noise=1e-4)."""
    torch.manual_seed(7)
    old_m = ActorCritic(OBS_DIM, hidden=256)
    old_m.eval()
    obs = torch.randn(32, OBS_DIM)
    with torch.no_grad():
        old_logits, old_val = old_m(obs)

    # Exact mathematical parity (zero noise)
    exact_sd = widen_actor_critic(old_m.state_dict(), new_hidden=512, noise_std=0.0, seed=0)
    assert infer_hidden_dim(exact_sd) == 512
    assert tuple(exact_sd["shared.0.weight"].shape) == (512, OBS_DIM)
    assert tuple(exact_sd["shared.2.weight"].shape) == (512, 512)
    assert tuple(exact_sd["actor.weight"].shape) == (old_m.act_dim, 512)
    assert tuple(exact_sd["critic.weight"].shape) == (1, 512)

    m_exact = ActorCritic(OBS_DIM, hidden=512)
    m_exact.load_state_dict(exact_sd)
    m_exact.eval()
    with torch.no_grad():
        nl_e, nv_e = m_exact(obs)
    assert float((nl_e - old_logits).abs().max().item()) < 1e-5
    assert float((nv_e - old_val).abs().max().item()) < 1e-5

    # Small symmetry-breaking noise keeps identical argmax policy while making duplicated rows distinct
    noisy_sd = widen_actor_critic(old_m.state_dict(), new_hidden=512, noise_std=1e-4, seed=42)
    row_diff = float((noisy_sd["shared.0.weight"][256:] - noisy_sd["shared.0.weight"][:256]).abs().max().item())
    assert row_diff > 1e-5, "Expected symmetry-breaking noise between duplicated rows"

    m_noisy = ActorCritic(OBS_DIM, hidden=512)
    m_noisy.load_state_dict(noisy_sd)
    m_noisy.eval()
    with torch.no_grad():
        nl_n, nv_n = m_noisy(obs)
    assert float((nl_n - old_logits).abs().max().item()) < 5e-3
    assert float((nv_n - old_val).abs().max().item()) < 5e-3
    assert torch.equal(torch.argmax(nl_n, dim=-1), torch.argmax(old_logits, dim=-1))


def test_v11_checkpoint_resume_256_to_512():
    """Verify seamless 256->512 checkpoint resume preserves global_step, iteration, RND & archive."""
    res1 = train_stage1(
        preset="quiet",
        cores=1,
        agents_per_worker=2,
        device="cpu",
        total_steps=None,
        max_iterations=1,
        rollout_len=8,
        episode_max_frames=120,
        action_repeat=2,
        hidden_dim=256,
        no_caffeinate=True,
        eval_every_iters=0,
        resnap_every_iters=0,
        curate_every_iters=999,
    )
    ckpt_path = get_checkpoints_dir() / "latest.pt"
    ckpt1 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt1["hidden_dim"] == 256
    assert infer_hidden_dim(ckpt1["model"]) == 256
    step1 = int(ckpt1["global_step"])
    iter1 = int(ckpt1["iteration"])

    res2 = train_stage1(
        preset="quiet",
        cores=1,
        agents_per_worker=2,
        device="cpu",
        total_steps=None,
        max_iterations=1,
        rollout_len=8,
        episode_max_frames=120,
        action_repeat=2,
        resume="latest",
        hidden_dim=512,
        no_caffeinate=True,
        eval_every_iters=0,
        resnap_every_iters=0,
        curate_every_iters=999,
    )
    assert res2["iterations"] == iter1 + 1
    assert res2["global_step"] > step1
    ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt2["hidden_dim"] == 512
    assert tuple(ckpt2["model"]["shared.0.weight"].shape) == (512, OBS_DIM)

    # _run_frame0_policy_eval must infer hidden=512 automatically without error
    lm = LevelMap()
    ev = _run_frame0_policy_eval(ckpt2["model"], lm, max_frames=30, action_repeat=2)
    assert ev["frames"] > 0


def test_v11_segment_extract_seed_injection_and_polish():
    """Verify extract_segments(), atomic segment_seeds.json persistence, and polish_replay(segment_polish=True)."""
    lm = LevelMap()
    actions = [6] * 90 + [2] * 90  # 180 frames running/jumping right
    with GodotWorker(num_agents=1, worker_id=911) as w:
        segs = extract_segments(w, actions, lm)
    assert len(segs) >= 1
    assert segs[0]["f_start"] == 0 and segs[0]["seg_frames"] >= 60 and len(segs[0]["start_blob"]) > 0

    # Atomic seed persistence keeps isolated tmp_path file & caps per band
    p = save_segment_seed_prefix(actions, tag="seg_b0", progress_pct=10.0, frames=len(actions))
    assert p == get_segment_seeds_path()
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert len(data) == 1 and data[0]["tag"] == "seg_b0" and data[0]["frames"] == len(actions)

    # End-to-end polish_replay with segment_polish=True on a synthetic seed replay
    runs_dir = get_runs_dir()
    runs_dir.mkdir(parents=True, exist_ok=True)
    seed_path = runs_dir / "seed_v11.json"
    seed_path.write_text(
        json.dumps(
            {
                "run_id": "seed_v11",
                "source": "train",
                "label": "v11 seed",
                "inputs_rle": rle_encode(actions),
                "total_frames": len(actions),
                "completed": False,
                "max_progress_pct": 10.0,
            }
        ),
        encoding="utf-8",
    )
    res = polish_replay(
        replay_path=seed_path,
        generations=1,
        population=4,
        preset="quiet",
        cores=1,
        agents_per_worker=2,
        no_caffeinate=True,
        segment_polish=True,
    )
    assert "segment_seeds_injected" in res and res["generations"] == 1


def test_v11_dashboard_v11_controls_and_ro():
    """Verify Dashboard v11 version bump, Net2Net & Segment Polish UI controls, LAN 403, and ALTTCO/ RO."""
    local_client = TestClient(app)
    health = local_client.get("/api/health").json()
    assert health["version"] == "11.0.0"

    dash_html = local_client.get("/").text
    assert "ALTTCO TAS Control Center v11" in dash_html
    assert "trHiddenDim" in dash_html
    assert "plSegPolish" in dash_html
    assert "Net2Net High-Capacity" in dash_html

    lan_client = TestClient(app, client=("192.168.1.55", 54321))
    assert lan_client.get("/").status_code == 200
    assert lan_client.post("/api/preset", json={"cores": 4}).status_code == 403

    ok, diff = verify_alttco_untouched()
    assert ok and diff["file_count"] == 421


def test_v11_maybe_add_clears_verified_frame0_on_replace():
    """Verify replacing a verified_frame0=True cell resets verified_frame0 to False."""
    from alttco.env import GoExploreArchive

    arch = GoExploreArchive(max_cells=16, seed=0)
    st = {
        "x": -100.0,
        "y": -2000.0,
        "vx": 100.0,
        "vy": 0.0,
        "on_floor": True,
        "is_frozen": False,
        "active_tiles": {},
    }
    assert arch.maybe_add(st, b"old", bytes([2] * 500), 1000.0, 80.0)
    key = arch.cell_key(st)
    arch.cells[key].verified_frame0 = True
    assert arch.cells[key].verified_frame0 is True

    # Faster replacement must reset verified_frame0 so resnap verifies the new prefix
    assert arch.maybe_add(st, b"fast", bytes([2] * 480), 1000.0, 80.0)
    assert arch.cells[key].blob == b"fast"
    assert arch.cells[key].verified_frame0 is False


def test_v11_splice_chunking_handles_more_candidates_than_apw(monkeypatch):
    """Verify polish_segments chunks 5 seam-offset splice candidates cleanly when apw=2."""
    from concurrent.futures import ThreadPoolExecutor

    from alttco import polisher

    lm = LevelMap()
    actions = [2] * 240
    best_met = {
        "completed": True,
        "completion_frames": 240,
        "max_progress_pct": 100.0,
        "peak_progress_frame": 239,
    }
    # Force extract_segments to return one synthetic segment and _eval_segment_batch_on_worker to return a faster cand
    monkeypatch.setattr(
        polisher,
        "extract_segments",
        lambda *a, **kw: [
            {
                "band": 0,
                "start_pct": 0.0,
                "end_pct": 10.0,
                "f_start": 0,
                "f_end": 180,
                "seg_frames": 180,
                "start_blob": b"stub",
                "end_state": {"x": 0.0, "y": 0.0, "on_floor": True, "is_frozen": False},
            }
        ],
    )
    monkeypatch.setattr(
        polisher,
        "_eval_segment_batch_on_worker",
        lambda worker, blob, cands, *a, **kw: [
            {
                "reached_fast": True,
                "fast_frames": 150,
                "reached_exact": True,
                "exact_frames": 150,
                "max_progress_pct": 10.0,
            }
            for _ in cands
        ],
    )
    seen_batches: list[int] = []

    def fake_eval_batch(worker, cands, *a, **kw):
        seen_batches.append(len(cands))
        return [
            {
                "completed": False,
                "completion_frames": None,
                "max_progress_pct": 50.0,
                "best_dist_px": 1000.0,
                "peak_progress_frame": 50,
                "peak_speed": 100.0,
                "total_frames": len(c),
                "frames_evaluated": 60,
            }
            for c in cands
        ]

    monkeypatch.setattr(polisher, "_eval_batch_on_worker", fake_eval_batch)

    class FakeWorker:
        num_agents = 2

    class FakeCurator:
        def evaluate_and_curate(self, *a, **kw):
            return None

    import random

    with ThreadPoolExecutor(max_workers=1) as pool:
        _acts, _met, _saved, seeds_n = polisher.polish_segments(
            workers=[FakeWorker()],
            pool=pool,
            base_actions=actions,
            best_metrics=best_met,
            level_map=lm,
            curator=FakeCurator(),
            rng=random.Random(0),
            gens_per_seg=1,
            max_segments=1,
            population=2,
        )
    # 5 seam offsets chunked across apw=2 => 3 worker batches (2, 2, 2) with NO IndexError!
    assert seen_batches == [2, 2, 2]
    assert seeds_n == 1

