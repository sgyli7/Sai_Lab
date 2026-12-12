"""Unit and integration tests for Goose V0.3R3 V2 unified Walk."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from ... import gpu
from ...plant import NativeWorld
from ...policy import BEAK_AXIS, COMMAND_DIM, N_JOINTS
from ...qualification import UPPER_AMPLITUDE
from ..common.abi import (
    BEAK_COMMAND,
    CLOCK_DIM,
    OBS_DIM,
    TRANSPORT_MODE,
    V2_OBS_DIM,
    make_v2_observation,
)
from ..common.ppo_loop import PPOConfig, run_ppo_loop
from ..eval.suite import V2Actor
from .mirror import UnifiedWalkMirror, walk_symmetry_cfg
from .task import BUCKET_NAMES, BUCKET_PROBS, PRIVILEGED_DIM, WALK_PHASE_HZ, WalkTask, default_walk_targets
from .train import prepare_staged_init_checkpoint


def test_unified_walk_mirror_involution_and_action_commutes() -> None:
    world = NativeWorld("light", hot=False)
    action_map = default_walk_targets(world.spec)
    mirror = UnifiedWalkMirror(action_map)

    gen = torch.Generator().manual_seed(42)
    raw = torch.randn((16, N_JOINTS), generator=gen).clamp(-1.0, 1.0)
    assert torch.allclose(mirror.mirror_joints(mirror.mirror_joints(raw)), raw, atol=1e-6)

    history = torch.randn((16, 4, 60), generator=gen) * 0.3
    # Generate previous targets strictly inside the policy's reflection-closed operating box.
    op_lo = torch.maximum(action_map.lower, action_map.center - action_map.scale)
    op_hi = torch.minimum(action_map.upper, action_map.center + action_map.scale)
    prev_t = op_lo + torch.rand((16, N_JOINTS), generator=gen) * (op_hi - op_lo)
    prev_t[8:, BEAK_AXIS] = 0.0
    history[..., -N_JOINTS:] = action_map.position.encode(prev_t).unsqueeze(1).expand(-1, 4, -1)

    cmd = torch.zeros((16, COMMAND_DIM))
    cmd[:, 1] = 1.0
    cmd[:, 5:8] = torch.randn((16, 3), generator=gen) * 0.3
    cmd[:8, BEAK_COMMAND] = -0.35
    cmd[8:, BEAK_COMMAND] = 0.0  # quiet beak rows
    clock = torch.randn((16, CLOCK_DIM), generator=gen)

    obs = make_v2_observation(history, cmd, clock)
    m_obs = mirror.mirror_obs(obs)
    mm_obs = mirror.mirror_obs(m_obs)
    assert torch.allclose(mm_obs, obs, atol=1e-5)

    # Verify clock flips sign and action mapping commutes with reflection
    assert torch.allclose(m_obs[:, OBS_DIM:], -clock, atol=1e-6)
    targets_orig = action_map.forward(raw, obs)
    targets_mir = action_map.forward(mirror.mirror_joints(raw), m_obs)
    assert torch.allclose(targets_mir, mirror.mirror_joints(targets_orig), atol=1e-6)

    # Quiet rows must keep beak strictly zero after reflection too
    assert torch.all(targets_orig[8:, BEAK_AXIS] == 0.0)
    assert torch.all(targets_mir[8:, BEAK_AXIS] == 0.0)

    # Symmetry callback TensorDict interface
    td = TensorDict({"actor": obs, "privileged": torch.zeros((16, PRIVILEGED_DIM))}, batch_size=[16])
    aug_obs, aug_act = mirror(None, obs=td, actions=raw)
    assert aug_obs is not None and aug_act is not None
    assert aug_obs["actor"].shape == (32, V2_OBS_DIM)
    assert torch.allclose(aug_obs["actor"][16:], m_obs, atol=1e-6)
    assert aug_act.shape == (32, N_JOINTS)


def test_walk_task_buckets_upper_waves_hot_restart_and_snapshot(tmp_path: Path) -> None:
    assert len(BUCKET_NAMES) == 11
    assert abs(sum(BUCKET_PROBS) - 1.0) < 1e-6

    world = gpu.VectorWorld(8, device="cpu", backend="cpu", scene="terrain", seed=7, workers=2)
    try:
        task = WalkTask(world, episode_steps=950, seed=7, training=True)
        obs = task.observe()
        assert obs["actor"].shape == (8, V2_OBS_DIM)
        assert obs["privileged"].shape == (8, PRIVILEGED_DIM)
        assert torch.isfinite(obs["actor"]).all()
        assert torch.isfinite(obs["privileged"]).all()

        # Verify bucket frequency distribution on a large draw
        draws = task._sample_bucket_ids(10000)
        counts = torch.bincount(draws, minlength=11).float() / 10000.0
        for idx, expected_p in enumerate(BUCKET_PROBS):
            assert abs(float(counts[idx]) - expected_p) < 0.02, f"bucket {BUCKET_NAMES[idx]}: {counts[idx]} vs {expected_p}"

        # Step 15 turns and verify stats + quiet beak gating
        zero_raw = torch.zeros((8, N_JOINTS))
        for _ in range(15):
            next_obs, term_obs, rew, done, timeout, stats = task.step(zero_raw)
            assert torch.isfinite(next_obs["actor"]).all()
            assert torch.isfinite(term_obs["actor"]).all()
            assert torch.isfinite(rew).all()
            assert "walk_progress_mean" in stats
            assert float(stats["fall_rate_mean"].sum()) == 0.0

        # Snapshot and restore parity
        snap = task.snapshot()
        obs_before = task.observe()
        r1 = task.step(zero_raw)[2].clone()
        task.restore(snap)
        obs_after = task.observe()
        assert torch.allclose(obs_after["actor"], obs_before["actor"], atol=1e-6)
        assert torch.allclose(obs_after["privileged"], obs_before["privileged"], atol=1e-6)
        r2 = task.step(zero_raw)[2]
        assert torch.allclose(r1, r2, atol=1e-5)

        # Verify active upper amplitudes match qualification UPPER_AMPLITUDE bounds
        all_idx = torch.arange(8)
        task.upper_active[:] = True
        task.upper_beak_probe[:] = True
        task.upper_time[:] = 1.0
        task._apply_upper_commands(all_idx)
        upper_cmd = task.command[:, 10:16]
        for j, amp in enumerate(UPPER_AMPLITUDE[:5]):
            assert float(upper_cmd[:, j].abs().max()) <= amp + 1e-6
        assert torch.all((upper_cmd[:, 5] >= -0.65) & (upper_cmd[:, 5] <= -0.04))

        # Verify hot_restart sequence transitions cleanly: fwd -> 6s hot stop -> restart walk -> 4s final stop
        task.is_hot_restart[0] = True
        task.hot_stage[0] = 0
        task.seg_steps[0] = task.seg_len[0] - 1
        task._advance_commands_and_pushes()
        assert int(task.hot_stage[0]) == 1 and int(task.bucket_id[0]) == 0 and int(task.seg_len[0]) == 300
        task.seg_steps[0] = task.seg_len[0] - 1
        task._advance_commands_and_pushes()
        assert int(task.hot_stage[0]) == 2 and int(task.bucket_id[0]) != 0 and int(task.seg_len[0]) == 300
        task.seg_steps[0] = task.seg_len[0] - 1
        task._advance_commands_and_pushes()
        assert int(task.hot_stage[0]) == 3 and int(task.bucket_id[0]) == 0 and int(task.seg_len[0]) == 200

        # Tiny 2-update CPU PPO + ONNX export + V2Actor load + init-checkpoint staging check
        out_dir = tmp_path / "walk_cpu_smoke"
        cfg = PPOConfig(
            total_updates=2,
            horizon=4,
            seed=7,
            device="cpu",
            skill="walk",
            phase_hz=WALK_PHASE_HZ,
            hidden_dims=(64, 64),
            checkpoint_interval=2,
            export_interval=2,
            watchdog_enabled=False,
            primary_metric_key="walk_progress_mean",
        )
        res = run_ppo_loop(
            task,
            task.action_map,
            out_dir,
            cfg,
            symmetry_cfg=walk_symmetry_cfg(task.action_map),
        )
        assert res["last_update"] == 2
        assert res["last_row"]["losses"] is not None
        onnx_path = out_dir / "actor.onnx"
        receipt_path = out_dir / "policy.json"
        assert onnx_path.is_file() and receipt_path.is_file()

        nw = NativeWorld("light", hot=False)
        actor = V2Actor(nw, onnx_path, policy_json=receipt_path, expected_skill="walk")
        quiet_cmd = np.zeros(COMMAND_DIM, dtype=np.float32)
        quiet_cmd[0] = 1.0
        tgt = actor(quiet_cmd)
        assert float(tgt[BEAK_AXIS]) == 0.0

        # Stage-2 init checkpoint stripping check
        staged = prepare_staged_init_checkpoint(out_dir / "resume.pt", out_dir / "staged.pt", learning_rate=1e-4)
        staged_ckpt = torch.load(staged, map_location="cpu", weights_only=False)
        assert staged_ckpt["task"] is None
        assert staged_ckpt["update"] == 0
        assert staged_ckpt["lr"] == 1e-4
    finally:
        world.close()
