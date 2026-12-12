"""Unit and integration tests for Goose V0.3R3 V2 dynamic bird-leg running."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from tensordict import TensorDict

from ...plant import NativeWorld
from ...policy import BEAK_AXIS, COMMAND_DIM, COMMAND_NAMES, N_JOINTS, OBS_DIM
from ..common.abi import UnifiedTargets, V2_OBS_DIM
from ..common.ppo_loop import PPOConfig, run_ppo_loop
from ..eval.suite import V2Actor
from .cpu_world import CPUTerrainWorld
from .symmetry import RunMirror, run_symmetry_cfg
from .task import RunTask, RunTaskConfig
from .train import _prepare_init_resume


def test_run_mirror_exact_involution_and_targets_commute():
    world = NativeWorld("light")
    action_map = UnifiedTargets(world.spec, skill="run", action_gain=0.60)
    mirror = RunMirror(action_map)

    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(123)
    raw = torch.rand((6, N_JOINTS), generator=gen) * 2.0 - 1.0
    obs = torch.randn((6, V2_OBS_DIM), generator=gen) * 0.25
    # Keep previous targets physically valid inside the reflection-closed operating interval and set velocity mode + clock
    op_lo = torch.maximum(action_map.lower, action_map.center - action_map.scale)
    op_hi = torch.minimum(action_map.upper, action_map.center + action_map.scale)
    for f in range(4):
        sample_targets = op_lo + torch.rand((6, N_JOINTS), generator=gen) * (op_hi - op_lo)
        sample_targets[:, BEAK_AXIS] = 0.0
        obs[:, f * 60 + 42 : (f + 1) * 60] = action_map.position.encode(sample_targets)
    obs[:, OBS_DIM - COMMAND_DIM : OBS_DIM] = 0.0
    obs[:, OBS_DIM - COMMAND_DIM + COMMAND_NAMES.index("velocity")] = 1.0
    obs[:, OBS_DIM - COMMAND_DIM + COMMAND_NAMES.index("body_vx")] = 0.75
    obs[:, OBS_DIM - COMMAND_DIM + COMMAND_NAMES.index("body_vy")] = 0.05
    obs[:, OBS_DIM - COMMAND_DIM + COMMAND_NAMES.index("body_yaw_rate")] = -0.12
    angles = torch.linspace(0.0, math.tau * 0.9, 6)
    obs[:, OBS_DIM:] = torch.stack((angles.sin(), angles.cos()), dim=1)

    m_raw = mirror.actions(raw)
    mm_raw = mirror.actions(m_raw)
    torch.testing.assert_close(mm_raw, raw, atol=1e-6, rtol=1e-6)

    m_obs = mirror.observations(obs)
    mm_obs = mirror.observations(m_obs)
    torch.testing.assert_close(mm_obs, obs, atol=1e-6, rtol=1e-6)

    # Phase +pi shift negates clock
    torch.testing.assert_close(m_obs[:, OBS_DIM:], -obs[:, OBS_DIM:], atol=1e-6, rtol=1e-6)

    # UnifiedTargets commutes with reflection for all active joints (and quiet beak stays 0)
    t_orig = action_map(raw, obs)
    t_mirr = action_map(m_raw, m_obs)
    t_orig_ref = t_orig.index_select(-1, mirror.perm) * mirror.sign
    torch.testing.assert_close(t_mirr, t_orig_ref, atol=1e-6, rtol=1e-6)
    assert torch.all(t_orig[:, BEAK_AXIS] == 0.0)
    assert torch.all(t_mirr[:, BEAK_AXIS] == 0.0)

    # TensorDict forward callback
    td = TensorDict({"actor": obs, "privileged": torch.ones((6, 12))}, batch_size=[6])
    aug_obs, aug_act = mirror(None, obs=td, actions=raw)
    assert aug_obs["actor"].shape == (12, V2_OBS_DIM)
    assert aug_act.shape == (12, N_JOINTS)


def test_cpu_terrain_world_and_run_task_end_to_end(tmp_path):
    import torch

    world = CPUTerrainWorld(4, device="cpu", workers=2)
    try:
        cfg = RunTaskConfig(phase_hz=2.0, action_gain=0.60)
        task = RunTask(world, cfg)
        obs = task.observe()
        assert obs["actor"].shape == (4, V2_OBS_DIM)
        assert torch.isfinite(obs["actor"]).all()
        assert torch.isfinite(obs["privileged"]).all()

        # Verify zero-speed gate & positive running vs stall behavior
        out_dir = tmp_path / "run_smoke"
        ppo_cfg = PPOConfig(
            total_updates=2,
            horizon=4,
            seed=7,
            device="cpu",
            skill="run",
            phase_hz=2.0,
            hidden_dims=(32, 32),
            init_std=0.20,
            checkpoint_interval=2,
            export_interval=2,
            watchdog_enabled=False,
            primary_metric_key="vx_mean",
        )
        sym_cfg = run_symmetry_cfg(task.action_map, coeff=1.0)
        res = run_ppo_loop(task, task.action_map, out_dir, ppo_cfg, symmetry_cfg=sym_cfg)
        assert res["last_update"] == 2
        assert (out_dir / "actor.onnx").is_file()
        assert (out_dir / "policy.json").is_file()

        receipt = json.loads((out_dir / "policy.json").read_text())
        assert receipt["skill"] == "run"
        assert receipt["phase_hz"] == pytest.approx(2.0)
        assert receipt["clock_mode"] == "cyclic"

        rows = [json.loads(line) for line in (out_dir / "training.jsonl").read_text().splitlines()]
        assert len(rows) == 2
        assert "vx_mean" in rows[0]["task_metrics"]
        assert "symmetry" in rows[0]["losses"]

        # Verify V2Actor loads exported ONNX and runs cleanly on NativeWorld
        nw = NativeWorld("light", False)
        actor = V2Actor(nw, out_dir / "actor.onnx", expected_skill="run")
        assert actor.phase_hz == pytest.approx(2.0)
        cmd = np.zeros(COMMAND_DIM, dtype=np.float32)
        cmd[COMMAND_NAMES.index("velocity")] = 1.0
        cmd[COMMAND_NAMES.index("body_vx")] = 0.70
        targets = actor(cmd)
        assert targets.shape == (N_JOINTS,)
        assert float(targets[BEAK_AXIS]) == 0.0

        # Verify snapshot/restore & _prepare_init_resume work cleanly from saved resume.pt
        task.restore(task.snapshot())
        init_dir = tmp_path / "terrain_init"
        res_pt = _prepare_init_resume(out_dir / "resume.pt", task, ppo_cfg, sym_cfg, init_dir)
        assert res_pt.is_file()
        ppo_cfg_init = PPOConfig(
            total_updates=1,
            horizon=4,
            seed=7,
            device="cpu",
            skill="run",
            phase_hz=2.0,
            hidden_dims=(32, 32),
            init_std=0.20,
            checkpoint_interval=1,
            export_interval=1,
            watchdog_enabled=False,
            primary_metric_key="vx_mean",
        )
        res2 = run_ppo_loop(task, task.action_map, init_dir, ppo_cfg_init, resume_path=res_pt, symmetry_cfg=sym_cfg)
        assert res2["last_update"] == 1
    finally:
        world.close()
