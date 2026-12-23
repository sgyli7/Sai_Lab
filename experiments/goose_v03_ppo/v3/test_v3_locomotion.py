"""Unit tests for Goose V3 12-Terrain Perceptive Locomotion symmetry, task, PPO smoke, and CPU eval."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
import torch
from tensordict import TensorDict

from experiments.goose_v03_ppo.plant import load_model, spec_for
from experiments.goose_v03_ppo.v3.abi import (
    V3_COMMAND_SLICE,
    V3_EXTERO_AND_SCAN_SLICE,
    V3_EXTERO_VALID_SLICE,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HEIGHT_SCAN_SLICE,
    V3_HISTORY,
    V3_MODES,
    V3_NON_CYCLIC_CLOCK,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3UnifiedTargets,
    v3_artifacts_root,
)
from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
    V3PPOConfig,
    build_v3_ppo,
    current_v3_actor_std,
    load_v3_weights,
    run_v3_ppo_loop,
)
from experiments.goose_v03_ppo.v3.locomotion import colab_run as loco_colab_run
from experiments.goose_v03_ppo.v3.locomotion import eval as loco_eval
from experiments.goose_v03_ppo.v3.locomotion import train as loco_train
from experiments.goose_v03_ppo.v3.locomotion.eval import (
    EVAL_DURATION_S,
    MIN_TRAVERSAL_M,
    SPRINT_MULTI_TILES,
    _eval_gait_and_stall_gates,
    _scripted_command,
    evaluate_locomotion_onnx,
    gait_tier_for_tile,
)
from experiments.goose_v03_ppo.v3.locomotion.task import (
    LOCO_ACTION_GAIN,
    LOCO_KNEE_BEND,
    LOCO_PHASE_HZ,
    LOCO_PRIVILEGED_DIM,
    MID_OBSTACLE_SPAWN_SPECS,
    TILE_SPAWN_SPECS,
    V3LocomotionTask,
    _curriculum_cat_weights,
    compute_target_clear,
    locomotion_symmetry_augment,
    mirror_locomotion_actor_obs,
    mirror_locomotion_privileged_obs,
)
from experiments.goose_v03_ppo.v3.terrain_arena import (
    ArenaLayout,
    FLOOR_Z_BASE,
    TerrainTileSpec,
    V3CPUTerrainWorld,
    V3_TERRAIN_CATEGORIES,
)


class _FakeLocoWorld:
    """Deterministic lightweight CPU mock of V3DualMassTerrainWorld matching exact tensor contract."""

    def __init__(self, num_envs: int = 8) -> None:
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.spec = spec_for("light", load_model("light"))
        tile = TerrainTileSpec(
            tile_id="overhangs",
            category="overhangs",
            center_xy=(0.0, 0.0),
            spawn_pos=(0.0, 0.0, 0.015),
            spawn_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            floor_geom_names=("floor",),
            overhang_geom_names=("beam_low_50",),
        )
        self.layout = ArenaLayout(
            tiles=(tile,),
            tile_by_id={"overhangs": tile},
            floor_geom_ids_by_tile={"overhangs": (1,)},
            overhang_geom_ids=(2,),
            mocap_body_id=None,
        )
        self.env_mass_id = torch.arange(num_envs, dtype=torch.long) % 2
        self.env_corner_id = torch.arange(num_envs, dtype=torch.long) % 4
        self.qpos = torch.zeros((num_envs, 27), dtype=torch.float32)
        self.qvel = torch.zeros((num_envs, 26), dtype=torch.float32)
        self.torso_com = torch.zeros((num_envs, 3), dtype=torch.float32)
        self.torso_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(num_envs, 3, 3).clone()
        self.foot_pos = torch.zeros((num_envs, 2, 3), dtype=torch.float32)
        self.foot_up = torch.ones((num_envs, 2), dtype=torch.float32)
        self.foot_load_sub = torch.full((num_envs, 2, 2), 80.0, dtype=torch.float32)
        self.foot_normal_sub = torch.full((num_envs, 2, 2), 80.0, dtype=torch.float32)
        self.head_bill_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
        self.other_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
        self.self_pen_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
        self.rom_excess_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
        self.pos_power_sub = torch.full((num_envs, 2), 40.0, dtype=torch.float32)
        self.thermal = torch.zeros((num_envs, V3_N_JOINTS), dtype=torch.float32)
        self.invalid = torch.zeros(num_envs, dtype=torch.bool)
        self.overflow = torch.zeros(num_envs, dtype=torch.int32)
        self.leg_guard_gain = torch.ones((num_envs, 12), dtype=torch.float32)
        self.env_kp_scale = torch.ones((num_envs, V3_N_JOINTS), dtype=torch.float32)
        self.env_friction_scale = torch.ones(num_envs, dtype=torch.float32)
        self.env_damping_scale = torch.ones(num_envs, dtype=torch.float32)
        self.raw_height_scan = torch.full((num_envs, V3_HEIGHT_SCAN_DIM), FLOOR_Z_BASE - 0.01, dtype=torch.float32)
        env_blind = torch.zeros(num_envs, dtype=torch.bool)
        env_blind[0] = True
        self.sensor_dr = SimpleNamespace(env_blind=env_blind)

    def reset(self, mask: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor, tile_ids: torch.Tensor | None = None) -> None:
        del tile_ids
        self.qpos[mask] = qpos[mask]
        self.qvel[mask] = qvel[mask]
        self.torso_com[mask, 0] = qpos[mask, 0]
        self.torso_com[mask, 1] = qpos[mask, 1]
        self.torso_com[mask, 2] = qpos[mask, 2] + 0.317
        self.torso_rot[mask] = torch.eye(3)
        self.foot_pos[mask, :, 0] = qpos[mask, 0:1]
        self.foot_pos[mask, :, 1] = qpos[mask, 1:2] + torch.tensor([[0.14, -0.14]])
        self.foot_pos[mask, :, 2] = FLOOR_Z_BASE + 0.020
        self.raw_height_scan[mask] = (FLOOR_Z_BASE - qpos[mask, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)

    def step(self, targets: torch.Tensor, **_kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        qadr = torch.as_tensor(self.spec.qpos_adr, dtype=torch.long)
        self.qpos[:, qadr] = targets
        self.torso_com[:, 0] = self.qpos[:, 0]
        self.torso_com[:, 1] = self.qpos[:, 1]
        valid = (~self.sensor_dr.env_blind).float().unsqueeze(-1)
        scan = torch.where(valid > 0.5, self.raw_height_scan, torch.zeros_like(self.raw_height_scan))
        return valid, scan

    def snapshot(self) -> dict:
        return {"qpos": self.qpos.clone()}

    def restore(self, state: dict) -> None:
        self.qpos.copy_(state["qpos"])


def test_locomotion_symmetry_involution_and_stand_clock_preservation() -> None:
    gen = torch.Generator().manual_seed(321)
    actor = torch.randn((8, V3_OBS_DIM), generator=gen, dtype=torch.float32)
    priv = torch.randn((8, LOCO_PRIVILEGED_DIM), generator=gen, dtype=torch.float32)
    actions = torch.randn((8, V3_N_JOINTS), generator=gen, dtype=torch.float32)

    # First 4 rows in mode_stand, last 4 rows in mode_locomotion
    actor[:, V3_COMMAND_SLICE.start + 11 : V3_COMMAND_SLICE.start + 14] = 0.0
    actor[:4, V3_COMMAND_SLICE.start + 11 + V3_MODES.index("stand")] = 1.0
    actor[4:, V3_COMMAND_SLICE.start + 11 + V3_MODES.index("locomotion")] = 1.0
    for f in range(V3_HISTORY):
        base = f * V3_FRAME_DIM + 60
        actor[:4, base : base + 2] = torch.tensor(V3_NON_CYCLIC_CLOCK)

    m_actor = mirror_locomotion_actor_obs(actor)
    m_priv = mirror_locomotion_privileged_obs(priv)
    assert torch.allclose(mirror_locomotion_actor_obs(m_actor), actor, atol=1e-6)
    assert torch.allclose(mirror_locomotion_privileged_obs(m_priv), priv, atol=1e-6)

    # Verify stand rows keep V3_NON_CYCLIC_CLOCK=(0, 1) while locomotion rows flip clock across all 4 frames
    for f in range(V3_HISTORY):
        base = f * V3_FRAME_DIM + 60
        assert torch.allclose(m_actor[:4, base : base + 2], torch.tensor(V3_NON_CYCLIC_CLOCK))
        assert torch.allclose(m_actor[4:, base : base + 2], -actor[4:, base : base + 2])

    td = TensorDict({"actor": actor, "privileged": priv}, batch_size=[8])
    aug_obs, aug_act = locomotion_symmetry_augment(obs=td, actions=actions)
    assert aug_obs is not None and aug_act is not None
    assert tuple(aug_obs["actor"].shape) == (16, V3_OBS_DIM)
    assert tuple(aug_obs["privileged"].shape) == (16, LOCO_PRIVILEGED_DIM)
    assert tuple(aug_act.shape) == (16, V3_N_JOINTS)


def test_locomotion_task_reset_step_blind_and_course_timeout() -> None:
    world = _FakeLocoWorld(num_envs=8)
    task = V3LocomotionTask(world, episode_s=2.0, init_curr_level=1.0, seed=17)
    obs0 = task.observe()
    assert tuple(obs0["actor"].shape) == (8, V3_OBS_DIM)
    assert tuple(obs0["privileged"].shape) == (8, LOCO_PRIVILEGED_DIM)
    # Blind env[0] has strictly zero scan
    assert float(obs0["actor"][0, V3_EXTERO_VALID_SLICE.start]) == 0.0
    assert float(obs0["actor"][0, V3_HEIGHT_SCAN_SLICE].abs().max()) == 0.0
    # Perceptive env[1] has non-zero scan relative height
    assert float(obs0["actor"][1, V3_EXTERO_VALID_SLICE.start]) == 1.0
    assert float(obs0["actor"][1, V3_HEIGHT_SCAN_SLICE].abs().max()) > 0.0

    # Place env[2] near overhang low beam (x=1.75) -> height target lowers to 0.22 m
    task.env_cat_id[2] = task.overhangs_cat_idx
    world.qpos[2, 0] = 1.70
    world.torso_com[2, 0] = 1.70
    task._refresh_command(torch.tensor([False, False, True, False, False, False, False, False]))
    assert abs(float(task.command[2, 3]) - 0.22) < 1e-4

    # Advance past safe tile bound while upright -> clean course_completed timeout=True, done=True, reward > 0
    world.qpos[3, 0] = 5.0
    world.torso_com[3, 0] = 5.0
    obs_next, term_obs, rew, done, timeout, stats = task.step(torch.zeros((8, V3_N_JOINTS)))
    assert bool(done[3]) and bool(timeout[3])
    assert float(rew[3]) > 1.5
    assert int(stats["overflow_faults"].item()) == 0
    assert torch.isfinite(obs_next["actor"]).all()
    assert torch.isfinite(term_obs["privileged"]).all()


def test_locomotion_anti_rocking_stall_penalty_and_gated_curriculum() -> None:
    world = _FakeLocoWorld(num_envs=16)
    task = V3LocomotionTask(world, episode_s=4.0, init_curr_level=0.0, seed=42)
    task.set_progress(1.0)
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = 0.60
    task.cmd_vel[:, 1] = 0.0
    task.cmd_vel[:, 2] = 0.0
    task._refresh_command()

    zeros = torch.zeros((16, V3_N_JOINTS), dtype=torch.float32)
    # Oscillate instantaneous qvel without displacing torso -> 10-tick disp ~ 0, stance > 22 ticks -> stalled & no curriculum jump
    for step_idx in range(30):
        sign = 1.0 if step_idx % 2 == 0 else -1.0
        world.qvel[:, 0] = sign * 0.85
        _, _, rew_stall, _, _, stats_stall = task.step(zeros)
    assert float(rew_stall.mean()) < 0.35
    assert float(task.curr_level) == 0.0
    assert float(stats_stall["curriculum_level_mean"].mean().item()) == 0.0

    # Snapshot / restore preserves filtered_vel, com_xy_hist, and step_ema
    snap = task.snapshot()
    assert "filtered_vel" in snap and "com_xy_hist" in snap and "step_ema" in snap
    task.filtered_vel.zero_()
    task.restore(snap)
    assert torch.allclose(task.filtered_vel, snap["filtered_vel"])
    assert torch.allclose(task.com_xy_hist, snap["com_xy_hist"])
    assert torch.allclose(task.step_ema, snap["step_ema"])

    # Genuine forward displacement at commanded speed with alternating footsteps earns substantial positive reward
    task.reset(torch.ones(16, dtype=torch.bool), stagger_phase=False)
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = 0.50
    task.cmd_vel[:, 1:] = 0.0
    task._refresh_command()
    for t in range(25):
        world.qpos[:, 0] += 0.50 * 0.020
        world.torso_com[:, 0] = world.qpos[:, 0]
        world.qvel[:, 0] = 0.50
        # Alternate left/right foot contact every 12 ticks
        swing_left = (t // 12) % 2 == 0
        world.foot_load_sub[:, :, 0] = 0.0 if swing_left else 90.0
        world.foot_load_sub[:, :, 1] = 90.0 if swing_left else 0.0
        world.foot_normal_sub.copy_(world.foot_load_sub)
        world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + (0.065 if swing_left else 0.020)
        world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + (0.020 if swing_left else 0.065)
        _, _, rew_walk, _, _, _ = task.step(zeros)
    assert float(rew_walk.mean()) > 3.0


def test_locomotion_s3_yaw_sp_delta_curriculum_and_init_weights_resume(tmp_path: Path) -> None:
    world = _FakeLocoWorld(num_envs=16)
    task = V3LocomotionTask(world, episode_s=4.0, init_curr_level=0.0, seed=53)
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = 0.50
    task.cmd_vel[:, 1:] = 0.0
    task._refresh_command()

    zeros = torch.zeros((16, V3_N_JOINTS), dtype=torch.float32)
    # High instantaneous yaw oscillation (qvel[5]=+-1.5 rad/s) triggers yaw_osc_pen & blocks track_ok even if moving
    for t in range(26):
        world.qpos[:, 0] += 0.50 * 0.020
        world.torso_com[:, 0] = world.qpos[:, 0]
        world.qvel[:, 0] = 0.50
        world.qvel[:, 5] = 1.5 if t % 2 == 0 else -1.5
        swing_left = (t // 12) % 2 == 0
        world.foot_load_sub[:, :, 0] = 0.0 if swing_left else 90.0
        world.foot_load_sub[:, :, 1] = 90.0 if swing_left else 0.0
        world.foot_normal_sub.copy_(world.foot_load_sub)
        world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + (0.065 if swing_left else 0.020)
        world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + (0.020 if swing_left else 0.065)
        _, _, rew_yaw_osc, _, _, _ = task.step(zeros)
    assert float(task.curr_level) == 0.0

    # Quiet yaw + discrete self-penetration penalty verification on non-touchdown tick (t=26 vs t=25)
    world.qvel[:, 5] = 0.0
    world.self_pen_sub[:] = 0.0
    _, _, rew_clean, _, _, _ = task.step(zeros)
    assert float(rew_yaw_osc.mean()) < float(rew_clean.mean())
    world.self_pen_sub[:] = -0.002
    _, _, rew_sp, _, _, _ = task.step(zeros)
    assert float(rew_clean.mean()) - float(rew_sp.mean()) >= 1.15

    # Stage-1 curriculum unlocks cleanly when e0 >= 0.42
    world.self_pen_sub[:] = 0.0
    task.lvl_ema[0] = 0.43
    _, _, _, _, _, _ = task.step(zeros)
    assert float(task.curr_level) > 0.0

    # Verify init_weights resume with actor_scan_init_scale=None preserves scan weights and supports custom gain/level
    out0 = tmp_path / "s2_ckpt"
    cfg0 = V3PPOConfig(
        total_updates=2,
        horizon=4,
        seed=31,
        device="cpu",
        skill="locomotion",
        hidden_dims=(32, 32),
        init_std=0.16,
        actor_scan_init_scale=0.25,
        checkpoint_interval=2,
        export_interval=2,
        best_warmup_updates=1,
        watchdog_enabled=False,
        primary_metric_key="primary_metric_mean",
    )
    run_v3_ppo_loop(task, task.actions, out0, cfg0, symmetry_fn=locomotion_symmetry_augment)
    ckpt0 = torch.load(out0 / "resume.pt", map_location="cpu", weights_only=False)
    actor_sd0 = ckpt0["ppo"]["actor_state_dict"]
    w0 = actor_sd0["mlp.0.weight"][:, 271:458].clone()

    task_res = V3LocomotionTask(world, episode_s=4.0, action_gain=0.22, init_curr_level=0.25, seed=54)
    assert abs(float(task_res.curr_level) - 0.25) < 1e-6
    out1 = tmp_path / "s3_resume"
    cfg1 = V3PPOConfig(
        total_updates=2,
        horizon=4,
        seed=54,
        device="cpu",
        skill="locomotion",
        hidden_dims=(32, 32),
        init_std=0.05,
        min_std=0.015,
        max_std=0.14,
        learning_rate=8e-5,
        actor_scan_init_scale=None,
        critic_warmup_updates=1,
        checkpoint_interval=2,
        export_interval=2,
        best_warmup_updates=1,
        watchdog_enabled=False,
        primary_metric_key="primary_metric_mean",
    )
    res1 = run_v3_ppo_loop(
        task_res,
        task_res.actions,
        out1,
        cfg1,
        init_weights_path=out0 / "resume.pt",
        symmetry_fn=locomotion_symmetry_augment,
    )
    assert res1["last_update"] == 2
    assert (out1 / "actor.onnx").is_file()
    assert float(w0.abs().sum()) > 0.0


def test_locomotion_s4_yaw_gate_heading_drift_and_smoothness_cliff() -> None:
    world = _FakeLocoWorld(num_envs=8)
    task = V3LocomotionTask(world, episode_s=4.0, init_curr_level=0.5, seed=61)
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = 0.50
    task.cmd_vel[:, 1:] = 0.0
    task.target_yaw[:] = 0.0
    task.lane_target_yaw[:] = 0.0
    task._refresh_command()

    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)
    # Walk straight forward along x with zero heading drift
    for t in range(16):
        world.qpos[:, 0] += 0.50 * 0.020
        world.torso_com[:, 0] = world.qpos[:, 0]
        world.qvel[:, 0] = 0.50
        world.qvel[:, 5] = 0.0
        world.torso_rot[:] = torch.eye(3)
        swing_left = (t // 8) % 2 == 0
        world.foot_load_sub[:, :, 0] = 0.0 if swing_left else 90.0
        world.foot_load_sub[:, :, 1] = 90.0 if swing_left else 0.0
        world.foot_normal_sub.copy_(world.foot_load_sub)
        world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + (0.065 if swing_left else 0.020)
        world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + (0.020 if swing_left else 0.065)
        _, _, rew_straight, _, _, _ = task.step(zeros)

    # Now test slow circling: wz = 0.45 rad/s and world heading drifted by 0.80 rad
    yaw_drift = 0.80
    rot_drift = torch.tensor(
        [
            [math.cos(yaw_drift), -math.sin(yaw_drift), 0.0],
            [math.sin(yaw_drift), math.cos(yaw_drift), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    world.torso_rot[:] = rot_drift.unsqueeze(0).expand(8, 3, 3)
    world.qvel[:, 0] = 0.50 * math.cos(yaw_drift)
    world.qvel[:, 1] = 0.50 * math.sin(yaw_drift)
    world.qvel[:, 5] = 0.45
    world.qpos[:, 0] += 0.50 * math.cos(yaw_drift) * 0.020
    world.qpos[:, 1] += 0.50 * math.sin(yaw_drift) * 0.020
    world.torso_com[:, :2] = world.qpos[:, :2]
    _, _, rew_circle, _, _, _ = task.step(zeros)
    assert float(rew_straight.mean()) - float(rew_circle.mean()) > 2.5

    # Reset straight yaw and verify max_delta > 0.145 triggers smoothness cliff (> 1.20 penalty)
    world.torso_rot[:] = torch.eye(3)
    world.qvel[:, :2] = torch.tensor([0.50, 0.0])
    world.qvel[:, 5] = 0.0
    task.target_yaw[:] = 0.0
    _, _, rew_smooth, _, _, _ = task.step(zeros)
    big_raw = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)
    big_raw[:, 8] = 1.0  # right_hip_pitch: 0.35 * 2.20 = 0.77 > 0.145 delta
    _, _, rew_jerky, _, _, _ = task.step(big_raw)
    assert float(rew_smooth.mean()) - float(rew_jerky.mean()) > 1.20

    # Verify target_yaw is included in snapshot / restore
    snap = task.snapshot()
    assert "target_yaw" in snap
    task.target_yaw.fill_(1.23)
    task.restore(snap)
    assert torch.allclose(task.target_yaw, snap["target_yaw"])


def test_locomotion_s5_void_step_target_clear_crouch_gap_leap_and_disp_stall() -> None:
    world = _FakeLocoWorld(num_envs=8)
    task = V3LocomotionTask(world, episode_s=4.0, init_curr_level=0.5, seed=71)
    task.env_cat_id[:] = 0
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = 0.45
    task.cmd_vel[:, 1:] = 0.0
    task.target_yaw[:] = 0.0
    task.lane_target_yaw[:] = 0.0
    task._refresh_command()

    # Put all 8 envs in identical aligned forward walking state on flat ground before taking snapshots
    world.torso_rot[:] = torch.eye(3)
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = FLOOR_Z_BASE + 0.317
    world.qvel[:] = 0.0
    world.qvel[:, 0] = 0.45
    world.torso_com[:, :2] = 0.0
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.317
    world.foot_pos[:, :, 0] = 0.0
    world.foot_pos[:, 0, 1] = 0.14
    world.foot_pos[:, 1, 1] = -0.14
    world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
    world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
    task.prev_com.copy_(world.torso_com)
    task.com_xy_hist.copy_(world.torso_com[:, None, :2].expand(-1, task.com_xy_hist.shape[1], -1))
    task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])

    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)
    for t in range(16):
        world.qpos[:, 0] += 0.45 * 0.020
        world.torso_com[:, 0] = world.qpos[:, 0]
        world.foot_pos[:, :, 0] = world.qpos[:, 0:1]
        swing_left = (t // 8) % 2 == 0
        world.foot_load_sub[:, :, 0] = 0.0 if swing_left else 90.0
        world.foot_load_sub[:, :, 1] = 90.0 if swing_left else 0.0
        world.foot_normal_sub.copy_(world.foot_load_sub)
        world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + (0.065 if swing_left else 0.020)
        world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + (0.020 if swing_left else 0.065)
        task.step(zeros)
    snap_base = task.snapshot()
    scan_base = world.raw_height_scan.clone()
    com_base = world.torso_com.clone()
    foot_base = world.foot_pos.clone()

    def _restore_base() -> None:
        task.restore(snap_base)
        world.raw_height_scan.copy_(scan_base)
        world.torso_com.copy_(com_base)
        world.foot_pos.copy_(foot_base)
        world.torso_rot[:] = torch.eye(3)
        world.qvel[:] = 0.0
        world.qvel[:, 0] = 0.45

    # 1) Void foot_clear clamping to floor_z + void_step_pen
    _restore_base()
    floor_z_solid, _, _, _ = task._local_ground_and_foot_clear()
    grid_view = world.raw_height_scan.view(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
    # Left foot sits at y=+0.14 -> grid iy=6, ix=4; patch3 still has 8 valid ground cells
    grid_view[:, 4, 6] = -1.0
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.020
    floor_z_void, clear_void, _, _ = task._local_ground_and_foot_clear()
    assert torch.allclose(floor_z_void, floor_z_solid, atol=1e-5)
    assert float(clear_void[:, 0].abs().max()) <= 1e-4
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE - 0.060
    _, clear_dip, _, _ = task._local_ground_and_foot_clear()
    assert float(clear_dip[:, 0].max()) < 0.0

    # Low foot over void triggers void_step_pen (>= 1.50) vs solid ground or high swing (>= floor_z + 0.03)
    _restore_base()
    world.foot_load_sub[:, :, 0] = 0.0
    world.foot_load_sub[:, :, 1] = 90.0
    world.foot_normal_sub.copy_(world.foot_load_sub)
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.015
    _, _, rew_solid_low, _, _, _ = task.step(zeros)

    _restore_base()
    world.raw_height_scan.view(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)[:, 4, 6] = -1.0
    world.foot_load_sub[:, :, 0] = 0.0
    world.foot_load_sub[:, :, 1] = 90.0
    world.foot_normal_sub.copy_(world.foot_load_sub)
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.015
    _, _, rew_void_low, _, _, _ = task.step(zeros)
    assert float(rew_solid_low.mean()) - float(rew_void_low.mean()) >= 1.50

    _restore_base()
    world.raw_height_scan.view(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)[:, 4, 6] = -1.0
    world.foot_load_sub[:, :, 0] = 0.0
    world.foot_load_sub[:, :, 1] = 90.0
    world.foot_normal_sub.copy_(world.foot_load_sub)
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.055
    _, _, rew_void_high, _, _, _ = task.step(zeros)
    assert float(rew_void_high.mean()) - float(rew_void_low.mean()) > 1.40

    # 2) target_clear >= 0.18 on 0.12 m step ahead (ix=6, iy=5 outside patch3) + clearance reward above 0.12 m
    _restore_base()
    grid_step = world.raw_height_scan.view(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
    grid_step[:, 6, 5] = grid_step[:, 4, 5] + 0.12
    _, _, ahead_step, ahead_gap = task._local_ground_and_foot_clear()
    assert float(ahead_step.mean()) >= 0.119
    assert float(compute_target_clear(ahead_step, ahead_gap).mean()) >= 0.18

    task.phase[:] = math.pi / 2.0
    world.foot_load_sub[:, :, 0] = 0.0
    world.foot_load_sub[:, :, 1] = 90.0
    world.foot_normal_sub.copy_(world.foot_load_sub)
    snap_step = task.snapshot()
    scan_step = world.raw_height_scan.clone()

    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.020 + 0.120
    _, _, rew_clear_120, _, _, _ = task.step(zeros)
    task.restore(snap_step)
    world.raw_height_scan.copy_(scan_step)
    world.torso_com.copy_(com_base)
    world.foot_pos.copy_(foot_base)
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.020 + 0.185
    _, _, rew_clear_185, _, _, _ = task.step(zeros)
    assert float(rew_clear_185.mean()) - float(rew_clear_120.mean()) > 0.35

    # 3) Wide-basin overhang crouch gradient (0.326 -> 0.22 m under low beam)
    _restore_base()
    task.env_cat_id[:] = task.overhangs_cat_idx
    task.lane_target_yaw[:] = 0.0
    world.qpos[:, 0] = 1.75
    world.torso_com[:, 0] = 1.75
    world.foot_pos[:, :, 0] = 1.75
    dx_tick = 0.45 * 0.020
    task.prev_com.copy_(world.torso_com)
    task.prev_com[:, 0] = 1.75 - dx_tick
    hist_x = torch.tensor([1.75 - (10 - k) * dx_tick for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
    task.com_xy_hist[:, :, 0] = hist_x.unsqueeze(0).expand(8, -1)
    task.com_xy_hist[:, :, 1] = 0.0
    task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
    task._refresh_command()
    assert abs(float(task.cmd_height.mean()) - 0.22) < 1e-4
    snap_ovr = task.snapshot()
    com_ovr = world.torso_com.clone()

    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
    _, _, rew_ovr_tall, _, _, _ = task.step(zeros)
    task.restore(snap_ovr)
    world.raw_height_scan.copy_(scan_base)
    world.torso_com.copy_(com_ovr)
    world.foot_pos.copy_(foot_base)
    world.foot_pos[:, :, 0] = 1.75
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.280
    _, _, rew_ovr_mid, _, _, _ = task.step(zeros)
    assert float(rew_ovr_mid.mean()) - float(rew_ovr_tall.mean()) > 0.25

    # 4) Exempt gap leaps (ahead_gap > 0.15) from double_flight penalty (-0.55)
    _restore_base()
    world.foot_load_sub[:] = 0.0
    world.foot_normal_sub[:] = 0.0
    snap_flight = task.snapshot()

    _, _, rew_flat_flight, _, _, _ = task.step(zeros)
    task.restore(snap_flight)
    world.raw_height_scan.copy_(scan_base)
    world.torso_com.copy_(com_base)
    world.foot_pos.copy_(foot_base)
    world.raw_height_scan.view(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)[:, 6, 5] = -1.0
    _, _, rew_gap_flight, _, _, _ = task.step(zeros)
    assert float(rew_gap_flight.mean()) - float(rew_flat_flight.mean()) > 0.50

    # 5) disp_stalled gates off r_gait and adds -0.90 when marching in place past seg_steps >= 35
    task.reset(torch.ones(8, dtype=torch.bool), stagger_phase=False)
    task.env_cat_id[:] = 0
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = 0.50
    task.cmd_vel[:, 1:] = 0.0
    task.target_yaw[:] = 0.0
    task.lane_target_yaw[:] = 0.0
    task._refresh_command()
    world.torso_rot[:] = torch.eye(3)
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = FLOOR_Z_BASE + 0.317
    world.torso_com[:, :2] = 0.0
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.317
    world.foot_pos[:, :, 0] = 0.0
    world.foot_pos[:, 0, 1] = 0.14
    world.foot_pos[:, 1, 1] = -0.14
    world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
    task.prev_com.copy_(world.torso_com)
    task.com_xy_hist.copy_(world.torso_com[:, None, :2].expand(-1, task.com_xy_hist.shape[1], -1))
    task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
    for t in range(34):
        world.qpos[:, 0] = 0.0
        world.torso_com[:, 0] = 0.0
        world.qvel[:] = 0.0
        swing_left = (t // 8) % 2 == 0
        world.foot_load_sub[:, :, 0] = 0.0 if swing_left else 90.0
        world.foot_load_sub[:, :, 1] = 90.0 if swing_left else 0.0
        world.foot_normal_sub.copy_(world.foot_load_sub)
        world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + (0.065 if swing_left else 0.020)
        world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + (0.020 if swing_left else 0.065)
        task.step(zeros)

    task.phase[:] = math.pi / 2.0
    world.foot_load_sub[:, :, 0] = 0.0
    world.foot_load_sub[:, :, 1] = 90.0
    world.foot_normal_sub.copy_(world.foot_load_sub)
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.065
    world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + 0.020
    snap_march = task.snapshot()

    task.seg_steps[:] = 34
    _, _, rew_before_35, _, _, _ = task.step(zeros)
    task.restore(snap_march)
    world.foot_load_sub[:, :, 0] = 0.0
    world.foot_load_sub[:, :, 1] = 90.0
    world.foot_normal_sub.copy_(world.foot_load_sub)
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.065
    world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + 0.020
    task.seg_steps[:] = 35
    _, _, rew_after_35, _, _, _ = task.step(zeros)
    assert float(rew_before_35.mean()) - float(rew_after_35.mean()) > 1.10


def test_locomotion_s6_negative_reward_completion_lane_void_and_slow_strafe() -> None:
    world = _FakeLocoWorld(num_envs=8)
    task = V3LocomotionTask(world, episode_s=12.0, init_curr_level=1.0, seed=83)
    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    # 1) Negative dense_rew under stall (reward floor trap removed -> -4.0)
    task.env_cat_id[:] = task.flat_micro_cat_idx
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = 0.60
    task.cmd_vel[:, 1:] = 0.0
    task.target_yaw[:] = 0.0
    task.lane_target_yaw[:] = 0.0
    task._refresh_command()
    world.torso_rot[:] = torch.eye(3)
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = FLOOR_Z_BASE + 0.317
    world.torso_com[:, :2] = 0.0
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.317
    world.qvel[:] = 0.0
    world.foot_pos[:, :, 0] = 0.0
    world.foot_pos[:, 0, 1] = 0.14
    world.foot_pos[:, 1, 1] = -0.14
    world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
    world.foot_load_sub[:] = 90.0
    world.foot_normal_sub[:] = 90.0
    world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
    task.prev_com.copy_(world.torso_com)
    task.com_xy_hist.copy_(world.torso_com[:, None, :2].expand(-1, task.com_xy_hist.shape[1], -1))
    task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
    task.seg_steps[:] = 40
    task.stance_ticks[:] = 40
    _, _, rew_stall, done_stall, _, _ = task.step(zeros)
    assert not bool(done_stall.any())
    assert float(rew_stall.mean()) < -0.5
    assert float(rew_stall.min()) >= -4.0 - 1e-5

    # 2) Negative dense_rew under overhang crouch HB fault + boosted overhang crouch reward gradient
    task.reset(torch.ones(8, dtype=torch.bool), stagger_phase=False)
    task.set_progress(0.0)
    task.env_cat_id[:] = task.overhangs_cat_idx
    task.lane_target_yaw[:] = 0.0
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = 0.40
    task.cmd_vel[:, 1:] = 0.0
    world.torso_rot[:] = torch.eye(3)
    world.qpos[:, 0] = 1.75
    world.qpos[:, 1] = 0.0
    world.qpos[:, 2] = FLOOR_Z_BASE + 0.317
    world.torso_com[:, 0] = 1.75
    world.torso_com[:, 1] = 0.0
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.220
    world.qvel[:] = 0.0
    world.qvel[:, 0] = 0.40
    world.foot_pos[:, :, 0] = 1.75
    world.foot_pos[:, 0, 1] = 0.14
    world.foot_pos[:, 1, 1] = -0.14
    world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
    world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
    dx_ovr = 0.40 * 0.020
    task.prev_com.copy_(world.torso_com)
    task.prev_com[:, 0] = 1.75 - dx_ovr
    hist_x = torch.tensor([1.75 - (10 - k) * dx_ovr for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
    task.com_xy_hist[:, :, 0] = hist_x.unsqueeze(0).expand(8, -1)
    task.com_xy_hist[:, :, 1] = 0.0
    task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
    task.filtered_vel[:, 0] = 0.40
    task._refresh_command()
    assert abs(float(task.cmd_height.mean()) - 0.22) < 1e-4
    snap_ovr = task.snapshot()
    scan_ovr = world.raw_height_scan.clone()
    com_ovr = world.torso_com.clone()
    foot_ovr = world.foot_pos.clone()

    world.head_bill_force_sub[:] = 0.0
    _, _, rew_ovr_clean_crouch, _, _, _ = task.step(zeros)

    task.restore(snap_ovr)
    world.raw_height_scan.copy_(scan_ovr)
    world.torso_com.copy_(com_ovr)
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
    world.foot_pos.copy_(foot_ovr)
    world.head_bill_force_sub[:] = 0.0
    _, _, rew_ovr_clean_tall, _, _, _ = task.step(zeros)
    assert float(rew_ovr_clean_crouch.mean()) - float(rew_ovr_clean_tall.mean()) > 2.5

    # 5-substep HB impact (>= 5 N) triggers hb_fault -> net negative dense_rew even while moving
    task.restore(snap_ovr)
    world.raw_height_scan.copy_(scan_ovr)
    world.torso_com.copy_(com_ovr)
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
    world.foot_pos.copy_(foot_ovr)
    world.head_bill_force_sub[:] = 15.0
    task.hb_streak[:] = 4
    _, _, rew_ovr_hb, done_hb, _, _ = task.step(zeros)
    assert not bool(done_hb.any())
    assert float(rew_ovr_hb.mean()) < -1.0
    assert float(rew_ovr_hb.min()) >= -4.0 - 1e-5
    world.head_bill_force_sub[:] = 0.0

    # 3) Forward lane progress delta (+12.0 * delta_lane_x) & remaining-horizon completion bonus
    stairs_idx = V3_TERRAIN_CATEGORIES.index("stairs_varied")
    task.restore(snap_ovr)
    world.raw_height_scan.copy_(scan_ovr)
    world.torso_com.copy_(com_ovr)
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
    world.foot_pos.copy_(foot_ovr)
    world.qpos[:, 0] = 0.50
    world.torso_com[:, 0] = 0.50
    world.foot_pos[:, :, 0] = 0.50
    task.prev_com.copy_(world.torso_com)
    task.prev_com[:, 0] = 0.48  # +0.02 m forward step -> +0.24 lane progress bonus
    task.com_xy_hist[:, :, 0] = 0.48
    task.env_cat_id[:] = stairs_idx
    task.lane_target_yaw[:] = 0.0
    task.lane_side_offset[:] = 0.0
    task.in_stand[:] = False
    task.cmd_height_base[:] = 0.326
    task.cmd_vel[:, 0] = 0.40
    task.cmd_vel[:, 1:] = 0.0
    task.stately_step_ema[:] = 1.0
    task.phase_lock_ema[:] = 1.0
    task.phase[:] = 0.0
    task._refresh_command()
    snap_lane = task.snapshot()
    com_lane = world.torso_com.clone()

    _, _, rew_lane_fwd, _, _, _ = task.step(zeros)

    task.restore(snap_lane)
    world.raw_height_scan.copy_(scan_ovr)
    world.torso_com.copy_(com_lane)
    world.foot_pos.copy_(foot_ovr)
    world.foot_pos[:, :, 0] = 0.50
    task.env_cat_id[:] = task.flat_micro_cat_idx
    task._refresh_command()
    _, _, rew_open_same, _, _, _ = task.step(zeros)
    assert abs((float(rew_lane_fwd.mean()) - float(rew_open_same.mean())) - 0.24) < 0.05

    # Flat +30.0 directional lane completion bonus (NO rem_ticks rushing jackpot): early == late >= 30.0 >> backward exit (0.0)
    task.restore(snap_lane)
    world.raw_height_scan.copy_(scan_ovr)
    world.torso_com.copy_(com_lane)
    world.foot_pos.copy_(foot_ovr)
    world.qpos[:, 0] = 2.50
    world.torso_com[:, 0] = 2.50
    dx_l = 0.40 * 0.020
    task.prev_com[:, 0] = 2.50 - dx_l
    task.com_xy_hist[:, :, 0] = torch.tensor(
        [2.50 - (10 - k) * dx_l for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32
    ).unsqueeze(0).expand(8, -1)
    task.age[:] = 50
    _, _, rew_comp_early, done_ce, to_ce, _ = task.step(zeros)
    assert bool(done_ce.all()) and bool(to_ce.all())
    assert float(rew_comp_early.mean()) >= 30.0

    task.restore(snap_lane)
    world.raw_height_scan.copy_(scan_ovr)
    world.torso_com.copy_(com_lane)
    world.foot_pos.copy_(foot_ovr)
    world.qpos[:, 0] = 2.50
    world.torso_com[:, 0] = 2.50
    task.prev_com[:, 0] = 2.50 - dx_l
    task.com_xy_hist[:, :, 0] = torch.tensor(
        [2.50 - (10 - k) * dx_l for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32
    ).unsqueeze(0).expand(8, -1)
    task.age[:] = 550
    _, _, rew_comp_late, done_cl, to_cl, _ = task.step(zeros)
    assert bool(done_cl.all()) and bool(to_cl.all())
    assert abs(float(rew_comp_early.mean()) - float(rew_comp_late.mean())) < 1.0
    assert float(rew_comp_late.mean()) >= 30.0

    task.restore(snap_lane)
    world.raw_height_scan.copy_(scan_ovr)
    world.torso_com.copy_(com_lane)
    world.foot_pos.copy_(foot_ovr)
    world.qpos[:, 0] = -1.00
    world.torso_com[:, 0] = -1.00
    task.prev_com[:, 0] = -1.00 - dx_l
    task.com_xy_hist[:, :, 0] = torch.tensor(
        [-1.00 - (10 - k) * dx_l for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32
    ).unsqueeze(0).expand(8, -1)
    task.age[:] = 50
    _, _, rew_comp_back, done_cb, to_cb, _ = task.step(zeros)
    assert bool(done_cb.all()) and bool(to_cb.all())
    assert float(rew_comp_early.mean()) - float(rew_comp_back.mean()) > 25.0

    # 4) Stance-foot void_step exemption (#177 P1.1): supported foot on beam/stone border gets 0 void penalty
    task.restore(snap_lane)
    world.raw_height_scan.copy_(scan_ovr)
    world.torso_com.copy_(com_lane)
    world.foot_pos.copy_(foot_ovr)
    world.foot_pos[:, :, 0] = 0.50
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.015
    world.foot_load_sub[:] = 90.0
    world.foot_normal_sub[:] = 90.0
    snap_stance = task.snapshot()

    _, _, rew_solid_stance, _, _, _ = task.step(zeros)
    task.restore(snap_stance)
    world.raw_height_scan.copy_(scan_ovr)
    world.raw_height_scan.view(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)[:, 4, 6] = -1.0
    world.torso_com.copy_(com_lane)
    world.foot_pos.copy_(foot_ovr)
    world.foot_pos[:, :, 0] = 0.50
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.015
    world.foot_load_sub[:] = 90.0
    world.foot_normal_sub[:] = 90.0
    _, _, rew_void_stance, _, _, _ = task.step(zeros)
    assert abs(float(rew_solid_stance.mean()) - float(rew_void_stance.mean())) < 0.05

    # 5) Slow-strafe disp_stalled exemption (#177 P1.1): tracking vy=0.05 m/s at 0.045 m/s is NOT penalized
    task.reset(torch.ones(8, dtype=torch.bool), stagger_phase=False)
    task.env_cat_id[:] = task.flat_micro_cat_idx
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = 0.0
    task.cmd_vel[:, 1] = 0.05
    task.cmd_vel[:, 2] = 0.0
    task.target_yaw[:] = 0.0
    task.lane_target_yaw[:] = 0.0
    task._refresh_command()
    world.torso_rot[:] = torch.eye(3)
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = FLOOR_Z_BASE + 0.317
    world.torso_com[:, :2] = 0.0
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.317
    world.qvel[:] = 0.0
    world.qvel[:, 1] = 0.045
    world.foot_pos[:, :, 0] = 0.0
    world.foot_pos[:, 0, 1] = 0.14
    world.foot_pos[:, 1, 1] = -0.14
    world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
    world.foot_load_sub[:, :, 0] = 0.0
    world.foot_load_sub[:, :, 1] = 90.0
    world.foot_normal_sub.copy_(world.foot_load_sub)
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.065
    world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
    dy_tick = 0.045 * 0.020
    task.prev_com.copy_(world.torso_com)
    task.prev_com[:, 1] = -dy_tick
    hist_y = torch.tensor([-(10 - k) * dy_tick for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
    task.com_xy_hist[:, :, 0] = 0.0
    task.com_xy_hist[:, :, 1] = hist_y.unsqueeze(0).expand(8, -1)
    task.filtered_vel[:, 0] = 0.0
    task.filtered_vel[:, 1] = 0.045
    task.phase[:] = math.pi / 2.0
    task.age[:] = 40
    snap_strafe = task.snapshot()
    scan_strafe = world.raw_height_scan.clone()
    com_strafe = world.torso_com.clone()
    foot_strafe = world.foot_pos.clone()

    task.seg_steps[:] = 34
    _, _, rew_strafe_34, _, _, _ = task.step(zeros)
    task.restore(snap_strafe)
    world.raw_height_scan.copy_(scan_strafe)
    world.torso_com.copy_(com_strafe)
    world.foot_pos.copy_(foot_strafe)
    world.qvel[:, 1] = 0.045
    task.seg_steps[:] = 35
    _, _, rew_strafe_35, _, _, _ = task.step(zeros)
    assert abs(float(rew_strafe_34.mean()) - float(rew_strafe_35.mean())) < 0.05

    # 6) Wave 7 >=40% open/apron + balanced obstacle weights & omnidirectional walk distribution
    w_s3 = dict(zip(V3_TERRAIN_CATEGORIES, _curriculum_cat_weights(1.0, V3_TERRAIN_CATEGORIES)))
    open_sum = sum(
        w_s3[c] for c in ("flat_micro", "friction_compliance", "sensor_actuator_dr", "rough_cobbles", "dynamic_perturb", "standup_clutter")
    )
    focus_sum = sum(
        w_s3[c] for c in ("stairs_varied", "curbs_dropoffs", "gaps_trenches", "stepping_stones_beams", "overhangs")
    )
    assert open_sum >= 0.40
    assert focus_sum >= 0.45

    world_big = _FakeLocoWorld(num_envs=512)
    task_big = V3LocomotionTask(world_big, episode_s=4.0, init_curr_level=1.0, seed=97)
    task_big.env_cat_id[:] = task_big.flat_micro_cat_idx
    task_big.virtual_beamdojo_active[:] = False
    task_big._sample_command_segments(torch.ones(512, dtype=torch.bool))
    full_walk_frac = float(((task_big.cmd_vel[:, 0] >= 0.20) & (task_big.cmd_vel[:, 0] <= 0.60)).float().mean().item())
    rev_frac = float(((task_big.cmd_vel[:, 0] <= -0.10) & (task_big.cmd_vel[:, 0] >= -0.40)).float().mean().item())
    assert full_walk_frac > 0.35
    assert rev_frac >= 0.10
    assert float(task_big.cmd_vel[:, 0].max().item()) <= 0.60 + 1e-6


def test_locomotion_s7_big_stride_dominates_shuffler_and_obstacle_foothold() -> None:
    assert abs(LOCO_PHASE_HZ - 0.95) < 1e-6

    def _run_gait_profile(mode: str) -> tuple[float, float, int]:
        world = _FakeLocoWorld(num_envs=8)
        task = V3LocomotionTask(world, episode_s=12.0, init_curr_level=1.0, seed=91)
        task.env_cat_id[:] = task.flat_micro_cat_idx
        task.in_stand[:] = False
        task.cmd_vel[:, 0] = 0.45
        task.cmd_vel[:, 1:] = 0.0
        task.target_yaw[:] = 0.0
        task.phase[:] = 0.0
        task._refresh_command()

        world.torso_rot[:] = torch.eye(3)
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = FLOOR_Z_BASE + 0.317
        world.torso_com[:, :2] = 0.0
        world.torso_com[:, 2] = FLOOR_Z_BASE + 0.317
        world.qvel[:] = 0.0
        world.foot_pos[:, :, 0] = 0.0
        world.foot_pos[:, 0, 1] = 0.14
        world.foot_pos[:, 1, 1] = -0.14
        world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        task.prev_com.copy_(world.torso_com)
        task.com_xy_hist.copy_(world.torso_com[:, None, :2].expand(-1, task.com_xy_hist.shape[1], -1))
        task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])

        zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)
        rews: list[float] = []
        chatter_total = 0
        speed = 0.0 if mode == "inplace_shuffle" else 0.45
        for t in range(80):
            world.qpos[:, 0] += speed * 0.020
            world.torso_com[:, 0] = world.qpos[:, 0]
            world.qvel[:, 0] = speed
            if mode == "stately_big_stride":
                # Synchronized to 0.95 Hz clock (~1.9 steps/s, 235 mm sagittal foot separation, 75 mm swing lift)
                s = math.sin(float(task.phase[0].item()))
                if s > 0.25:
                    world.foot_load_sub[:, :, 0] = 0.0
                    world.foot_load_sub[:, :, 1] = 90.0
                    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.020 + 0.075 * s
                    world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + 0.020
                    lead_x = 0.235 * (0.5 - 0.5 * math.cos(float(task.phase[0].item())))
                    world.foot_pos[:, 0, 0] = world.qpos[:, 0] + 0.5 * lead_x
                    world.foot_pos[:, 1, 0] = world.qpos[:, 0] - 0.5 * lead_x
                elif s < -0.25:
                    world.foot_load_sub[:, :, 0] = 90.0
                    world.foot_load_sub[:, :, 1] = 0.0
                    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.020
                    world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + 0.020 + 0.075 * (-s)
                    lead_x = 0.235 * (0.5 + 0.5 * math.cos(float(task.phase[0].item())))
                    world.foot_pos[:, 1, 0] = world.qpos[:, 0] + 0.5 * lead_x
                    world.foot_pos[:, 0, 0] = world.qpos[:, 0] - 0.5 * lead_x
                else:
                    world.foot_load_sub[:] = 90.0
                    world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
                    c = math.cos(float(task.phase[0].item()))
                    sign = -1.0 if c < 0.0 else 1.0  # Left ahead near pi (c<0), right ahead near 0 (c>0)
                    world.foot_pos[:, 0, 0] = world.qpos[:, 0] - 0.115 * sign
                    world.foot_pos[:, 1, 0] = world.qpos[:, 0] + 0.115 * sign
            else:
                # 7 Hz shuffler: alternates rapid 3-tick swings & 4-tick stances, 12 mm lift, 25 mm stride
                cyc = t % 14
                if cyc < 3:
                    world.foot_load_sub[:, :, 0] = 0.0
                    world.foot_load_sub[:, :, 1] = 90.0
                    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.032
                    world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + 0.020
                    world.foot_pos[:, 0, 0] = world.qpos[:, 0] + 0.012
                    world.foot_pos[:, 1, 0] = world.qpos[:, 0] - 0.012
                elif cyc < 7:
                    world.foot_load_sub[:] = 90.0
                    world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
                    world.foot_pos[:, 0, 0] = world.qpos[:, 0] + 0.012
                    world.foot_pos[:, 1, 0] = world.qpos[:, 0] - 0.012
                elif cyc < 10:
                    world.foot_load_sub[:, :, 0] = 90.0
                    world.foot_load_sub[:, :, 1] = 0.0
                    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.020
                    world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + 0.032
                    world.foot_pos[:, 1, 0] = world.qpos[:, 0] + 0.012
                    world.foot_pos[:, 0, 0] = world.qpos[:, 0] - 0.012
                else:
                    world.foot_load_sub[:] = 90.0
                    world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
                    world.foot_pos[:, 1, 0] = world.qpos[:, 0] + 0.012
                    world.foot_pos[:, 0, 0] = world.qpos[:, 0] - 0.012
            world.foot_normal_sub.copy_(world.foot_load_sub)
            _, _, rew, _, _, stats = task.step(zeros)
            if t >= 20:
                rews.append(float(rew.mean().item()))
                chatter_total += int(stats["chatter_events"].item())
        return float(np.mean(rews)), float(task.stately_step_ema.mean().item()), chatter_total

    rew_stately, ema_stately, chat_stately = _run_gait_profile("stately_big_stride")
    rew_move_shuf, ema_move_shuf, chat_move_shuf = _run_gait_profile("moving_shuffle")
    rew_inplace_shuf, ema_inplace_shuf, chat_inplace_shuf = _run_gait_profile("inplace_shuffle")

    assert rew_stately > rew_move_shuf + 3.0
    assert rew_stately > rew_inplace_shuf + 6.0
    assert rew_inplace_shuf < 0.0
    assert ema_stately > 0.65 and ema_move_shuf < 0.20 and ema_inplace_shuf < 0.20
    assert chat_stately == 0 and chat_move_shuf >= 24 and chat_inplace_shuf >= 24

    # Verify obstacle foothold advancement on stairs_varied (solid riser touchdown >> flat zero-advance or void)
    world = _FakeLocoWorld(num_envs=8)
    task = V3LocomotionTask(world, episode_s=12.0, init_curr_level=1.0, seed=93)
    stairs_idx = V3_TERRAIN_CATEGORIES.index("stairs_varied")
    task.env_cat_id[:] = stairs_idx
    task.lane_target_yaw[:] = 0.0
    task.lane_side_offset[:] = 0.0
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = 0.40
    task.cmd_vel[:, 1:] = 0.0
    task.target_yaw[:] = 0.0
    task.lane_target_yaw[:] = 0.0
    task._refresh_command()

    world.torso_rot[:] = torch.eye(3)
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = FLOOR_Z_BASE + 0.317
    world.torso_com[:, :2] = 0.0
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.317
    world.qvel[:] = 0.0
    world.qvel[:, 0] = 0.40
    world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
    world.raw_height_scan.view(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)[:, 6, 5] += 0.10  # 10 cm riser ahead
    task.prev_com.copy_(world.torso_com)
    task.prev_com[:, 0] = -0.40 * 0.020
    task.com_xy_hist[:, :, 0] = -0.08
    task.filtered_vel[:, 0] = 0.40
    # Prepare clean 18-tick left swing arriving at left touchdown window (phase=pi -> cos=-1)
    task.phase[:] = math.pi
    task.prev_foot_contact[:, 0] = False
    task.prev_foot_contact[:, 1] = True
    task.last_td_side[:] = 1
    task.air_ticks[:, 0] = 18
    task.peak_clean_air_ticks[:, 0] = 14
    task.peak_swing_clear[:, 0] = 0.10
    task.last_stance_ticks[:, 0] = 20
    world.foot_load_sub[:] = 90.0
    world.foot_normal_sub[:] = 90.0
    world.foot_pos[:, 0, 1] = 0.14
    world.foot_pos[:, 1, 1] = -0.14
    world.foot_pos[:, 1, 0] = -0.05
    world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + 0.020
    snap_td = task.snapshot()
    scan_td = world.raw_height_scan.clone()
    com_td = world.torso_com.clone()
    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    # Case A: solid left foot lands +0.20 m ahead and +0.09 m up on riser
    world.foot_pos[:, 0, 0] = 0.15
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.020 + 0.09
    task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
    _, _, rew_riser, _, _, _ = task.step(zeros)

    # Case B: zero forward/elevation advance on flat
    task.restore(snap_td)
    world.raw_height_scan.copy_(scan_td)
    world.torso_com.copy_(com_td)
    world.foot_pos[:, 0, 0] = -0.05
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.020
    task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
    _, _, rew_flat_td, _, _, _ = task.step(zeros)
    assert float(rew_riser.mean()) - float(rew_flat_td.mean()) > 2.0

    # Verify snapshot/restore preserves new stately buffers
    assert all(k in snap_td for k in ("last_stance_ticks", "cur_clean_air_ticks", "peak_clean_air_ticks", "stately_step_ema", "phase_lock_ema"))

    # Verify CLI defaults: unfrozen exteroception, G4->H100->A100->L4->T4 tier order, 0.95 Hz phase
    t_args = loco_train.build_parser().parse_args([])
    assert not hasattr(t_args, "freeze_actor_extero")
    assert abs(float(t_args.phase_hz) - 0.95) < 1e-6
    assert abs(float(t_args.actor_scan_weight_decay) - 1e-4) < 1e-9
    c_args = loco_colab_run.build_parser().parse_args([])
    assert not hasattr(c_args, "freeze_actor_extero")
    assert c_args.tiers == ["G4", "H100", "A100", "L4", "T4"]
    assert abs(float(c_args.phase_hz) - 0.95) < 1e-6


def test_locomotion_eval_gait_and_stall_gates() -> None:
    # 1) Small-step shuffling across slopes_multi -> not_stalled=True, gait_big_stride_ok=False
    ns1, gait1 = _eval_gait_and_stall_gates(
        "slopes_multi",
        dur_s=9.0,
        moving_s=9.0,
        course_completed=False,
        traversal_m=2.99,
        moving_cmd_progress_m=3.00,
        cadence_steps_per_s=7.11,
        stride_advance_mm=46.8,
        foot_sep_x_p95_mm=76.1,
    )
    assert ns1 is True and gait1 is False

    # 2) In-place marching / stalling on stairs_varied -> both False
    ns2, gait2 = _eval_gait_and_stall_gates(
        "stairs_varied",
        dur_s=9.0,
        moving_s=9.0,
        course_completed=False,
        traversal_m=0.49,
        moving_cmd_progress_m=0.49,
        cadence_steps_per_s=6.89,
        stride_advance_mm=7.9,
        foot_sep_x_p95_mm=70.0,
    )
    assert ns2 is False and gait2 is False

    # 3) Stately big-stride walk -> both True
    ns3, gait3 = _eval_gait_and_stall_gates(
        "slopes_multi",
        dur_s=9.0,
        moving_s=9.0,
        course_completed=False,
        traversal_m=2.80,
        moving_cmd_progress_m=2.85,
        cadence_steps_per_s=1.95,
        stride_advance_mm=235.0,
        foot_sep_x_p95_mm=220.0,
    )
    assert ns3 is True and gait3 is True


def test_locomotion_s7b_sprint_sampling_rough_balance_and_tiered_eval() -> None:
    # 1) Pure V2-aligned stately walk sampling across open & directional obstacle tiles (zero >0.60 m/s sprint distortion)
    world_big = _FakeLocoWorld(num_envs=512)
    task_big = V3LocomotionTask(world_big, episode_s=4.0, init_curr_level=1.0, seed=107)

    # Open tiles (friction_compliance -> 0.20-0.60 m/s forward walk + omnidirectional reverse/strafe/turn)
    task_big.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("friction_compliance")
    task_big._sample_command_segments(torch.ones(512, dtype=torch.bool))
    fric_walk = float(((task_big.cmd_vel[:, 0] >= 0.20) & (task_big.cmd_vel[:, 0] <= 0.60)).float().mean().item())
    assert fric_walk > 0.35
    assert float(task_big.cmd_vel[:, 0].max().item()) <= 0.60 + 1e-6

    # Rough cobbles -> 0.22-0.55 m/s walk envelope
    task_big.env_cat_id[:] = task_big.rough_cobbles_cat_idx
    task_big._sample_command_segments(torch.ones(512, dtype=torch.bool))
    cob_walk = float(((task_big.cmd_vel[:, 0] >= 0.22) & (task_big.cmd_vel[:, 0] <= 0.55)).float().mean().item())
    assert cob_walk > 0.35
    assert float(task_big.cmd_vel[:, 0].max().item()) <= 0.55 + 1e-6

    # Directional slopes_multi -> 0.32-0.58 m/s stately walk among moving segments
    task_big.env_cat_id[:] = task_big.slopes_multi_cat_idx
    task_big._sample_command_segments(torch.ones(512, dtype=torch.bool))
    moving_sl = ~task_big.in_stand
    assert float(task_big.cmd_vel[moving_sl, 0].min().item()) >= 0.32 - 1e-6
    assert float(task_big.cmd_vel[moving_sl, 0].max().item()) <= 0.58 + 1e-6

    # Discrete obstacles (stairs_varied) -> 0.28-0.52 m/s steady big-stride walk among moving segments
    task_big.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("stairs_varied")
    task_big._sample_command_segments(torch.ones(512, dtype=torch.bool))
    moving_st = ~task_big.in_stand
    assert float(task_big.cmd_vel[moving_st, 0].min().item()) >= 0.28 - 1e-6
    assert float(task_big.cmd_vel[moving_st, 0].max().item()) <= 0.52 + 1e-6

    # Overhangs -> 0.30-0.50 m/s uncrouched, clamped <=0.45 when crouched under low beam
    task_big.env_cat_id[:] = task_big.overhangs_cat_idx
    world_big.torso_com[:, 0] = -0.35
    task_big._sample_command_segments(torch.ones(512, dtype=torch.bool))
    moving_ov = ~task_big.in_stand
    assert float(task_big.cmd_vel[moving_ov, 0].min().item()) >= 0.30 - 1e-6
    assert float(task_big.cmd_vel[moving_ov, 0].max().item()) <= 0.50 + 1e-6
    world_big.torso_com[:, 0] = 1.75
    task_big._refresh_command()
    assert float(task_big.command[:, 0].max().item()) <= 0.45 + 1e-6

    # 2) Normal-vs-rough balance-recovery distinction (rough moving softened vs flat & stalled strict)
    world = _FakeLocoWorld(num_envs=8)
    task = V3LocomotionTask(world, episode_s=12.0, init_curr_level=1.0, seed=109)
    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    def _eval_chatter_step(cat_idx: int, *, moving: bool, tilt_pitch: float = 0.0) -> float:
        task.reset(torch.ones(8, dtype=torch.bool), stagger_phase=False)
        task.env_cat_id[:] = cat_idx
        task.lane_target_yaw[:] = 0.0
        task.in_stand[:] = False
        task.cmd_vel[:, 0] = 0.45
        task.cmd_vel[:, 1:] = 0.0
        task.target_yaw[:] = 0.0
        task._refresh_command()

        rot = torch.tensor(
            [
                [math.cos(tilt_pitch), 0.0, math.sin(tilt_pitch)],
                [0.0, 1.0, 0.0],
                [-math.sin(tilt_pitch), 0.0, math.cos(tilt_pitch)],
            ],
            dtype=torch.float32,
        )
        world.torso_rot[:] = rot.unsqueeze(0).expand(8, 3, 3)
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = FLOOR_Z_BASE + 0.317
        world.torso_com[:, :2] = 0.0
        world.torso_com[:, 2] = FLOOR_Z_BASE + 0.317
        spd = 0.45 if moving else 0.0
        world.qvel[:] = 0.0
        world.qvel[:, 0] = spd
        world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        dx = spd * 0.020
        task.prev_com.copy_(world.torso_com)
        task.prev_com[:, 0] = -dx
        hist_x = torch.tensor([-(10 - k) * dx for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
        task.com_xy_hist[:, :, 0] = hist_x.unsqueeze(0).expand(8, -1)
        task.com_xy_hist[:, :, 1] = 0.0
        task.filtered_vel[:, 0] = spd
        task.stately_step_ema[:] = 0.30
        task.phase_lock_ema[:] = 0.30
        task.seg_steps[:] = 40
        # Trigger short chatter touchdown + wrong-phase error (clock wants left swing sin=+1, but left lands after 4 ticks)
        task.phase[:] = math.pi / 2.0
        task.prev_foot_contact[:, 0] = False
        task.prev_foot_contact[:, 1] = True
        task.last_td_side[:] = 1
        task.air_ticks[:, 0] = 4
        task.peak_clean_air_ticks[:, 0] = 2
        task.peak_swing_clear[:, 0] = 0.015
        world.foot_load_sub[:] = 90.0
        world.foot_normal_sub[:] = 90.0
        world.foot_pos[:, :, 0] = 0.0
        world.foot_pos[:, 0, 1] = 0.14
        world.foot_pos[:, 1, 1] = -0.14
        world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
        _, _, rew, _, _, _ = task.step(zeros)
        return float(rew.mean().item())

    rew_flat_move = _eval_chatter_step(task.flat_micro_cat_idx, moving=True)
    rew_rough_move = _eval_chatter_step(task.rough_cobbles_cat_idx, moving=True)
    rew_rough_stall = _eval_chatter_step(task.rough_cobbles_cat_idx, moving=False)
    rew_flat_tilted = _eval_chatter_step(task.flat_micro_cat_idx, moving=True, tilt_pitch=0.22)

    assert rew_rough_move - rew_flat_move > 0.75
    assert rew_flat_tilted - rew_flat_move > 0.50
    assert rew_rough_stall < -1.5 and rew_rough_move - rew_rough_stall > 3.5

    # Pure grounded walk double_flight penalty: flat double-flight penalized, gap-crossing (>0.15 m drop ahead) exempt
    task.reset(torch.ones(8, dtype=torch.bool), stagger_phase=False)
    task.env_cat_id[:] = task.flat_micro_cat_idx
    task.in_stand[:] = False
    task.target_yaw[:] = 0.0
    task.lane_target_yaw[:] = 0.0
    world.torso_rot[:] = torch.eye(3)
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = FLOOR_Z_BASE + 0.317
    world.torso_com[:, :2] = 0.0
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.317
    world.foot_load_sub[:] = 0.0
    world.foot_normal_sub[:] = 0.0
    world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.060
    flat_scan = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM).clone()
    world.raw_height_scan.copy_(flat_scan)
    task.prev_com.copy_(world.torso_com)
    task.com_xy_hist.zero_()
    task.cmd_vel[:, 0] = 0.50
    task.cmd_vel[:, 1:] = 0.0
    task._refresh_command()
    snap_df = task.snapshot()
    _, _, rew_df_flat, _, _, _ = task.step(zeros)
    task.restore(snap_df)
    world.foot_load_sub[:] = 0.0
    world.foot_normal_sub[:] = 0.0
    gap_scan = flat_scan.clone()
    gap_scan.view(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)[:, 6:10, 4:7] -= 0.30
    world.raw_height_scan.copy_(gap_scan)
    _, _, rew_df_gap, _, _, _ = task.step(zeros)
    assert float(rew_df_gap.mean()) - float(rew_df_flat.mean()) > 0.45

    # 3) Tiered eval gait gates (normal_strict vs rough_balance & sprint_multi)
    assert gait_tier_for_tile("flat_micro") == "normal_strict"
    assert gait_tier_for_tile("open_rough_flat") == "normal_strict"
    assert gait_tier_for_tile("friction_compliance") == "normal_strict"
    assert gait_tier_for_tile("slopes_multi") == "rough_balance"
    assert gait_tier_for_tile("rough_cobbles") == "rough_balance"
    assert gait_tier_for_tile("stairs_varied") == "rough_balance"

    # Quick balance-recovery steps (3.8 steps/s, 95 mm stride, 120 mm sep): rejected on flat, accepted on rough if moving
    ns_f, g_f = _eval_gait_and_stall_gates(
        "flat_micro", dur_s=9.0, moving_s=9.0, course_completed=False,
        traversal_m=2.2, moving_cmd_progress_m=2.2,
        cadence_steps_per_s=3.8, stride_advance_mm=95.0, foot_sep_x_p95_mm=120.0,
    )
    assert ns_f is True and g_f is False

    ns_r, g_r = _eval_gait_and_stall_gates(
        "rough_cobbles", dur_s=8.0, moving_s=8.0, course_completed=False,
        traversal_m=2.2, moving_cmd_progress_m=2.2,
        cadence_steps_per_s=3.8, stride_advance_mm=95.0, foot_sep_x_p95_mm=120.0,
    )
    assert ns_r is True and g_r is True

    # Stalled on rough still fails not_stalled; s4b 7.5 Hz chatter still fails rough gait gate
    ns_rs, _ = _eval_gait_and_stall_gates(
        "rough_cobbles", dur_s=8.0, moving_s=8.0, course_completed=False,
        traversal_m=0.45, moving_cmd_progress_m=0.45,
        cadence_steps_per_s=3.8, stride_advance_mm=95.0, foot_sep_x_p95_mm=120.0,
    )
    assert ns_rs is False
    _, g_shuf = _eval_gait_and_stall_gates(
        "rough_cobbles", dur_s=8.0, moving_s=8.0, course_completed=False,
        traversal_m=2.2, moving_cmd_progress_m=2.2,
        cadence_steps_per_s=7.5, stride_advance_mm=35.0, foot_sep_x_p95_mm=75.0,
    )
    assert g_shuf is False

    # Sprint-multi normal tile requires stride >= 180 mm, sep >= 160 mm, cadence in [1.4, 3.4]
    _, g_sp_ok = _eval_gait_and_stall_gates(
        "open_rough_flat", dur_s=14.0, moving_s=12.0, course_completed=False,
        traversal_m=6.5, moving_cmd_progress_m=6.5,
        cadence_steps_per_s=3.2, stride_advance_mm=195.0, foot_sep_x_p95_mm=170.0,
        eval_suite="sprint_multi",
    )
    _, g_sp_short = _eval_gait_and_stall_gates(
        "open_rough_flat", dur_s=14.0, moving_s=12.0, course_completed=False,
        traversal_m=6.5, moving_cmd_progress_m=6.5,
        cadence_steps_per_s=2.2, stride_advance_mm=150.0, foot_sep_x_p95_mm=150.0,
        eval_suite="sprint_multi",
    )
    assert g_sp_ok is True and g_sp_short is False

    # 4) open_rough_flat & flat_micro pure V2 walk profiles + sprint_multi CLI parser
    assert EVAL_DURATION_S["open_rough_flat"] == 14.0
    assert MIN_TRAVERSAL_M["open_rough_flat"] == 4.0
    assert SPRINT_MULTI_TILES == (
        "open_rough_flat", "flat_micro", "slopes_multi", "rough_cobbles",
        "friction_compliance", "stairs_varied", "curbs_dropoffs", "gaps_trenches",
    )
    c_xy = np.array([0.0, 0.0], dtype=np.float64)
    assert _scripted_command("open_rough_flat", 1.0, c_xy, 0.0)[:2] == (0.45, 0.0)
    assert _scripted_command("open_rough_flat", 4.0, c_xy, 0.0)[:2] == (0.58, 0.0)
    assert _scripted_command("open_rough_flat", 8.0, c_xy, 0.0)[:3] == (0.45, 0.0, 0.45)
    assert _scripted_command("open_rough_flat", 13.0, c_xy, 0.0)[5] == "stand"
    assert _scripted_command("flat_micro", 1.0, c_xy, 0.0)[:2] == (0.45, 0.0)
    assert _scripted_command("flat_micro", 3.5, c_xy, 0.0)[:2] == (0.55, 0.0)
    assert _scripted_command("slopes_multi", 2.0, c_xy, 0.0, eval_suite="sprint_multi")[0] == 0.85
    assert _scripted_command("rough_cobbles", 2.0, c_xy, 0.0, eval_suite="sprint_multi")[0] == 0.85
    assert _scripted_command("stairs_varied", 2.0, c_xy, 0.0, eval_suite="sprint_multi")[0] == 0.70
    assert _scripted_command("curbs_dropoffs", 2.0, c_xy, 0.0, eval_suite="sprint_multi")[0] == 0.75
    assert _scripted_command("gaps_trenches", 2.0, c_xy, 0.0, eval_suite="sprint_multi")[0] == 0.80
    e_args = loco_eval.build_parser().parse_args(["--onnx", "dummy.onnx", "--suite", "sprint_multi"])
    assert e_args.suite == "sprint_multi" and e_args.categories is None


def test_locomotion_ppo_smoke_and_eval_onnx(tmp_path: Path) -> None:
    world = _FakeLocoWorld(num_envs=8)
    task = V3LocomotionTask(world, episode_s=1.0, seed=29)
    out = tmp_path / "loco_ppo_smoke"
    cfg = V3PPOConfig(
        total_updates=2,
        horizon=4,
        seed=29,
        device="cpu",
        skill="locomotion",
        hidden_dims=(32, 32),
        init_std=0.14,
        min_std=0.025,
        max_std=0.30,
        actor_scan_init_scale=0.25,
        actor_scan_weight_decay=0.0005,
        freeze_actor_extero=False,
        use_symmetry=True,
        symmetry_mirror_loss_coeff=0.20,
        checkpoint_interval=2,
        export_interval=2,
        best_warmup_updates=1,
        watchdog_enabled=False,
        primary_metric_key="primary_metric_mean",
    )
    res = run_v3_ppo_loop(task, task.actions, out, cfg, symmetry_fn=locomotion_symmetry_augment)
    assert res["last_update"] == 2
    assert (out / "actor.onnx").is_file()
    rows = [json.loads(line) for line in (out / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(math.isfinite(float(r["losses"]["symmetry"])) for r in rows)

    # Verify ONNX outputs stay safe & quiet beak holds when uncommanded
    sess = ort.InferenceSession(str(out / "actor.onnx"), providers=["CPUExecutionProvider"])
    sample = task.observe()["actor"].numpy()
    y = sess.run(["targets"], {"obs": sample})[0]
    assert y.shape == (8, V3_N_JOINTS)
    assert np.isfinite(y).all()

    # Run CPU 100 Hz held-out evaluation smoke on flat_micro (perceptive + blind)
    eval_json = tmp_path / "eval_loco_smoke.json"
    summary = evaluate_locomotion_onnx(
        out / "actor.onnx",
        out_json=eval_json,
        categories=("flat_micro",),
        masses=("light",),
        sensor_modes=("perceptive", "blind"),
        seed=9001,
        workers=1,
        render_videos=False,
    )
    assert eval_json.is_file()
    assert summary["total_trials"] == 2
    assert summary["overall"]["beak_quiet_rate"] == 1.0
    for key in ("not_stalled_rate", "gait_big_stride_ok_rate", "mean_cadence_steps_per_s", "mean_stride_advance_mm"):
        assert key in summary["overall"]
    assert summary["eval_suite"] == "standard"
    assert "by_gait_tier" in summary and summary["by_gait_tier"]["normal_strict"]["count"] == 2
    assert summary["trials"][0]["gait_tier"] == "normal_strict"
    assert summary["by_sensor_mode"]["perceptive"]["count"] == 1
    assert summary["by_sensor_mode"]["blind"]["count"] == 1


def test_locomotion_s8_walk_curriculum_sweep_and_anti_stall() -> None:
    # 32 envs: 8 per curriculum tier (Tier 0: flat/fric/dr, Tier 1: slopes/curbs/cobbles/overhangs/perturb/clutter,
    # Tier 2: stairs_varied, Tier 3: stepping_stones_beams/gaps_trenches)
    world = _FakeLocoWorld(num_envs=32)
    task = V3LocomotionTask(world, episode_s=20.0, init_curr_level=0.25, seed=123)
    zeros = torch.zeros((32, V3_N_JOINTS), dtype=torch.float32)

    tier_cats = (
        [0, 0, 0, 8, 8, 8, 11, 11],       # Tier 0: flat_micro, friction_compliance, sensor_actuator_dr
        [1, 5, 6, 7, 9, 10, 7, 9],        # Tier 1: slopes, curbs, cobbles, overhangs, perturb, clutter
        [2, 2, 2, 2, 2, 2, 2, 2],         # Tier 2: stairs_varied
        [3, 3, 3, 3, 4, 4, 4, 4],         # Tier 3: stepping_stones_beams, gaps_trenches
    )
    flat_cat_ids = torch.tensor([c for grp in tier_cats for c in grp], dtype=torch.long)

    def _setup_envs(*, moving: bool, riser_h_offset: float = 0.0) -> None:
        task.reset(torch.ones(32, dtype=torch.bool), stagger_phase=False)
        task.env_cat_id.copy_(flat_cat_ids)
        task.in_stand[:] = False
        task.cmd_vel[:, 0] = 0.45
        task.cmd_vel[:, 1:] = 0.0
        task.target_yaw[:] = 0.0
        task.lane_target_yaw[:] = 0.0
        task.lane_side_offset.zero_()
        task.cmd_height_base[:] = 0.326
        task.phase[:] = 0.0
        task.age[:] = 50
        task.lvl_ema.zero_()
        task.curr_level = 0.25
        world.torso_rot[:] = torch.eye(3)
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        world.torso_com[:, :2] = 0.0
        world.torso_com[:, 2] = FLOOR_Z_BASE + 0.326 + riser_h_offset
        world.qvel[:] = 0.0
        spd = 0.45 if moving else 0.0
        world.qvel[:, 0] = spd
        world.foot_pos[:, :, 0] = 0.0
        world.foot_pos[:, 0, 1] = 0.14
        world.foot_pos[:, 1, 1] = -0.14
        world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        dx = spd * 0.020
        task.prev_com.copy_(world.torso_com)
        task.prev_com[:, 0] = -dx
        hist_x = torch.tensor([-(10 - k) * dx for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
        task.com_xy_hist[:, :, 0] = hist_x.unsqueeze(0).expand(32, -1)
        task.com_xy_hist[:, :, 1] = 0.0
        task.filtered_vel[:, 0] = spd
        task.filtered_vel[:, 1:] = 0.0
        task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
        task._refresh_command()

    # 1) Stalled envs keep curr_level strictly locked at init_curr_level=0.25
    _setup_envs(moving=False)
    for _ in range(60):
        task.step(zeros)
    assert float(task.curr_level) == pytest.approx(0.25)
    assert float(task.lvl_ema.max().item()) < 0.05

    # 2) Tier 0 (flat/fric/dr) decoupled from Tier 1 (overhangs/dynamic_perturb), and stair riser h_err=0.09 allowed on stairs but rejected on flat
    _setup_envs(moving=True, riser_h_offset=0.09)
    task.seg_steps[:] = 50
    task.step_ema[:] = 0.025
    task.stately_step_ema[:] = 0.80
    task.phase_lock_ema[:] = 0.80
    _, _, _, _, _, st_riser = task.step(zeros)
    # flat_micro (normal_strict) strictly rejects h_err=0.09 > 0.065; stairs_varied accepts h_err=0.09 < 0.11
    assert float(st_riser["tile_flat_micro_ok_mean"].item()) / 32.0 == 0.0
    assert float(st_riser["tile_stairs_varied_ok_mean"].item()) / 32.0 == 1.0

    # 3) Starting at init_curr_level=0.25, clean 0.95 Hz stately stepping sweeps curr_level smoothly 0.25 -> 1.00
    _setup_envs(moving=True, riser_h_offset=0.0)
    # Pre-check: Tier 0 rises independently even if Tier 1 is zeroed
    task.lvl_ema[:] = torch.tensor([0.50, 0.0, 0.0, 0.0])
    reached_mid = False
    reached_high = False
    for t in range(420):
        # Keep x inside all tile bounds while advancing com_delta_xy cleanly each tick
        world.qpos[:, 0] = 0.20 + (t % 30) * (0.45 * 0.020)
        if t % 30 == 0:
            task.prev_com[:, 0] = world.qpos[:, 0] - 0.45 * 0.020
            hist_x = world.qpos[:, 0:1] - torch.arange(10, 0, -1, dtype=torch.float32).unsqueeze(0) * (0.45 * 0.020)
            task.com_xy_hist[:, :, 0] = hist_x
        world.torso_com[:, 0] = world.qpos[:, 0]
        world.qvel[:, 0] = 0.45
        world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        s = math.sin(float(task.phase[0].item()))
        if s > 0.25:
            world.foot_load_sub[:, :, 0] = 0.0
            world.foot_load_sub[:, :, 1] = 90.0
            world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.020 + 0.075 * s
            world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + 0.020
            world.foot_pos[:, 0, 0] = world.qpos[:, 0] + 0.12
            world.foot_pos[:, 1, 0] = world.qpos[:, 0] - 0.12
        elif s < -0.25:
            world.foot_load_sub[:, :, 0] = 90.0
            world.foot_load_sub[:, :, 1] = 0.0
            world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.020
            world.foot_pos[:, 1, 2] = FLOOR_Z_BASE + 0.020 + 0.075 * (-s)
            world.foot_pos[:, 1, 0] = world.qpos[:, 0] + 0.12
            world.foot_pos[:, 0, 0] = world.qpos[:, 0] - 0.12
        else:
            world.foot_load_sub[:] = 90.0
            world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
            world.foot_pos[:, 0, 0] = world.qpos[:, 0] + 0.11
            world.foot_pos[:, 1, 0] = world.qpos[:, 0] - 0.11
        world.foot_normal_sub.copy_(world.foot_load_sub)
        # Keep commands pinned to forward stately walk for sweep test
        task.env_cat_id.copy_(flat_cat_ids)
        task.in_stand[:] = False
        task.cmd_vel[:, 0] = 0.45
        task.cmd_vel[:, 1:] = 0.0
        task.cmd_height_base[:] = 0.326
        task.lane_target_yaw[:] = 0.0
        task.target_yaw[:] = 0.0
        task._refresh_command()
        task.step(zeros)
        if task.curr_level >= 0.55:
            reached_mid = True
        if task.curr_level >= 0.80:
            reached_high = True
    assert reached_mid and reached_high
    assert float(task.curr_level) >= 0.99
    assert float(task.step_ema.mean().item()) > 0.010
    assert float(task.lvl_ema.min().item()) > 0.50


def test_locomotion_s9_waddle_damping_fall_penalty_perturb_stand_and_warmstart(tmp_path: Path) -> None:
    # (a) Lateral-waddle damping strictly penalizes instantaneous vy spikes even when EMA vy == 0 and disp vy == 0,
    #     and inst_vel_rmse gates track_ok while telemetry logs finite inst_vel_rmse_mean & inst_vy_abs_mean.
    world = _FakeLocoWorld(num_envs=8)
    task = V3LocomotionTask(world, episode_s=12.0, init_curr_level=1.0, seed=191)
    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    def _prepare_clean_walk() -> None:
        task.reset(torch.ones(8, dtype=torch.bool), stagger_phase=False)
        task.env_cat_id[:] = task.flat_micro_cat_idx
        task.in_stand[:] = False
        task.cmd_vel[:, 0] = 0.45
        task.cmd_vel[:, 1:] = 0.0
        task.target_yaw[:] = 0.0
        task.lane_target_yaw[:] = 0.0
        task.cmd_height_base[:] = 0.326
        task.age[:] = 50
        task.seg_steps[:] = 50
        task.step_ema[:] = 0.025
        task.stately_step_ema[:] = 0.80
        task.phase_lock_ema[:] = 0.80
        world.torso_rot[:] = torch.eye(3)
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        world.torso_com[:, :2] = 0.0
        world.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
        world.qvel[:] = 0.0
        world.qvel[:, 0] = 0.45
        world.foot_pos[:, :, 0] = 0.0
        world.foot_pos[:, 0, 1] = 0.14
        world.foot_pos[:, 1, 1] = -0.14
        world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        world.foot_load_sub[:] = 90.0
        world.foot_normal_sub[:] = 90.0
        world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        dx = 0.45 * 0.020
        task.prev_com.copy_(world.torso_com)
        task.prev_com[:, 0] = -dx
        hist_x = torch.tensor([-(10 - k) * dx for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
        task.com_xy_hist[:, :, 0] = hist_x.unsqueeze(0).expand(8, -1)
        task.com_xy_hist[:, :, 1] = 0.0
        task.filtered_vel[:, 0] = 0.45
        task.filtered_vel[:, 1:] = 0.0
        task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
        task._refresh_command()

    _prepare_clean_walk()
    snap = task.snapshot()
    _, _, rew_clean, _, _, st_clean = task.step(zeros)

    # Spike instantaneous vy to +0.35 m/s directly via qvel_y=0.35 (zero 0.5 dilution; com_vel_y=0.0) while cancelling post-EMA vy to 0.0
    task.restore(snap)
    world.qvel[:, 1] = 0.35
    task.filtered_vel[:, 1] = -(0.14 / 0.86) * 0.35
    _, _, rew_waddle, _, _, st_waddle = task.step(zeros)

    # EMA velocity error stays ~0 while instantaneous lateral waddle cuts reward by exact 2.20 * 0.35^2 = 0.2695 & fails track_ok
    assert float(st_waddle["vel_err_mean"].mean().item()) < 1e-5
    assert bool(torch.isfinite(st_waddle["inst_vel_rmse_mean"]).all())
    assert bool(torch.isfinite(st_waddle["inst_vy_abs_mean"]).all())
    assert float(st_clean["inst_vel_rmse_mean"].mean().item()) < 1e-5
    assert float(st_clean["inst_vy_abs_mean"].mean().item()) < 1e-5
    assert float(st_waddle["inst_vy_abs_mean"].mean().item()) == pytest.approx(0.35, abs=1e-4)
    assert float(st_waddle["inst_vel_rmse_mean"].mean().item()) == pytest.approx(0.35, abs=1e-4)
    assert float(rew_clean.mean().item()) - float(rew_waddle.mean().item()) == pytest.approx(2.20 * (0.35 ** 2), abs=1e-3)
    assert float(st_clean["curr_stand_rate_mean"].mean().item()) == 1.0
    assert float(st_waddle["curr_stand_rate_mean"].mean().item()) == 0.0

    # (b) Terminal fall reward is -45.0 while non-failed extreme penalty stays clamped at -4.0
    _prepare_clean_walk()
    world.torso_rot[:] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))  # inverted: up = -1.0 < 0.68 -> failed
    _, _, rew_fall, done_fall, _, _ = task.step(zeros)
    assert bool(done_fall.all())
    assert float(rew_fall.mean().item()) == pytest.approx(-45.0, abs=1e-5)

    _prepare_clean_walk()
    world.head_bill_force_sub[:] = 250.0  # heavy non-fatal head/beak penalty without falling
    world.qvel[:, 3:5] = 4.0
    _, _, rew_nonfall_pen, done_nonfall, _, _ = task.step(zeros)
    assert not bool(done_nonfall.any())
    assert float(rew_nonfall_pen.min().item()) >= -4.0 - 1e-6

    # (c) dynamic_perturb samples ~50% stand segments with zero cmd_vel & randomized 0.5..4.5s delay, and stage3 raises overhangs & dynamic_perturb
    world_big = _FakeLocoWorld(num_envs=1024)
    task_big = V3LocomotionTask(world_big, episode_s=4.0, init_curr_level=1.0, seed=193)
    task_big.env_cat_id[:] = task_big.dynamic_perturb_cat_idx
    task_big._sample_command_segments(torch.ones(1024, dtype=torch.bool))
    stand_mask = task_big.in_stand
    stand_frac = float(stand_mask.float().mean().item())
    assert 0.42 < stand_frac < 0.58
    assert int(task_big.seg_len.min().item()) < 50
    assert int(task_big.seg_len.max().item()) > 200
    assert float(task_big.cmd_vel[stand_mask].abs().max().item()) == 0.0
    move_speed = torch.linalg.norm(task_big.cmd_vel[~stand_mask], dim=-1)
    assert float(move_speed.min().item()) > 0.0
    assert float(move_speed.mean().item()) > 0.30

    w_stage3 = dict(zip(V3_TERRAIN_CATEGORIES, _curriculum_cat_weights(1.0, V3_TERRAIN_CATEGORIES)))
    assert w_stage3["overhangs"] == pytest.approx(0.16 / 2.00, abs=1e-4)
    assert w_stage3["dynamic_perturb"] == pytest.approx(0.18 / 2.00, abs=1e-4)

    # (d) & (e) train.py polish defaults (max_std=0.042 cap) + fresh perceptive_conv2d vs legacy mlp scan init scale
    p_args = loco_train.build_parser().parse_args(["--stage", "polish", "--init-weights", "walk_v3_s10/resume.pt"])
    hp_polish = loco_train.resolve_locomotion_hparams(p_args)
    assert hp_polish["arch"] == "perceptive_conv2d"
    assert hp_polish["init_std"] == pytest.approx(0.035)
    assert hp_polish["min_std"] == pytest.approx(0.015)
    assert hp_polish["max_std"] == pytest.approx(0.042)
    assert hp_polish["lr"] == pytest.approx(7.0e-5)
    assert hp_polish["actor_scan_init_scale"] is None

    # Verify polish caps overly high --init-std at max_std=0.042 when --max-std is omitted
    hi_args = loco_train.build_parser().parse_args(["--stage", "polish", "--init-std", "0.08"])
    assert loco_train.resolve_locomotion_hparams(hi_args)["init_std"] == pytest.approx(0.042)

    r_args = loco_train.build_parser().parse_args(["--stage", "train", "--resume", "walk_v3_s10/resume.pt"])
    assert loco_train.resolve_locomotion_hparams(r_args)["actor_scan_init_scale"] is None
    fresh_conv_args = loco_train.build_parser().parse_args(["--stage", "train"])
    assert loco_train.resolve_locomotion_hparams(fresh_conv_args)["arch"] == "perceptive_conv2d"
    assert loco_train.resolve_locomotion_hparams(fresh_conv_args)["actor_scan_init_scale"] is None
    fresh_mlp_args = loco_train.build_parser().parse_args(["--stage", "train", "--arch", "mlp"])
    assert loco_train.resolve_locomotion_hparams(fresh_mlp_args)["actor_scan_init_scale"] == pytest.approx(0.08)

    cfg = V3PPOConfig(
        total_updates=1,
        horizon=4,
        seed=197,
        device="cpu",
        skill="locomotion",
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        init_std=float(hp_polish["init_std"]),
        min_std=float(hp_polish["min_std"]),
        max_std=float(hp_polish["max_std"]),
        entropy_coef_start=float(hp_polish["entropy_coef_start"]),
        entropy_coef_end=float(hp_polish["entropy_coef_end"]),
        learning_rate=float(hp_polish["lr"]),
        actor_scan_init_scale=hp_polish["actor_scan_init_scale"],
        freeze_actor_extero=False,
        watchdog_enabled=False,
    )
    ppo = build_v3_ppo(task, cfg, task.observe())
    ckpt_path = tmp_path / "synthetic_walk_v3_mlp_resume.pt"
    with torch.no_grad():
        ppo.actor.mlp[0].weight[:, V3_EXTERO_AND_SCAN_SLICE].fill_(0.012)
    torch.save(
        {
            "ppo": {
                "actor_state_dict": ppo.actor.state_dict(),
                "critic_state_dict": ppo.critic.state_dict(),
            }
        },
        ckpt_path,
    )
    with torch.no_grad():
        ppo.actor.mlp[0].weight[:, V3_EXTERO_AND_SCAN_SLICE].zero_()

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_state = raw_ckpt.get("ppo", raw_ckpt)
    expected_ext = raw_state["actor_state_dict"]["mlp.0.weight"][:, V3_EXTERO_AND_SCAN_SLICE].clone()
    load_v3_weights(
        ppo,
        ckpt_path,
        init_std=cfg.init_std,
        actor_scan_init_scale=cfg.actor_scan_init_scale,
        freeze_actor_extero=False,
    )
    loaded_w0 = ppo.actor.mlp[0].weight
    loaded_ext = loaded_w0[:, V3_EXTERO_AND_SCAN_SLICE].detach()
    assert torch.equal(loaded_ext, expected_ext)
    assert float(torch.linalg.norm(loaded_ext).item()) > 2.5
    assert bool(loaded_w0.requires_grad)
    assert float(current_v3_actor_std(ppo).mean().item()) == pytest.approx(0.035, abs=1e-5)
    assert float(current_v3_actor_std(ppo).max().item()) <= 0.042 + 1e-6


def test_locomotion_s10_direct_qvel_bounce_impact_tilt_and_s9_warmstart_cap(tmp_path: Path) -> None:
    world = _FakeLocoWorld(num_envs=8)
    task = V3LocomotionTask(world, episode_s=12.0, init_curr_level=1.0, seed=211)
    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    def _prepare_walk_base() -> None:
        task.reset(torch.ones(8, dtype=torch.bool), stagger_phase=False)
        task.env_cat_id[:] = task.flat_micro_cat_idx
        task.in_stand[:] = False
        task.cmd_vel[:, 0] = 0.45
        task.cmd_vel[:, 1:] = 0.0
        task.target_yaw[:] = 0.0
        task.lane_target_yaw[:] = 0.0
        task.cmd_height_base[:] = 0.326
        task.phase[:] = math.pi  # left touchdown window (cos=-1)
        task.age[:] = 50
        task.seg_steps[:] = 50
        task.step_ema[:] = 0.025
        task.stately_step_ema[:] = 0.80
        task.phase_lock_ema[:] = 0.80
        world.torso_rot[:] = torch.eye(3)
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        world.torso_com[:, :2] = 0.0
        world.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
        world.qvel[:] = 0.0
        world.qvel[:, 0] = 0.45
        world.foot_pos[:, :, 0] = 0.0
        world.foot_pos[:, 0, 1] = 0.14
        world.foot_pos[:, 1, 1] = -0.14
        world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        world.foot_load_sub[:] = 90.0
        world.foot_normal_sub[:] = 90.0
        world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        dx = 0.45 * 0.020
        task.prev_com.copy_(world.torso_com)
        task.prev_com[:, 0] = -dx
        hist_x = torch.tensor([-(10 - k) * dx for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
        task.com_xy_hist[:, :, 0] = hist_x.unsqueeze(0).expand(8, -1)
        task.com_xy_hist[:, :, 1] = 0.0
        task.filtered_vel[:, 0] = 0.45
        task.filtered_vel[:, 1:] = 0.0
        task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
        task.prev_foot_z.copy_(world.foot_pos[:, :, 2])
        task._refresh_command()

    # 1) Direct qvel (zero 0.5 dilution) + sharper roll/pitch attitude (3.0) & rate (0.50) + sp_min (2.20 + 45.0)
    _prepare_walk_base()
    snap = task.snapshot()
    assert "prev_foot_z" in snap
    _, _, rew_base, _, _, st_base = task.step(zeros)

    def _restore_walk_snap() -> None:
        task.restore(snap)
        world.torso_rot[:] = torch.eye(3)
        world.qvel[:] = 0.0
        world.qvel[:, 0] = 0.45
        world.self_pen_sub[:] = 0.0

    # Pure roll angular rate wx=1.0 rad/s -> exact 0.50 * 1.0^2 = 0.50 drop
    _restore_walk_snap()
    world.qvel[:, 3] = 1.0
    _, _, rew_wx, _, _, _ = task.step(zeros)
    assert float(rew_base.mean().item()) - float(rew_wx.mean().item()) == pytest.approx(0.50, abs=1e-3)

    # Roll tilt 15 deg -> sin_tilt^2 penalty (3.0 * sin(15 deg)^2 = 0.201) + upright gate strictly lowers reward > 0.25
    _restore_walk_snap()
    th = math.radians(15.0)
    c, s = math.cos(th), math.sin(th)
    world.torso_rot[:] = torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=torch.float32)
    _, _, rew_tilt, _, _, _ = task.step(zeros)
    assert float(rew_base.mean().item()) - float(rew_tilt.mean().item()) > 0.25

    # Self-penetration sp_min = -0.01 -> exact 2.20 + 45.0 * 0.01 = 2.65 penalty
    _restore_walk_snap()
    world.self_pen_sub[:] = -0.01
    _, _, rew_sp, _, _, _ = task.step(zeros)
    world.self_pen_sub[:] = 0.0
    assert float(rew_base.mean().item()) - float(rew_sp.mean().item()) == pytest.approx(2.65, abs=1e-3)

    # 2) Landing downward impact velocity penalty + 3.5x short-air (air<=4) bounce chatter + last_stance_ticks >= 8 gate
    _prepare_walk_base()
    task.prev_foot_contact[:, 0] = False
    task.prev_foot_contact[:, 1] = True
    task.last_td_side[:] = 1
    task.air_ticks[:, 0] = 16
    task.peak_clean_air_ticks[:, 0] = 12
    task.peak_swing_clear[:, 0] = 0.08
    task.last_stance_ticks[:, 0] = 16
    world.foot_pos[:, 0, 0] = 0.12
    world.foot_pos[:, 1, 0] = -0.12
    task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
    snap_td = task.snapshot()

    # Soft touchdown (foot_vz = 0) vs hard slap (prev_foot_z = foot_z + 0.026 -> foot_vz = -1.30 m/s -> 1.00 * (1.30-0.30)^2 = 1.00)
    _, _, rew_soft_td, _, _, _ = task.step(zeros)
    task.restore(snap_td)
    task.prev_foot_z[:, 0] = world.foot_pos[:, 0, 2] + 0.026
    _, _, rew_hard_td, _, _, _ = task.step(zeros)
    assert float(rew_soft_td.mean().item()) - float(rew_hard_td.mean().item()) == pytest.approx(1.00, abs=1e-3)

    # Clean prior stance gate (last_stance_ticks < 8 blocks step_event_bonus completely)
    task.restore(snap_td)
    task.last_stance_ticks[:, 0] = 7
    _, _, rew_short_stance, _, _, _ = task.step(zeros)
    assert float(rew_soft_td.mean().item()) - float(rew_short_stance.mean().item()) > 2.0

    # Short-air liftoff/bounce re-contact (air_ticks=6 <= 6) pays 3.5x bounce chatter penalty vs medium short-air (air_ticks=8 > 6)
    task.restore(snap_td)
    task.air_ticks[:, 0] = 8
    task.peak_clean_air_ticks[:, 0] = 3
    task.peak_swing_clear[:, 0] = 0.020
    _, _, rew_med_short, _, _, _ = task.step(zeros)
    task.restore(snap_td)
    task.air_ticks[:, 0] = 6
    task.peak_clean_air_ticks[:, 0] = 2
    task.peak_swing_clear[:, 0] = 0.020
    _, _, rew_bounce, _, _, _ = task.step(zeros)
    assert float(rew_med_short.mean().item()) - float(rew_bounce.mean().item()) > 2.2

    # 3) Bounded adaptive sampling & hard-tile floors on low-survival categories
    task.curr_level = 1.0
    task.cat_ema[:] = 0.65
    p_hi = task._category_sampling_probs()
    dp_i = task.dynamic_perturb_cat_idx
    assert float(p_hi[dp_i].item()) >= 0.075 / float(p_hi.sum().item())
    task.cat_ema[dp_i] = 0.05
    p_lo = task._category_sampling_probs()
    assert float(p_lo[dp_i].item()) > float(p_hi[dp_i].item()) + 0.010

    # 4) 2-update CPU PPO warm-start dry-step verifying log_std <= log(0.045) & finite losses
    seed_dir = tmp_path / "seed_s9"
    cfg_seed = V3PPOConfig(
        total_updates=1,
        horizon=4,
        seed=211,
        device="cpu",
        skill="locomotion",
        arch="mlp",
        hidden_dims=(128, 64),
        activation="elu",
        obs_normalization=True,
        init_std=0.08,
        min_std=0.015,
        max_std=0.15,
        watchdog_enabled=False,
        checkpoint_interval=1,
        export_interval=10,
        primary_metric_key="primary_metric_mean",
    )
    run_v3_ppo_loop(task, task.actions, seed_dir, cfg_seed)
    out_dir = tmp_path / "dry_s10"
    cfg_dry = V3PPOConfig(
        total_updates=2,
        horizon=4,
        seed=213,
        device="cpu",
        skill="locomotion",
        arch="mlp",
        hidden_dims=(128, 64),
        activation="elu",
        obs_normalization=True,
        init_std=0.038,
        min_std=0.015,
        max_std=0.045,
        entropy_coef_start=1e-4,
        entropy_coef_end=2e-5,
        schedule="fixed",
        learning_rate=8.0e-5,
        actor_scan_init_scale=None,
        actor_scan_weight_decay=1e-4,
        freeze_actor_extero=False,
        watchdog_enabled=False,
        checkpoint_interval=10,
        export_interval=10,
        primary_metric_key="primary_metric_mean",
    )
    res = run_v3_ppo_loop(task, task.actions, out_dir, cfg_dry, init_weights_path=seed_dir / "resume.pt")
    last_row = res["last_row"]
    assert float(last_row["std_max"]) <= 0.045 + 1e-5
    assert float(last_row["std_min"]) >= 0.015 - 1e-5
    assert all(math.isfinite(float(v)) for v in last_row["losses"].values())
    assert math.isfinite(float(last_row["mean_reward"]))


def test_locomotion_s11_toe_scuff_mid_spawns_asym_pitch_completion_and_smooth_cliff(tmp_path: Path) -> None:
    from experiments.goose_v03_ppo.direct_locomotion import preserve_footprint, resting_center

    world = _FakeLocoWorld(num_envs=8)
    task = V3LocomotionTask(world, episode_s=12.0, init_curr_level=1.0, seed=233)
    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    def _prepare_s11_base(*, cat_idx: int | None = None, phase: float = 0.35) -> dict:
        task.reset(torch.ones(8, dtype=torch.bool), stagger_phase=False)
        task.env_cat_id[:] = task.flat_micro_cat_idx if cat_idx is None else cat_idx
        task.in_stand[:] = False
        task.cmd_vel[:, 0] = 0.45
        task.cmd_vel[:, 1:] = 0.0
        task.target_yaw[:] = 0.0
        task.lane_target_yaw[:] = 0.0
        task.cmd_height_base[:] = 0.326
        task.phase[:] = phase
        task.age[:] = 50
        task.seg_steps[:] = 50
        task.step_ema[:] = 0.025
        task.stately_step_ema[:] = 0.80
        task.phase_lock_ema[:] = 0.80
        world.torso_rot[:] = torch.eye(3)
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        world.torso_com[:, :2] = 0.0
        world.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
        world.qvel[:] = 0.0
        world.qvel[:, 0] = 0.45
        world.foot_pos[:, :, 0] = 0.0
        world.foot_pos[:, 0, 1] = 0.14
        world.foot_pos[:, 1, 1] = -0.14
        world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        world.foot_up[:] = 1.0
        world.foot_load_sub[:] = 90.0
        world.foot_normal_sub[:] = 90.0
        world.self_pen_sub[:] = 0.0
        world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        dx = 0.45 * 0.020
        task.prev_com.copy_(world.torso_com)
        task.prev_com[:, 0] = -dx
        hist_x = torch.tensor([-(10 - k) * dx for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
        task.com_xy_hist[:, :, 0] = hist_x.unsqueeze(0).expand(8, -1)
        task.com_xy_hist[:, :, 1] = 0.0
        task.filtered_vel[:, 0] = 0.45
        task.filtered_vel[:, 1:] = 0.0
        task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
        task.prev_foot_z.copy_(world.foot_pos[:, :, 2])
        task._refresh_command()
        return task.snapshot()

    def _restore_s11(snap: dict) -> None:
        task.restore(snap)
        world.torso_rot[:] = torch.eye(3)
        world.qvel[:] = 0.0
        world.qvel[:, 0] = 0.45
        world.foot_pos[:, :, 0] = 0.0
        world.foot_pos[:, 0, 1] = 0.14
        world.foot_pos[:, 1, 1] = -0.14
        world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        world.foot_up[:] = 1.0
        world.foot_load_sub[:] = 90.0
        world.foot_normal_sub[:] = 90.0
        world.self_pen_sub[:] = 0.0
        world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)

    # 1) Toe-off scuff contact penalty (elevated/plantarflexed foot_contact during swing/liftoff) + early-swing dorsiflexion bonus
    snap = _prepare_s11_base(phase=0.35)  # clock_sin > 0 -> left foot in liftoff/early-swing window
    _, _, rew_clean_stance, _, _, _ = task.step(zeros)
    _restore_s11(snap)
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.042  # elevated ankle z (+22mm clear) yet still in contact -> toe scuff!
    world.foot_up[:, 0] = 0.86
    _, _, rew_scuff, _, _, _ = task.step(zeros)
    assert float(rew_clean_stance.mean().item()) - float(rew_scuff.mean().item()) > 1.4

    # Early-swing flat dorsiflexed foot (foot_up=1.0) strictly beats plantarflexed toe drag (foot_up=0.80)
    _restore_s11(snap)
    world.foot_load_sub[:, :, 0] = 0.0
    world.foot_normal_sub[:, :, 0] = 0.0
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.075
    world.foot_up[:, 0] = 1.0
    _, _, rew_dorsi_flat, _, _, _ = task.step(zeros)
    _restore_s11(snap)
    world.foot_load_sub[:, :, 0] = 0.0
    world.foot_normal_sub[:, :, 0] = 0.0
    world.foot_pos[:, 0, 2] = FLOOR_Z_BASE + 0.075
    world.foot_up[:, 0] = 0.80
    _, _, rew_dorsi_droop, _, _, _ = task.step(zeros)
    assert float(rew_dorsi_flat.mean().item()) - float(rew_dorsi_droop.mean().item()) > 0.30

    # 2) Un-discounted 3.5x liftoff/bounce re-contact chatter for air_ticks <= 6 EVEN on rough_cobbles (no 0.45x discount)
    snap_rc = _prepare_s11_base(cat_idx=task.rough_cobbles_cat_idx, phase=math.pi)
    task.prev_foot_contact[:, 0] = False
    task.prev_foot_contact[:, 1] = True
    task.last_td_side[:] = 1
    task.air_ticks[:, 0] = 8
    task.peak_clean_air_ticks[:, 0] = 3
    task.peak_swing_clear[:, 0] = 0.020
    snap_rc_td = task.snapshot()
    _, _, rew_rc_air8, _, _, _ = task.step(zeros)  # rough_active_balance discounts air=8 by 0.45x
    _restore_s11(snap_rc_td)
    task.air_ticks[:, 0] = 5  # <= 6: un-discounted 1.0 * 3.5x -> ~7.8x harder than discounted air=8!
    _, _, rew_rc_air5, _, _, _ = task.step(zeros)
    assert float(rew_rc_air8.mean().item()) - float(rew_rc_air5.mean().item()) > 3.0

    # 3) Asymmetric backward-pitch penalty (-10 deg back >> +10 deg fwd) & uphill +3.5 deg lean bonus
    snap_p = _prepare_s11_base(phase=0.0)
    th_back = math.radians(-10.0)  # backward lean -> R[2,0] = -sin(-10 deg) = +0.1736 > 0
    th_fwd = math.radians(+10.0)   # forward lean  -> R[2,0] = -sin(+10 deg) = -0.1736 < 0
    _restore_s11(snap_p)
    world.torso_rot[:] = torch.tensor(
        [[math.cos(th_back), 0.0, math.sin(th_back)], [0.0, 1.0, 0.0], [-math.sin(th_back), 0.0, math.cos(th_back)]],
        dtype=torch.float32,
    )
    _, _, rew_back10, _, _, _ = task.step(zeros)
    _restore_s11(snap_p)
    world.torso_rot[:] = torch.tensor(
        [[math.cos(th_fwd), 0.0, math.sin(th_fwd)], [0.0, 1.0, 0.0], [-math.sin(th_fwd), 0.0, math.cos(th_fwd)]],
        dtype=torch.float32,
    )
    _, _, rew_fwd10, _, _, _ = task.step(zeros)
    assert float(rew_fwd10.mean().item()) - float(rew_back10.mean().item()) > 0.18

    # Ahead step (> 0.02 m) rewards +3.5 deg forward lean over -3.5 deg backward lean
    th_up = math.radians(3.5)
    _restore_s11(snap_p)
    world.raw_height_scan.view(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)[:, 7, 5] += 0.08
    world.torso_rot[:] = torch.tensor(
        [[math.cos(th_up), 0.0, math.sin(th_up)], [0.0, 1.0, 0.0], [-math.sin(th_up), 0.0, math.cos(th_up)]],
        dtype=torch.float32,
    )
    _, _, rew_up_fwd, _, _, _ = task.step(zeros)
    _restore_s11(snap_p)
    world.raw_height_scan.view(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)[:, 7, 5] += 0.08
    world.torso_rot[:] = torch.tensor(
        [[math.cos(-th_up), 0.0, math.sin(-th_up)], [0.0, 1.0, 0.0], [-math.sin(-th_up), 0.0, math.cos(-th_up)]],
        dtype=torch.float32,
    )
    _, _, rew_up_back, _, _, _ = task.step(zeros)
    assert float(rew_up_fwd.mean().item()) - float(rew_up_back.mean().item()) > 0.25

    # 4) Flat +30.0 directional lane course_completed bonus (NOT on open non-lane tiles!) + hard smoothness cliff
    _restore_s11(snap_p)
    task.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("stairs_varied")
    task.lane_target_yaw[:] = 0.0
    world.qpos[:, 0] = 2.50
    world.torso_com[:, 0] = 2.50
    dx_s11 = 0.45 * 0.020
    task.prev_com[:, 0] = 2.50 - dx_s11
    task.com_xy_hist[:, :, 0] = torch.tensor(
        [2.50 - (10 - k) * dx_s11 for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32
    ).unsqueeze(0).expand(8, -1)
    task.age[:] = 595
    task._refresh_command()
    _, _, rew_comp_late30, done_cl, to_cl, _ = task.step(zeros)
    assert bool(done_cl.all()) and bool(to_cl.all())
    assert float(rew_comp_late30.mean().item()) >= 30.0

    # Smoothness cliff: max_delta=0.140 (> 0.125) vs 0.120, and max_delta=0.150 (> 0.145) adds +3.00 cliff
    _restore_s11(snap_p)
    task.last_target.copy_(task.center.unsqueeze(0).expand(8, -1))
    task.last_target[:, 9] -= 0.120  # raw=zeros -> target=center -> exact max_delta=0.120
    _, _, rew_d120, _, _, _ = task.step(zeros)
    _restore_s11(snap_p)
    task.last_target.copy_(task.center.unsqueeze(0).expand(8, -1))
    task.last_target[:, 9] -= 0.140  # exact max_delta=0.140 (> 0.125 cliff)
    _, _, rew_d140, _, _, _ = task.step(zeros)
    _restore_s11(snap_p)
    task.last_target.copy_(task.center.unsqueeze(0).expand(8, -1))
    task.last_target[:, 9] -= 0.150  # exact max_delta=0.150 (> 0.145 +3.00 cliff)
    _, _, rew_d150, _, _, _ = task.step(zeros)
    assert float(rew_d120.mean().item()) - float(rew_d140.mean().item()) > 0.60  # 14*0.02 + 25*0.015 = 0.655+
    assert float(rew_d140.mean().item()) - float(rew_d150.mean().item()) > 3.20  # +3.00 hard cliff + 39*0.01 = 3.39+

    # 5) TILE_SPAWN_SPECS[tile][0] untouched & all 7 MID_OBSTACLE_SPAWN_SPECS valid (0 env_pen, 0 sp, 0 void, 0 HB) on real CPU MuJoCo
    assert TILE_SPAWN_SPECS["stairs_varied"][0] == (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.06)
    assert TILE_SPAWN_SPECS["slopes_multi"][0] == (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.25, 0.08)
    assert TILE_SPAWN_SPECS["gaps_trenches"][0] == (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.06)
    assert TILE_SPAWN_SPECS["stepping_stones_beams"][0] == (-0.25, 0.00, FLOOR_Z_BASE, 0.0, 0.15, 0.05)
    assert TILE_SPAWN_SPECS["curbs_dropoffs"][0] == (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.06)
    assert TILE_SPAWN_SPECS["overhangs"][0] == (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.06)
    assert TILE_SPAWN_SPECS["rough_cobbles"][0] == (0.00, 0.00, FLOOR_Z_BASE, 0.0, math.pi, 0.08)

    expected_mid_cats = {
        "stairs_varied",
        "slopes_multi",
        "gaps_trenches",
        "stepping_stones_beams",
        "curbs_dropoffs",
        "overhangs",
        "rough_cobbles",
    }
    assert set(MID_OBSTACLE_SPAWN_SPECS.keys()) == expected_mid_cats
    for tile_id, specs in MID_OBSTACLE_SPAWN_SPECS.items():
        w_cpu = V3CPUTerrainWorld(mass="light", tile_id=tile_id, hot=False, arena=False, seed=17)
        c_q = resting_center(w_cpu.spec, LOCO_KNEE_BEND)
        q_base = preserve_footprint(w_cpu.spec, "light", c_q)
        for lx, ly, top_z, yaw, _, _ in specs:
            q = q_base.copy()
            q[0], q[1], q[2] = lx, ly, float(q_base[2]) + float(top_z) + 0.002
            q[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
            w_cpu.reset(tile_id=tile_id, qpos=q, qvel=np.zeros(w_cpu.model.nv))
            for ci in range(int(w_cpu.data.ncon)):
                con = w_cpu.data.contact[ci]
                assert float(con.dist) >= -1e-4, f"{tile_id} ({lx},{ly}) pen={con.dist}"
            scan = w_cpu.query_height_scan(extero_valid=1.0).reshape(V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
            rmat = w_cpu.data.xmat[w_cpu.torso_id].reshape(3, 3)
            fwd = rmat[:2, 0] / max(float(np.linalg.norm(rmat[:2, 0])), 1e-6)
            for fb in w_cpu.feet_ids:
                diff = w_cpu.data.xipos[fb, :2] - w_cpu.data.qpos[:2]
                fx = float(diff[0] * fwd[0] + diff[1] * fwd[1])
                fy = float(-diff[0] * fwd[1] + diff[1] * fwd[0])
                ix = int(np.clip(round((fx + 0.40) / 0.10), 0, V3_HEIGHT_SCAN_NX - 1))
                iy = int(np.clip(round((fy + 0.50) / 0.10), 0, V3_HEIGHT_SCAN_NY - 1))
                assert float(scan[ix, iy]) > -0.95, f"{tile_id} ({lx},{ly}) foot on void!"
            out1 = w_cpu.step(c_q)
            assert float(out1["head_beak_force_n"]) < 1.0
            assert float(out1["self_penetration_min_m"]) >= -1e-4

    # 6) 2-update CPU PPO dry-step verifying max_std <= 0.042 & finite losses on perceptive_conv2d
    cfg_s11 = V3PPOConfig(
        total_updates=2,
        horizon=4,
        seed=239,
        device="cpu",
        skill="locomotion",
        arch="perceptive_conv2d",
        hidden_dims=(128, 64),
        activation="elu",
        obs_normalization=True,
        init_std=0.035,
        min_std=0.015,
        max_std=0.042,
        entropy_coef_start=1e-4,
        entropy_coef_end=2e-5,
        schedule="fixed",
        learning_rate=7.0e-5,
        actor_scan_init_scale=None,
        actor_scan_weight_decay=1e-4,
        freeze_actor_extero=False,
        watchdog_enabled=False,
        checkpoint_interval=10,
        export_interval=10,
        primary_metric_key="primary_metric_mean",
    )
    res = run_v3_ppo_loop(task, task.actions, tmp_path / "dry_s11", cfg_s11)
    lr_row = res["last_row"]
    assert float(lr_row["std_max"]) <= 0.042 + 1e-5
    assert float(lr_row["std_min"]) >= 0.015 - 1e-5
    assert all(math.isfinite(float(v)) for v in lr_row["losses"].values())
    assert math.isfinite(float(lr_row["mean_reward"]))


def test_locomotion_s12_wave7_omni_crouch_scoping_stumble_sole_beamdojo_and_eval_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from experiments.goose_v03_ppo.v3.locomotion.task import OPEN_OMNI_CATS

    # 1) >= 40% open/apron sampling across ALL curriculum stages & even under adversarial adaptive mining
    for lv in (0.0, 0.25, 0.55, 0.80, 1.0):
        w_map = dict(zip(V3_TERRAIN_CATEGORIES, _curriculum_cat_weights(lv, V3_TERRAIN_CATEGORIES)))
        open_share = sum(w_map[c] for c in OPEN_OMNI_CATS)
        assert open_share >= 0.40, f"open_share={open_share:.3f} < 0.40 at lv={lv}"

    world_dist = _FakeLocoWorld(num_envs=4096)
    task_dist = V3LocomotionTask(world_dist, episode_s=4.0, init_curr_level=1.0, seed=311, beamdojo_enabled=False)
    for ci, c in enumerate(V3_TERRAIN_CATEGORIES):
        task_dist.cat_ema[ci] = 1.0 if c in OPEN_OMNI_CATS else 0.0
    probs_adv = task_dist._category_sampling_probs()
    open_adv = sum(float(probs_adv[i].item()) for i, c in enumerate(V3_TERRAIN_CATEGORIES) if c in OPEN_OMNI_CATS)
    assert open_adv >= 0.40, f"Adversarial adaptive open share dropped to {open_adv:.3f}"

    # 2) Omnidirectional + crouch command distribution on open tile (N=4096):
    # >= 12% rev, >= 16% strafe, >= 14% pure turn, >= 18% fwd+turn arc, >= 20% crouch [0.20, 0.34]
    task_dist.env_cat_id[:] = task_dist.flat_micro_cat_idx
    task_dist.virtual_beamdojo_active[:] = False
    task_dist._sample_command_segments(torch.ones(4096, dtype=torch.bool))
    vx = task_dist.cmd_vel[:, 0]
    vy = task_dist.cmd_vel[:, 1]
    vw = task_dist.cmd_vel[:, 2]
    h = task_dist.cmd_height_base
    rev_f = float(((~task_dist.in_stand) & (vx <= -0.10) & (vx >= -0.40)).float().mean().item())
    str_f = float(((~task_dist.in_stand) & (vy.abs() >= 0.10) & (vy.abs() <= 0.30 + 1e-5)).float().mean().item())
    trn_f = float(((~task_dist.in_stand) & (vx == 0.0) & (vy == 0.0) & (vw.abs() >= 0.25)).float().mean().item())
    arc_f = float(((~task_dist.in_stand) & (vx >= 0.20) & (vw.abs() >= 0.25)).float().mean().item())
    crh_f = float(((h >= 0.20 - 1e-5) & (h <= 0.34 + 1e-5) & ((h - 0.326).abs() > 1e-4)).float().mean().item())
    assert rev_f >= 0.12, f"reverse={rev_f:.3f}"
    assert str_f >= 0.16, f"strafe={str_f:.3f}"
    assert trn_f >= 0.14, f"pure_turn={trn_f:.3f}"
    assert arc_f >= 0.18, f"arc={arc_f:.3f}"
    assert crh_f >= 0.20, f"crouch={crh_f:.3f}"

    # 3) Forward-only big-stride scoping + steep-slope adaptive fallback + uphill lean/drop + symmetric reverse pitch
    world = _FakeLocoWorld(num_envs=8)
    world.foot_horiz_force = torch.zeros((8, 2), dtype=torch.float32)
    world.foot_body_pos = torch.zeros((8, 2, 3), dtype=torch.float32)
    world.foot_rot = torch.eye(3, dtype=torch.float32).reshape(1, 1, 3, 3).repeat(8, 2, 1, 1)
    world.xfrc_applied = torch.zeros((8, 24, 6), dtype=torch.float32)
    world.feet_ids = [10, 16]
    task = V3LocomotionTask(world, episode_s=12.0, init_curr_level=1.0, seed=313, beamdojo_enabled=False)
    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    def _setup_step(*, vx_c: float, vy_c: float, vw_c: float, phase: float = math.pi, slope_dz_dx: float = 0.0, pitch_deg: float = 0.0, com_h: float = 0.326):
        task.reset(torch.ones(8, dtype=torch.bool), stagger_phase=False)
        task.env_cat_id[:] = task.flat_micro_cat_idx
        task.virtual_beamdojo_active[:] = False
        task.in_stand[:] = False
        task.cmd_vel[:, 0] = vx_c
        task.cmd_vel[:, 1] = vy_c
        task.cmd_vel[:, 2] = vw_c
        task.cmd_height_base[:] = 0.326
        task.upper_active[:] = False
        task.beak_probe[:] = False
        task.target_yaw[:] = 0.0
        task.lane_target_yaw[:] = 0.0
        task.lane_side_offset[:] = 0.0
        task.phase[:] = phase
        task.age[:] = 50
        task.seg_steps[:] = 50
        task.step_ema[:] = 0.025
        task.stately_step_ema[:] = 0.80
        task.phase_lock_ema[:] = 0.80
        th = math.radians(pitch_deg)
        world.torso_rot[:] = torch.tensor(
            [[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]],
            dtype=torch.float32,
        )
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = FLOOR_Z_BASE + com_h
        world.qpos[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        world.torso_com[:, :2] = 0.0
        world.torso_com[:, 2] = FLOOR_Z_BASE + com_h
        world.qvel[:] = 0.0
        world.qvel[:, 0] = vx_c
        world.qvel[:, 1] = vy_c
        world.qvel[:, 5] = vw_c
        world.foot_pos[:, :, 0] = 0.0
        world.foot_pos[:, 0, 1] = 0.14
        world.foot_pos[:, 1, 1] = -0.14
        world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        world.foot_body_pos[:, :, 0] = 0.0
        world.foot_body_pos[:, 0, 1] = 0.14
        world.foot_body_pos[:, 1, 1] = -0.14
        world.foot_body_pos[:, :, 2] = FLOOR_Z_BASE + 0.071
        world.foot_rot[:] = torch.eye(3, dtype=torch.float32).reshape(1, 1, 3, 3)
        world.foot_up[:] = 1.0
        world.foot_load_sub[:] = 90.0
        world.foot_normal_sub[:] = 90.0
        world.foot_horiz_force[:] = 0.0
        world.self_pen_sub[:] = 0.0
        xs = torch.tensor([-0.40 + 0.10 * i for i in range(V3_HEIGHT_SCAN_NX)], dtype=torch.float32)
        rel_grid = (FLOOR_Z_BASE - world.qpos[:, 2:3]).unsqueeze(-1) + slope_dz_dx * xs[None, :, None]
        world.raw_height_scan[:] = rel_grid.expand(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY).reshape(8, V3_HEIGHT_SCAN_DIM)
        dx, dy = vx_c * 0.020, vy_c * 0.020
        task.prev_com.copy_(world.torso_com)
        task.prev_com[:, 0] = -dx
        task.prev_com[:, 1] = -dy
        hist_k = torch.tensor([-(10 - k) for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
        task.com_xy_hist[:, :, 0] = (hist_k * dx).unsqueeze(0).expand(8, -1)
        task.com_xy_hist[:, :, 1] = (hist_k * dy).unsqueeze(0).expand(8, -1)
        task.filtered_vel[:, 0] = vx_c
        task.filtered_vel[:, 1] = vy_c
        task.filtered_vel[:, 2] = vw_c
        task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
        task.prev_foot_z.copy_(world.foot_pos[:, :, 2])
        task._refresh_command()

    # Air=5, clean_air=3, clear=0.025, last_stance=5:
    # - Forward flat (big_stride_mask=True) -> penalized as short-step bounce chatter!
    # - Reverse S / Strafe Q/E / Steep slope (|dz/dx|=0.30 > 0.14) -> valid adaptive step (chatter_events == 0)!
    for label, kw, expect_chatter in (
        ("fwd_flat", dict(vx_c=0.45, vy_c=0.0, vw_c=0.0, slope_dz_dx=0.0), True),
        ("reverse_S", dict(vx_c=-0.25, vy_c=0.0, vw_c=0.0, slope_dz_dx=0.0), False),
        ("strafe_QE", dict(vx_c=0.0, vy_c=0.20, vw_c=0.0, slope_dz_dx=0.0), False),
        ("steep_up18", dict(vx_c=0.40, vy_c=0.0, vw_c=0.0, slope_dz_dx=0.32), False),
    ):
        _setup_step(**kw)
        task.prev_foot_contact[:, 0] = False
        task.prev_foot_contact[:, 1] = True
        task.last_td_side[:] = 1
        task.air_ticks[:, 0] = 5
        task.peak_clean_air_ticks[:, 0] = 3
        task.peak_swing_clear[:, 0] = 0.025
        task.last_stance_ticks[:, 0] = 5
        _, _, _, _, _, stats_s = task.step(zeros)
        ch_n = int(stats_s["chatter_events"].item())
        assert (ch_n > 0) == expect_chatter, f"{label}: chatter_events={ch_n}, expected={expect_chatter}"

    # Uphill steep slope (dz/dx = +0.32): +7.5 deg lean + -2.5 cm CoM drop (0.301 m) beats upright 0 deg + 0.326 m
    _setup_step(vx_c=0.40, vy_c=0.0, vw_c=0.0, phase=0.0, slope_dz_dx=0.32, pitch_deg=7.5, com_h=0.301)
    _, _, rew_up_good, _, _, _ = task.step(zeros)
    _setup_step(vx_c=0.40, vy_c=0.0, vw_c=0.0, phase=0.0, slope_dz_dx=0.32, pitch_deg=0.0, com_h=0.326)
    _, _, rew_up_rigid, _, _, _ = task.step(zeros)
    assert float(rew_up_good.mean().item()) > float(rew_up_rigid.mean().item()) + 0.30

    # Reverse S: symmetric pitch tolerance (-5 deg == +5 deg)
    _setup_step(vx_c=-0.25, vy_c=0.0, vw_c=0.0, phase=0.0, pitch_deg=-5.0)
    _, _, rew_rev_b5, _, _, _ = task.step(zeros)
    _setup_step(vx_c=-0.25, vy_c=0.0, vw_c=0.0, phase=0.0, pitch_deg=+5.0)
    _, _, rew_rev_f5, _, _, _ = task.step(zeros)
    assert abs(float(rew_rev_b5.mean().item()) - float(rew_rev_f5.mean().item())) < 1e-4

    # 4) Anti-tripping: pen_stumble + sole_pitch_rad dorsiflexion (+10 deg > -8 deg) + stumble impulse DR
    _setup_step(vx_c=0.45, vy_c=0.0, vw_c=0.0, phase=0.0)
    world.foot_horiz_force[:, 0] = 9.0  # quiet stance: 9 N < 2.5 * 90 N -> 0 penalty
    _, _, rew_quiet_h, _, _, st_q = task.step(zeros)
    assert int(st_q["stumble_events"].item()) == 0
    _setup_step(vx_c=0.45, vy_c=0.0, vw_c=0.0, phase=0.0)
    world.foot_load_sub[:, :, 0] = 5.0
    world.foot_normal_sub[:, :, 0] = 5.0
    world.foot_horiz_force[:, 0] = 120.0  # stub: 120 > 2.5*5 -> big pen_stumble!
    _, _, rew_stub_h, _, _, st_s = task.step(zeros)
    assert int(st_s["stumble_events"].item()) == 8
    assert float(rew_quiet_h.mean().item()) - float(rew_stub_h.mean().item()) > 3.5

    # Dorsiflexion (+10 deg toe-up -> foot_rot Ry(-10 deg)) beats plantarflexion (-8 deg toe-down -> Ry(+8 deg))
    def _rot_y(rad: float) -> torch.Tensor:
        c, s = math.cos(rad), math.sin(rad)
        return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float32)

    _setup_step(vx_c=0.45, vy_c=0.0, vw_c=0.0, phase=0.50)
    world.foot_load_sub[:, :, 0] = 0.0
    world.foot_normal_sub[:, :, 0] = 0.0
    world.foot_body_pos[:, 0, 2] = FLOOR_Z_BASE + 0.145
    world.foot_rot[:, 0] = _rot_y(math.radians(-10.0))  # toe (+0.124,0,-0.071) lifted -> sole_pitch_rad = +10 deg
    _, _, rew_toe_up, _, _, _ = task.step(zeros)

    _setup_step(vx_c=0.45, vy_c=0.0, vw_c=0.0, phase=0.50)
    world.foot_load_sub[:, :, 0] = 0.0
    world.foot_normal_sub[:, :, 0] = 0.0
    world.foot_body_pos[:, 0, 2] = FLOOR_Z_BASE + 0.145
    world.foot_rot[:, 0] = _rot_y(math.radians(+8.0))  # toe drooping -> sole_pitch_rad = -8 deg
    _, _, rew_toe_dn, _, _, _ = task.step(zeros)
    assert float(rew_toe_up.mean().item()) > float(rew_toe_dn.mean().item()) + 0.15

    # Stumble impulse DR applies active backward force onto swing foot and zeroes when expired
    task.stumble_ticks_left[:] = 2
    task.stumble_foot_side[:] = 0
    task.stumble_force_xyz[:] = torch.tensor([-18.0, 0.0, 0.0])
    task._apply_stumble_impulse_to_world()
    assert float(world.xfrc_applied[0, 10, 0].item()) == pytest.approx(-18.0)
    assert float(world.xfrc_applied[0, 16, 0].item()) == pytest.approx(0.0)
    task.stumble_ticks_left[:] = 0
    task._apply_stumble_impulse_to_world()
    assert float(world.xfrc_applied[:, 10, :3].abs().max().item()) == 0.0

    # 5) SOLE affordance & BeamDojo Stage 1 -> Stage 2 curriculum
    _setup_step(vx_c=0.45, vy_c=0.0, vw_c=0.0, phase=0.0)
    task.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("stairs_varied")
    st_flat = task._terrain_and_sole_state()
    assert float(st_flat["sole_affordance"].mean().item()) == pytest.approx(1.0, abs=1e-4)
    # Put front half of left foot over void (ix >= 5 void) -> sole_overhang > 0 & affordance drops sharply
    grid_v = world.raw_height_scan.view(8, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
    grid_v[:, 5:, :] = -1.0
    st_ovh = task._terrain_and_sole_state()
    assert float(st_ovh["sole_overhang"][:, 0].mean().item()) >= 0.30
    assert float(st_ovh["sole_affordance"][:, 0].mean().item()) <= 0.70

    # BeamDojo Stage 1 active at lv=0.15, injects -1.0 voids on perceptive actor_scan while keeping blind 0.0, anneals to 0 at lv=0.70
    world_bd = _FakeLocoWorld(num_envs=64)
    task_bd = V3LocomotionTask(world_bd, episode_s=4.0, init_curr_level=0.15, seed=317, beamdojo_enabled=True)
    assert int(task_bd.virtual_beamdojo_active.sum().item()) > 0
    bd_obs = task_bd.observe()
    assert bd_obs["privileged"].shape == (64, LOCO_PRIVILEGED_DIM)
    assert float(bd_obs["privileged"][task_bd.virtual_beamdojo_active, 229].min().item()) == 1.0
    blind_bd = task_bd.extero_valid[:, 0] < 0.5
    if bool(blind_bd.any()):
        assert float(task_bd.actor_scan[blind_bd].abs().max().item()) == 0.0
    task_bd.curr_level = 0.70
    task_bd.reset(torch.ones(64, dtype=torch.bool), stagger_phase=False)
    assert int(task_bd.virtual_beamdojo_active.sum().item()) == 0

    # 6) eval.py: dynamic_perturb 0-step fall no longer falsely sets gait_big_stride_ok=True, & seed forwarded to render_v3_dual_view
    ns_dp, g_dp = _eval_gait_and_stall_gates(
        "dynamic_perturb",
        dur_s=8.0,
        moving_s=0.0,
        course_completed=False,
        traversal_m=0.09,
        moving_cmd_progress_m=0.0,
        cadence_steps_per_s=0.0,
        stride_advance_mm=0.0,
        foot_sep_x_p95_mm=0.0,
        survived=False,
    )
    assert ns_dp is False and g_dp is False

    seen_seeds: list[int] = []
    def _fake_render(*args, **kwargs):
        seen_seeds.append(int(kwargs["seed"]))
        return {}

    monkeypatch.setattr(loco_eval, "render_v3_dual_view", _fake_render)
    monkeypatch.setattr(loco_eval, "SHOWCASE_SPECS", (("flat_micro", "light", "perceptive"),))
    # Build tiny ONNX for videos_only seed-forwarding check
    tiny_w = _FakeLocoWorld(num_envs=4)
    tiny_t = V3LocomotionTask(tiny_w, episode_s=0.5, init_curr_level=0.0, seed=319)
    cfg_t = V3PPOConfig(
        total_updates=1,
        horizon=2,
        seed=319,
        device="cpu",
        skill="locomotion",
        arch="perceptive_conv2d",
        hidden_dims=(64, 32),
        watchdog_enabled=False,
        checkpoint_interval=1,
        export_interval=1,
    )
    run_v3_ppo_loop(tiny_t, tiny_t.actions, tmp_path / "tiny_conv", cfg_t)
    evaluate_locomotion_onnx(
        tmp_path / "tiny_conv" / "actor.onnx",
        seed=9001,
        videos_only=True,
        media_dir=tmp_path / "vid",
    )
    assert seen_seeds == [9001]


def test_locomotion_s13_closed_loophole_fall_gate_hip_lockout_and_conv2d_init_ckpt(tmp_path: Path) -> None:
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import V3PerceptiveConvActor

    # 1) Closed (seg_steps < 45) loophole: moving command with step_ema==0 MUST NOT pass track_ok on tick 10!
    world = _FakeLocoWorld(num_envs=16)
    task = V3LocomotionTask(world, episode_s=12.0, init_curr_level=0.0, seed=401, beamdojo_enabled=False)
    zeros = torch.zeros((16, V3_N_JOINTS), dtype=torch.float32)

    def _setup_walk_state(*, seg_steps: int = 10, step_ema: float = 0.0) -> None:
        task.reset(torch.ones(16, dtype=torch.bool), stagger_phase=False)
        task.env_cat_id[:] = task.flat_micro_cat_idx
        task.in_stand[:] = False
        task.cmd_vel[:, 0] = 0.45
        task.cmd_vel[:, 1:] = 0.0
        task.target_yaw[:] = 0.0
        task.lane_target_yaw[:] = 0.0
        task.cmd_height_base[:] = 0.326
        task.age[:] = seg_steps
        task.seg_steps[:] = seg_steps
        task.step_ema[:] = step_ema
        task.stately_step_ema[:] = 0.80
        task.phase_lock_ema[:] = 0.80
        world.torso_rot[:] = torch.eye(3)
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        world.torso_com[:, :2] = 0.0
        world.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
        world.qvel[:] = 0.0
        world.qvel[:, 0] = 0.45
        world.foot_pos[:, :, 0] = 0.0
        world.foot_pos[:, 0, 1] = 0.14
        world.foot_pos[:, 1, 1] = -0.14
        world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        world.foot_load_sub[:] = 90.0
        world.foot_normal_sub[:] = 90.0
        world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        dx = 0.45 * 0.020
        task.prev_com.copy_(world.torso_com)
        task.prev_com[:, 0] = -dx
        hist_x = torch.tensor([-(10 - k) * dx for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
        task.com_xy_hist[:, :, 0] = hist_x.unsqueeze(0).expand(16, -1)
        task.com_xy_hist[:, :, 1] = 0.0
        task.filtered_vel[:, 0] = 0.45
        task.filtered_vel[:, 1:] = 0.0
        task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
        task._refresh_command()

    _setup_walk_state(seg_steps=10, step_ema=0.0)
    _, _, _, _, _, st_nostep = task.step(zeros)
    assert float(st_nostep["curr_stand_rate_mean"].mean().item()) == 0.0, (
        "Moving env with step_ema==0 must NOT get a free pass for seg_steps < 45!"
    )

    # 2) Episode-level <2.5s falling gate: 16 envs falling at 0.86s (age=43) MUST lock curr_level & suppress lvl_ema!
    _setup_walk_state(seg_steps=43, step_ema=0.025)
    task.lvl_ema[0] = 0.50  # even if lvl_ema was artificially high, falling episodes block curr_level advance!
    world.torso_rot[:] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))  # immediate posture fall at age=43 (0.86s)
    _, _, _, done_f, _, st_fall = task.step(zeros)
    assert bool(done_f.all())
    assert task.ep_done_count >= 16
    assert task.ep_surv_ema < 0.05
    assert task.ep_dur_s_ema < 1.0
    assert float(task.curr_level) == 0.0, f"Falling episodes at 0.86s must lock curr_level at 0.0, got {task.curr_level}"
    assert float(st_fall["ep_surv_ema_mean"].mean().item()) < 0.05
    assert float(st_fall["ep_dur_s_ema_mean"].mean().item()) < 1.0

    # Snapshot/restore preserves ep_surv_ema, ep_dur_s_ema, ep_done_count, hip_opp_ema, hip_vel_opp_ema
    snap = task.snapshot()
    assert "ep_surv_ema" in snap and "hip_opp_ema" in snap
    task.ep_surv_ema = 1.0
    task.ep_done_count = 0
    task.hip_opp_ema.fill_(0.99)
    task.restore(snap)
    assert math.isclose(task.ep_surv_ema, float(snap["ep_surv_ema"]), abs_tol=1e-7)
    assert task.ep_done_count == int(snap["ep_done_count"])
    assert torch.allclose(task.hip_opp_ema, snap["hip_opp_ema"])

    # 3) Exact MJCF bilateral hip-lockout & double-leg bow penalty vs healthy alternating hip/knee phase opposition
    def _hip_probe(*, lockstep_bow: bool) -> float:
        pw = _FakeLocoWorld(num_envs=8)
        pt = V3LocomotionTask(pw, episode_s=12.0, init_curr_level=0.0, seed=409, beamdojo_enabled=False)
        pt.env_cat_id[:] = pt.flat_micro_cat_idx
        pt.in_stand[:] = False
        pt.cmd_vel[:, 0] = 0.45
        pt.cmd_vel[:, 1:] = 0.0
        pt.target_yaw[:] = 0.0
        pt.lane_target_yaw[:] = 0.0
        pt.cmd_height_base[:] = 0.326
        pt.age[:] = 40
        pt.seg_steps[:] = 40
        pt.phase[:] = 1.05  # sin=+0.87 (left swing), cos=+0.50
        pt.step_ema[:] = 0.025
        pt.stately_step_ema[:] = 0.80
        pt.phase_lock_ema[:] = 0.80
        pt.hip_opp_ema[:] = 0.01 if lockstep_bow else 0.32
        pt.hip_vel_opp_ema[:] = 0.02 if lockstep_bow else 1.10
        pw.torso_rot[:] = torch.eye(3)
        pw.qpos[:, :2] = 0.0
        pw.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        pw.torso_com[:, :2] = 0.0
        pw.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
        pw.qvel[:] = 0.0
        pw.qvel[:, 0] = 0.45
        pw.foot_pos[:, :, 0] = 0.0
        pw.foot_pos[:, 0, 1] = 0.14
        pw.foot_pos[:, 1, 1] = -0.14
        pw.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        pw.foot_load_sub[:] = 90.0
        pw.foot_normal_sub[:] = 90.0
        pw.raw_height_scan[:] = (FLOOR_Z_BASE - pw.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        dx = 0.45 * 0.020
        pt.prev_com.copy_(pw.torso_com)
        pt.prev_com[:, 0] = -dx
        hist_x = torch.tensor([-(10 - k) * dx for k in range(pt.com_xy_hist.shape[1])], dtype=torch.float32)
        pt.com_xy_hist[:, :, 0] = hist_x.unsqueeze(0).expand(8, -1)
        pt.com_xy_hist[:, :, 1] = 0.0
        pt.filtered_vel[:, 0] = 0.45
        pt.prev_foot_xy.copy_(pw.foot_pos[:, :, :2])
        pt._refresh_command()

        # Construct joint targets directly matching MJCF sign convention (j8=-hipR_phys, j14=+hipL_phys, j9=+kneeR, j15=-kneeL)
        q_tgt = pt.center.clone()
        if lockstep_bow:
            # Bilateral double-leg bow (walk_v3_s12 failure mode): hipR=-0.90, hipL=+0.90 -> q14+q8 == 0.0!
            q_tgt[8] = -0.90
            q_tgt[14] = +0.90
            q_tgt[9] = +0.45
            q_tgt[15] = -0.45
        else:
            # Healthy alternating left-swing gait: hip_opp = q14+q8 = -0.25, kneeL-kneeR = +0.35, -(qd14+qd8)*cos > 0
            q_tgt[8] = -0.35
            q_tgt[14] = +0.10
            q_tgt[9] = +0.20
            q_tgt[15] = -0.55
            pw.qvel[:, pt.vadr[8]] = -0.60
            pw.qvel[:, pt.vadr[14]] = -0.60  # qd14 + qd8 = -1.20 -> -(qd14+qd8)*cos(1.05) = +0.60 > 0
        pt.last_target.copy_(q_tgt.unsqueeze(0).expand(8, -1))
        pt.previous.copy_(pt.actions.encode(q_tgt).unsqueeze(0).expand(8, -1))
        raw_cmd = ((q_tgt - pt.actions.center) / pt.actions.scale).clamp(-0.98, 0.98)
        _, _, r, _, _, _ = pt.step(raw_cmd.unsqueeze(0).expand(8, -1))
        return float(r.mean().item())

    r_lock = _hip_probe(lockstep_bow=True)
    r_alt = _hip_probe(lockstep_bow=False)
    assert r_alt - r_lock > 1.8, f"Alternating gait must strongly beat bilateral hip-lockout bow: alt={r_alt:.3f} vs lock={r_lock:.3f}"

    # 4) train.py --init-ckpt alias + perceptive_conv2d warmstart hparams + use_symmetry PPO compatibility
    w_args = loco_train.build_parser().parse_args(
        ["--stage", "train", "--arch", "perceptive_conv2d", "--init-ckpt", "walk_v3_s13_bc/init_weights.pt", "--use-symmetry"]
    )
    assert str(w_args.init_weights).endswith("init_weights.pt")
    hp_w = loco_train.resolve_locomotion_hparams(w_args)
    assert hp_w["arch"] == "perceptive_conv2d"
    assert hp_w["is_warm_train"] is True
    assert hp_w["critic_warmup"] == 30
    assert hp_w["init_std"] == pytest.approx(0.050)
    assert hp_w["max_std"] == pytest.approx(0.090)
    assert hp_w["lr"] == pytest.approx(8.0e-5)
    assert hp_w["schedule"] == "fixed"
    assert hp_w["actor_scan_init_scale"] is None

    # Verify perceptive_conv2d + --init-ckpt + use_symmetry=True runs 2 PPO updates cleanly
    pw2 = _FakeLocoWorld(num_envs=8)
    pt2 = V3LocomotionTask(pw2, episode_s=1.0, init_curr_level=0.0, seed=419, beamdojo_enabled=False)
    cfg_src = V3PPOConfig(
        total_updates=1,
        horizon=4,
        seed=419,
        device="cpu",
        skill="locomotion",
        arch="perceptive_conv2d",
        hidden_dims=(64, 32),
        init_std=0.06,
        min_std=0.020,
        max_std=0.14,
        use_symmetry=True,
        watchdog_enabled=False,
        checkpoint_interval=1,
        export_interval=1,
    )
    ppo_src = build_v3_ppo(pt2, cfg_src, pt2.observe(), symmetry_fn=locomotion_symmetry_augment)
    assert isinstance(ppo_src.actor, V3PerceptiveConvActor)
    init_p = tmp_path / "conv_init_weights.pt"
    torch.save({"actor_state_dict": ppo_src.actor.state_dict(), "meta": {"arch": "perceptive_conv2d"}}, init_p)
    res_w = run_v3_ppo_loop(
        pt2,
        pt2.actions,
        tmp_path / "warm_conv_out",
        V3PPOConfig(
            total_updates=2,
            horizon=4,
            seed=421,
            device="cpu",
            skill="locomotion",
            arch="perceptive_conv2d",
            hidden_dims=(64, 32),
            init_std=0.06,
            min_std=0.020,
            max_std=0.14,
            learning_rate=1.5e-4,
            critic_warmup_updates=1,
            use_symmetry=True,
            watchdog_enabled=False,
            checkpoint_interval=2,
            export_interval=2,
        ),
        init_weights_path=init_p,
        symmetry_fn=locomotion_symmetry_augment,
    )
    assert res_w["last_update"] == 2
    assert (tmp_path / "warm_conv_out" / "actor.onnx").is_file()


def test_locomotion_s14_exit_bonus_crouch_curriculum_and_warmstart_hparams() -> None:
    world = _FakeLocoWorld(num_envs=8)
    task = V3LocomotionTask(world, episode_s=12.0, init_curr_level=0.0, seed=503, beamdojo_enabled=False)
    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    def _prep_base(
        *,
        cat_idx: int,
        in_stand: bool,
        cmd_vx: float,
        actual_vx: float,
        cmd_h: float,
        actual_h: float,
        x_pos: float = 0.0,
        age: int = 80,
    ) -> None:
        task.reset(torch.ones(8, dtype=torch.bool), stagger_phase=False)
        task.env_cat_id[:] = cat_idx
        task.in_stand[:] = in_stand
        task.cmd_vel[:, 0] = 0.0 if in_stand else cmd_vx
        task.cmd_vel[:, 1:] = 0.0
        task.target_yaw[:] = 0.0
        task.lane_target_yaw[:] = 0.0
        task.lane_side_offset.zero_()
        task.upper_active[:] = False
        task.beak_probe[:] = False
        task.cmd_height_base[:] = cmd_h
        task.age[:] = age
        task.seg_steps[:] = age
        task.step_ema[:] = 0.025
        task.stately_step_ema[:] = 0.80
        task.phase_lock_ema[:] = 0.80
        task.hip_opp_ema[:] = 0.30
        task.hip_vel_opp_ema[:] = 1.00
        task.ep_surv_ema = 1.0
        task.ep_dur_s_ema = 8.0
        task.ep_done_count = 0
        world.torso_rot[:] = torch.eye(3)
        world.qpos[:, 0] = x_pos
        world.qpos[:, 1] = 0.0
        world.qpos[:, 2] = FLOOR_Z_BASE + actual_h
        world.torso_com[:, 0] = x_pos
        world.torso_com[:, 1] = 0.0
        world.torso_com[:, 2] = FLOOR_Z_BASE + actual_h
        world.qvel[:] = 0.0
        world.qvel[:, 0] = actual_vx
        world.foot_pos[:, :, 0] = x_pos
        world.foot_pos[:, 0, 1] = 0.14
        world.foot_pos[:, 1, 1] = -0.14
        world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        world.foot_load_sub[:] = 90.0
        world.foot_normal_sub[:] = 90.0
        world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        dx = actual_vx * 0.020
        task.prev_com.copy_(world.torso_com)
        task.prev_com[:, 0] = x_pos - dx
        hist_x = torch.tensor([x_pos - (10 - k) * dx for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
        task.com_xy_hist[:, :, 0] = hist_x.unsqueeze(0).expand(8, -1)
        task.com_xy_hist[:, :, 1] = 0.0
        task.filtered_vel[:, 0] = actual_vx
        task.filtered_vel[:, 1:] = 0.0
        task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
        task.stop_anchor_xy.copy_(world.torso_com[:, :2])
        task._refresh_command()

    # 1) Open non-lane tile course_completed yields EXACT 0.0 completion bonus (neutral truncation) & honest age duration
    _prep_base(
        cat_idx=task.flat_micro_cat_idx,
        in_stand=False,
        cmd_vx=0.45,
        actual_vx=0.45,
        cmd_h=0.326,
        actual_h=0.326,
        x_pos=0.0,
        age=80,
    )
    _, _, rew_open_in, done_in, _, _ = task.step(zeros)
    assert not bool(done_in.any())

    _prep_base(
        cat_idx=task.flat_micro_cat_idx,
        in_stand=False,
        cmd_vx=0.45,
        actual_vx=0.45,
        cmd_h=0.326,
        actual_h=0.326,
        x_pos=3.00,  # exits open flat_micro tile bounds cleanly
        age=80,
    )
    _, _, rew_open_exit, done_oe, to_oe, _ = task.step(zeros)
    assert bool(done_oe.all()) and bool(to_oe.all())
    assert abs(float(rew_open_exit.mean()) - float(rew_open_in.mean())) < 1e-4, (
        f"Non-lane course_completed must earn 0.0 bonus: exit={float(rew_open_exit.mean()):.3f} vs in={float(rew_open_in.mean()):.3f}"
    )
    # Non-lane exit records actual age (81 * 0.02 = 1.62 s), NOT inflated 12.0 s full episode!
    assert task.ep_dur_s_ema < 2.0

    # 2) Directional lane completion: flat +30.0 ONLY when is_lane_now & lane_fwd_exit & (vel_rmse < 0.35)
    stairs_idx = V3_TERRAIN_CATEGORIES.index("stairs_varied")
    _prep_base(
        cat_idx=stairs_idx,
        in_stand=False,
        cmd_vx=0.45,
        actual_vx=0.45,
        cmd_h=0.326,
        actual_h=0.326,
        x_pos=2.60,
        age=60,
    )
    _, _, rew_lane_early, done_le, to_le, _ = task.step(zeros)
    assert bool(done_le.all()) and bool(to_le.all())
    assert float(rew_lane_early.mean()) >= 30.0
    assert task.ep_dur_s_ema >= 11.9  # valid lane completion credits full episode duration

    _prep_base(
        cat_idx=stairs_idx,
        in_stand=False,
        cmd_vx=0.45,
        actual_vx=0.45,
        cmd_h=0.326,
        actual_h=0.326,
        x_pos=2.60,
        age=560,
    )
    _, _, rew_lane_late, _, _, _ = task.step(zeros)
    assert abs(float(rew_lane_early.mean()) - float(rew_lane_late.mean())) < 1e-4, (
        "Lane completion bonus must be flat +30.0 with zero rem_ticks rushing jackpot"
    )

    # Lane exit with vel_rmse >= 0.35 (mistracking/spinning out) earns 0.0 completion bonus
    _prep_base(
        cat_idx=stairs_idx,
        in_stand=False,
        cmd_vx=0.45,
        actual_vx=0.00,  # vel_rmse = 0.45 >= 0.35
        cmd_h=0.326,
        actual_h=0.326,
        x_pos=2.60,
        age=60,
    )
    _, _, rew_lane_bad_vel, done_lbv, to_lbv, _ = task.step(zeros)
    assert bool(done_lbv.all()) and bool(to_lbv.all())
    assert float(rew_lane_bad_vel.mean()) < 10.0

    # 3) C crouch (cmd_h=0.220) applies strong monotonic height reward in BOTH stand AND walk modes
    for mode_name, in_stand_m, vx_m in (("stand", True, 0.0), ("walk", False, 0.30)):
        rews_h = []
        for h_actual in (0.326, 0.270, 0.220):
            _prep_base(
                cat_idx=task.flat_micro_cat_idx,
                in_stand=in_stand_m,
                cmd_vx=vx_m,
                actual_vx=vx_m,
                cmd_h=0.220,
                actual_h=h_actual,
                x_pos=0.0,
                age=60,
            )
            assert abs(float(task.command[:, 3].mean()) - 0.220) < 1e-5
            _, _, r_h, _, _, _ = task.step(zeros)
            rews_h.append(float(r_h.mean()))
        r_tall, r_mid, r_low = rews_h
        assert r_mid - r_tall > 1.2, f"C crouch {mode_name}: mid (0.27) must beat tall (0.326): {rews_h}"
        assert r_low - r_mid > 2.5, f"C crouch {mode_name}: low (0.22) must beat mid (0.27): {rews_h}"
        assert r_low - r_tall > 4.2, f"C crouch {mode_name}: low (0.22) must strongly beat tall (0.326): {rews_h}"

    # 4) Tier-0 curriculum unlocks gently across e0 = 0.25 -> 0.38 while ep_gate_ok stays strictly enforced
    _prep_base(
        cat_idx=task.flat_micro_cat_idx,
        in_stand=False,
        cmd_vx=0.45,
        actual_vx=0.45,
        cmd_h=0.326,
        actual_h=0.326,
        x_pos=0.0,
        age=60,
    )
    task.curr_level = 0.0
    task.ep_done_count = 16
    task.ep_surv_ema = 0.60
    task.ep_dur_s_ema = 5.0
    task.lvl_ema[:] = torch.tensor([0.32, 0.0, 0.0, 0.0])  # > 0.25 unlocks smoothly now!
    task.step(zeros)
    assert float(task.curr_level) > 0.0

    # With failing episode gate (ep_surv_ema < 0.18 / ep_dur_s_ema < 3.2), curr_level stays strictly locked even at e0=0.40
    task.curr_level = 0.0
    task.ep_done_count = 16
    task.ep_surv_ema = 0.10
    task.ep_dur_s_ema = 1.5
    task.lvl_ema[:] = torch.tensor([0.40, 0.0, 0.0, 0.0])
    task.step(zeros)
    assert float(task.curr_level) == 0.0


def test_locomotion_s15_ep_gate_unblock_crouch_omni_phase_and_protect_steps() -> None:
    # 1) Unblocked ep_gate_ok (dur>=3.2 & surv>=0.18) + undamped ep_lvl_scale==1.0 when dur>=3.2
    world = _FakeLocoWorld(num_envs=16)
    task = V3LocomotionTask(world, episode_s=12.0, init_curr_level=0.0, seed=607, beamdojo_enabled=False)
    zeros = torch.zeros((16, V3_N_JOINTS), dtype=torch.float32)

    def _prep_flat(*, vx_c: float = 0.45, vy_c: float = 0.0) -> None:
        task.reset(torch.ones(16, dtype=torch.bool), stagger_phase=False)
        task.env_cat_id[:] = task.flat_micro_cat_idx
        task.in_stand[:] = False
        task.cmd_vel[:, 0] = vx_c
        task.cmd_vel[:, 1] = vy_c
        task.cmd_vel[:, 2] = 0.0
        task.target_yaw[:] = 0.0
        task.lane_target_yaw[:] = 0.0
        task.upper_active[:] = False
        task.beak_probe[:] = False
        task.cmd_height_base[:] = 0.326
        task.age[:] = 60
        task.seg_steps[:] = 60
        task.step_ema[:] = 0.025
        task.stately_step_ema[:] = 0.80
        task.phase_lock_ema[:] = 0.80
        task.hip_opp_ema[:] = 0.30
        task.hip_vel_opp_ema[:] = 1.00
        world.torso_rot[:] = torch.eye(3)
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        world.torso_com[:, :2] = 0.0
        world.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
        world.qvel[:] = 0.0
        world.qvel[:, 0] = vx_c
        world.qvel[:, 1] = vy_c
        world.foot_pos[:, :, 0] = 0.0
        world.foot_pos[:, 0, 1] = 0.14
        world.foot_pos[:, 1, 1] = -0.14
        world.foot_pos[:, :, 2] = FLOOR_Z_BASE + 0.020
        world.foot_load_sub[:] = 90.0
        world.foot_normal_sub[:] = 90.0
        world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        dx = vx_c * 0.020
        dy = vy_c * 0.020
        task.prev_com.copy_(world.torso_com)
        task.prev_com[:, 0] = -dx
        task.prev_com[:, 1] = -dy
        hist_x = torch.tensor([-(10 - k) * dx for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
        hist_y = torch.tensor([-(10 - k) * dy for k in range(task.com_xy_hist.shape[1])], dtype=torch.float32)
        task.com_xy_hist[:, :, 0] = hist_x.unsqueeze(0).expand(16, -1)
        task.com_xy_hist[:, :, 1] = hist_y.unsqueeze(0).expand(16, -1)
        task.filtered_vel[:, 0] = vx_c
        task.filtered_vel[:, 1] = vy_c
        task.filtered_vel[:, 2] = 0.0
        task.prev_foot_xy.copy_(world.foot_pos[:, :, :2])
        task._refresh_command()

    # s14 regime (dur=4.35s >= 3.2, surv=0.25 >= 0.18) MUST advance curr_level & NOT damp lvl_ema[0]!
    _prep_flat()
    task.curr_level = 0.0
    task.ep_done_count = 32
    task.ep_dur_s_ema = 4.35
    task.ep_surv_ema = 0.25
    task.lvl_ema[:] = torch.tensor([0.32, 0.0, 0.0, 0.0])
    task.step(zeros)
    assert float(task.curr_level) > 0.0, "dur>=3.2 & surv>=0.18 must unblock curr_level!"
    assert float(task.lvl_ema[0].item()) > 0.32, "ep_lvl_scale must be 1.0 (undamped) when dur>=3.2!"

    # s12 collapse regime (dur=0.86s < 3.2, surv=0.08 < 0.18) MUST still strictly lock curr_level at 0.0!
    _prep_flat()
    task.curr_level = 0.0
    task.ep_done_count = 32
    task.ep_dur_s_ema = 0.86
    task.ep_surv_ema = 0.08
    task.lvl_ema[:] = torch.tensor([0.45, 0.0, 0.0, 0.0])
    task.step(zeros)
    assert float(task.curr_level) == 0.0, "s12 collapse (0.86s/8%) must remain strictly locked!"

    # dur>=3.2 but surv<0.18: does NOT damp lvl_ema[0], yet holds curr_level until surv>=0.18
    _prep_flat()
    task.curr_level = 0.0
    task.ep_done_count = 32
    task.ep_dur_s_ema = 4.00
    task.ep_surv_ema = 0.12
    task.lvl_ema[:] = torch.tensor([0.32, 0.0, 0.0, 0.0])
    task.step(zeros)
    assert float(task.curr_level) == 0.0
    assert float(task.lvl_ema[0].item()) > 0.32

    # 2) Rebalanced omni & crouch distribution on open tile (N=8192):
    # 50% stand crouch [0.20, 0.26], 30% walk crouch, ~18% S reverse [-0.38, -0.12], ~20% balanced 50/50 Q/E strafe
    w_big = _FakeLocoWorld(num_envs=8192)
    t_big = V3LocomotionTask(w_big, episode_s=4.0, init_curr_level=0.0, seed=613, beamdojo_enabled=False)
    t_big.env_cat_id[:] = t_big.flat_micro_cat_idx
    t_big.virtual_beamdojo_active[:] = False
    t_big._sample_command_segments(torch.ones(8192, dtype=torch.bool))
    is_st = t_big.in_stand
    vx, vy, h = t_big.cmd_vel[:, 0], t_big.cmd_vel[:, 1], t_big.cmd_height_base
    st_cr = ((h[is_st] >= 0.20 - 1e-5) & (h[is_st] <= 0.26 + 1e-5)).float().mean().item()
    wk_cr = ((h[~is_st] - 0.326).abs() > 1e-4).float().mean().item()
    s_rev = ((~is_st) & (vx <= -0.12 + 1e-5) & (vx >= -0.38 - 1e-5)).float().mean().item()
    qe_str = ((~is_st) & (vy.abs() >= 0.10 - 1e-5)).float().mean().item()
    qe_pos_share = (vy[(~is_st) & (vy.abs() >= 0.10 - 1e-5)] > 0.0).float().mean().item()
    assert 0.43 <= st_cr <= 0.57, f"stand crouch={st_cr:.3f} (expected ~0.50)"
    assert 0.26 <= wk_cr <= 0.34, f"walk crouch={wk_cr:.3f} (expected ~0.30)"
    assert s_rev >= 0.16, f"S_reverse={s_rev:.3f} (expected ~0.18)"
    assert qe_str >= 0.18, f"Q/E strafe={qe_str:.3f} (expected ~0.20)"
    assert 0.45 <= qe_pos_share <= 0.55, f"Q/E L/R balance={qe_pos_share:.3f} (expected ~0.50)"

    # 3) Phase randomization on segment switch (seg_steps >= seg_len) spans [0, 2*pi)
    _prep_flat()
    task.phase[:] = 0.0
    task.seg_steps[:] = task.seg_len - 1
    task.step(zeros)
    assert float(task.phase.std().item()) > 0.50, "Segment switch must randomize self.phase across [0, 2*pi)!"

    # 4) pen_hip_lockout MUST NOT penalize S reverse or Q/E strafe (~big_stride_mask)
    for vx_o, vy_o in ((-0.30, 0.0), (0.0, 0.25)):
        _prep_flat(vx_c=vx_o, vy_c=vy_o)
        task.phase[:] = 1.05
        task.hip_opp_ema[:] = 0.01
        task.hip_vel_opp_ema[:] = 0.02
        _, _, r_low_ema, _, _, _ = task.step(zeros)
        _prep_flat(vx_c=vx_o, vy_c=vy_o)
        task.phase[:] = 1.05
        task.hip_opp_ema[:] = 0.35
        task.hip_vel_opp_ema[:] = 1.20
        _, _, r_hi_ema, _, _, _ = task.step(zeros)
        assert abs(float(r_hi_ema.mean()) - float(r_low_ema.mean())) < 1e-5, (
            f"pen_hip_lockout must be 0.0 on omni ({vx_o},{vy_o}), got diff={float(r_hi_ema.mean() - r_low_ema.mean()):.4f}"
        )

    # 5) Exact s15 CLI flag parsing with walk_v3_s14/best_resume.pt
    s15_args = loco_train.build_parser().parse_args(
        [
            "--stage",
            "train",
            "--arch",
            "perceptive_conv2d",
            "--use-symmetry",
            "--init-ckpt",
            "Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/locomotion/walk_v3_s14/best_resume.pt",
            "--init-curr-level",
            "0.45",
            "--critic-warmup",
            "25",
            "--init-std",
            "0.055",
            "--max-std",
            "0.095",
            "--lr",
            "8.0e-5",
            "--updates",
            "1200",
        ]
    )
    hp15 = loco_train.resolve_locomotion_hparams(s15_args)
    assert hp15["arch"] == "perceptive_conv2d"
    assert hp15["init_curr_level"] == pytest.approx(0.45)
    assert hp15["critic_warmup"] == 25
    assert hp15["init_std"] == pytest.approx(0.055)
    assert hp15["max_std"] == pytest.approx(0.095)
    assert hp15["lr"] == pytest.approx(8.0e-5)
    assert hp15["actor_scan_init_scale"] is None


def test_locomotion_jolt_polish_r3d(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from experiments.goose_v03_ppo.direct_locomotion import preserve_footprint, resting_center
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import V3PPOConfig, run_v3_ppo_loop
    from experiments.goose_v03_ppo.v3.locomotion import train as loco_train
    from experiments.goose_v03_ppo.v3.locomotion.task import (
        LOCO_KNEE_BEND,
        TILE_SAFE_BOUNDS,
        V3LocomotionTask,
    )
    from experiments.goose_v03_ppo.v3.terrain_arena import (
        FLOOR_Z_BASE,
        GRADED_LANE_YS,
        STAIRS_GRADED_RISERS_M,
        V3_GRADED_TRAINING_TILES,
        V3_TERRAIN_CATEGORIES,
        V3CPUTerrainWorld,
    )

    # (a) stairs_graded extended [-1.50, 0.00] apron -> lx=-0.95 has 0/187 void cells across all 4 lanes
    w_st = V3CPUTerrainWorld(mass="light", tile_id="stairs_graded", hot=False, arena=False, seed=17)
    q_base = preserve_footprint(w_st.spec, "light", resting_center(w_st.spec, LOCO_KNEE_BEND))
    for riser, ly in zip(STAIRS_GRADED_RISERS_M, GRADED_LANE_YS, strict=True):
        q = q_base.copy()
        q[0], q[1], q[2] = -0.95, ly, FLOOR_Z_BASE + float(q_base[2])
        q[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        w_st.reset(tile_id="stairs_graded", qpos=q, qvel=np.zeros(w_st.model.nv))
        scan = w_st.query_height_scan(extero_valid=1.0)
        n_void = int((scan <= -0.90).sum())
        assert n_void == 0, f"stairs_graded riser={riser} ly={ly} lx=-0.95: expected 0/187 voids, got {n_void}"
    assert TILE_SAFE_BOUNDS["stairs_graded"][0] <= -1.10

    # (b) CLI parsing & default invariance for --jolt-polish, --schedule, --desired-kl, --export-interval
    hp_def = loco_train.resolve_locomotion_hparams(loco_train.build_parser().parse_args([]))
    assert hp_def["jolt_polish"] is False
    assert hp_def["schedule"] == "fixed"
    assert hp_def["desired_kl"] == pytest.approx(0.01)
    assert hp_def["export_interval"] == 100

    jp_args = loco_train.build_parser().parse_args(
        [
            "--jolt-polish",
            "--schedule",
            "adaptive",
            "--desired-kl",
            "0.008",
            "--export-interval",
            "50",
            "--arch",
            "foothold_conv2d",
        ]
    )
    hp_jp = loco_train.resolve_locomotion_hparams(jp_args)
    assert hp_jp["jolt_polish"] is True
    assert hp_jp["schedule"] == "adaptive"
    assert hp_jp["desired_kl"] == pytest.approx(0.008)
    assert hp_jp["export_interval"] == 50

    # (c) jolt_polish=True task behavior: lane_level floor, Lane-0 STAND coverage, dense r_stand_flat braking,
    #     tightened heading_drift deadband (0.12 vs 0.35), and long-approach stairs/gaps spawns
    all_cats_16 = V3_TERRAIN_CATEGORIES + ("open_rough_flat",) + V3_GRADED_TRAINING_TILES

    def _make_16tile_world(n: int = 512) -> _FakeLocoWorld:
        w = _FakeLocoWorld(num_envs=n)
        tiles = [SimpleNamespace(tile_id=c, center_xy=(float(i * 10), 0.0)) for i, c in enumerate(all_cats_16)]
        w.layout = SimpleNamespace(tiles=tiles, tile_by_id={t.tile_id: t for t in tiles})
        w.env_corner_id = torch.zeros(n, dtype=torch.long)
        return w

    w_jp = _make_16tile_world(1024)
    t_jp = V3LocomotionTask(w_jp, parallel_lanes=True, jolt_polish=True, seed=17)
    assert float(t_jp.lane_level[1].item()) >= 0.80 - 1e-6
    assert float(t_jp.lane_level[2].item()) >= 0.75 - 1e-6
    assert float(t_jp.lane_level[3].item()) >= 0.85 - 1e-6
    # Verify stairs_graded & gaps_graded long-approach spawns exist and stay inside TILE_SAFE_BOUNDS
    st_m = t_jp.env_cat_id == t_jp.stairs_graded_cat_idx
    gp_m = t_jp.env_cat_id == t_jp.gaps_graded_cat_idx
    assert int(st_m.sum().item()) > 10 and int(gp_m.sum().item()) > 10
    st_lx = w_jp.qpos[st_m, 0] - t_jp.cat_center_xy[t_jp.stairs_graded_cat_idx, 0]
    gp_lx = w_jp.qpos[gp_m, 0] - t_jp.cat_center_xy[t_jp.gaps_graded_cat_idx, 0]
    assert int((st_lx <= -0.42).sum().item()) > 0 and float(st_lx.min().item()) > TILE_SAFE_BOUNDS["stairs_graded"][0]
    assert int((gp_lx <= -0.42).sum().item()) > 0 and float(gp_lx.min().item()) > TILE_SAFE_BOUNDS["gaps_graded"][0]
    # Verify floor holds even after curriculum step with zero lane_ema
    t_jp.lane_ema.zero_()
    _, _, _, _, _, _ = t_jp.step(torch.zeros((1024, V3_N_JOINTS), dtype=torch.float32))
    assert float(t_jp.lane_level[1].item()) >= 0.80 - 1e-6
    assert float(t_jp.lane_level[2].item()) >= 0.75 - 1e-6
    assert float(t_jp.lane_level[3].item()) >= 0.85 - 1e-6

    # Lane 0 STAND coverage: ~0.30 at age=0, ~0.45 at age>=80
    t_jp.env_cat_id[:] = t_jp.flat_micro_cat_idx
    t_jp.virtual_beamdojo_active[:] = False
    t_jp.age[:] = 0
    t_jp._sample_command_segments(torch.ones(1024, dtype=torch.bool))
    st_frac_0 = float(t_jp.in_stand.float().mean().item())
    t_jp.age[:] = 100
    t_jp._sample_command_segments(torch.ones(1024, dtype=torch.bool))
    st_frac_2 = float(t_jp.in_stand.float().mean().item())
    assert 0.24 <= st_frac_0 <= 0.36, f"Expected ~0.30 Lane-0 stand prob at age=0, got {st_frac_0:.3f}"
    assert 0.39 <= st_frac_2 <= 0.51, f"Expected ~0.45 Lane-0 stand prob at age>=80, got {st_frac_2:.3f}"

    # Dense r_stand_flat braking: drifting at 0.35 m/s earns strictly lower reward than standing at 0.00 m/s,
    # and the braking differential under jolt_polish=True is strictly stronger than jolt_polish=False!
    def _stand_drift_probe(jp_flag: bool, vx_drift: float, anchor_dx: float) -> float:
        w_p = _make_16tile_world(4)
        t_p = V3LocomotionTask(w_p, parallel_lanes=True, jolt_polish=jp_flag, seed=17)
        fm_i = t_p.flat_micro_cat_idx
        t_p.env_cat_id[:] = fm_i
        t_p.env_lane_id[:] = 0
        t_p.in_stand[:] = True
        t_p.cmd_vel[:] = 0.0
        t_p.cmd_height_base[:] = 0.326
        cx_p = float(t_p.cat_center_xy[fm_i, 0].item())
        w_p.qpos[:, 0] = cx_p + anchor_dx
        w_p.qpos[:, 1] = 0.0
        w_p.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        w_p.qvel[:] = 0.0
        w_p.qvel[:, 0] = vx_drift
        w_p.torso_com[:, 0] = cx_p + anchor_dx
        w_p.torso_com[:, 1] = 0.0
        w_p.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
        w_p.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(4, 1, 1)
        w_p.raw_height_scan[:] = -0.326
        w_p.foot_load_sub[:] = 60.0
        w_p.foot_normal_sub[:] = 60.0
        t_p.stop_anchor_xy[:, 0] = cx_p
        t_p.stop_anchor_xy[:, 1] = 0.0
        t_p.prev_com.copy_(w_p.torso_com)
        t_p.filtered_vel[:, 0] = vx_drift
        t_p._refresh_command()
        _, _, rew_p, _, _, _ = t_p.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        return float(rew_p.mean().item())

    r_still_jp = _stand_drift_probe(True, 0.0, 0.0)
    r_drift_jp = _stand_drift_probe(True, 0.35, 0.25)
    r_still_base = _stand_drift_probe(False, 0.0, 0.0)
    r_drift_base = _stand_drift_probe(False, 0.35, 0.25)
    assert r_drift_jp < r_still_jp - 3.5, f"Expected strong STAND braking gradient: still={r_still_jp:.3f}, drift={r_drift_jp:.3f}"
    assert (r_still_jp - r_drift_jp) > (r_still_base - r_drift_base) + 1.5

    # Tightened heading_drift deadband on lane (0.12 under jolt_polish vs 0.35 default):
    # At yaw_err = 0.30 rad on identical state, jolt_polish penalizes heading_drift (0.18 rad excess) while default has 0.0 excess!
    def _lane_drift_probe(jp_flag: bool, yaw_rad: float) -> float:
        w_d = _make_16tile_world(4)
        t_d = V3LocomotionTask(w_d, parallel_lanes=True, jolt_polish=False, seed=17)
        t_d.jolt_polish = jp_flag
        sl_i = t_d.slopes_graded_cat_idx
        t_d.env_cat_id[:] = sl_i
        t_d.env_lane_id[:] = 1
        t_d.in_stand[:] = False
        t_d.lane_target_yaw[:] = 0.0
        t_d.lane_side_offset[:] = 0.0
        t_d.upper_active[:] = False
        t_d.cmd_vel[:, 0] = 0.45
        t_d.cmd_vel[:, 1:] = 0.0
        t_d.cmd_height_base[:] = 0.326
        t_d.phase[:] = 0.0
        cx_d = float(t_d.cat_center_xy[sl_i, 0].item())
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        rot_z = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        w_d.torso_rot[:] = rot_z.unsqueeze(0).repeat(4, 1, 1)
        w_d.qpos[:, 0] = cx_d
        w_d.qpos[:, 1] = 0.0
        w_d.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        w_d.qvel[:] = 0.0
        w_d.qvel[:, 0] = 0.45 * c
        w_d.qvel[:, 1] = 0.45 * s
        w_d.torso_com[:, 0] = cx_d
        w_d.torso_com[:, 1] = 0.0
        w_d.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
        w_d.raw_height_scan[:] = -0.326
        t_d.prev_com.copy_(w_d.torso_com)
        t_d.prev_com[:, 0] -= 0.45 * c * 0.020
        t_d.prev_com[:, 1] -= 0.45 * s * 0.020
        hist_k = torch.tensor([-(10 - k) * 0.45 * 0.020 for k in range(t_d.com_xy_hist.shape[1])], dtype=torch.float32)
        t_d.com_xy_hist[:, :, 0] = cx_d + (hist_k * c).unsqueeze(0)
        t_d.com_xy_hist[:, :, 1] = (hist_k * s).unsqueeze(0)
        t_d.filtered_vel[:, 0] = 0.45
        t_d.filtered_vel[:, 1:] = 0.0
        t_d._refresh_command()
        _, _, rew_d, _, _, _ = t_d.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        return float(rew_d.mean().item())

    diff_jp = _lane_drift_probe(True, 0.0) - _lane_drift_probe(True, 0.30)
    diff_base = _lane_drift_probe(False, 0.0) - _lane_drift_probe(False, 0.30)
    assert diff_jp > diff_base + 0.15, f"Expected tighter 0.12 rad lane drift penalty: diff_jp={diff_jp:.4f}, diff_base={diff_base:.4f}"

    # (d) schedule="adaptive" + critic_warmup LR protection + checkpoints/actor_u{update:04d}.onnx second-half export copy
    w_ppo = _make_16tile_world(8)
    t_ppo = V3LocomotionTask(w_ppo, parallel_lanes=True, jolt_polish=True, seed=17)
    out_dir = tmp_path / "loco_adaptive_smoke"
    cfg_ad = V3PPOConfig(
        total_updates=4,
        horizon=4,
        device="cpu",
        skill="locomotion",
        arch="foothold_conv2d",
        hidden_dims=(64, 32),
        init_std=0.06,
        min_std=0.02,
        max_std=0.14,
        learning_rate=1.0e-4,
        schedule="adaptive",
        desired_kl=0.01,
        num_learning_epochs=2,
        num_mini_batches=2,
        checkpoint_interval=2,
        export_interval=2,
        critic_warmup_updates=1,
        watchdog_enabled=False,
        use_amp=False,
    )
    res_ad = run_v3_ppo_loop(
        t_ppo,
        t_ppo.actions,
        out_dir,
        cfg_ad,
        metadata={
            "jolt_polish": True,
            "schedule": "adaptive",
            "desired_kl": 0.01,
            "export_interval": 2,
        },
    )
    assert res_ad["last_update"] == 4
    rcfg = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
    assert rcfg["jolt_polish"] is True
    assert rcfg["schedule"] == "adaptive"
    assert rcfg["desired_kl"] == pytest.approx(0.01)
    assert rcfg["export_interval"] == 2
    assert rcfg["config"]["schedule"] == "adaptive"
    # Second-half checkpoints (update >= total_updates // 2 == 2) MUST be copied cleanly to checkpoints/actor_u*.onnx
    assert (out_dir / "checkpoints" / "actor_u0002.onnx").is_file()
    assert (out_dir / "checkpoints" / "actor_u0004.onnx").is_file()
    assert not (out_dir / "checkpoints" / "actor_u0001.onnx").is_file()
    # Verify warmup update 1 kept lr == 1.0e-4 (no critic-warmup KL corruption)
    rows = [json.loads(line) for line in (out_dir / "training.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows[0]["learning_rate"] == pytest.approx(1.0e-4, rel=1e-6)
    assert all(math.isfinite(r["learning_rate"]) and 1e-5 <= r["learning_rate"] <= 1e-2 for r in rows)


def test_locomotion_multi_lane_teacher_dagger(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
        MultiLaneV3Teacher,
        V3FootholdPerceptiveActor,
        V3PPOConfig,
        V3PerceptiveConvActor,
        build_v3_ppo,
        run_v3_ppo_loop,
    )
    from experiments.goose_v03_ppo.v3.locomotion import train as loco_train
    from experiments.goose_v03_ppo.v3.locomotion.task import (
        V3LocomotionTask,
        locomotion_symmetry_augment,
    )
    from experiments.goose_v03_ppo.v3.terrain_arena import (
        V3_GRADED_TRAINING_TILES,
        V3_TERRAIN_CATEGORIES,
    )

    all_cats_16 = V3_TERRAIN_CATEGORIES + ("open_rough_flat",) + V3_GRADED_TRAINING_TILES

    def _make_16tile_world(n: int = 16) -> _FakeLocoWorld:
        w = _FakeLocoWorld(num_envs=n)
        tiles = [SimpleNamespace(tile_id=c, center_xy=(float(i * 10), 0.0)) for i, c in enumerate(all_cats_16)]
        w.layout = SimpleNamespace(tiles=tiles, tile_by_id={t.tile_id: t for t in tiles})
        w.env_corner_id = torch.zeros(n, dtype=torch.long)
        return w

    w_ref = _make_16tile_world(16)
    t_ref = V3LocomotionTask(w_ref, parallel_lanes=True, include_teacher_obs=True, seed=17)
    sample_obs = t_ref.observe()

    # Build 4 distinct specialist teacher checkpoints:
    # T0: perceptive_conv2d (like walk_v3_s15), T1/T2/T3: foothold_conv2d (like r3b/r3c/r3d),
    # each with a distinct constant output bias (+0.10, +0.25, -0.30, +0.45) so routing is verified bit-exact!
    specs = (
        ("t0_flat_s15.pt", "perceptive_conv2d", 0.10),
        ("t1_slope_r3b.pt", "foothold_conv2d", 0.25),
        ("t2_stair_r3c.pt", "foothold_conv2d", -0.30),
        ("t3_gap_r3d.pt", "foothold_conv2d", 0.45),
    )
    ckpt_paths: list[Path] = []
    for fname, arch_name, bias_val in specs:
        cfg_t = V3PPOConfig(
            total_updates=1,
            horizon=4,
            device="cpu",
            skill="locomotion",
            arch=arch_name,
            hidden_dims=(64, 32),
            init_std=0.05,
            min_std=0.02,
            max_std=0.14,
            use_amp=False,
        )
        ppo_t = build_v3_ppo(None, cfg_t, sample_obs)
        # Zero tail weights & set exact bias so actor deterministic mean == bias_val everywhere!
        tail = [m for m in ppo_t.actor.mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
        with torch.no_grad():
            tail.weight.zero_()
            tail.bias.fill_(bias_val)
        p_out = tmp_path / fname
        torch.save({"ppo": ppo_t.save(), "config": {"arch": arch_name, "hidden_dims": [64, 32], "activation": "elu", "obs_normalization": True}}, p_out)
        ckpt_paths.append(p_out)

    fallback_cfg = V3PPOConfig(
        total_updates=2,
        horizon=4,
        device="cpu",
        skill="locomotion",
        arch="foothold_conv2d",
        hidden_dims=(64, 32),
        init_std=0.05,
        min_std=0.02,
        max_std=0.14,
        use_amp=False,
    )

    # (a) Mixed-arch routing (perceptive_conv2d T0 + foothold_conv2d T1-T3), deduplication, & eval() freeze
    mt = MultiLaneV3Teacher(tuple(ckpt_paths), sample_obs, fallback_cfg, device="cpu")
    assert len(mt.teachers) == 4
    assert isinstance(mt.teachers[0], V3PerceptiveConvActor)
    assert all(isinstance(mt.teachers[i], V3FootholdPerceptiveActor) for i in (1, 2, 3))
    # Verify .train(True) keeps all sub-teachers strictly in eval() with requires_grad=False
    mt.train(True)
    assert all((not m.training) for m in mt.teachers)
    assert all((not p.requires_grad) for p in mt.parameters())

    # Deduplication check: sharing T1 across lanes 1 and 3 loads ONLY 3 modules!
    mt_dedup = MultiLaneV3Teacher((ckpt_paths[0], ckpt_paths[1], ckpt_paths[2], ckpt_paths[1]), sample_obs, fallback_cfg, device="cpu")
    assert len(mt_dedup.teachers) == 3
    assert mt_dedup.lane_to_module_idx == (0, 1, 2, 1)

    # Exact lane routing on batch of 8 rows covering lanes [0,1,2,3,0,1,2,3]
    lanes_test = torch.tensor([[0], [1], [2], [3], [0], [1], [2], [3]], dtype=torch.long)
    td_test = TensorDict(
        {"actor": sample_obs["teacher_actor"][:8], "teacher_lane": lanes_test},
        batch_size=[8],
    )
    preds = mt(td_test, stochastic_output=False)
    assert preds.shape == (8, V3_N_JOINTS)
    for row_i, expected_b in enumerate((0.10, 0.25, -0.30, 0.45, 0.10, 0.25, -0.30, 0.45)):
        assert torch.allclose(preds[row_i], torch.full((V3_N_JOINTS,), expected_b), atol=1e-5)

    # (b) V3LocomotionTask teacher_lane (in_stand -> 0 override) + locomotion_symmetry_augment preservation
    t_ref.env_lane_id[:] = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)
    t_ref.in_stand[:] = False
    t_ref.in_stand[1] = True  # Lane 1 env standing -> MUST route to teacher 0!
    t_ref.in_stand[2] = True  # Lane 2 env standing -> MUST route to teacher 0!
    t_ref.in_stand[3] = True  # Lane 3 env standing -> MUST route to teacher 0!
    obs_tl = t_ref.observe()
    assert "teacher_lane" in obs_tl.keys()
    assert obs_tl["teacher_lane"].shape == (16, 1) and obs_tl["teacher_lane"].dtype == torch.long
    expected_tl = [0, 0, 0, 0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    assert obs_tl["teacher_lane"].squeeze(-1).tolist() == expected_tl

    aug_obs, aug_act = locomotion_symmetry_augment(obs=obs_tl, actions=torch.zeros((16, V3_N_JOINTS)))
    assert isinstance(aug_obs, TensorDict) and "teacher_lane" in aug_obs.keys()
    assert aug_obs["teacher_lane"].shape == (32, 1) and aug_obs["teacher_lane"].dtype == torch.long
    assert aug_obs["teacher_lane"].squeeze(-1).tolist() == expected_tl + expected_tl
    assert aug_act is not None and aug_act.shape == (32, V3_N_JOINTS)

    # (c) CLI parsing & validation for --multi-teacher-ckpts + DAgger overrides on legacy stage
    csv_ckpts = ",".join(str(p) for p in ckpt_paths)
    args_mt = loco_train.build_parser().parse_args(
        [
            "--pipeline-stage",
            "legacy",
            "--arch",
            "foothold_conv2d",
            "--multi-teacher-ckpts",
            csv_ckpts,
            "--dagger-coef-start",
            "1.5",
            "--dagger-coef-end",
            "0.2",
            "--dagger-decay-updates",
            "150",
        ]
    )
    hp_mt = loco_train.resolve_locomotion_hparams(args_mt)
    assert hp_mt["include_teacher_obs"] is True
    assert hp_mt["multi_teacher_ckpt_paths"] == tuple(str(p) for p in ckpt_paths)
    assert hp_mt["dagger_coef_start"] == pytest.approx(1.5)
    assert hp_mt["dagger_coef_end"] == pytest.approx(0.2)
    assert hp_mt["dagger_decay_updates"] == 150
    with pytest.raises(ValueError):
        loco_train.parse_multi_teacher_ckpts("a.pt,b.pt,c.pt")
    with pytest.raises(ValueError):
        loco_train.parse_multi_teacher_ckpts("a.pt,,c.pt,d.pt")

    # (d) 2-update CPU PPO+DAgger smoke run with multi_teacher_ckpt_paths + symmetry
    w_smoke = _make_16tile_world(8)
    t_smoke = V3LocomotionTask(w_smoke, parallel_lanes=True, include_teacher_obs=True, jolt_polish=True, seed=17)
    out_dir = tmp_path / "loco_multi_teacher_smoke"
    cfg_smoke = V3PPOConfig(
        total_updates=2,
        horizon=4,
        device="cpu",
        skill="locomotion",
        arch="foothold_conv2d",
        hidden_dims=(64, 32),
        init_std=0.05,
        min_std=0.02,
        max_std=0.14,
        learning_rate=1.0e-4,
        schedule="adaptive",
        desired_kl=0.008,
        multi_teacher_ckpt_paths=tuple(str(p) for p in ckpt_paths),
        dagger_coef_start=1.5,
        dagger_coef_end=0.0,
        dagger_decay_updates=2,
        use_symmetry=True,
        symmetry_mirror_loss_coeff=0.20,
        num_learning_epochs=2,
        num_mini_batches=2,
        checkpoint_interval=1,
        export_interval=1,
        watchdog_enabled=False,
        use_amp=False,
    )
    res_mt = run_v3_ppo_loop(
        t_smoke,
        t_smoke.actions,
        out_dir,
        cfg_smoke,
        symmetry_fn=locomotion_symmetry_augment,
        metadata={"multi_teacher_ckpt_paths": [str(p) for p in ckpt_paths]},
    )
    assert res_mt["last_update"] == 2
    rows = [json.loads(line) for line in (out_dir / "training.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["dagger_coef"] == pytest.approx(1.5)
    assert rows[1]["dagger_coef"] == pytest.approx(0.75)
    for r in rows:
        assert "dagger" in r["losses"] and math.isfinite(r["losses"]["dagger"]) and r["losses"]["dagger"] > 0.0
    assert (out_dir / "checkpoints" / "actor_u0001.onnx").is_file()
    assert (out_dir / "checkpoints" / "actor_u0002.onnx").is_file()
    assert res_mt["last_export"]["ort_parity_max_abs_rad"]["overall"] < 2e-5


def test_locomotion_r3f_stair_lock_and_dagger_lane_weights(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
        V3PPOConfig,
        build_v3_ppo,
        run_v3_ppo_loop,
    )
    from experiments.goose_v03_ppo.v3.locomotion import train as loco_train
    from experiments.goose_v03_ppo.v3.locomotion.task import (
        TILE_SAFE_BOUNDS,
        V3LocomotionTask,
        locomotion_symmetry_augment,
    )
    from experiments.goose_v03_ppo.v3.terrain_arena import (
        FLOOR_Z_BASE,
        GRADED_LANE_YS,
        STAIRS_GRADED_RISERS_M,
        V3_GRADED_TRAINING_TILES,
        V3_TERRAIN_CATEGORIES,
    )

    # 1. CLI parsing, defaults, normalization & validation for --lane-probs, --dagger-lane-weights, --stair-focus
    hp_def = loco_train.resolve_locomotion_hparams(loco_train.build_parser().parse_args([]))
    assert hp_def["lane_probs"] is None
    assert hp_def["dagger_lane_weights"] is None
    assert hp_def["stair_focus"] is False

    args_r3f = loco_train.build_parser().parse_args(
        [
            "--arch",
            "foothold_conv2d",
            "--jolt-polish",
            "--stair-focus",
            "--lane-probs",
            "18,14,48,20",
            "--dagger-lane-weights",
            "1.2,1.0,0.0,1.4",
        ]
    )
    hp_r3f = loco_train.resolve_locomotion_hparams(args_r3f)
    assert hp_r3f["stair_focus"] is True
    assert hp_r3f["lane_probs"] == pytest.approx((0.18, 0.14, 0.48, 0.20))
    assert hp_r3f["dagger_lane_weights"] == pytest.approx((1.2, 1.0, 0.0, 1.4))

    for bad_lp in ("0.5,0.5,0.0,0.5", "-0.1,0.5,0.5,0.5", "0.25,0.25,0.5"):
        with pytest.raises(ValueError):
            loco_train.parse_lane_probs(bad_lp)
    for bad_dw in ("0,0,0,0", "-0.1,1,1,1", "1,1,1"):
        with pytest.raises(ValueError):
            loco_train.parse_dagger_lane_weights(bad_dw)
    with pytest.raises(ValueError):
        V3PPOConfig(dagger_lane_weights=(0.0, 0.0, 0.0, 0.0))

    # 2. V3LocomotionTask(stair_focus=True, lane_probs=(0.18, 0.14, 0.48, 0.20))
    all_cats_16 = V3_TERRAIN_CATEGORIES + ("open_rough_flat",) + V3_GRADED_TRAINING_TILES

    def _make_16tile_world(n: int = 1024) -> _FakeLocoWorld:
        w = _FakeLocoWorld(num_envs=n)
        tiles = [SimpleNamespace(tile_id=c, center_xy=(float(i * 10), 0.0)) for i, c in enumerate(all_cats_16)]
        w.layout = SimpleNamespace(tiles=tiles, tile_by_id={t.tile_id: t for t in tiles})
        w.env_corner_id = torch.zeros(n, dtype=torch.long)
        return w

    w_sf = _make_16tile_world(1024)
    t_sf = V3LocomotionTask(
        w_sf,
        parallel_lanes=True,
        jolt_polish=True,
        stair_focus=True,
        lane_probs=(0.18, 0.14, 0.48, 0.20),
        include_teacher_obs=True,
        seed=17,
    )
    # jp_floor[2] == 0.95 (init & post-step with zero lane_ema)
    assert float(t_sf.lane_level[1].item()) >= 0.80 - 1e-6
    assert float(t_sf.lane_level[2].item()) == pytest.approx(0.95)
    assert float(t_sf.lane_level[3].item()) >= 0.85 - 1e-6

    # _category_sampling_probs: Lane 2 sum == 0.48, stairs_graded == 80% of Lane 2 (0.384)
    probs = t_sf._category_sampling_probs()
    l2_sum = float(probs[t_sf.cat_to_lane == 2].sum().item())
    sg_prob = float(probs[t_sf.stairs_graded_cat_idx].item())
    assert l2_sum == pytest.approx(0.48, abs=1e-5)
    assert sg_prob == pytest.approx(0.48 * 0.80, abs=1e-5)

    # stairs_graded spawns: long-approach, close, AND top-landing (lx in [1.92, 2.58] with exact FLOOR_Z_BASE + 5*riser),
    # ALL strictly inside TILE_SAFE_BOUNDS["stairs_graded"] = (-1.15, 4.55)
    sg_m = t_sf.env_cat_id == t_sf.stairs_graded_cat_idx
    assert int(sg_m.sum().item()) > 200
    cx_sg = float(t_sf.cat_center_xy[t_sf.stairs_graded_cat_idx, 0].item())
    cy_sg = float(t_sf.cat_center_xy[t_sf.stairs_graded_cat_idx, 1].item())
    sg_lx = w_sf.qpos[sg_m, 0] - cx_sg
    sg_ly = w_sf.qpos[sg_m, 1] - cy_sg
    sg_z = w_sf.qpos[sg_m, 2]
    sg_mass = t_sf.env_mass_id[sg_m]
    assert float(sg_lx.min().item()) > TILE_SAFE_BOUNDS["stairs_graded"][0]
    assert float(sg_lx.max().item()) < TILE_SAFE_BOUNDS["stairs_graded"][1]
    assert int((sg_lx <= -0.42).sum().item()) > 50, "Expected ~50% long-approach spawns on stairs_graded"
    assert int(((sg_lx >= -0.38) & (sg_lx <= -0.12)).sum().item()) > 30, "Expected ~30% close spawns on stairs_graded"
    top_m = sg_lx >= 1.90
    assert int(top_m.sum().item()) > 25, "Expected ~20% top-landing descent spawns on stairs_graded"
    assert float(sg_lx[top_m].min().item()) >= 1.92 - 1e-4
    assert float(sg_lx[top_m].max().item()) <= 2.58 + 1e-4
    # Check exact top-landing z == FLOOR_Z_BASE + 5.0 * riser + base_qpos_z for every top-landing env!
    lane_ys_t = torch.tensor(GRADED_LANE_YS, dtype=torch.float32)
    risers_t = torch.tensor(STAIRS_GRADED_RISERS_M, dtype=torch.float32)
    top_sub_idx = (sg_ly[top_m].unsqueeze(-1) - lane_ys_t.unsqueeze(0)).abs().argmin(dim=-1)
    exp_top_z = FLOOR_Z_BASE + 5.0 * risers_t[top_sub_idx] + t_sf.base_qpos_by_mass[sg_mass[top_m], 2]
    assert torch.allclose(sg_z[top_m], exp_top_z, atol=1e-5)

    # Lane 2 non-stand cmd_vx strictly in [0.32, 0.48]
    l2_move = (t_sf.env_lane_id == 2) & (~t_sf.in_stand)
    assert int(l2_move.sum().item()) > 100
    assert float(t_sf.cmd_vel[l2_move, 0].min().item()) >= 0.32 - 1e-5
    assert float(t_sf.cmd_vel[l2_move, 0].max().item()) <= 0.48 + 1e-5

    # Floor persists after step() with zero lane_ema
    t_sf.lane_ema.zero_()
    _, _, _, _, _, _ = t_sf.step(torch.zeros((1024, V3_N_JOINTS), dtype=torch.float32))
    assert float(t_sf.lane_level[2].item()) >= 0.95 - 1e-6

    # 3. Exact zero-gradient & invariance check for dagger_lane_weights=(1.2, 1.0, 0.0, 1.4)
    w_small = _make_16tile_world(8)
    t_small = V3LocomotionTask(w_small, parallel_lanes=True, include_teacher_obs=True, seed=17)
    obs_s = t_small.observe()

    def _make_teacher_ckpt(path: Path, arch_name: str, bias_val: float) -> Path:
        cfg_t = V3PPOConfig(
            total_updates=1,
            horizon=4,
            device="cpu",
            skill="locomotion",
            arch=arch_name,
            hidden_dims=(64, 32),
            init_std=0.05,
            min_std=0.02,
            max_std=0.14,
            use_amp=False,
        )
        ppo_t = build_v3_ppo(None, cfg_t, obs_s)
        tail = [m for m in ppo_t.actor.mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
        with torch.no_grad():
            tail.weight.zero_()
            tail.bias.fill_(bias_val)
        torch.save(
            {"ppo": ppo_t.save(), "config": {"arch": arch_name, "hidden_dims": [64, 32], "activation": "elu", "obs_normalization": True}},
            path,
        )
        return path

    p0 = _make_teacher_ckpt(tmp_path / "t0.pt", "perceptive_conv2d", 0.15)
    p1 = _make_teacher_ckpt(tmp_path / "t1.pt", "foothold_conv2d", -0.20)
    p2_a = _make_teacher_ckpt(tmp_path / "t2_a.pt", "foothold_conv2d", -0.90)
    p2_b = _make_teacher_ckpt(tmp_path / "t2_b.pt", "foothold_conv2d", +8.50)
    p3 = _make_teacher_ckpt(tmp_path / "t3.pt", "foothold_conv2d", 0.35)

    # Direct autograd check: s_mean_cmp with requires_grad=True -> Lane 2 grad is EXACT 0.0, Lanes 0/1/3 non-zero!
    s_mean_probe = torch.zeros((4, V3_N_JOINTS), dtype=torch.float32, requires_grad=True)
    t_mean_probe = torch.tensor(
        [[0.15] * V3_N_JOINTS, [-0.20] * V3_N_JOINTS, [-0.90] * V3_N_JOINTS, [0.35] * V3_N_JOINTS],
        dtype=torch.float32,
    )
    dlw_t = torch.tensor((1.2, 1.0, 0.0, 1.4), dtype=torch.float32)
    lanes_p = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    d_loss_probe = ((s_mean_probe - t_mean_probe).pow(2).mean(dim=-1) * dlw_t[lanes_p]).mean()
    d_loss_probe.backward()
    assert s_mean_probe.grad is not None
    assert float(s_mean_probe.grad[2].abs().max().item()) == 0.0
    assert float(s_mean_probe.grad[0].abs().max().item()) > 0.0
    assert float(s_mean_probe.grad[1].abs().max().item()) > 0.0
    assert float(s_mean_probe.grad[3].abs().max().item()) > 0.0

    # End-to-end _V3ExtendedPPO.update() check:
    # (i) Lane-2-only rollout yields exact 0.0 dagger loss;
    # (ii) Mixed-lane rollout gives IDENTICAL dagger loss whether T2 bias is -0.90 or +8.50!
    def _run_one_update_dagger(t2_ckpt: Path, lane_ids: list[int]) -> float:
        torch.manual_seed(123)
        cfg_u = V3PPOConfig(
            total_updates=1,
            horizon=2,
            device="cpu",
            skill="locomotion",
            arch="foothold_conv2d",
            hidden_dims=(64, 32),
            init_std=0.05,
            min_std=0.02,
            max_std=0.14,
            multi_teacher_ckpt_paths=(str(p0), str(p1), str(t2_ckpt), str(p3)),
            dagger_lane_weights=(1.2, 1.0, 0.0, 1.4),
            dagger_coef_start=1.0,
            dagger_coef_end=1.0,
            num_learning_epochs=1,
            num_mini_batches=1,
            use_amp=False,
        )
        obs_u = obs_s.clone()
        obs_u["teacher_lane"] = torch.tensor(lane_ids, dtype=torch.long).unsqueeze(-1)
        ppo_u = build_v3_ppo(None, cfg_u, obs_u)
        with torch.no_grad():
            for _ in range(2):
                ppo_u.act(obs_u)
                ppo_u.process_env_step(obs_u, torch.zeros(8), torch.zeros(8, dtype=torch.bool), {})
            ppo_u.compute_returns(obs_u)
        losses_u = ppo_u.update()
        return float(losses_u["dagger"])

    assert _run_one_update_dagger(p2_a, [2] * 8) == 0.0
    dag_a = _run_one_update_dagger(p2_a, [0, 1, 2, 3, 0, 1, 2, 3])
    dag_b = _run_one_update_dagger(p2_b, [0, 1, 2, 3, 0, 1, 2, 3])
    assert dag_a > 0.0 and dag_a == pytest.approx(dag_b, abs=1e-7)

    # 4. 2-update CPU PPO + weighted DAgger smoke with stair_focus=True & dagger_lane_weights=(1.2, 1.0, 0.0, 1.4)
    w_sm = _make_16tile_world(8)
    t_sm = V3LocomotionTask(
        w_sm,
        parallel_lanes=True,
        jolt_polish=True,
        stair_focus=True,
        lane_probs=(0.18, 0.14, 0.48, 0.20),
        include_teacher_obs=True,
        seed=17,
    )
    out_dir = tmp_path / "loco_r3f_smoke"
    cfg_sm = V3PPOConfig(
        total_updates=2,
        horizon=4,
        device="cpu",
        skill="locomotion",
        arch="foothold_conv2d",
        hidden_dims=(64, 32),
        init_std=0.05,
        min_std=0.02,
        max_std=0.14,
        learning_rate=5.0e-5,
        schedule="fixed",
        multi_teacher_ckpt_paths=(str(p0), str(p1), str(p2_a), str(p3)),
        dagger_lane_weights=(1.2, 1.0, 0.0, 1.4),
        dagger_coef_start=1.2,
        dagger_coef_end=0.6,
        dagger_decay_updates=2,
        use_symmetry=True,
        symmetry_mirror_loss_coeff=0.20,
        num_learning_epochs=2,
        num_mini_batches=2,
        checkpoint_interval=2,
        export_interval=2,
        watchdog_enabled=False,
        use_amp=False,
    )
    res_sm = run_v3_ppo_loop(
        t_sm,
        t_sm.actions,
        out_dir,
        cfg_sm,
        symmetry_fn=locomotion_symmetry_augment,
        metadata={
            "stair_focus": True,
            "lane_probs": [0.18, 0.14, 0.48, 0.20],
            "dagger_lane_weights": [1.2, 1.0, 0.0, 1.4],
        },
    )
    assert res_sm["last_update"] == 2
    rows = [json.loads(line) for line in (out_dir / "training.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all("dagger" in r["losses"] and math.isfinite(r["losses"]["dagger"]) and r["losses"]["dagger"] >= 0.0 for r in rows)
    assert res_sm["last_export"]["ort_parity_max_abs_rad"]["overall"] < 2e-5


def test_slope_static_stand_spawns_and_stair_descent_mix() -> None:
    from experiments.goose_v03_ppo.v3.locomotion.task import (
        LOCO_NOMINAL_COM_H,
        V3LocomotionTask,
    )
    from experiments.goose_v03_ppo.v3.terrain_arena import (
        V3_GRADED_TRAINING_TILES,
        V3_TERRAIN_CATEGORIES,
    )

    all_cats_16 = V3_TERRAIN_CATEGORIES + ("open_rough_flat",) + V3_GRADED_TRAINING_TILES
    n = 2048
    w = _FakeLocoWorld(num_envs=n)
    tiles = [SimpleNamespace(tile_id=c, center_xy=(float(i * 10), 0.0)) for i, c in enumerate(all_cats_16)]
    w.layout = SimpleNamespace(tiles=tiles, tile_by_id={t.tile_id: t for t in tiles})
    w.env_corner_id = torch.zeros(n, dtype=torch.long)

    task = V3LocomotionTask(
        w,
        parallel_lanes=True,
        jolt_polish=True,
        stair_focus=True,
        lane_probs=(0.18, 0.14, 0.48, 0.20),
        include_teacher_obs=True,
        seed=42,
    )
    # Sample many resets to verify slopes_graded static-stand spawns
    ss_count = 0
    yaw_vals: list[float] = []
    for _ in range(4):
        task.reset(torch.ones(n, dtype=torch.bool))
        ss = task.slope_static_stand
        cnt = int(ss.sum().item())
        if cnt > 0:
            ss_count += cnt
            assert bool((task.env_cat_id[ss] == task.slopes_graded_cat_idx).all())
            assert bool(task.in_stand[ss].all())
            assert float(task.cmd_vel[ss].abs().max().item()) == 0.0
            assert torch.allclose(task.cmd_height_base[ss], torch.full((cnt,), LOCO_NOMINAL_COM_H))
            cx = task.cat_center_xy[task.slopes_graded_cat_idx, 0]
            lx = w.qpos[ss, 0] - cx
            assert float(lx.min().item()) >= 0.30 and float(lx.max().item()) <= 1.10
            q = w.qpos[ss, 3:7]
            yaws = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            yaw_vals.extend(yaws.tolist())
    assert ss_count >= 40, f"expected >=40 slope_static_stand spawns, got {ss_count}"
    yaw_arr = np.asarray(yaw_vals, dtype=np.float64)
    assert float(yaw_arr.min()) < -1.5 and float(yaw_arr.max()) > 1.5, "expected wide yaw coverage"








