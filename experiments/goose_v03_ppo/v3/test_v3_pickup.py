"""Unit and integration tests for Goose V3 100 Hz Implicit-PD Pickup."""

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

from experiments.goose_v03_ppo.cargo import CargoPose, KINDS
from experiments.goose_v03_ppo.plant import load_model, spec_for
from experiments.goose_v03_ppo.v3.abi import (
    V3_BEAK_AXIS,
    V3_BEAK_CMD_IDX,
    V3_BEAK_MAX_RAD,
    V3_BEAK_MIN_RAD,
    V3_COMMAND_SLICE,
    V3_EXTERO_VALID_SLICE,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_SLICE,
    V3_HISTORY,
    V3_IMPLICIT_KD,
    V3_JOINT_ORDER,
    V3_MODES,
    V3_NON_CYCLIC_CLOCK,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_PHYSICS_DT,
    V3_SUBSTEPS,
    compute_v3_joint_stability,
)
from experiments.goose_v03_ppo.v3.common.ppo_v3 import V3PPOConfig, run_v3_ppo_loop
from experiments.goose_v03_ppo.v3.pickup import (
    V3CPUCargoWorld,
    V3DualMassCargoWorld,
    V3_PICKUP_ACTION_GAIN,
    V3_PICKUP_KNEE_BEND,
    V3_PICKUP_PRIVILEGED_DIM,
    V3PickupTask,
    build_pickup_seed_banks,
    build_v3_cargo_model,
    compute_pickup_v3_command,
    evaluate_pickup_onnx,
    invert_v3_raw_action,
    make_v3_pickup_action_map,
    mirror_pickup_actor_obs,
    mirror_pickup_privileged_obs,
    pickup_symmetry_augment,
)
from experiments.goose_v03_ppo.v3.pickup.bc_warmstart import _V3StudentObsTracker
from experiments.goose_v03_ppo.v3.pickup.task import (
    STAGE_CARRY_PLACE,
    STAGE_FULL_STAND,
    STAGE_STAND_ONLY,
    V3_PICKUP_FLOOR_Z,
)
from experiments.goose_v03_ppo.v3.terrain_arena import FLOOR_Z_BASE


def _cuda_and_warp_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import warp  # noqa: F401
        import mujoco_warp  # noqa: F401
    except Exception:
        return False
    return True


class _FakeCargoWorld:
    """Lightweight deterministic CPU mock of V3DualMassCargoWorld matching exact tensor contract."""

    def __init__(self, num_envs: int = 12) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device("cpu")
        self.spec = spec_for("light", load_model("light"))
        self.nq = 34
        self.nv = 32
        self.cargo_qadr = 27
        self.cargo_dadr = 26

        self.kind_ids = torch.arange(self.num_envs, dtype=torch.long) % 3
        self.env_mass_id = torch.arange(self.num_envs, dtype=torch.long) % 2
        self.env_hot_mask = (torch.arange(self.num_envs, dtype=torch.long) // 2) % 2 == 1
        self.cargo_weights = torch.tensor([0.981, 0.118, 0.177], dtype=torch.float32)[self.kind_ids]

        self.qpos = torch.zeros((self.num_envs, self.nq), dtype=torch.float32)
        self.qvel = torch.zeros((self.num_envs, self.nv), dtype=torch.float32)
        self.torso_com = torch.zeros((self.num_envs, 3), dtype=torch.float32)
        self.torso_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32)
        self.torso_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(self.num_envs, 3, 3).clone()
        self.foot_pos = torch.zeros((self.num_envs, 2, 3), dtype=torch.float32)
        self.foot_up = torch.ones((self.num_envs, 2), dtype=torch.float32)
        self.cargo_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32)
        self.cargo_com = torch.zeros((self.num_envs, 3), dtype=torch.float32)
        self.cargo_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(self.num_envs, 3, 3).clone()
        self.pad_pos = torch.zeros((self.num_envs, 2, 3), dtype=torch.float32)
        self.pad_tip_pos = torch.zeros((self.num_envs, 2, 3), dtype=torch.float32)

        self.foot_load_sub = torch.full((self.num_envs, V3_SUBSTEPS, 2), 80.0, dtype=torch.float32)
        self.foot_normal_sub = torch.full((self.num_envs, V3_SUBSTEPS, 2), 80.0, dtype=torch.float32)
        self.head_bill_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.other_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.forbidden_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.self_pen_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.rom_excess_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.pos_power_sub = torch.full((self.num_envs, V3_SUBSTEPS), 40.0, dtype=torch.float32)
        self.pad_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS, 2), dtype=torch.float32)
        self.pad_normal_sub = torch.zeros((self.num_envs, V3_SUBSTEPS, 2, 3), dtype=torch.float32)
        self.cargo_ground_force_sub = self.cargo_weights[:, None].expand(-1, V3_SUBSTEPS).clone()
        self.robot_cargo_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.non_bill_cargo_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.cargo_clearance_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)

        self.thermal = torch.zeros((self.num_envs, V3_N_JOINTS), dtype=torch.float32)
        self.invalid = torch.zeros(self.num_envs, dtype=torch.bool)
        self.overflow = torch.zeros(self.num_envs, dtype=torch.int32)
        self.env_kp_scale = torch.ones((self.num_envs, V3_N_JOINTS), dtype=torch.float32)
        self.env_friction_scale = torch.ones(self.num_envs, dtype=torch.float32)
        self.env_damping_scale = torch.ones(self.num_envs, dtype=torch.float32)
        self.raw_height_scan = torch.full((self.num_envs, V3_HEIGHT_SCAN_DIM), FLOOR_Z_BASE - 0.015, dtype=torch.float32)
        self.env_blind = torch.zeros(self.num_envs, dtype=torch.bool)
        self.env_blind[0] = True
        self.sensor_dr = SimpleNamespace(env_blind=self.env_blind)

    def reset(self, mask: torch.Tensor, qpos: torch.Tensor | None = None, qvel: torch.Tensor | None = None, hot: torch.Tensor | None = None) -> None:
        del qvel, hot
        if qpos is not None:
            self.qpos[mask] = qpos[mask]
        self.torso_pos[mask] = self.qpos[mask, :3]
        self.torso_com[mask, 0] = self.qpos[mask, 0]
        self.torso_com[mask, 1] = self.qpos[mask, 1]
        self.torso_com[mask, 2] = self.qpos[mask, 2] + 0.312
        self.torso_rot[mask] = torch.eye(3)
        self.foot_pos[mask, :, 0] = self.qpos[mask, 0:1]
        self.foot_pos[mask, :, 1] = self.qpos[mask, 1:2] + torch.tensor([[0.14, -0.14]])
        self.foot_pos[mask, :, 2] = FLOOR_Z_BASE + 0.020
        self.cargo_pos[mask] = self.qpos[mask, 27:30]
        self.cargo_com[mask] = self.qpos[mask, 27:30]
        self.pad_tip_pos[mask, :, 0] = self.qpos[mask, 0:1] + 0.22
        self.pad_tip_pos[mask, :, 1] = self.qpos[mask, 1:2]
        self.pad_tip_pos[mask, 0, 2] = self.qpos[mask, 2] + 0.62
        self.pad_tip_pos[mask, 1, 2] = self.qpos[mask, 2] + 0.60
        self.raw_height_scan[mask] = (FLOOR_Z_BASE - self.qpos[mask, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)

    def step(self, targets: torch.Tensor, **_kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        qadr = torch.as_tensor(self.spec.qpos_adr, dtype=torch.long)
        self.qpos[:, qadr] = targets
        valid = (~self.env_blind).float().unsqueeze(-1)
        scan = torch.where(valid > 0.5, self.raw_height_scan, torch.zeros_like(self.raw_height_scan))
        return valid, scan

    def snapshot(self) -> dict:
        return {"qpos": self.qpos.clone()}

    def restore(self, state: dict) -> None:
        self.qpos.copy_(state["qpos"])


def test_v3_cargo_100hz_implicit_model_and_stability() -> None:
    rows = compute_v3_joint_stability("light", dt=V3_PHYSICS_DT, implicit_kd=V3_IMPLICIT_KD)
    assert all(r["stable"] and r["max_abs_eig"] < 1.0 for r in rows)
    for kind in KINDS:
        for mass in ("light", "heavy"):
            m = build_v3_cargo_model(kind, mass, CargoPose(), implicit_kd=True)
            assert m.nhfield == 0
            assert math.isclose(float(m.opt.timestep), V3_PHYSICS_DT, abs_tol=1e-9)
            spec = spec_for(mass, load_model(mass))
            for ax, name in enumerate(V3_JOINT_ORDER):
                dof = int(m.jnt_dofadr[m.joint(name).id])
                assert float(m.dof_damping[dof]) >= float(spec.kd[ax])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mass", ("light", "heavy"))
def test_v3_cpu_cargo_world_100hz_stand_grasped_and_height_scan(kind: str, mass: str) -> None:
    banks = build_pickup_seed_banks()
    kidx = KINDS.index(kind)
    w = V3CPUCargoWorld(kind=kind, mass=mass, hot=True)
    w.reset(qpos=banks["stand_grasped_qpos"][kidx])
    tgt = banks["stand_grasped_tgt"][kidx]
    for _ in range(15):
        out = w.step(tgt)
    assert np.isfinite(out["qpos"]).all()
    assert out["rom_excess_all18"] <= 0.001
    assert out["self_penetration_min_m"] >= -1e-6
    assert out["positive_power_w"] <= 750.0
    assert out["max_thermal"] < 0.85
    assert out["cargo_clearance"] > 0.45
    assert min(out["pad_force_sub"][-1]) >= 0.4
    assert "mid_squat_qpos" in banks and banks["mid_squat_qpos"].shape == (27,)
    assert "mid_squat_tgt" in banks and banks["mid_squat_tgt"].shape == (18,)
    assert math.isclose(V3_PICKUP_ACTION_GAIN, 0.18, abs_tol=1e-9)
    assert math.isclose(V3_PICKUP_KNEE_BEND, 0.30, abs_tol=1e-9)

    scan_p = w.query_height_scan(extero_valid=1.0)
    assert scan_p.shape == (V3_HEIGHT_SCAN_DIM,)
    assert np.allclose(scan_p, FLOOR_Z_BASE - float(w.data.qpos[2]), atol=2e-3)
    scan_b = w.query_height_scan(extero_valid=0.0)
    assert np.all(scan_b == 0.0)


def test_v3_pickup_action_map_quiet_beak_and_symmetry() -> None:
    spec = spec_for("light", load_model("light"))
    umap = make_v3_pickup_action_map(spec)

    # Quiet-beak gating: cmd[9] == 0.0 -> beak == 0.0 even under extreme raw=-1 and corrupted prev_act=-0.9
    obs = torch.zeros((4, V3_OBS_DIM), dtype=torch.float32)
    obs[:, 234:252] = -0.9
    obs[:, V3_COMMAND_SLICE.start + 11] = 1.0
    obs[2:, V3_COMMAND_SLICE.start + V3_BEAK_CMD_IDX] = -0.62
    raw = torch.full((4, V3_N_JOINTS), -1.0, dtype=torch.float32)
    targets = umap(raw, obs)
    assert torch.all(targets >= umap.hard_lo - 1e-7)
    assert torch.all(targets <= umap.hard_hi + 1e-7)
    assert float(targets[0, V3_BEAK_AXIS]) == 0.0 and float(targets[1, V3_BEAK_AXIS]) == 0.0
    assert V3_BEAK_MIN_RAD - 1e-7 <= float(targets[2, V3_BEAK_AXIS]) < 0.0
    assert float(targets[3, V3_BEAK_AXIS]) <= V3_BEAK_MAX_RAD + 1e-7

    # invert_v3_raw_action + _V3StudentObsTracker 458-D roundtrip
    w = V3CPUCargoWorld(kind="standard", mass="light")
    tr = _V3StudentObsTracker(w, umap, standoff_r=0.52)
    tr.reset(w.spec.neutral, zone_xy=(1.2, 0.0))
    obs_vec, bk_en = tr.build_obs((1.2, 0.0))
    assert obs_vec.shape == (V3_OBS_DIM,)
    assert bk_en is False
    desired = w.spec.neutral.copy()
    desired[V3_BEAK_AXIS] = -0.35
    raw_q, app_q = invert_v3_raw_action(umap, desired, w.spec.neutral, beak_enabled=False)
    assert float(raw_q[V3_BEAK_AXIS]) == 0.0 and float(app_q[V3_BEAK_AXIS]) == 0.0
    raw_b, app_b = invert_v3_raw_action(umap, desired, w.spec.neutral, beak_enabled=True)
    assert float(app_b[V3_BEAK_AXIS]) < 0.0 and float(raw_b[V3_BEAK_AXIS]) < 0.0

    # Symmetry involution check (stand vs locomotion clock preservation + 46-D privileged)
    gen = torch.Generator().manual_seed(99)
    actor = torch.randn((8, V3_OBS_DIM), generator=gen, dtype=torch.float32)
    priv = torch.randn((8, V3_PICKUP_PRIVILEGED_DIM), generator=gen, dtype=torch.float32)
    actions = torch.randn((8, V3_N_JOINTS), generator=gen, dtype=torch.float32)
    actor[:, V3_COMMAND_SLICE.start + 11 : V3_COMMAND_SLICE.start + 14] = 0.0
    actor[:4, V3_COMMAND_SLICE.start + 11 + V3_MODES.index("stand")] = 1.0
    actor[4:, V3_COMMAND_SLICE.start + 11 + V3_MODES.index("locomotion")] = 1.0
    for f in range(V3_HISTORY):
        base = f * V3_FRAME_DIM + 60
        actor[:4, base : base + 2] = torch.tensor(V3_NON_CYCLIC_CLOCK)

    m_actor = mirror_pickup_actor_obs(actor)
    m_priv = mirror_pickup_privileged_obs(priv)
    assert torch.allclose(mirror_pickup_actor_obs(m_actor), actor, atol=1e-6)
    assert torch.allclose(mirror_pickup_privileged_obs(m_priv), priv, atol=1e-6)
    for f in range(V3_HISTORY):
        base = f * V3_FRAME_DIM + 60
        assert torch.allclose(m_actor[:4, base : base + 2], torch.tensor(V3_NON_CYCLIC_CLOCK))
        assert torch.allclose(m_actor[4:, base : base + 2], -actor[4:, base : base + 2])

    td = TensorDict({"actor": actor, "privileged": priv}, batch_size=[8])
    aug_obs, aug_act = pickup_symmetry_augment(obs=td, actions=actions)
    assert aug_obs is not None and aug_act is not None
    assert tuple(aug_obs["actor"].shape) == (16, V3_OBS_DIM)
    assert tuple(aug_obs["privileged"].shape) == (16, V3_PICKUP_PRIVILEGED_DIM)
    assert tuple(aug_act.shape) == (16, V3_N_JOINTS)


def test_v3_pickup_command_planner_and_task_safety_faults() -> None:
    world = _FakeCargoWorld(num_envs=12)
    task = V3PickupTask(world, episode_s=4.0, seed=17)
    obs0 = task.observe()
    assert tuple(obs0["actor"].shape) == (12, V3_OBS_DIM)
    assert tuple(obs0["privileged"].shape) == (12, V3_PICKUP_PRIVILEGED_DIM)

    # Blind env[0] strictly zeroes height scan
    assert float(obs0["actor"][0, V3_EXTERO_VALID_SLICE.start]) == 0.0
    assert float(obs0["actor"][0, V3_HEIGHT_SCAN_SLICE].abs().max()) == 0.0
    assert float(obs0["actor"][1, V3_EXTERO_VALID_SLICE.start]) == 1.0
    assert float(obs0["actor"][1, V3_HEIGHT_SCAN_SLICE].abs().max()) > 0.0

    # Verify quiet beak in stand_only & approach walk
    cmd, in_loco = compute_pickup_v3_command(
        root_pos=torch.tensor([[0.0, 0.0, 0.015], [0.0, 0.0, 0.015]]),
        root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        torso_rot=torch.eye(3).unsqueeze(0).expand(2, 3, 3),
        torso_com_z=torch.tensor([0.326, 0.326]),
        foot_mid_xy=torch.zeros((2, 2)),
        pad_tip_mid=torch.tensor([[0.22, 0.0, 0.60], [0.22, 0.0, 0.60]]),
        cargo_com=torch.tensor([[1.2, 0.0, 0.01], [0.85, 0.0, 0.01]]),
        tab_world=torch.tensor([[1.17, 0.0, 0.01], [0.82, 0.0, 0.01]]),
        cargo_clr=torch.tensor([0.0, 0.0]),
        cargo_gf=torch.tensor([0.98, 0.98]),
        cargo_weight=torch.tensor([0.98, 0.98]),
        zone_xy=torch.tensor([[0.5, 0.0], [0.5, 0.0]]),
        dual_now=torch.tensor([False, False]),
        picked_up=torch.tensor([False, False]),
        place_done=torch.tensor([False, False]),
        is_stand_only=torch.tensor([True, False]),
        standoff_r=0.52,
    )
    assert float(cmd[0, V3_BEAK_CMD_IDX]) == 0.0 and not bool(in_loco[0])
    assert float(cmd[1, V3_BEAK_CMD_IDX]) == 0.0 and bool(in_loco[1])

    # Squat commitment prevents body_vel_norm (> 0.09) during hip/knee flexion from flickering cmd[9] back to 0.0
    cmd_sq_unlatched, _ = compute_pickup_v3_command(
        root_pos=torch.tensor([[0.0, 0.0, 0.015]]),
        root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        torso_rot=torch.eye(3).unsqueeze(0),
        torso_com_z=torch.tensor([0.320]),
        foot_mid_xy=torch.tensor([[0.04, 0.0]]),
        pad_tip_mid=torch.tensor([[0.22, 0.0, 0.45]]),
        cargo_com=torch.tensor([[0.56, 0.0, 0.01]]),
        tab_world=torch.tensor([[0.53, 0.0, 0.01]]),
        cargo_clr=torch.tensor([0.0]),
        cargo_gf=torch.tensor([0.98]),
        cargo_weight=torch.tensor([0.98]),
        zone_xy=torch.tensor([[1.2, 0.0]]),
        dual_now=torch.tensor([False]),
        picked_up=torch.tensor([False]),
        place_done=torch.tensor([False]),
        is_stand_only=torch.tensor([False]),
        standoff_r=0.52,
        body_vel_norm=torch.tensor([0.27]),
        squat_committed=torch.tensor([False]),
    )
    cmd_sq_latched, _ = compute_pickup_v3_command(
        root_pos=torch.tensor([[0.0, 0.0, 0.015]]),
        root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        torso_rot=torch.eye(3).unsqueeze(0),
        torso_com_z=torch.tensor([0.320]),
        foot_mid_xy=torch.tensor([[0.04, 0.0]]),
        pad_tip_mid=torch.tensor([[0.22, 0.0, 0.45]]),
        cargo_com=torch.tensor([[0.56, 0.0, 0.01]]),
        tab_world=torch.tensor([[0.53, 0.0, 0.01]]),
        cargo_clr=torch.tensor([0.0]),
        cargo_gf=torch.tensor([0.98]),
        cargo_weight=torch.tensor([0.98]),
        zone_xy=torch.tensor([[1.2, 0.0]]),
        dual_now=torch.tensor([False]),
        picked_up=torch.tensor([False]),
        place_done=torch.tensor([False]),
        is_stand_only=torch.tensor([False]),
        standoff_r=0.52,
        body_vel_norm=torch.tensor([0.27]),
        squat_committed=torch.tensor([True]),
    )
    assert float(cmd_sq_unlatched[0, V3_BEAK_CMD_IDX]) == 0.0
    assert float(cmd_sq_latched[0, V3_BEAK_CMD_IDX]) == pytest.approx(-0.62)

    # Hysteresis: once squat_committed is True, a 2cm foot-to-cargo drift (+0.06m vs +0.05m band) keeps SQ latched
    cmd_sq_hyst, in_loco_hyst = compute_pickup_v3_command(
        root_pos=torch.tensor([[0.0, 0.0, 0.015]]),
        root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        torso_rot=torch.eye(3).unsqueeze(0),
        torso_com_z=torch.tensor([0.320]),
        foot_mid_xy=torch.tensor([[0.0, 0.0]]),
        pad_tip_mid=torch.tensor([[0.22, 0.0, 0.45]]),
        cargo_com=torch.tensor([[0.585, 0.0, 0.01]]),
        tab_world=torch.tensor([[0.555, 0.0, 0.01]]),
        cargo_clr=torch.tensor([0.0]),
        cargo_gf=torch.tensor([0.98]),
        cargo_weight=torch.tensor([0.98]),
        zone_xy=torch.tensor([[1.2, 0.0]]),
        dual_now=torch.tensor([False]),
        picked_up=torch.tensor([False]),
        place_done=torch.tensor([False]),
        is_stand_only=torch.tensor([False]),
        standoff_r=0.52,
        body_vel_norm=torch.tensor([0.20]),
        squat_committed=torch.tensor([True]),
    )
    assert float(cmd_sq_hyst[0, V3_BEAK_CMD_IDX]) == pytest.approx(-0.62) and not bool(in_loco_hyst[0])

    # Release hysteresis: once release_committed is True, cargo drift from 0.11m to 0.16m stays in release
    cmd_rel_unlatched, loco_rel_unlatched = compute_pickup_v3_command(
        root_pos=torch.tensor([[0.0, 0.0, 0.015]]),
        root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        torso_rot=torch.eye(3).unsqueeze(0),
        torso_com_z=torch.tensor([0.24]),
        foot_mid_xy=torch.tensor([[0.0, 0.0]]),
        pad_tip_mid=torch.tensor([[0.30, 0.0, 0.25]]),
        cargo_com=torch.tensor([[0.30, 0.0, 0.25]]),
        tab_world=torch.tensor([[0.27, 0.0, 0.25]]),
        cargo_clr=torch.tensor([0.23]),
        cargo_gf=torch.tensor([0.0]),
        cargo_weight=torch.tensor([0.98]),
        zone_xy=torch.tensor([[0.46, 0.0]]),
        dual_now=torch.tensor([True]),
        picked_up=torch.tensor([True]),
        place_done=torch.tensor([False]),
        is_stand_only=torch.tensor([False]),
        standoff_r=0.52,
        release_committed=torch.tensor([False]),
    )
    cmd_rel_latched, loco_rel_latched = compute_pickup_v3_command(
        root_pos=torch.tensor([[0.0, 0.0, 0.015]]),
        root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        torso_rot=torch.eye(3).unsqueeze(0),
        torso_com_z=torch.tensor([0.24]),
        foot_mid_xy=torch.tensor([[0.0, 0.0]]),
        pad_tip_mid=torch.tensor([[0.30, 0.0, 0.25]]),
        cargo_com=torch.tensor([[0.30, 0.0, 0.25]]),
        tab_world=torch.tensor([[0.27, 0.0, 0.25]]),
        cargo_clr=torch.tensor([0.23]),
        cargo_gf=torch.tensor([0.0]),
        cargo_weight=torch.tensor([0.98]),
        zone_xy=torch.tensor([[0.46, 0.0]]),
        dual_now=torch.tensor([True]),
        picked_up=torch.tensor([True]),
        place_done=torch.tensor([False]),
        is_stand_only=torch.tensor([False]),
        standoff_r=0.52,
        release_committed=torch.tensor([True]),
    )
    assert bool(loco_rel_unlatched[0]) and float(cmd_rel_unlatched[0, 3]) == pytest.approx(0.326)
    assert not bool(loco_rel_latched[0]) and float(cmd_rel_latched[0, 3]) == pytest.approx(0.22)

    # Snapshot/restore roundtrip
    snap = task.snapshot()
    obs_next, term_obs, rew, done, timeout, stats = task.step(torch.zeros((12, V3_N_JOINTS)))
    assert torch.isfinite(obs_next["actor"]).all()
    assert torch.isfinite(term_obs["privileged"]).all()
    assert torch.isfinite(rew).all()
    task.restore(snap)
    torch.testing.assert_close(task.observe()["actor"], obs0["actor"])

    # Sustained 50 ms (>= 5 substeps = 3 ticks) >= 5 N head/beak fault + ROM > 0.001 fault detection
    task.set_progress(1.0)
    world.head_bill_force_sub[2, :] = 6.5
    world.rom_excess_sub[3, :] = 0.0025
    for _ in range(3):
        _, _, _, done_f, _, stats_f = task.step(torch.zeros((12, V3_N_JOINTS)))
    assert int(stats_f["hb_faults"].sum().item()) >= 1 or bool(done_f[2])
    assert int(stats_f["rom_faults"].sum().item()) >= 1 or bool(done_f[3])

    # Upright survival stays non-negative (no s0 suicide drain) while stationary loco_posture_gate decays past startup
    world_s = _FakeCargoWorld(num_envs=12)
    task_s = V3PickupTask(world_s, episode_s=4.0, seed=17)
    task_s.reset(torch.ones(12, dtype=torch.bool))
    task_s.ep_stage[:] = STAGE_FULL_STAND
    task_s.is_stand_only[:] = False
    task_s.picked_up[:] = False
    task_s.place_done[:] = False
    world_s.cargo_com[:, :2] = torch.tensor([1.0, 0.0])
    task_s._refresh_command(torch.zeros(12, dtype=torch.bool))
    assert bool(task_s.in_loco.all())
    rew_ticks = []
    for _ in range(20):
        _, _, r_st, _, _, _ = task_s.step(torch.zeros((12, V3_N_JOINTS)))
        rew_ticks.append(float(r_st[0].item()))
    # Gentle -0.015/tick time cost prevents frozen-statue farming while staying far above -35 fall penalty
    assert -0.05 < rew_ticks[-1] < 0.0 and rew_ticks[-1] < rew_ticks[5]


def test_v3_pickup_reward_dominance_grasp_over_statue() -> None:
    """Assert frozen statue loses gentle time cost (still >> -35 fall) while BC grasp+lift strictly dominates."""

    def _run_statue(mode: str) -> float:
        w = _FakeCargoWorld(num_envs=12)
        t = V3PickupTask(w, episode_s=6.0, seed=17)
        t.reset(torch.ones(12, dtype=torch.bool))
        t.ep_stage[:] = STAGE_FULL_STAND
        t.is_stand_only[:] = False
        t.picked_up[:] = False
        t.place_done[:] = False
        if mode == "standoff_idle":
            w.cargo_com[:, :2] = torch.tensor([t.standoff_r, 0.0])
            w.qvel[:, :2] = 0.0
        else:
            w.cargo_com[:, :2] = torch.tensor([1.0, 0.0])
            w.qvel[:, 0] = 0.095
            w.qvel[:, 1] = 0.0
        t._refresh_command(torch.zeros(12, dtype=torch.bool))
        total = 0.0
        for _ in range(100):
            if mode == "creep":
                w.qpos[:, 0] += 0.095 * 0.02
                w.torso_pos[:, 0] = w.qpos[:, 0]
                w.torso_com[:, 0] = w.qpos[:, 0]
                w.foot_pos[:, :, 0] = w.qpos[:, 0:1]
            _, _, r, _, _, _ = t.step(torch.zeros((12, V3_N_JOINTS)))
            total += float(r[0].item())
        return total

    ret_idle = _run_statue("standoff_idle")
    ret_creep = _run_statue("creep")
    assert -15.0 < ret_idle < 0.0
    assert ret_creep > -15.0

    # Simulate BC grasp + lift trajectory from squat over 70 steps (1.4s): dual contact -> lift -> picked_up
    w_g = _FakeCargoWorld(num_envs=12)
    t_g = V3PickupTask(w_g, episode_s=6.0, seed=17)
    t_g.reset(torch.ones(12, dtype=torch.bool))
    t_g.ep_stage[:] = STAGE_FULL_STAND
    t_g.is_stand_only[:] = False
    t_g.picked_up[:] = False
    t_g.place_done[:] = False
    w_g.cargo_com[:, :2] = torch.tensor([t_g.standoff_r, 0.0])
    w_g.pad_tip_pos[:, :, 0] = t_g.standoff_r
    w_g.pad_tip_pos[:, :, 2] = 0.05
    t_g._refresh_command(torch.zeros(12, dtype=torch.bool))
    ret_grasp = 0.0
    for step_i in range(70):
        if step_i >= 8:
            w_g.pad_force_sub[:, :, :] = 25.0
            w_g.pad_normal_sub[:, :, 0, 2] = -1.0
            w_g.pad_normal_sub[:, :, 1, 2] = 1.0
            w_g.cargo_ground_force_sub[:] = 0.0
        if step_i >= 15:
            clr = min(0.55, 0.02 * (step_i - 14))
            w_g.cargo_clearance_sub[:] = clr
            w_g.cargo_com[:, 2] = 0.04 + clr
            w_g.pad_tip_pos[:, :, 2] = 0.04 + clr
            w_g.torso_com[:, 2] = min(0.32, 0.17 + 0.004 * (step_i - 14))
        _, _, r_g, _, _, _ = t_g.step(torch.zeros((12, V3_N_JOINTS)))
        ret_grasp += float(r_g[0].item())

    assert ret_grasp > ret_idle + 100.0
    assert ret_grasp > ret_creep + 100.0


def test_v3_pickup_s4_p0_guards_and_metric() -> None:
    """Verify #178 P0.1 guards: squat pitch tolerance, ROM command cushion, forward curriculum, statue metric cap."""
    # 1. Squat pitch up_z (~0.696) does not fall-terminate even at progress=1.0
    w = _FakeCargoWorld(num_envs=12)
    t = V3PickupTask(w, episode_s=6.0, seed=17)
    t.set_progress(1.0)
    t.reset(torch.ones(12, dtype=torch.bool))
    w.torso_rot[:, 2, 2] = 0.696
    _, _, _, done, _, stats = t.step(torch.zeros((12, V3_N_JOINTS)))
    assert not bool(done.any()), "Squat torso_up=0.696 must not fault-terminate"
    assert float(stats["fall_faults"].max().item()) == 0.0

    # 2. Primary metric stays low for non-moving statue even at standoff_r, and climbs on real pickup/place
    w.cargo_com[:, :2] = torch.tensor([t.standoff_r, 0.0])
    t.ep_stage[:] = STAGE_FULL_STAND
    t.is_stand_only[:] = False
    t.picked_up[:] = False
    t.place_done[:] = False
    _, _, _, _, _, st_statue = t.step(torch.zeros((12, V3_N_JOINTS)))
    assert float(st_statue["primary_metric_mean"].mean().item()) <= 0.25

    t.picked_up[:] = True
    t.place_done[:] = True
    _, _, _, _, _, st_done = t.step(torch.zeros((12, V3_N_JOINTS)))
    assert float(st_done["primary_metric_mean"].mean().item()) >= 0.50

    # 3. Squat command targets preserve >= 0.024 rad cushion inside hard_lo/hard_hi
    w.torso_com[:, 2] = 0.148
    w.pad_tip_pos[:, :, 2] = 0.05
    t._refresh_command(torch.zeros(12, dtype=torch.bool))
    q_sq_cmd = t.command[0, 5:8]
    for idx_j, val in zip((1, 2, 3), q_sq_cmd):
        lo = float(t.hard_lo[idx_j].item())
        hi = float(t.hard_hi[idx_j].item())
        assert float(val.item()) >= lo + 0.024 and float(val.item()) <= hi - 0.024

    # 4. Omitted --critic-warmup defaults to None so --init-weights triggers >=24 critic warmup
    from experiments.goose_v03_ppo.v3.pickup import colab_run as pickup_colab, train as pickup_train

    assert pickup_train.build_parser().parse_args([]).critic_warmup is None
    assert pickup_colab.build_parser().parse_args([]).critic_warmup is None


def test_v3_pickup_s5_already_low_dobj_and_s2_carry_place() -> None:
    """Verify #210 guards: narrowed already_low / widened stay_zone, progress=0 STAGE_FULL_STAND d_obj, and s2 carry/place rewards."""
    # 1. already_low must NOT fire during crouched backward walk far inside standoff_r, and stay_zone extends to +0.16
    w = _FakeCargoWorld(num_envs=4)
    t = V3PickupTask(w, episode_s=6.0, seed=17)
    t.reset(torch.ones(4, dtype=torch.bool))
    t.ep_stage[:] = STAGE_FULL_STAND
    t.is_stand_only[:] = False
    t.picked_up[:] = False
    t.place_done[:] = False
    t.squat_committed[:] = False

    w.qpos[:, :2] = 0.0
    w.qpos[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    w.torso_rot[:] = torch.eye(3)
    w.foot_pos[:, :, :2] = 0.0
    w.cargo_com[:, 0] = 0.35  # < standoff_r - 0.10: mid backward-walk
    w.cargo_com[:, 1] = 0.0
    w.torso_com[:, 2] = 0.25  # crouched, > 0.22
    w.pad_tip_pos[:, :, 2] = 0.12
    t._refresh_command(torch.zeros(4, dtype=torch.bool))
    assert bool(t.in_loco.all()), "Backward walk inside standoff_r - 0.10 must stay in loco, not trigger already_low"
    assert float(t.command[:, V3_BEAK_CMD_IDX].abs().max().item()) < 1e-6
    assert float(t.command[0, 0].item()) < -0.10

    # Inside [standoff_r - 0.10, standoff_r + 0.16] with low CoM -> already_low engages & stay_zone holds out to +0.14
    w.cargo_com[:, 0] = t.standoff_r
    w.torso_com[:, 2] = 0.18
    w.pad_tip_pos[:, :, 2] = 0.05
    t._refresh_command(torch.zeros(4, dtype=torch.bool))
    assert not bool(t.in_loco.any())
    assert bool(t.squat_committed.all())
    assert float(t.command[0, V3_BEAK_CMD_IDX].item()) < -0.20

    w.cargo_com[:, 0] = t.standoff_r + 0.14
    t._refresh_command(torch.zeros(4, dtype=torch.bool))
    assert bool(t.squat_committed.all()), "stay_zone must hold squat_committed out to standoff_r + 0.16"
    assert float(t.command[0, V3_BEAK_CMD_IDX].item()) < -0.20

    # at_standoff_hold enforces obj_b.y <= 0.10 and dir_obj_x >= 0.85 when not already_low
    w.torso_com[:, 2] = 0.30
    w.pad_tip_pos[:, :, 2] = 0.45
    w.cargo_com[:, 0] = t.standoff_r
    w.cargo_com[:, 1] = 0.14  # > 0.10 lateral limit
    t._refresh_command(torch.zeros(4, dtype=torch.bool))
    assert bool(t.in_loco.all()), "Lateral drift > 0.10 m must exit at_standoff_hold back to approach"
    w.cargo_com[:, 1] = 0.0
    w.torso_com[:, 2] = 0.18
    w.pad_tip_pos[:, :, 2] = 0.05
    t._refresh_command(torch.zeros(4, dtype=torch.bool))
    assert bool(t.squat_committed.all())

    w.cargo_com[:, 0] = t.standoff_r + 0.18
    t._refresh_command(torch.zeros(4, dtype=torch.bool))
    assert not bool(t.squat_committed.any())

    # 1b. Gap 1: ready_to_pinch must require pad_tip_mid[:, 2] < 0.025 (keep beak open at 0.040, pinch at 0.015)
    w.cargo_com[:, 0] = t.standoff_r
    w.cargo_com[:, 2] = 0.020
    w.torso_com[:, 2] = 0.18
    w.pad_tip_pos[:, :, 0] = w.cargo_com[:, 0].unsqueeze(-1)
    w.pad_tip_pos[:, :, 1] = w.cargo_com[:, 1].unsqueeze(-1)
    w.pad_tip_pos[:, :, 2] = 0.040
    t._refresh_command(torch.zeros(4, dtype=torch.bool))
    assert not bool(t.in_loco.any())
    assert abs(float(t.command[0, V3_BEAK_CMD_IDX].item()) - (-0.62)) < 1e-5, (
        "pad_tip_mid.z=0.040 >= 0.025 must keep ready_to_pinch False (beak=-0.62)"
    )

    w.pad_tip_pos[:, :, 2] = 0.015
    t._refresh_command(torch.zeros(4, dtype=torch.bool))
    assert abs(float(t.command[0, V3_BEAK_CMD_IDX].item()) - (-0.05)) < 1e-5, (
        "pad_tip_mid.z=0.015 < 0.025 and d_pad_target < 0.036 must pinch (beak=-0.05)"
    )

    # 2. STAGE_FULL_STAND covers d_obj in [0.28, 0.62] from progress=0.0
    w_fs = _FakeCargoWorld(num_envs=96)
    t_fs = V3PickupTask(w_fs, episode_s=6.0, seed=17)
    t_fs.set_progress(0.0)
    t_fs.reset(torch.ones(96, dtype=torch.bool))
    fs_mask = t_fs.ep_stage == STAGE_FULL_STAND
    assert int(fs_mask.sum().item()) >= 6
    delta_xy = w_fs.cargo_com[fs_mask, :2] - w_fs.qpos[fs_mask, :2]
    qw, qx, qy, qz = w_fs.qpos[fs_mask, 3:7].unbind(dim=-1)
    fwd_x = 1.0 - 2.0 * (qy * qy + qz * qz)
    fwd_y = 2.0 * (qx * qy + qw * qz)
    d_obj_fs = delta_xy[:, 0] * fwd_x + delta_xy[:, 1] * fwd_y
    assert float(d_obj_fs.min().item()) >= 0.279
    assert float(d_obj_fs.max().item()) <= 0.621
    assert bool((d_obj_fs < 0.50).any()) and bool((d_obj_fs > 0.55).any())

    # 3. Stage 2 carry -> lower -> settle rewards are strictly positive and ordered settled > lower > 0 and hold > drop
    def _s2_step_reward(mode: str) -> float:
        w_s2 = _FakeCargoWorld(num_envs=8)
        t_s2 = V3PickupTask(w_s2, episode_s=6.0, seed=19)
        t_s2.set_progress(0.5)
        t_s2.reset(torch.ones(8, dtype=torch.bool))
        t_s2.ep_stage[:] = STAGE_CARRY_PLACE
        t_s2.is_stand_only[:] = False
        t_s2.picked_up[:] = True
        t_s2.place_done[:] = False
        t_s2.zone_xy[:, 0] = 0.60
        t_s2.zone_xy[:, 1] = 0.0
        w_s2.qpos[:, :2] = 0.0
        w_s2.foot_pos[:, :, :2] = 0.0
        w_s2.torso_com[:, 2] = 0.30
        w_s2.torso_rot[:, 2, 2] = 0.96
        w_s2.forbidden_sub[:] = 0.0
        w_s2.non_bill_cargo_force_sub[:] = 0.0
        if mode == "far_hold":
            w_s2.cargo_com[:, 0] = 0.25
            w_s2.cargo_com[:, 1] = 0.0
            w_s2.cargo_com[:, 2] = 0.42
            w_s2.pad_tip_pos[:, :, 0] = 0.25
            w_s2.pad_tip_pos[:, :, 2] = 0.42
            w_s2.pad_force_sub[:] = 25.0
            w_s2.pad_normal_sub[:, :, 0, 2] = -1.0
            w_s2.pad_normal_sub[:, :, 1, 2] = 1.0
            w_s2.cargo_clearance_sub[:] = 0.42
            w_s2.cargo_ground_force_sub[:] = 0.0
        elif mode == "far_drop":
            w_s2.cargo_com[:, 0] = 0.25
            w_s2.cargo_com[:, 1] = 0.0
            w_s2.cargo_com[:, 2] = 0.01
            w_s2.pad_force_sub[:] = 0.0
            w_s2.cargo_clearance_sub[:] = 0.005
            w_s2.cargo_ground_force_sub[:] = t_s2.cargo_weights[:, None]
        elif mode == "near_lower":
            w_s2.cargo_com[:, 0] = 0.56
            w_s2.cargo_com[:, 1] = 0.0
            w_s2.cargo_com[:, 2] = 0.10
            w_s2.torso_com[:, 2] = 0.24
            w_s2.pad_tip_pos[:, :, 0] = 0.56
            w_s2.pad_tip_pos[:, :, 2] = 0.10
            w_s2.pad_force_sub[:] = 25.0
            w_s2.pad_normal_sub[:, :, 0, 2] = -1.0
            w_s2.pad_normal_sub[:, :, 1, 2] = 1.0
            w_s2.cargo_clearance_sub[:] = 0.10
            w_s2.cargo_ground_force_sub[:] = 0.0
        else:
            w_s2.cargo_com[:, 0] = 0.58
            w_s2.cargo_com[:, 1] = 0.0
            w_s2.cargo_com[:, 2] = 0.01
            w_s2.torso_com[:, 2] = 0.28
            w_s2.pad_force_sub[:] = 0.0
            w_s2.cargo_clearance_sub[:] = 0.005
            w_s2.cargo_ground_force_sub[:] = t_s2.cargo_weights[:, None]
        t_s2._refresh_command(torch.any(w_s2.pad_force_sub.amin(dim=-1) >= t_s2.dual_thresh[:, None], dim=-1))
        t_s2.best_zone_d[:] = torch.linalg.norm(w_s2.cargo_com[:, :2] - t_s2.zone_xy, dim=-1)
        t_s2.step(torch.zeros((8, V3_N_JOINTS)))
        _, _, rew, _, _, _ = t_s2.step(torch.zeros((8, V3_N_JOINTS)))
        return float(rew[0].item())

    r_hold = _s2_step_reward("far_hold")
    r_drop = _s2_step_reward("far_drop")
    r_lower = _s2_step_reward("near_lower")
    r_settled = _s2_step_reward("near_settled")
    assert r_hold > 0.0 and r_hold > r_drop + 0.8
    assert r_lower > r_hold + 0.25
    assert r_settled > r_lower + 2.0


def test_v3_pickup_s6_upright_survival_beats_fault_fall() -> None:
    """Verify #252 Fix 1: s0 upright survival strictly beats falling backward (eliminates suicide trap)."""
    w_alive = _FakeCargoWorld(num_envs=4)
    t_alive = V3PickupTask(w_alive, episode_s=15.0, seed=17)
    t_alive.reset(torch.ones(4, dtype=torch.bool))
    t_alive.ep_stage[:] = STAGE_FULL_STAND
    t_alive.is_stand_only[:] = False
    t_alive.picked_up[:] = False
    t_alive.place_done[:] = False
    w_alive.cargo_com[:, :2] = torch.tensor([0.34, 0.0])
    t_alive._refresh_command(torch.zeros(4, dtype=torch.bool))
    ret_alive = 0.0
    for _ in range(120):
        _, _, r_a, done_a, _, _ = t_alive.step(torch.zeros((4, V3_N_JOINTS)))
        assert not bool(done_a[0])
        ret_alive += float(r_a[0].item())

    w_fall = _FakeCargoWorld(num_envs=4)
    t_fall = V3PickupTask(w_fall, episode_s=15.0, seed=17)
    t_fall.reset(torch.ones(4, dtype=torch.bool))
    t_fall.ep_stage[:] = STAGE_FULL_STAND
    t_fall.is_stand_only[:] = False
    t_fall.picked_up[:] = False
    t_fall.place_done[:] = False
    w_fall.cargo_com[:, :2] = torch.tensor([0.34, 0.0])
    t_fall._refresh_command(torch.zeros(4, dtype=torch.bool))
    ret_fall = 0.0
    for tick in range(38):
        if tick == 37:
            w_fall.torso_rot[:, 2, 2] = 0.35
        _, _, r_f, done_f, _, _ = t_fall.step(torch.zeros((4, V3_N_JOINTS)))
        ret_fall += float(r_f[0].item())
        if bool(done_f[0]):
            break
    assert -15.0 < ret_alive < 0.0
    assert ret_fall < -30.0
    assert ret_alive > ret_fall + 20.0


def test_v3_pickup_s7_statue_killer_servo_curriculum_smooth_and_train_defaults() -> None:
    """Verify #306 Option A fixes: statue killer, r_squat_servo, standoff curriculum, 0.10 smooth, BC defaults."""
    # (a) Frozen upright statue (both closed-beak and open-beak) earns strictly < 0 per tick and over 750 ticks (>> -35 fall) with r_squat_servo == 0
    w_st = _FakeCargoWorld(num_envs=4)
    t_st = V3PickupTask(w_st, episode_s=15.0, seed=17)
    t_st.reset(torch.ones(4, dtype=torch.bool))
    t_st.ep_stage[:] = STAGE_FULL_STAND
    t_st.is_stand_only[:] = False
    t_st.picked_up[:] = False
    t_st.place_done[:] = False
    w_st.qpos[:, :2] = 0.0
    w_st.qpos[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    w_st.foot_pos[:, :, 0] = 0.0
    w_st.foot_pos[:, :, 1] = torch.tensor([[0.14, -0.14]])
    w_st.cargo_pos[:, 0] = t_st.standoff_r
    w_st.cargo_pos[:, 1] = 0.0
    w_st.cargo_com[:, 0] = t_st.standoff_r
    w_st.cargo_com[:, 1] = 0.0
    w_st.torso_com[:, 2] = 0.326 + V3_PICKUP_FLOOR_Z  # upright >= 0.28 -> in_squat_servo False
    t_st._refresh_command(torch.zeros(4, dtype=torch.bool))
    assert float(t_st.command[0, V3_BEAK_CMD_IDX].item()) < -0.02
    t_st.step(torch.zeros((4, V3_N_JOINTS)))
    _, _, r_statue_tick, _, _, _ = t_st.step(torch.zeros((4, V3_N_JOINTS)))
    r_statue = float(r_statue_tick[0].item())
    assert -0.03 < r_statue < 0.0, f"Frozen statue must lose gentle time cost, got {r_statue}"
    assert 750.0 * r_statue > -35.0, "Full-episode statue drain must stay well above -35 fault suicide"

    # Even if an upright statue opens its beak to match cmd[9], com_h >= 0.28 keeps reward strictly < 0
    raw_open_beak = torch.zeros((4, V3_N_JOINTS))
    raw_open_beak[:, V3_BEAK_AXIS] = -1.0
    for _ in range(15):
        _, _, r_open_upright, _, _, _ = t_st.step(raw_open_beak)
    assert float(r_open_upright[0].item()) < 0.0, f"Open-beak upright statue must stay < 0, got {float(r_open_upright[0].item())}"

    # (b) Active descending squat following cmd[3:9] (com_h < 0.28) strictly beats statue & stays below dual/lifted
    w_sq = _FakeCargoWorld(num_envs=4)
    t_sq = V3PickupTask(w_sq, episode_s=15.0, seed=17)
    t_sq.reset(torch.ones(4, dtype=torch.bool))
    t_sq.ep_stage[:] = STAGE_FULL_STAND
    t_sq.is_stand_only[:] = False
    t_sq.picked_up[:] = False
    t_sq.place_done[:] = False
    w_sq.qpos[:, :2] = 0.0
    w_sq.qpos[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    w_sq.foot_pos[:, :, 0] = 0.0
    w_sq.foot_pos[:, :, 1] = torch.tensor([[0.14, -0.14]])
    w_sq.cargo_pos[:, 0] = t_sq.standoff_r
    w_sq.cargo_pos[:, 1] = 0.0
    w_sq.cargo_com[:, 0] = t_sq.standoff_r
    w_sq.cargo_com[:, 1] = 0.0
    w_sq.torso_com[:, 2] = 0.148 + V3_PICKUP_FLOOR_Z  # com_h == 0.148 matching squat target_h, < 0.28
    w_sq.pad_tip_pos[:, :, 0] = t_sq.standoff_r
    w_sq.pad_tip_pos[:, :, 2] = 0.08
    t_sq._refresh_command(torch.zeros(4, dtype=torch.bool))

    def _step_tracking_cmd(task_obj: V3PickupTask, world_obj: _FakeCargoWorld) -> float:
        des = world_obj.qpos[:, task_obj.qadr].clone()
        des[:, :5] = task_obj.command[:, 4:9]
        raw_rows = []
        for i in range(task_obj.num_envs):
            r_i, _ = invert_v3_raw_action(
                task_obj.actions,
                des[i].cpu().numpy(),
                des[i].cpu().numpy(),
                beak_enabled=float(task_obj.command[i, V3_BEAK_CMD_IDX].item()) != 0.0,
            )
            raw_rows.append(r_i)
        raw_cmd = torch.as_tensor(np.stack(raw_rows), dtype=torch.float32)
        enc = task_obj.actions.encode(des)
        task_obj.previous.copy_(enc)
        task_obj.last_target.copy_(des)
        task_obj.history[:, -1, :] = task_obj._frame()
        _, _, rew_out, _, _, _ = task_obj.step(raw_cmd)
        return float(rew_out[0].item())

    _step_tracking_cmd(t_sq, w_sq)
    r_servo = _step_tracking_cmd(t_sq, w_sq)
    assert r_servo > r_statue + 0.45, f"Active squat servo ({r_servo}) must strictly beat statue ({r_statue})"
    assert r_servo < 1.20, f"Squat servo ({r_servo}) must stay strictly dominated by dual_now (+1.50)"

    # Now enable dual_now + lifted_now and confirm strict dominance over r_squat_servo
    w_sq.pad_force_sub[:] = 25.0
    w_sq.pad_normal_sub[:, :, 0, 2] = -1.0
    w_sq.pad_normal_sub[:, :, 1, 2] = 1.0
    w_sq.cargo_ground_force_sub[:] = 0.0
    w_sq.cargo_clearance_sub[:] = 0.25
    w_sq.torso_rot[:, 2, 2] = 0.90
    r_dual_first = _step_tracking_cmd(t_sq, w_sq)  # includes just_dual/just_lifted
    r_dual_steady = _step_tracking_cmd(t_sq, w_sq)
    assert r_dual_first > r_servo + 20.0
    assert r_dual_steady > r_servo + 1.50

    # (c1) STAGE_FULL_STAND standoff curriculum narrows at progress=0.0 and opens to [0.28, 0.62] at progress>=0.65
    w_cur = _FakeCargoWorld(num_envs=192)
    t_cur = V3PickupTask(w_cur, episode_s=6.0, seed=31)
    t_cur.set_progress(0.0)
    t_cur.reset(torch.ones(192, dtype=torch.bool))
    fs0 = t_cur.ep_stage == STAGE_FULL_STAND
    assert int(fs0.sum().item()) >= 20
    dxy0 = w_cur.cargo_com[fs0, :2] - w_cur.qpos[fs0, :2]
    qw0, qx0, qy0, qz0 = w_cur.qpos[fs0, 3:7].unbind(dim=-1)
    fx0 = 1.0 - 2.0 * (qy0 * qy0 + qz0 * qz0)
    fy0 = 2.0 * (qx0 * qy0 + qw0 * qz0)
    d_obj0 = dxy0[:, 0] * fx0 + dxy0[:, 1] * fy0
    lat0 = -dxy0[:, 0] * fy0 + dxy0[:, 1] * fx0
    assert float(d_obj0.min().item()) >= max(0.28, t_cur.standoff_r - 0.12) - 1e-3
    assert float(d_obj0.max().item()) <= min(0.62, t_cur.standoff_r + 0.12) + 1e-3
    assert float(lat0.abs().max().item()) <= 0.081

    t_cur.set_progress(0.65)
    t_cur.reset(torch.ones(192, dtype=torch.bool))
    fs1 = t_cur.ep_stage == STAGE_FULL_STAND
    assert int(fs1.sum().item()) >= 40
    dxy1 = w_cur.cargo_com[fs1, :2] - w_cur.qpos[fs1, :2]
    qw1, qx1, qy1, qz1 = w_cur.qpos[fs1, 3:7].unbind(dim=-1)
    fx1 = 1.0 - 2.0 * (qy1 * qy1 + qz1 * qz1)
    fy1 = 2.0 * (qx1 * qy1 + qw1 * qz1)
    d_obj1 = dxy1[:, 0] * fx1 + dxy1[:, 1] * fy1
    lat1 = -dxy1[:, 0] * fy1 + dxy1[:, 1] * fx1
    assert float(d_obj1.min().item()) < 0.36 and float(d_obj1.min().item()) >= 0.279
    assert float(d_obj1.max().item()) <= 0.621
    assert float(lat1.abs().max().item()) > 0.09 and float(lat1.abs().max().item()) <= 0.141

    # (c2) Smoothness penalty activates above 0.10 rad/tick with 2.5 slope
    w_sm = _FakeCargoWorld(num_envs=4)
    t_sm = V3PickupTask(w_sm, episode_s=6.0, seed=17)
    t_sm.reset(torch.ones(4, dtype=torch.bool))
    t_sm.ep_stage[:] = STAGE_STAND_ONLY
    t_sm.is_stand_only[:] = True
    t_sm._refresh_command(torch.zeros(4, dtype=torch.bool))
    # Force exact delta on last_target vs next target (neutral -> 0.09 vs 0.14 rad on hip_pitch)
    snap_sm = t_sm.snapshot()
    t_sm.last_target[:] = t_sm.neutral
    t_sm.last_target[:, 8] = t_sm.actions(torch.zeros((4, V3_N_JOINTS)), t_sm.actor_obs())[:, 8] - 0.10
    _, _, r_d10, _, _, _ = t_sm.step(torch.zeros((4, V3_N_JOINTS)))
    t_sm.restore(snap_sm)
    t_sm.last_target[:] = t_sm.neutral
    t_sm.last_target[:, 8] = t_sm.actions(torch.zeros((4, V3_N_JOINTS)), t_sm.actor_obs())[:, 8] - 0.14
    _, _, r_d14, _, _, _ = t_sm.step(torch.zeros((4, V3_N_JOINTS)))
    assert float((r_d10[0] - r_d14[0]).item()) == pytest.approx(2.5 * 0.04, abs=1e-3)

    # (d) train.py BC-init defaults satisfy V3_STD_HARD_MIN >= 0.015 & safe BC exploration
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import V3_STD_HARD_MIN
    from experiments.goose_v03_ppo.v3.pickup import train as pickup_train

    args_bc = pickup_train.build_parser().parse_args(["--init-weights", "bc_init.pt"])
    hp_bc = pickup_train.resolve_pickup_ppo_defaults(args_bc, init_weights=args_bc.init_weights)
    assert hp_bc["init_std"] == pytest.approx(0.018)
    assert hp_bc["min_std"] == pytest.approx(0.015) and hp_bc["min_std"] >= V3_STD_HARD_MIN
    assert hp_bc["max_std"] == pytest.approx(0.08)
    assert hp_bc["lr"] == pytest.approx(5.0e-5)
    assert hp_bc["critic_warmup"] == 25
    assert hp_bc["entropy_coef_start"] == pytest.approx(8e-5)
    assert hp_bc["entropy_coef_end"] == pytest.approx(1e-5)
    assert hp_bc["scan_init_scale"] is None

    args_fresh = pickup_train.build_parser().parse_args([])
    hp_fresh = pickup_train.resolve_pickup_ppo_defaults(args_fresh, init_weights=None)
    assert hp_fresh["init_std"] == pytest.approx(0.14)
    assert hp_fresh["min_std"] == pytest.approx(0.018)
    assert hp_fresh["critic_warmup"] == 0
    assert hp_fresh["scan_init_scale"] == pytest.approx(0.25)

    args_resume = pickup_train.build_parser().parse_args(["--resume", "resume.pt", "--init-weights", "bc_init.pt"])
    hp_resume = pickup_train.resolve_pickup_ppo_defaults(args_resume, init_weights=args_resume.init_weights)
    assert hp_resume["critic_warmup"] == 0
    assert hp_resume["scan_init_scale"] is None

    args_ovr = pickup_train.build_parser().parse_args(
        ["--init-weights", "bc_init.pt", "--init-std", "0.022", "--lr", "6e-5", "--critic-warmup", "10"]
    )
    hp_ovr = pickup_train.resolve_pickup_ppo_defaults(args_ovr, init_weights=args_ovr.init_weights)
    assert hp_ovr["init_std"] == pytest.approx(0.022)
    assert hp_ovr["lr"] == pytest.approx(6.0e-5)
    assert hp_ovr["critic_warmup"] == 10


def test_v3_pickup_s6_carry_place_dominates_600_tick_static_hold() -> None:
    """Verify #252 Fix 2: complete carry->place->quiet-stand beats 600-tick static hold by >= 200 and > 7x."""
    # 1. 600-tick static holding in place in STAGE_CARRY_PLACE (timeout_s=12.0)
    w_h = _FakeCargoWorld(num_envs=4)
    t_h = V3PickupTask(w_h, episode_s=19.0, seed=23)
    t_h.reset(torch.ones(4, dtype=torch.bool))
    t_h.ep_stage[:] = STAGE_CARRY_PLACE
    t_h.timeout_s[:] = 12.0
    t_h.is_stand_only[:] = False
    t_h.picked_up[:] = True
    t_h.place_done[:] = False
    t_h.zone_xy[:, 0] = 0.70
    t_h.zone_xy[:, 1] = 0.0
    w_h.qpos[:, :2] = 0.0
    w_h.foot_pos[:, :, :2] = 0.0
    w_h.torso_com[:, 2] = 0.326
    w_h.torso_rot[:, 2, 2] = 0.99
    w_h.cargo_com[:, 0] = 0.22
    w_h.cargo_com[:, 1] = 0.0
    w_h.cargo_com[:, 2] = 0.45
    w_h.pad_force_sub[:] = 25.0
    w_h.pad_normal_sub[:, :, 0, 2] = -1.0
    w_h.pad_normal_sub[:, :, 1, 2] = 1.0
    w_h.cargo_clearance_sub[:] = 0.45
    w_h.cargo_ground_force_sub[:] = 0.0
    t_h._refresh_command(torch.ones(4, dtype=torch.bool))
    t_h.best_zone_d[:] = 0.48
    ret_hold_600 = 0.0
    for _ in range(600):
        _, _, r_h, done_h, _, _ = t_h.step(torch.zeros((4, V3_N_JOINTS)))
        ret_hold_600 += float(r_h[0].item())
        if bool(done_h[0]):
            break

    # 2. Carry (60 ticks) -> lower (20 ticks) -> settle 2.0s (100 ticks -> just_placed) -> quiet stand 3.2s (160 ticks -> quiet_stand_done)
    w_c = _FakeCargoWorld(num_envs=4)
    t_c = V3PickupTask(w_c, episode_s=19.0, seed=23)
    t_c.reset(torch.ones(4, dtype=torch.bool))
    t_c.ep_stage[:] = STAGE_CARRY_PLACE
    t_c.timeout_s[:] = 12.0
    t_c.is_stand_only[:] = False
    t_c.picked_up[:] = True
    t_c.place_done[:] = False
    t_c.zone_xy[:, 0] = 0.70
    t_c.zone_xy[:, 1] = 0.0
    w_c.qpos[:, :2] = 0.0
    w_c.foot_pos[:, :, :2] = 0.0
    w_c.torso_com[:, 2] = 0.326
    w_c.torso_rot[:, 2, 2] = 0.99
    w_c.cargo_com[:, 0] = 0.22
    w_c.cargo_com[:, 1] = 0.0
    w_c.cargo_com[:, 2] = 0.45
    w_c.pad_force_sub[:] = 25.0
    w_c.pad_normal_sub[:, :, 0, 2] = -1.0
    w_c.pad_normal_sub[:, :, 1, 2] = 1.0
    w_c.cargo_clearance_sub[:] = 0.45
    w_c.cargo_ground_force_sub[:] = 0.0
    t_c._refresh_command(torch.ones(4, dtype=torch.bool))
    t_c.best_zone_d[:] = 0.48
    ret_complete = 0.0
    saw_placed = False
    for step_i in range(400):
        if step_i < 60:
            frac = (step_i + 1) / 60.0
            cx = 0.22 + 0.48 * frac
            rx = cx - 0.22
            w_c.qpos[:, 0] = rx
            w_c.torso_pos[:, 0] = rx
            w_c.torso_com[:, 0] = rx
            w_c.foot_pos[:, :, 0] = rx
            w_c.qvel[:, 0] = 0.40
            w_c.cargo_com[:, 0] = cx
        elif step_i < 80:
            w_c.qvel[:, 0] = 0.0
            clr = max(0.02, 0.45 * (1.0 - (step_i - 59) / 20.0))
            w_c.cargo_com[:, 0] = 0.69
            w_c.cargo_com[:, 2] = 0.01 + clr
            w_c.cargo_clearance_sub[:] = clr
            w_c.torso_com[:, 2] = 0.24
        else:
            w_c.qvel[:, :6] = 0.0
            w_c.cargo_com[:, 0] = 0.69
            w_c.cargo_com[:, 2] = 0.01
            w_c.cargo_clearance_sub[:] = 0.002
            w_c.pad_force_sub[:] = 0.0
            w_c.cargo_ground_force_sub[:] = t_c.cargo_weights[:, None]
            w_c.torso_com[:, 2] = 0.326
            w_c.torso_rot[:, 2, 2] = 0.995
        _, _, r_c, done_c, _, stats_c = t_c.step(torch.zeros((4, V3_N_JOINTS)))
        ret_complete += float(r_c[0].item())
        if float(stats_c["placed_events"][0].item()) > 0.5:
            saw_placed = True
        if bool(done_c[0]):
            break

    assert saw_placed, "Complete trajectory must trigger just_placed"
    assert ret_hold_600 >= 0.0, "Static hold must remain non-suicidal"
    assert ret_complete >= ret_hold_600 + 200.0
    assert ret_complete > 7.0 * max(1.0, ret_hold_600)


def test_v3_pickup_s6_approach_vx_deadzone_floor() -> None:
    """Verify #252 Fix 3: aligned approach enforces |app_vx| >= 0.18 whenever |dist_err_obj| > 0.050."""
    standoff_r = 0.55
    # Cases: [0] backward dist_err=-0.10 aligned, [1] forward dist_err=+0.10 aligned,
    # [2] tiny dist_err=-0.02 inside enter band, [3] misaligned yaw > 0.45
    cargo_x = torch.tensor([standoff_r - 0.10, standoff_r + 0.10, standoff_r - 0.02, 0.20])
    cargo_y = torch.tensor([0.0, 0.0, 0.0, 0.30])
    cargo_com = torch.stack((cargo_x, cargo_y, torch.full((4,), 0.01)), dim=-1)
    tab_world = cargo_com - torch.tensor([[0.03, 0.0, 0.0]])
    cmd, in_loco = compute_pickup_v3_command(
        root_pos=torch.tensor([[0.0, 0.0, 0.015]]).repeat(4, 1),
        root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1),
        torso_rot=torch.eye(3).unsqueeze(0).repeat(4, 1, 1),
        torso_com_z=torch.full((4,), 0.326),
        foot_mid_xy=torch.zeros((4, 2)),
        pad_tip_mid=torch.tensor([[0.22, 0.0, 0.60]]).repeat(4, 1),
        cargo_com=cargo_com,
        tab_world=tab_world,
        cargo_clr=torch.zeros(4),
        cargo_gf=torch.full((4,), 0.98),
        cargo_weight=torch.full((4,), 0.98),
        zone_xy=torch.tensor([[1.2, 0.0]]).repeat(4, 1),
        dual_now=torch.zeros(4, dtype=torch.bool),
        picked_up=torch.zeros(4, dtype=torch.bool),
        place_done=torch.zeros(4, dtype=torch.bool),
        is_stand_only=torch.zeros(4, dtype=torch.bool),
        standoff_r=standoff_r,
    )
    assert bool(in_loco[0]) and float(cmd[0, 0].item()) <= -0.18 + 1e-6
    assert bool(in_loco[1]) and float(cmd[1, 0].item()) >= 0.18 - 1e-6
    assert not bool(in_loco[2]) and float(cmd[2, 0].item()) == 0.0
    assert bool(in_loco[3]) and abs(float(cmd[3, 0].item())) <= 0.15 + 1e-6


def test_v3_pickup_ppo_smoke_and_eval_onnx(tmp_path: Path) -> None:
    world = _FakeCargoWorld(num_envs=12)
    task = V3PickupTask(world, episode_s=2.0, seed=29)
    out = tmp_path / "pickup_ppo_smoke"
    cfg = V3PPOConfig(
        total_updates=2,
        horizon=4,
        seed=29,
        device="cpu",
        skill="pickup",
        hidden_dims=(32, 32),
        init_std=0.11,
        min_std=0.025,
        max_std=0.25,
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
    res = run_v3_ppo_loop(task, task.actions, out, cfg, symmetry_fn=pickup_symmetry_augment)
    assert res["last_update"] == 2
    assert (out / "actor.onnx").is_file()
    rows = [json.loads(line) for line in (out / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(math.isfinite(float(r["losses"]["symmetry"])) for r in rows)

    sess = ort.InferenceSession(str(out / "actor.onnx"), providers=["CPUExecutionProvider"])
    sample = task.observe()["actor"].numpy()
    y = sess.run(["targets"], {"obs": sample})[0]
    assert y.shape == (12, V3_N_JOINTS)
    assert np.isfinite(y).all()

    eval_json = tmp_path / "eval_pickup_smoke.json"
    summary = evaluate_pickup_onnx(
        out / "actor.onnx",
        out_json=eval_json,
        kinds=("standard",),
        masses=("light",),
        thermals=(False,),
        sensor_modes=("perceptive", "blind"),
        trials_per_cell=1,
        seed=9001,
        workers=1,
        max_completion_s=0.4,
        stand_hold_s=0.2,
        render_videos=False,
    )
    assert eval_json.is_file()
    assert summary["total_trials"] == 2
    assert summary["overall"]["beak_quiet_rate"] == 1.0


@pytest.mark.skipif(not _cuda_and_warp_available(), reason="CUDA + Warp + MJWarp required for GPU cargo parity")
def test_v3_gpu_cargo_world_100hz_parity_and_preflight() -> None:
    gw = V3DualMassCargoWorld(12, device="cuda:0", enable_physics_dr=False, use_cuda_graph=False)
    try:
        banks = build_pickup_seed_banks()
        q0_list = []
        tgts_list = []
        cpus = []
        for idx, (kind, mass, hot) in enumerate(gw.cases):
            kidx = KINDS.index(kind)
            cw = V3CPUCargoWorld(kind=kind, mass=mass, hot=hot)
            cw.reset(qpos=banks["stand_grasped_qpos"][kidx])
            cpus.append(cw)
            q0_list.append(cw.data.qpos.astype(np.float32))
            tgts_list.append(banks["stand_grasped_tgt"][kidx].astype(np.float32))

        gw.reset(torch.ones(12, device="cuda:0", dtype=torch.bool), qpos=torch.as_tensor(np.stack(q0_list), device="cuda:0"))
        tgts_gpu = torch.as_tensor(np.stack(tgts_list), device="cuda:0")
        for _ in range(3):
            for cw, tgt in zip(cpus, tgts_list, strict=True):
                cw.step(tgt)
            valid, scan = gw.step(tgts_gpu, apply_sensor_dr=False)
        torch.cuda.synchronize()
        assert int((gw.overflow != 0).sum().item()) == 0
        assert not bool(gw.invalid.any().item())
        assert torch.all(valid == 1.0)
        cpu_q = np.stack([cw.data.qpos for cw in cpus])
        gpu_q = gw.qpos.cpu().numpy()
        assert float(np.max(np.abs(gpu_q[:, :27] - cpu_q[:, :27]))) < 5e-4
        assert float(np.max(np.abs(gpu_q[:, 27:] - cpu_q[:, 27:]))) < 5e-3
    finally:
        gw.close()
