"""Unit and integration tests for Goose V3 HOMIE + FALCON + HiWET Whole-Body Loco-Manipulation."""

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
    V3_COMMAND_SLICE,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_DIM,
    V3_HISTORY,
    V3_MIRROR_COMMAND_SIGNS,
    V3_MODES,
    V3_NON_CYCLIC_CLOCK,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_POLICY_DT,
    V3_PREV_ACTION_SLICE,
    V3_SUBSTEPS,
    export_v3_onnx,
)
from experiments.goose_v03_ppo.v3.common.ppo_v3 import V3PPOConfig, V3_STD_HARD_MIN, run_v3_ppo_loop
from experiments.goose_v03_ppo.v3.pickup.task import TAB_LOCAL_OFFSETS
from experiments.goose_v03_ppo.v3.pickup.world import V3CPUCargoWorld
from experiments.goose_v03_ppo.v3.terrain_arena import FLOOR_Z_BASE, V3CPUTerrainWorld, V3_TERRAIN_CATEGORIES
from experiments.goose_v03_ppo.v3.wbc import (
    WBC_BEAK_ACTIVE_INSET_RAD,
    WBC_COM_HEIGHT_RANGE,
    WBC_FLOOR_CLEARANCE_M,
    WBC_PRIVILEGED_DIM,
    WBC_TORSO_PITCH_CMD_IDX,
    WBC_TORSO_PITCH_RANGE,
    WBC_UPPER_INSET_RAD,
    BeakEECommand,
    V3LocoManipTargets,
    V3LocoManipTask,
    WbcCargoPlanner,
    compute_com_support_margin,
    evaluate_wbc_balance_suite,
    evaluate_wbc_cargo_integration,
    loco_manip_symmetry_augment,
    make_v3_wbc_action_map,
    mirror_wbc_actor_obs,
    mirror_wbc_privileged_obs,
    set_head_wrench,
    solve_beak_ee_ik,
    torso_pitch_roll_from_rot,
)
from experiments.goose_v03_ppo.v3.locomotion.task import TILE_SPAWN_SPECS
from experiments.goose_v03_ppo.v3.wbc.eval import (
    BALANCE_BENCH_SCENARIOS,
    _build_head_wrench_array,
    _compute_breakaway_assist_wrench,
    _local_floor_height_cpu,
    _smoothstep_close,
    _smoothstep_open,
    preserve_footprint,
    resting_center,
)
from experiments.goose_v03_ppo.v3.wbc.ik import virtual_torso_xipos_offsets
from experiments.goose_v03_ppo.v3.wbc.task import (
    HIP_YAW_ROLL_IDX,
    WBC_KNEE_BEND,
    WBC_MID_OBSTACLE_SPAWN_SPECS,
    WBC_NOMINAL_COM_H,
)
from experiments.goose_v03_ppo.v3.wbc import train as wbc_train


class _FakeTerrainWorld:
    """Lightweight deterministic CPU mock of V3DualMassTerrainWorld for fast WBC unit tests."""

    def __init__(self, num_envs: int = 8) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device("cpu")
        self.model = load_model("light")
        self.spec = spec_for("light", self.model)
        self.torso_id = int(self.model.body("torso").id)
        self.head_body_id = int(self.model.body("head_roll").id)
        self.beak_site_id = int(self.model.site("beak_tip").id)

        tiles = [SimpleNamespace(tile_id=c, center_xy=(i * 10.0, 0.0)) for i, c in enumerate(V3_TERRAIN_CATEGORIES)]
        self.layout = SimpleNamespace(tiles=tiles)

        self.env_mass_id = torch.arange(self.num_envs, dtype=torch.long) % 2
        self.env_hot_mask = (torch.arange(self.num_envs, dtype=torch.long) // 2) % 2 == 1
        self.env_corner_id = self.env_mass_id * 2 + self.env_hot_mask.long()

        self.qpos = torch.zeros((self.num_envs, 27), dtype=torch.float32)
        self.qvel = torch.zeros((self.num_envs, 26), dtype=torch.float32)
        self.torso_com = torch.zeros((self.num_envs, 3), dtype=torch.float32)
        self.torso_xipos = torch.zeros((self.num_envs, 3), dtype=torch.float32)
        self.torso_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(self.num_envs, 3, 3).clone()
        self.foot_pos = torch.zeros((self.num_envs, 2, 3), dtype=torch.float32)
        self.foot_up = torch.ones((self.num_envs, 2), dtype=torch.float32)
        self.foot_load = torch.full((self.num_envs, 2), 80.0, dtype=torch.float32)
        self.foot_load_sub = torch.full((self.num_envs, V3_SUBSTEPS, 2), 80.0, dtype=torch.float32)
        self.foot_normal_sub = torch.full((self.num_envs, V3_SUBSTEPS, 2), 80.0, dtype=torch.float32)
        self.head_bill_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.other_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.self_pen_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.rom_excess_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.pos_power_sub = torch.full((self.num_envs, V3_SUBSTEPS), 40.0, dtype=torch.float32)
        self.raw_height_scan = torch.full((self.num_envs, V3_HEIGHT_SCAN_DIM), FLOOR_Z_BASE - 0.015, dtype=torch.float32)
        self.thermal = torch.zeros((self.num_envs, V3_N_JOINTS), dtype=torch.float32)
        self.invalid = torch.zeros(self.num_envs, dtype=torch.bool)
        self.overflow = torch.zeros(self.num_envs, dtype=torch.int32)
        self.env_kp_scale = torch.ones((self.num_envs, V3_N_JOINTS), dtype=torch.float32)
        self.env_friction_scale = torch.ones(self.num_envs, dtype=torch.float32)
        self.env_damping_scale = torch.ones(self.num_envs, dtype=torch.float32)
        self.xfrc_applied = torch.zeros((self.num_envs, self.model.nbody, 6), dtype=torch.float32)

        self.env_blind = torch.zeros(self.num_envs, dtype=torch.bool)
        self.env_blind[0] = True
        self.sensor_dr = SimpleNamespace(env_blind=self.env_blind)

    def reset(
        self,
        mask: torch.Tensor,
        qpos: torch.Tensor | None = None,
        qvel: torch.Tensor | None = None,
        *,
        tile_ids: torch.Tensor | None = None,
    ) -> None:
        del tile_ids
        if qpos is not None:
            self.qpos[mask] = qpos[mask]
        if qvel is not None:
            self.qvel[mask] = qvel[mask]
        else:
            self.qvel[mask] = 0.0
        self.torso_com[mask, 0] = self.qpos[mask, 0]
        self.torso_com[mask, 1] = self.qpos[mask, 1]
        self.torso_com[mask, 2] = FLOOR_Z_BASE + 0.326
        self.torso_xipos[mask] = self.torso_com[mask]
        self.torso_rot[mask] = torch.eye(3)
        self.foot_pos[mask, :, 0] = self.qpos[mask, 0:1]
        self.foot_pos[mask, :, 1] = self.qpos[mask, 1:2] + torch.tensor([[0.14, -0.14]])
        self.foot_pos[mask, :, 2] = FLOOR_Z_BASE + 0.020
        self.raw_height_scan[mask] = (FLOOR_Z_BASE - self.qpos[mask, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        self.xfrc_applied[mask] = 0.0

    def step(self, targets: torch.Tensor, **_kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        qadr = torch.as_tensor(self.spec.qpos_adr, dtype=torch.long)
        self.qpos[:, qadr] = targets
        valid = (~self.env_blind).float().unsqueeze(-1)
        scan = torch.where(valid > 0.5, self.raw_height_scan, torch.zeros_like(self.raw_height_scan))
        return valid, scan

    def snapshot(self) -> dict:
        return {
            "qpos": self.qpos.clone(),
            "qvel": self.qvel.clone(),
            "torso_com": self.torso_com.clone(),
            "torso_rot": self.torso_rot.clone(),
            "foot_pos": self.foot_pos.clone(),
            "raw_height_scan": self.raw_height_scan.clone(),
            "xfrc_applied": self.xfrc_applied.clone(),
        }

    def restore(self, state: dict) -> None:
        self.qpos.copy_(state["qpos"])
        self.qvel.copy_(state["qvel"])
        self.torso_com.copy_(state["torso_com"])
        self.torso_rot.copy_(state["torso_rot"])
        self.foot_pos.copy_(state["foot_pos"])
        self.raw_height_scan.copy_(state["raw_height_scan"])
        self.xfrc_applied.copy_(state["xfrc_applied"])


class _DummyActor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(V3_OBS_DIM, 32), torch.nn.ELU(), torch.nn.Linear(32, V3_N_JOINTS))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


def test_v3_wbc_targets_deterministic_upper_quiet_beak_and_onnx_parity(tmp_path: Path) -> None:
    """Verify V3LocoManipTargets deterministic targets[0:6], quiet beak, slew limit, and 458->18 ONNX export."""
    spec = spec_for("light", load_model("light"))
    umap = make_v3_wbc_action_map(spec, upper_gain=0.55, upper_max_delta=0.14)
    assert isinstance(umap, V3LocoManipTargets)

    gen = torch.Generator().manual_seed(42)
    obs = torch.zeros((6, V3_OBS_DIM), dtype=torch.float32)
    obs[:, V3_PREV_ACTION_SLICE] = 0.0
    obs[:, V3_COMMAND_SLICE.start + 11] = 1.0  # mode_stand
    # Assign distinct upper 6-DOF commands across batch; rows 0..2 quiet beak (0.0), rows 3..5 active beak
    obs[:, V3_COMMAND_SLICE.start + 4 : V3_COMMAND_SLICE.start + 9] = torch.tensor(
        [
            [0.20, 0.80, 0.12, -1.20, 0.15],
            [-0.35, -0.30, -0.25, 0.35, -0.30],
            [0.45, 0.95, 0.18, -1.55, 0.35],
            [0.10, 0.50, 0.05, -0.60, -0.10],
            [-0.20, 0.70, 0.10, -1.00, 0.20],
            [0.00, 0.00, 0.00, 0.00, 0.00],
        ],
        dtype=torch.float32,
    )
    obs[3:, V3_COMMAND_SLICE.start + V3_BEAK_CMD_IDX] = torch.tensor([-0.62, -0.30, -0.05])
    obs[:, V3_COMMAND_SLICE.start + WBC_TORSO_PITCH_CMD_IDX] = 0.55

    raw_a = torch.randn((6, V3_N_JOINTS), generator=gen)
    raw_b = raw_a.clone()
    raw_b[:, :6] = torch.randn((6, 6), generator=gen) * 50.0  # extreme RL noise on upper 6-DOF

    out_a = umap(raw_a, obs)
    out_b = umap(raw_b, obs)

    # Upper 0:6 MUST be bit-exact invariant to raw[0:6] (ZERO RL noise)
    assert torch.equal(out_a[:, :6], out_b[:, :6])
    # Lower 6:18 unchanged because raw[6:18] was identical
    assert torch.equal(out_a[:, 6:], out_b[:, 6:])
    # Changing raw[6:18] DOES move lower legs
    raw_c = raw_a.clone()
    raw_c[:, 6:] = -raw_a[:, 6:]
    assert float((umap(raw_c, obs)[:, 6:] - out_a[:, 6:]).abs().max().item()) > 0.05

    # Slew limit |delta| <= upper_max_delta on upper 0:6
    prev_pos = umap.position(obs[:, V3_PREV_ACTION_SLICE])
    assert float((out_a[:, :5] - prev_pos[:, :5]).abs().max().item()) <= 0.14 + 1e-6

    # Quiet beak strictly 0.0 when cmd[9] == 0.0 even with corrupted prev_act
    obs_q = obs.clone()
    obs_q[:3, V3_PREV_ACTION_SLICE] = -0.8
    out_q = umap(torch.full((6, V3_N_JOINTS), -1.0), obs_q)
    assert torch.all(out_q[:3, V3_BEAK_AXIS] == 0.0)
    assert torch.all(out_q[3:, V3_BEAK_AXIS] < 0.0)
    assert torch.all(out_q >= umap.hard_lo - 1e-7) and torch.all(out_q <= umap.hard_hi + 1e-7)

    # Wave 5 upper 0.030 rad soft-stop inset & active beak -0.635 inset (even under extreme commands)
    assert umap.upper_inset == pytest.approx(WBC_UPPER_INSET_RAD)
    assert umap.beak_active_min == pytest.approx(-0.65 + WBC_BEAK_ACTIVE_INSET_RAD, abs=1e-6)
    obs_ext = torch.zeros((2, V3_OBS_DIM), dtype=torch.float32)
    obs_ext[:, V3_COMMAND_SLICE.start + 11] = 1.0
    obs_ext[0, V3_COMMAND_SLICE.start + 4 : V3_COMMAND_SLICE.start + 9] = umap.hard_hi[:5] + 0.50
    obs_ext[1, V3_COMMAND_SLICE.start + 4 : V3_COMMAND_SLICE.start + 9] = umap.hard_lo[:5] - 0.50
    obs_ext[0, V3_COMMAND_SLICE.start + V3_BEAK_CMD_IDX] = -0.90  # active beak extreme
    obs_ext[1, V3_COMMAND_SLICE.start + V3_BEAK_CMD_IDX] = 0.0  # quiet beak exact 0.0
    obs_ext[0, V3_PREV_ACTION_SLICE] = umap.encode(
        torch.cat((umap.hard_hi[:5], torch.tensor([-0.65]), umap.center[6:]))
    )
    obs_ext[1, V3_PREV_ACTION_SLICE] = umap.encode(
        torch.cat((umap.hard_lo[:5], torch.tensor([-0.65]), umap.center[6:]))
    )
    out_ext = umap(torch.zeros((2, V3_N_JOINTS)), obs_ext)
    assert torch.all(out_ext[:, :5] <= umap.hard_hi[:5] - WBC_UPPER_INSET_RAD + 1e-6)
    assert torch.all(out_ext[:, :5] >= umap.hard_lo[:5] + WBC_UPPER_INSET_RAD - 1e-6)
    assert float(out_ext[0, V3_BEAK_AXIS].item()) >= -0.65 + WBC_BEAK_ACTIVE_INSET_RAD - 1e-6
    assert float(out_ext[1, V3_BEAK_AXIS].item()) == 0.0

    # Full 458-D -> 18-D ONNX export via untouched v3/abi.py export_v3_onnx
    actor = _DummyActor().eval()
    onnx_path = tmp_path / "loco_manip_wbc_v3.onnx"
    receipt = export_v3_onnx(actor, umap, onnx_path, obs, receipt_path=tmp_path / "policy_v3.json")
    assert onnx_path.is_file()
    assert receipt["quiet_beak_verified"] is True
    assert receipt["actor_contract"]["action_map_type"] == "V3LocoManipTargets"
    assert receipt["actor_contract"]["cmd10_semantic"] == "target_torso_pitch_rad"
    assert receipt["actor_contract"]["upper_inset_rad"] == pytest.approx(WBC_UPPER_INSET_RAD)
    assert receipt["actor_contract"]["beak_active_min_rad"] == pytest.approx(-0.65 + WBC_BEAK_ACTIVE_INSET_RAD)
    assert receipt["ort_parity_max_abs_rad"]["overall"] < 2e-5

    # Verify ONNX runtime deterministic upper 6-DOF is invariant (0.00e+00) to unrelated obs/extero changes
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    y_ort = sess.run(["targets"], {"obs": obs.numpy()})[0]
    assert np.allclose(y_ort[:, :6], out_a[:, :6].numpy(), atol=2e-5)
    obs_pert = obs.clone()
    obs_pert[:, 270:] = torch.randn((6, V3_OBS_DIM - 270), generator=gen)  # change scan/extero -> actor raw changes
    y_ort_pert = sess.run(["targets"], {"obs": obs_pert.numpy()})[0]
    assert float(np.max(np.abs(y_ort[:, :6] - y_ort_pert[:, :6]))) == 0.0


def test_v3_wbc_cmd10_pitch_mirror_symmetry_and_privileged_wrench() -> None:
    """Verify cmd[10] pitch preserves sign (+1.0) under XZ mirror and 229-D priv + 6-D wrench is an involution."""
    assert V3_MIRROR_COMMAND_SIGNS[WBC_TORSO_PITCH_CMD_IDX] == 1.0

    gen = torch.Generator().manual_seed(101)
    actor = torch.randn((8, V3_OBS_DIM), generator=gen, dtype=torch.float32)
    priv = torch.randn((8, WBC_PRIVILEGED_DIM), generator=gen, dtype=torch.float32)
    actions = torch.randn((8, V3_N_JOINTS), generator=gen, dtype=torch.float32)

    actor[:, V3_COMMAND_SLICE.start + 11 : V3_COMMAND_SLICE.start + 14] = 0.0
    actor[:4, V3_COMMAND_SLICE.start + 11 + V3_MODES.index("stand")] = 1.0
    actor[4:, V3_COMMAND_SLICE.start + 11 + V3_MODES.index("locomotion")] = 1.0
    actor[:, V3_COMMAND_SLICE.start + WBC_TORSO_PITCH_CMD_IDX] = 0.58
    for f in range(V3_HISTORY):
        base = f * V3_FRAME_DIM + 60
        actor[:4, base : base + 2] = torch.tensor(V3_NON_CYCLIC_CLOCK)

    m_actor = mirror_wbc_actor_obs(actor)
    m_priv = mirror_wbc_privileged_obs(priv)
    # cmd[10] (target_torso_pitch_rad) MUST stay +0.58 after XZ mirror
    assert torch.allclose(m_actor[:, V3_COMMAND_SLICE.start + WBC_TORSO_PITCH_CMD_IDX], torch.full((8,), 0.58))
    # Stand clock stays static; loco clock flips sign
    for f in range(V3_HISTORY):
        base = f * V3_FRAME_DIM + 60
        assert torch.allclose(m_actor[:4, base : base + 2], torch.tensor(V3_NON_CYCLIC_CLOCK))
        assert torch.allclose(m_actor[4:, base : base + 2], -actor[4:, base : base + 2])
    # 6-D FALCON beak wrench signs: (+fx, -fy, +fz, -tx, +ty, -tz)
    expected_w_signs = torch.tensor((1.0, -1.0, 1.0, -1.0, 1.0, -1.0))
    assert torch.allclose(m_priv[:, 223:229], priv[:, 223:229] * expected_w_signs)
    # Exact involutions
    assert torch.allclose(mirror_wbc_actor_obs(m_actor), actor, atol=1e-6)
    assert torch.allclose(mirror_wbc_privileged_obs(m_priv), priv, atol=1e-6)

    td = TensorDict({"actor": actor, "privileged": priv}, batch_size=[8])
    aug_obs, aug_act = loco_manip_symmetry_augment(obs=td, actions=actions)
    assert aug_obs is not None and aug_act is not None
    assert aug_obs["actor"].shape == (16, V3_OBS_DIM)
    assert aug_obs["privileged"].shape == (16, WBC_PRIVILEGED_DIM)
    assert aug_act.shape == (16, V3_N_JOINTS)


def test_v3_wbc_falcon_beak_wrench_real_mujoco_effect() -> None:
    """Verify FALCON beak-tip payload + lateral wrench produces real 100 Hz MuJoCo pitch & foot-load response."""
    w0 = V3CPUTerrainWorld(tile_id="flat_micro", mass="light", seed=17)
    w1 = V3CPUTerrainWorld(tile_id="flat_micro", mass="light", seed=17)
    tgt = w0.spec.neutral.copy()

    # Run 20 ticks (0.4 s): w0 unloaded vs w1 with 5.0 N downward payload + 3.0 N lateral beak force
    out0 = out1 = None
    for _ in range(20):
        out0 = w0.step(tgt, wrench=None)
        wr = _build_head_wrench_array(w1, np.array([0.0, 3.0, -5.0]))
        out1 = w1.step(tgt, wrench=wr)

    assert out0 is not None and out1 is not None
    # Verify non-zero lever-arm torque on head_roll
    wr_chk = _build_head_wrench_array(w1, np.array([0.0, 3.0, -5.0]))
    assert float(np.linalg.norm(wr_chk[w1.head_body_id, 3:6])) > 0.30
    # Downward +5N payload pitches neck_pitch further forward and lowers head_z; +3N lateral shifts foot load asymmetry
    neck_p_idx = int(w0.spec.qpos_adr[1])
    assert float(out1["qpos"][neck_p_idx] - out0["qpos"][neck_p_idx]) > 0.005
    assert float(out0["head_z_m"] - out1["head_z_m"]) > 0.003
    foot_diff_0 = float(out0["foot_load"][0] - out0["foot_load"][1])
    foot_diff_1 = float(out1["foot_load"][0] - out1["foot_load"][1])
    assert abs(foot_diff_1 - foot_diff_0) > 1.0


def test_v3_wbc_task_pitch_aware_fall_waddle_damping_and_falcon_dr() -> None:
    """Verify +0.60 rad floor-reach squat never false-faults, roll/pitch-error falls give -20, and vy_inst damping works."""
    world = _FakeTerrainWorld(num_envs=8)
    task = V3LocoManipTask(world, episode_s=6.0, enable_falcon_wrench=True, seed=23)

    # 1. Active +0.60 rad forward bow at h=0.162 m matching cmd[10]=+0.60 -> healthy, positive reward, NO fall
    task.reset(torch.ones(8, dtype=torch.bool))
    task.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("flat_micro")
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = task.base_qpos_by_mass[task.env_mass_id, 2]
    world.torso_com[:, :2] = 0.0
    world.foot_pos[:, :, 0] = 0.0
    world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
    task.prev_com.copy_(world.torso_com)
    task.com_xy_hist[:] = 0.0
    task.in_stand[:] = True
    task.cmd_height[:] = 0.162
    task.cmd_height_target[:] = 0.162
    task.cmd_pitch[:] = 0.60
    task.cmd_pitch_target[:] = 0.60
    task._refresh_command()

    c, s = math.cos(0.60), math.sin(0.60)
    r_bow = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float32)
    p_chk, r_chk = torso_pitch_roll_from_rot(r_bow.unsqueeze(0))
    assert float(p_chk[0].item()) == pytest.approx(0.60, abs=1e-5)
    assert float(r_chk[0].item()) == pytest.approx(0.0, abs=1e-5)

    world.torso_rot[:] = r_bow.unsqueeze(0).expand(8, 3, 3)
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.162
    obs, _, rew_bow, done_bow, _, stats_bow = task.step(torch.zeros((8, V3_N_JOINTS)))
    assert not bool(done_bow.any()), "+0.60 rad floor-reach bow matching cmd[10] must NEVER false-fault"
    assert float(rew_bow[0].item()) > 3.5, f"Matched deep bow should earn strong positive reward, got {rew_bow[0].item()}"
    assert float(stats_bow["pitch_err_rad_mean"][0].item()) < 1e-3
    assert obs["actor"].shape == (8, V3_OBS_DIM)
    assert obs["privileged"].shape == (8, WBC_PRIVILEGED_DIM)
    # Verify FALCON wrench was written onto world.xfrc_applied[:, head_body_id, :]
    assert float(world.xfrc_applied[:, world.head_body_id, :].abs().sum().item()) > 0.0

    # 2. Excessive roll (> 0.55 rad) AND pitch error (> 0.52 rad) both terminate with -20.0
    snap = task.snapshot()
    cr, sr = math.cos(0.65), math.sin(0.65)
    world.torso_rot[0] = torch.tensor([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=torch.float32)
    world.torso_rot[1] = torch.eye(3)  # pitch=0.0 vs cmd_pitch=0.60 -> pitch_err=0.60 > 0.52
    _, _, rew_fall, done_fall, _, _ = task.step(torch.zeros((8, V3_N_JOINTS)))
    assert bool(done_fall[0]) and float(rew_fall[0].item()) == pytest.approx(-20.0, abs=1e-4)
    assert bool(done_fall[1]) and float(rew_fall[1].item()) == pytest.approx(-20.0, abs=1e-4)

    # 3. Restore + verify Wave 4 instantaneous lateral-waddle damping (2.20 * 0.35^2 = 0.2695)
    task.restore(snap)
    task.enable_falcon_wrench = False
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = 0.40
    task.cmd_vel[:, 1] = 0.0
    task.cmd_vel[:, 2] = 0.0
    task.cmd_height[:] = 0.326
    task.cmd_height_target[:] = 0.326
    task.cmd_pitch[:] = 0.0
    task.cmd_pitch_target[:] = 0.0
    task._refresh_command()
    world.torso_rot[:] = torch.eye(3)
    world.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
    world.qvel[:] = 0.0
    world.qvel[:, 0] = 0.40
    task.filtered_vel[:] = 0.0
    task.filtered_vel[:, 0] = 0.40
    task.prev_com.copy_(world.torso_com)
    task.prev_com[:, 0] -= 0.40 * 0.020
    snap_w = task.snapshot()
    _, _, rew_clean, _, _, _ = task.step(torch.zeros((8, V3_N_JOINTS)))
    task.restore(snap_w)
    world.qvel[:, 1] = 0.35
    task.prev_com[:, 1] -= 0.35 * 0.020  # com_vel_world[:,1] == 0.35 so vel_b_inst[:,1] == 0.35 exact
    _, _, rew_waddle, _, _, stats_w = task.step(torch.zeros((8, V3_N_JOINTS)))
    assert float(stats_w["inst_vy_abs_mean"][0].item()) == pytest.approx(0.35, abs=1e-4)
    assert float((rew_clean[0] - rew_waddle[0]).item()) >= 2.20 * (0.35 ** 2) - 1e-3

    # 4. Verify Wave 5 walk-stall kill (loco_alive_scale + both_stalled/disp_stalled/obs_stalled),
    #    thermal regularization (> 0.65), and knee 0.0 hyperextension cushion
    task.restore(snap_w)
    task.seg_steps[:] = 40
    task.stance_ticks[:] = 30  # both feet stuck in stance -> both_stalled
    world.qvel[:] = 0.0  # frozen walker under vx=0.40 command
    task.filtered_vel[:] = 0.0
    task.prev_com.copy_(world.torso_com)
    task.com_xy_hist[:] = world.torso_com[:, None, :2]  # along_disp == 0 -> disp_stalled
    task.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("flat_micro")
    task.env_cat_id[1] = V3_TERRAIN_CATEGORIES.index("stairs_varied")  # also triggers obs_stalled
    snap_stall = task.snapshot()
    _, _, rew_stall, _, _, stats_stall = task.step(torch.zeros((8, V3_N_JOINTS)))
    assert float(stats_stall["stall_rate_mean"][0].item()) == 1.0
    assert float(rew_stall[0].item()) < 0.0, f"Stalled walker on flat must earn negative reward, got {rew_stall[0].item()}"
    assert float(rew_stall[1].item()) < float(rew_stall[0].item()) - 0.85, "Obstacle stall must incur extra obs_stalled penalty"
    assert float((rew_clean[0] - rew_stall[0]).item()) > 6.0

    # Verify thermal regularization (> 0.65) and knee 0.0 hyperextension cushion (joint 9 hard_lo=0, joint 15 hard_hi=0)
    task.restore(snap_w)
    world.thermal[:] = 0.60
    _, _, rew_cool, _, _, _ = task.step(torch.zeros((8, V3_N_JOINTS)))
    task.restore(snap_w)
    world.thermal[:] = 0.85
    _, _, rew_hot, _, _, _ = task.step(torch.zeros((8, V3_N_JOINTS)))
    assert float((rew_cool[0] - rew_hot[0]).item()) >= 2.50 * (0.85 - 0.65) - 0.05

    # Knee 0.0 hyperextension cushion fires when knees approach 0.0 without blocking normal squat bend
    task.restore(snap_w)
    world.qvel[:] = 0.0
    world.qvel[:, 0] = 0.40
    world.thermal[:] = 0.0
    snap_knee = task.snapshot()
    _, _, rew_knee_ok, _, _, _ = task.step(torch.zeros((8, V3_N_JOINTS)))
    task.restore(snap_knee)
    world.qvel[:] = 0.0
    world.qvel[:, 0] = 0.40
    q_near0 = task.center.clone()
    q_near0[9] = 0.004
    q_near0[15] = -0.004
    enc_near0 = task.actions.encode(q_near0).unsqueeze(0).expand(8, -1)
    task.previous[:] = enc_near0
    task.history[:, -1, 42:60] = enc_near0
    task.last_target[:] = q_near0.unsqueeze(0).expand(8, -1)
    raw_ext = torch.zeros((8, V3_N_JOINTS))
    raw_ext[:, 9] = -1.0  # drive right_knee_pitch right onto 0.0 hard_lo
    raw_ext[:, 15] = 1.0  # drive left_knee_pitch right onto 0.0 hard_hi
    _, _, rew_knee_ext, _, _, _ = task.step(raw_ext)
    assert float((rew_knee_ok[0] - rew_knee_ext[0]).item()) > 0.80

    # Verify knee-ROM-feasible [0.160, 0.340] & [-0.10, +1.10] + ~35% deep_stand unlocked immediately at curr_level=0.0
    world_big = _FakeTerrainWorld(num_envs=256)
    task_lvl0 = V3LocoManipTask(world_big, episode_s=6.0, init_curr_level=0.0, seed=77)
    task_lvl0.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("flat_micro")
    task_lvl0._sample_command_segments(torch.ones(256, dtype=torch.bool))
    deep_frac = float(task_lvl0.is_floor_reach.float().mean().item())
    assert 0.25 <= deep_frac <= 0.45, f"Expected ~35% deep_stand share at curr_level=0, got {deep_frac:.2f}"
    assert float(task_lvl0.cmd_height_target[task_lvl0.is_floor_reach].min().item()) < 0.170
    assert float(task_lvl0.cmd_pitch_target[task_lvl0.is_floor_reach].max().item()) > 0.65

    # 5. Verify set_head_wrench also splits cleanly across a dual-mass world wrapper
    lw, hw = _FakeTerrainWorld(4), _FakeTerrainWorld(4)
    dual = SimpleNamespace(worlds=(lw, hw), light_world=lw, heavy_world=hw, half=4)
    f_test = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    t_test = torch.arange(24, dtype=torch.float32).reshape(8, 3) * 0.1
    set_head_wrench(dual, f_test, t_test)
    assert torch.allclose(lw.xfrc_applied[:, lw.head_body_id, :3], f_test[:4])
    assert torch.allclose(hw.xfrc_applied[:, hw.head_body_id, 3:6], t_test[4:])


def test_v3_wbc_hiwet_dls_ik_cargo_tabs_bobbing_gravity_ff_and_kmp_clamp() -> None:
    """Verify HiWET DLS-IK <2 mm convergence on standard/blue/red tabs, bobbing comp, gravity FF, and KMP clamp."""
    # 1. < 2 mm convergence on all 3 cargo tabs (standard, blue, red) WITH 0.030 rad upper soft-stop inset
    spec_l = spec_for("light", load_model("light"))
    u_lo_exp = np.maximum(spec_l.command_ranges[:5, 0], spec_l.hard_ranges[:5, 0]) + WBC_UPPER_INSET_RAD
    u_hi_exp = np.minimum(spec_l.command_ranges[:5, 1], spec_l.hard_ranges[:5, 1]) - WBC_UPPER_INSET_RAD
    for idx, kind in enumerate(KINDS):
        w = V3CPUCargoWorld(kind=kind, mass="light", pose=CargoPose(x=0.52, y=0.0, yaw=0.0))
        w.reset()
        tab_w = w.data.xpos[w.cargo.body] + w.data.xmat[w.cargo.body].reshape(3, 3) @ np.asarray(TAB_LOCAL_OFFSETS[idx])
        res = solve_beak_ee_ik(
            BeakEECommand(
                target_pos_xyz=tuple(tab_w.tolist()),
                target_pitch_rad=0.25,
                target_yaw_rad=0.0,
                beak_aperture_rad=-0.62,
                frame="world_stabilized",
                pinch_mode=True,
                payload_mass_kg=0.50,
            ),
            w.data.qpos,
            mass="light",
            ee_site="beak_tip",
        )
        assert res.beak_ee_err_m < 0.002, f"{kind} tab IK error {res.beak_ee_err_m*1000:.2f} mm >= 2 mm"
        assert WBC_COM_HEIGHT_RANGE[0] <= res.target_com_height <= WBC_COM_HEIGHT_RANGE[1]
        assert WBC_TORSO_PITCH_RANGE[0] <= res.target_torso_pitch <= WBC_TORSO_PITCH_RANGE[1]
        assert not res.reach_saturated
        assert np.all(res.upper_6dof[:5] >= u_lo_exp - 1e-5) and np.all(res.upper_6dof[:5] <= u_hi_exp + 1e-5)
        assert res.upper_6dof[V3_BEAK_AXIS] == pytest.approx(-0.62, abs=1e-5)

        # Also verify WbcCargoPlanner at standoff reaches floor tab < 80 mm with upper_inset = 0.030 rad
        planner = WbcCargoPlanner(kind)
        planner.phase = "REACH_PINCH"
        foot_mid = np.mean([w.data.xipos[b] for b in w.feet_ids], axis=0)[:2]
        cmd_p, ik_p = planner.step(
            qpos=w.data.qpos,
            torso_rot=w.data.xmat[w.torso_id].reshape(3, 3),
            torso_com=w.data.subtree_com[w.torso_id],
            foot_mid_xy=foot_mid,
            beak_tip_world=w.data.site_xpos[w.model.site("beak_tip").id],
            cargo_com=w.data.xipos[w.cargo.body],
            tab_world=tab_w,
            cargo_clr=0.0,
            cargo_mass_kg=float(w.cargo.weight / 9.81),
            zone_xy=np.array([0.8, 0.0]),
            dual_now=False,
            picked_up=False,
            place_done=False,
            mass="light",
        )
        assert ik_p is not None and ik_p.beak_ee_err_m < 0.080
        assert np.all(cmd_p[4:9] >= u_lo_exp - 1e-5) and np.all(cmd_p[4:9] <= u_hi_exp + 1e-5)

    # 2. Live torso bobbing compensation (+25 mm Z shift -> live beak_tip moves < 1 mm)
    w_std = V3CPUCargoWorld(kind="standard", mass="light")
    w_std.reset()
    q_base = w_std.data.qpos.copy()
    p_mid = (0.30, 0.04, 0.45)
    r0 = solve_beak_ee_ik(BeakEECommand(p_mid, target_pitch_rad=0.0, target_yaw_rad=0.0, beak_aperture_rad=0.0), q_base)
    q_bob = q_base.copy()
    q_bob[2] += 0.025
    r1 = solve_beak_ee_ik(BeakEECommand(p_mid, target_pitch_rad=0.0, target_yaw_rad=0.0, beak_aperture_rad=0.0), q_bob)
    assert r0.beak_ee_err_m < 0.001 and r1.beak_ee_err_m < 0.001
    assert float(np.linalg.norm(r0.beak_ee_pos_world - r1.beak_ee_pos_world)) < 0.001
    assert float(r0.upper_6dof[V3_BEAK_AXIS]) == 0.0  # quiet beak preserved

    # 3. Gravity feedforward increases cleanly with 0.50 kg beak payload
    r_pay = solve_beak_ee_ik(BeakEECommand(p_mid, target_pitch_rad=0.0, target_yaw_rad=0.0, payload_mass_kg=0.50), q_base)
    assert float(np.linalg.norm(r0.gravity_ff_rad[:5])) > 0.01
    assert float(np.linalg.norm(r_pay.gravity_ff_rad[:5])) > float(np.linalg.norm(r0.gravity_ff_rad[:5])) + 0.01

    # 4. KMP floor clearance clamping (non-pinch target below floor -> >= floor_z + 0.008 m)
    r_fl = solve_beak_ee_ik(BeakEECommand((0.46, 0.0, FLOOR_Z_BASE - 0.02), pinch_mode=False), q_base, floor_z=FLOOR_Z_BASE)
    assert r_fl.floor_clamped is True
    assert float(r_fl.beak_ee_pos_world[2]) >= FLOOR_Z_BASE + WBC_FLOOR_CLEARANCE_M - 0.002

    # 5. KMP reach saturation + support-polygon stability clamping
    r_far = solve_beak_ee_ik(BeakEECommand((1.15, 0.0, 0.30)), q_base)
    assert r_far.reach_saturated is True
    assert r_far.stability_clamped is True
    assert r_far.raw_target_err_m > 0.45

    q_edge = q_base.copy()
    q_edge[0] = 0.0  # normal
    m_in = compute_com_support_margin(np.array([0.04, 0.0]), np.array([0.048, -0.14]), np.array([0.048, 0.14]), 0.0)
    m_out = compute_com_support_margin(np.array([0.20, 0.0]), np.array([0.048, -0.14]), np.array([0.048, 0.14]), 0.0)
    assert m_in > 0.05 and m_out < 0.0


def test_v3_wbc_ppo_smoke_hparams_warmstart_and_eval_suites(tmp_path: Path) -> None:
    """Verify resolve_wbc_hparams, 2-update CPU PPO smoke + ONNX export, and Suite A + Suite B CPU eval smoke."""
    args_ws = wbc_train.build_parser().parse_args(["--init-weights", "walk_v3_s9/best_resume.pt"])
    hp_ws = wbc_train.resolve_wbc_hparams(args_ws)
    assert hp_ws["actor_scan_init_scale"] is None
    assert hp_ws["min_std"] == pytest.approx(0.015) and hp_ws["min_std"] >= V3_STD_HARD_MIN
    assert hp_ws["critic_warmup"] == 25
    assert hp_ws["init_std"] == pytest.approx(0.045)
    assert hp_ws["max_std"] == pytest.approx(0.050)
    assert hp_ws["lr"] == pytest.approx(1.0e-4)

    args_pol = wbc_train.build_parser().parse_args(["--stage", "polish", "--init-weights", "wbc_s2/best_resume.pt"])
    hp_pol = wbc_train.resolve_wbc_hparams(args_pol)
    assert hp_pol["init_std"] == pytest.approx(0.032)
    assert hp_pol["max_std"] == pytest.approx(0.038)
    assert hp_pol["lr"] == pytest.approx(7.0e-5)

    args_cap = wbc_train.build_parser().parse_args(["--init-std", "0.060", "--max-std", "0.042"])
    hp_cap = wbc_train.resolve_wbc_hparams(args_cap)
    assert hp_cap["max_std"] == pytest.approx(0.042)
    assert hp_cap["init_std"] == pytest.approx(0.042)

    args_fresh = wbc_train.build_parser().parse_args([])
    hp_fresh = wbc_train.resolve_wbc_hparams(args_fresh)
    assert hp_fresh["actor_scan_init_scale"] == pytest.approx(0.08)
    assert hp_fresh["critic_warmup"] == 0
    assert hp_fresh["init_std"] == pytest.approx(0.050)
    assert hp_fresh["max_std"] == pytest.approx(0.050)

    world = _FakeTerrainWorld(num_envs=8)
    task = V3LocoManipTask(world, episode_s=2.0, seed=31)
    out = tmp_path / "wbc_ppo_smoke"
    cfg = V3PPOConfig(
        total_updates=2,
        horizon=4,
        seed=31,
        device="cpu",
        skill="loco_manip",
        hidden_dims=(32, 32),
        init_std=0.11,
        min_std=0.015,
        max_std=0.25,
        actor_scan_init_scale=0.08,
        actor_scan_weight_decay=1e-4,
        freeze_actor_extero=False,
        use_symmetry=True,
        symmetry_mirror_loss_coeff=0.20,
        checkpoint_interval=2,
        export_interval=2,
        best_warmup_updates=1,
        watchdog_enabled=False,
        primary_metric_key="primary_metric_mean",
    )
    res = run_v3_ppo_loop(task, task.actions, out, cfg, symmetry_fn=loco_manip_symmetry_augment)
    assert res["last_update"] == 2
    onnx_p = out / "actor.onnx"
    assert onnx_p.is_file()
    rows = [json.loads(line) for line in (out / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(math.isfinite(float(r["losses"]["symmetry"])) for r in rows)

    # Cross-skill warm-start (e.g. 223-D locomotion critic -> 229-D WBC critic) preserves actor w0[:, 270:458] bit-exact
    # AND sanitizes previously unused cmd[10] (obs[266]) normalizer + w0[:, 266] so +0.60 rad pitch never shocks layer 0
    ckpt_src = out / "resume.pt"
    raw_ckpt = torch.load(ckpt_src, map_location="cpu", weights_only=False)
    actor_sd_orig = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in raw_ckpt["ppo"]["actor_state_dict"].items()}
    w0_key = next(k for k, v in actor_sd_orig.items() if k.endswith(".weight") and v.ndim == 2 and v.shape[1] == V3_OBS_DIM)
    w0_ext_orig = actor_sd_orig[w0_key][:, 270:458].clone()
    pitch_obs_idx = V3_COMMAND_SLICE.start + WBC_TORSO_PITCH_CMD_IDX
    actor_sd_orig["obs_normalizer._mean"][..., pitch_obs_idx] = 0.0
    actor_sd_orig["obs_normalizer._std"][..., pitch_obs_idx] = 2.5e-3
    actor_sd_orig["obs_normalizer._var"][..., pitch_obs_idx] = 6.25e-6
    actor_sd_orig[w0_key][:, pitch_obs_idx] = 0.5
    fake_loco_ckpt = tmp_path / "fake_loco_223.pt"
    torch.save(
        {
            "ppo": {
                "actor_state_dict": actor_sd_orig,
                "critic_state_dict": {"mlp.0.weight": torch.zeros((32, V3_OBS_DIM + 223))},
            }
        },
        fake_loco_ckpt,
    )
    staged_ws = wbc_train.prepare_wbc_init_weights(fake_loco_ckpt, tmp_path / "ws_stage")
    assert staged_ws != fake_loco_ckpt and staged_ws.is_file()
    staged_ckpt = torch.load(staged_ws, map_location="cpu", weights_only=False)
    assert staged_ckpt["sanitized_cmd10_pitch_slot"] is True
    assert float(staged_ckpt["actor_state_dict"]["obs_normalizer._std"][..., pitch_obs_idx].item()) == pytest.approx(0.30)
    assert float(staged_ckpt["actor_state_dict"][w0_key][:, pitch_obs_idx].abs().max().item()) == 0.0
    out_ws = tmp_path / "wbc_ppo_ws_smoke"
    cfg_ws = V3PPOConfig(
        total_updates=1,
        horizon=4,
        seed=33,
        device="cpu",
        skill="loco_manip",
        hidden_dims=(32, 32),
        init_std=0.06,
        min_std=0.015,
        max_std=0.16,
        actor_scan_init_scale=None,
        actor_scan_weight_decay=0.0,
        critic_warmup_updates=1,
        use_symmetry=True,
        symmetry_mirror_loss_coeff=0.20,
        checkpoint_interval=1,
        export_interval=1,
        best_warmup_updates=1,
        watchdog_enabled=False,
        primary_metric_key="primary_metric_mean",
    )
    run_v3_ppo_loop(task, task.actions, out_ws, cfg_ws, init_weights_path=staged_ws, symmetry_fn=loco_manip_symmetry_augment)
    ws_after = torch.load(out_ws / "resume.pt", map_location="cpu", weights_only=False)["ppo"]["actor_state_dict"]
    assert torch.equal(ws_after[w0_key][:, 270:458], w0_ext_orig), "Warm-start must preserve actor w0[:, 270:458] bit-exact"

    # Same-dim WBC checkpoint returns original path untouched
    assert wbc_train.prepare_wbc_init_weights(ckpt_src, tmp_path / "ws_same") == ckpt_src

    # Suite A smoke (stand deep squat + stricter Wave 5 locomotion traversal gates that reject stalled walkers)
    sc_a = (
        {
            "id": "smoke_squat_pitch",
            "kind": "deep_squat_pitch_sweep",
            "tile_id": "flat_micro",
            "mass": "light",
            "hot": False,
            "sensor_mode": "perceptive",
            "duration_s": 0.4,
            "payload_kg": 0.50,
            "lat_wrench_n": 2.0,
        },
        {
            "id": "smoke_walk_flat_gate",
            "kind": "payload_carry_walk",
            "tile_id": "flat_micro",
            "mass": "light",
            "hot": False,
            "sensor_mode": "perceptive",
            "duration_s": 0.4,
            "payload_kg": 0.50,
            "lat_wrench_n": 2.0,
        },
        {
            "id": "smoke_walk_slopes_gate",
            "kind": "payload_carry_walk",
            "tile_id": "slopes_multi",
            "mass": "heavy",
            "hot": False,
            "sensor_mode": "perceptive",
            "duration_s": 0.4,
            "payload_kg": 0.50,
            "lat_wrench_n": 2.0,
        },
        {
            "id": "smoke_bobbing_gate",
            "kind": "ik_bobbing_stabilization",
            "tile_id": "flat_micro",
            "mass": "light",
            "hot": False,
            "sensor_mode": "perceptive",
            "duration_s": 0.4,
            "payload_kg": 0.35,
            "lat_wrench_n": 1.0,
        },
    )
    sum_a = evaluate_wbc_balance_suite(onnx_p, out_json=tmp_path / "suite_a.json", scenarios=sc_a, workers=1, seed=9001)
    sum_a_repeat = evaluate_wbc_balance_suite(onnx_p, scenarios=sc_a[:1], workers=1, seed=9001)
    assert (tmp_path / "suite_a.json").is_file()
    assert sum_a["total_trials"] == 4
    assert sum_a["overall"]["beak_quiet_rate"] == 1.0
    # Deterministic zlib.crc32 seeding guarantees exact reproducible Suite A metrics
    assert sum_a["trials"][0]["height_rmse_m"] == pytest.approx(sum_a_repeat["trials"][0]["height_rmse_m"], abs=1e-9)
    assert sum_a["trials"][0]["pitch_rmse_rad"] == pytest.approx(sum_a_repeat["trials"][0]["pitch_rmse_rad"], abs=1e-9)
    # Stricter Suite A locomotion traversal gates MUST fail stalled/untrained walkers on all 3 walk kinds
    t_flat, t_slope, t_bob = sum_a["trials"][1], sum_a["trials"][2], sum_a["trials"][3]
    assert t_flat["min_traversal_m"] == pytest.approx(1.20)
    assert t_slope["min_traversal_m"] == pytest.approx(0.70)
    assert t_bob["min_traversal_m"] == pytest.approx(0.45)
    assert not t_flat["traversal_ok"] and not t_flat["functional_pass"]
    assert not t_slope["traversal_ok"] and not t_slope["functional_pass"]
    assert not t_bob["traversal_ok"] and not t_bob["functional_pass"]

    # Local terrain floor_z helper tracks elevated platforms accurately (not stuck at FLOOR_Z_BASE)
    w_elev = V3CPUTerrainWorld(tile_id="stairs_varied", mass="light", seed=17)
    q_top = w_elev.data.qpos.copy()
    q_top[0] = float(w_elev.tile.center_xy[0]) + 1.81
    q_top[1] = float(w_elev.tile.center_xy[1])
    q_top[2] = float(FLOOR_Z_BASE) + 0.35 + 0.016
    w_elev.reset(qpos=q_top)
    fz_elev = _local_floor_height_cpu(w_elev, w_elev.query_height_scan(extero_valid=1.0))
    assert fz_elev > FLOOR_Z_BASE + 0.25, f"Elevated stairs top floor_z must reflect +0.35 m platform, got {fz_elev}"

    # Suite B smoke (1 short 3-cargo integration trial: WbcCargoPlanner -> HiWET IK -> WBC ONNX)
    sum_b = evaluate_wbc_cargo_integration(
        onnx_p,
        out_json=tmp_path / "suite_b.json",
        kinds=("standard",),
        masses=("light",),
        thermals=(False,),
        sensor_modes=("perceptive",),
        trials_per_cell=1,
        workers=1,
        max_completion_s=0.4,
        stand_hold_s=0.2,
    )
    assert (tmp_path / "suite_b.json").is_file()
    assert sum_b["total_trials"] == 1
    assert sum_b["overall"]["beak_quiet_rate"] == 1.0


def test_v3_wbc_s3_omnidir_deep_squat_mid_spawns_std_cap_and_option_a_eval(tmp_path: Path) -> None:
    """Verify Wave 6 (loco_manip_wbc_v3_s3) omnidir sampling/rewards, tight deep-squat, mid-spawns, std cap, & Option A+A1."""
    # 1. Omnidirectional flat walk distribution (~30% bwd, ~25% strafe, ~25% yaw/combo, ~20% fwd) + ~70% tight deep_stand
    world_big = _FakeTerrainWorld(num_envs=512)
    task_big = V3LocoManipTask(world_big, episode_s=6.0, init_curr_level=1.0, seed=103)
    task_big.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("flat_micro")
    task_big._sample_command_segments(torch.ones(512, dtype=torch.bool))

    walk_m = ~task_big.in_stand
    assert int(walk_m.sum().item()) > 150
    vx_w = task_big.cmd_vel[walk_m, 0]
    vy_w = task_big.cmd_vel[walk_m, 1]
    wz_w = task_big.cmd_vel[walk_m, 2]
    bwd_pure = (vx_w < -0.05) & (vy_w.abs() < 1e-4) & (wz_w.abs() < 1e-4)
    strafe_pure = (vx_w.abs() < 1e-4) & (vy_w.abs() > 0.05) & (wz_w.abs() < 1e-4)
    yaw_any = wz_w.abs() > 0.05
    fwd_pure = (vx_w > 0.10) & (vy_w.abs() < 1e-4) & (wz_w.abs() < 1e-4)
    assert 0.14 <= float(bwd_pure.float().mean().item()) <= 0.32
    assert 0.10 <= float(strafe_pure.float().mean().item()) <= 0.28
    assert 0.15 <= float(yaw_any.float().mean().item()) <= 0.36
    assert 0.25 <= float(fwd_pure.float().mean().item()) <= 0.45

    deep_m = task_big.is_floor_reach
    assert int(deep_m.sum().item()) > 80
    tight_m = (task_big.cmd_height_target[deep_m] <= 0.196) & (task_big.cmd_pitch_target[deep_m] >= 0.599)
    assert 0.68 <= float(tight_m.float().mean().item()) <= 0.92
    sweet_m = (task_big.cmd_height_target[deep_m] <= 0.193) & (task_big.cmd_pitch_target[deep_m] >= 0.919)
    assert 0.40 <= float(sweet_m.float().mean().item()) <= 0.72

    # 2. Strictly positive omnidirectional reward dominance (bwd, strafe, pure yaw turn + anti-drift) & hip yaw/roll cushion
    world = _FakeTerrainWorld(num_envs=8)
    task = V3LocoManipTask(world, episode_s=6.0, init_curr_level=1.0, seed=41)
    task.reset(torch.ones(8, dtype=torch.bool))
    task.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("flat_micro")
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = task.base_qpos_by_mass[task.env_mass_id, 2]
    world.torso_com[:, :2] = 0.0
    world.foot_pos[:, :, 0] = 0.0
    world.torso_rot[:] = torch.eye(3).unsqueeze(0).expand(8, 3, 3)
    world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
    task.prev_com.copy_(world.torso_com)
    task.com_xy_hist[:] = 0.0
    world.thermal[:] = 0.0
    task.in_stand[:] = False
    task.is_floor_reach[:] = False
    task.cmd_height_target[:] = WBC_NOMINAL_COM_H
    task.cmd_pitch_target[:] = 0.0
    task.upper_base[:] = 0.0
    task.upper_amp[:] = 0.0
    zero_act = torch.zeros((8, V3_N_JOINTS))

    def _eval_vel(vx_c: float, vy_c: float, vyaw_c: float, vx_a: float, vy_a: float, wz_a: float) -> float:
        snap = task.snapshot()
        task.cmd_vel[:, 0] = vx_c
        task.cmd_vel[:, 1] = vy_c
        task.cmd_vel[:, 2] = vyaw_c
        task._refresh_command()
        task.age[:] = 12
        task.seg_steps[:] = 12
        disp_dt = 10.0 * V3_POLICY_DT
        task.com_xy_hist[:, 0, 0] = world.torso_com[:, 0] - vx_a * disp_dt
        task.com_xy_hist[:, 0, 1] = world.torso_com[:, 1] - vy_a * disp_dt
        task.prev_com[:, 0] = world.torso_com[:, 0] - vx_a * V3_POLICY_DT
        task.prev_com[:, 1] = world.torso_com[:, 1] - vy_a * V3_POLICY_DT
        task.filtered_vel[:, 0] = vx_a
        task.filtered_vel[:, 1] = vy_a
        task.filtered_vel[:, 2] = wz_a
        world.qvel[:] = 0.0
        world.qvel[:, 0] = vx_a
        world.qvel[:, 1] = vy_a
        world.qvel[:, 5] = wz_a
        _, _, rew, _, _, _ = task.step(zero_act)
        val = float(rew[0].item())
        task.restore(snap)
        return val

    assert _eval_vel(-0.25, 0.0, 0.0, -0.25, 0.0, 0.0) > _eval_vel(-0.25, 0.0, 0.0, 0.0, 0.0, 0.0) + 2.0
    assert _eval_vel(-0.25, 0.0, 0.0, 0.0, 0.0, 0.0) > _eval_vel(-0.25, 0.0, 0.0, 0.25, 0.0, 0.0) + 0.5
    assert _eval_vel(0.0, 0.20, 0.0, 0.0, 0.20, 0.0) > _eval_vel(0.0, 0.20, 0.0, 0.0, 0.0, 0.0) + 2.0
    assert _eval_vel(0.0, 0.20, 0.0, 0.0, 0.0, 0.0) > _eval_vel(0.0, 0.20, 0.0, 0.0, -0.20, 0.0) + 0.5
    r_yaw_clean = _eval_vel(0.0, 0.0, 0.60, 0.0, 0.0, 0.60)
    r_yaw_drift = _eval_vel(0.0, 0.0, 0.60, 0.30, 0.0, 0.60)
    r_yaw_stall = _eval_vel(0.0, 0.0, 0.60, 0.0, 0.0, 0.0)
    r_yaw_wrong = _eval_vel(0.0, 0.0, 0.60, 0.0, 0.0, -0.23)
    assert r_yaw_clean > r_yaw_drift + 0.20
    assert r_yaw_clean > r_yaw_stall + 2.0
    assert r_yaw_stall > r_yaw_wrong + 0.4

    # Hip yaw/roll soft cushion fires near hard stop on HIP_YAW_ROLL_IDX=(6,7,12,13)
    snap_hip = task.snapshot()
    task.in_stand[:] = True
    task.cmd_vel[:] = 0.0
    task._refresh_command()
    world.qvel[:] = 0.0
    _, _, rew_hip_ok, _, _, _ = task.step(zero_act)
    task.restore(snap_hip)
    task.in_stand[:] = True
    task.cmd_vel[:] = 0.0
    task._refresh_command()
    world.qvel[:] = 0.0
    q_edge = task.center.clone()
    for j in HIP_YAW_ROLL_IDX:
        q_edge[j] = float(task.hard_hi[j].item()) - 0.002
    enc_edge = task.actions.encode(q_edge).unsqueeze(0).expand(8, -1)
    task.previous[:] = enc_edge
    task.history[:, -1, 42:60] = enc_edge
    task.last_target[:] = q_edge.unsqueeze(0).expand(8, -1)
    raw_edge = torch.zeros((8, V3_N_JOINTS))
    for j in HIP_YAW_ROLL_IDX:
        raw_edge[:, j] = 1.0
    _, _, rew_hip_bad, _, _, _ = task.step(raw_edge)
    assert float((rew_hip_ok[0] - rew_hip_bad[0]).item()) > 1.0

    # 3. Mid-obstacle spawns validated on real CPU MuJoCo while TILE_SPAWN_SPECS[tile][0] remains invariant
    expected_mid_tiles = ("slopes_multi", "stairs_varied", "curbs_dropoffs", "overhangs", "rough_cobbles", "friction_compliance")
    assert set(WBC_MID_OBSTACLE_SPAWN_SPECS.keys()) == set(expected_mid_tiles)
    assert TILE_SPAWN_SPECS["slopes_multi"][0] == (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.25, 0.08)
    assert TILE_SPAWN_SPECS["stairs_varied"][0] == (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.06)
    assert TILE_SPAWN_SPECS["overhangs"][0] == (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.06)
    for tile_id in expected_mid_tiles:
        lx, ly, lz, lyaw, _jyaw, _jxy = WBC_MID_OBSTACLE_SPAWN_SPECS[tile_id][-1]
        w_real = V3CPUTerrainWorld(tile_id=tile_id, mass="heavy", hot=False, seed=17)
        q_b = preserve_footprint(w_real.spec, "heavy", resting_center(w_real.spec, WBC_KNEE_BEND))
        q = q_b.copy()
        q[0] = float(w_real.tile.center_xy[0]) + lx
        q[1] = float(w_real.tile.center_xy[1]) + ly
        q[2] = lz + (float(q_b[2]) - float(FLOOR_Z_BASE))
        q[3], q[4], q[5], q[6] = math.cos(0.5 * lyaw), 0.0, 0.0, math.sin(0.5 * lyaw)
        w_real.reset(qpos=q)
        out0 = w_real.step(q[w_real.spec.qpos_adr].astype(np.float32))
        assert float(out0["self_penetration_min_m"]) >= -1e-6
        assert float(np.max(out0["head_beak_substeps_n"])) < 1.0
        assert float(out0["torso_rot"][2, 2]) > 0.98

    # 4. Warm-start max_std=0.050 clamps inflated source std (e.g. 0.08 -> <= 0.050)
    out_hi = tmp_path / "wbc_hi_std"
    run_v3_ppo_loop(
        task,
        task.actions,
        out_hi,
        V3PPOConfig(
            total_updates=1,
            horizon=4,
            seed=7,
            device="cpu",
            skill="loco_manip",
            hidden_dims=(32, 32),
            init_std=0.08,
            min_std=0.015,
            max_std=0.10,
            actor_scan_init_scale=0.08,
            use_symmetry=True,
            checkpoint_interval=1,
            export_interval=1,
            watchdog_enabled=False,
        ),
        symmetry_fn=loco_manip_symmetry_augment,
    )
    out_cap = tmp_path / "wbc_cap_std"
    run_v3_ppo_loop(
        task,
        task.actions,
        out_cap,
        V3PPOConfig(
            total_updates=1,
            horizon=4,
            seed=8,
            device="cpu",
            skill="loco_manip",
            hidden_dims=(32, 32),
            init_std=0.045,
            min_std=0.015,
            max_std=0.050,
            actor_scan_init_scale=None,
            critic_warmup_updates=1,
            use_symmetry=True,
            checkpoint_interval=1,
            export_interval=1,
            watchdog_enabled=False,
        ),
        init_weights_path=out_hi / "resume.pt",
        symmetry_fn=loco_manip_symmetry_augment,
    )
    cap_sd = torch.load(out_cap / "resume.pt", map_location="cpu", weights_only=False)["ppo"]["actor_state_dict"]
    std_k = next(k for k in cap_sd if "log_std" in k or k == "std")
    std_v = torch.exp(cap_sd[std_k]) if "log_std" in std_k else cap_sd[std_k]
    assert float(std_v.max().item()) <= 0.050 + 1e-6

    # 5. Option (A)+(A1) quintic smoothstep open/close continuity & strict 0.50 kg bench invariants
    assert _smoothstep_open(0.0, 0.2, 0.4, -0.45) == 0.0
    assert _smoothstep_open(0.4, 0.2, 0.4, -0.45) == pytest.approx(-0.225, abs=1e-6)
    assert _smoothstep_open(0.6, 0.2, 0.4, -0.45) == pytest.approx(-0.45, abs=1e-6)
    assert _smoothstep_close(6.4, 6.5, 1.0, -0.45) == pytest.approx(-0.45, abs=1e-6)
    assert _smoothstep_close(7.0, 6.5, 1.0, -0.45) == pytest.approx(-0.225, abs=1e-6)
    assert _smoothstep_close(7.5, 6.5, 1.0, -0.45) == 0.0
    assert BALANCE_BENCH_SCENARIOS[0]["payload_kg"] == pytest.approx(0.50)
    assert BALANCE_BENCH_SCENARIOS[1]["payload_kg"] == pytest.approx(0.50)
    assert BALANCE_BENCH_SCENARIOS[1]["hot"] is True


def test_v3_wbc_s4_wave7_grip_slow_close_assist_knee_barrier_and_cargo_dr() -> None:
    """Verify Wave 7 (loco_manip_wbc_v3_s4): grip IK <3 mm, Sai_001 slow close, opt-in 1.5 N assist, 0.06 rad knee barrier, cargo DR."""
    # 1. Default ee_site='grip', standoff_r in [0.43, 0.47], and <3 mm grip reach across all 3 cargo tabs
    planner_std = WbcCargoPlanner("standard")
    assert planner_std.ee_site == "grip"
    assert 0.43 <= planner_std.standoff_r <= 0.47
    assert 0.50 <= planner_std.close_ticks_total * V3_POLICY_DT <= 0.80
    assert WBC_COM_HEIGHT_RANGE == (0.160, 0.340)
    assert WBC_TORSO_PITCH_RANGE == (-0.10, 1.10)

    for k_idx, kind in enumerate(KINDS):
        w = V3CPUCargoWorld(kind=kind, mass="light", pose=CargoPose(x=0.45, y=0.0, yaw=0.0))
        w.reset()
        fm = 0.5 * (w.data.site_xpos[w.model.site("right_foot_center").id] + w.data.site_xpos[w.model.site("left_foot_center").id])
        tab_w0 = w.data.xpos[w.cargo.body] + w.data.xmat[w.cargo.body].reshape(3, 3) @ np.asarray(TAB_LOCAL_OFFSETS[k_idx])
        tgt = (
            float(fm[0] + planner_std.standoff_r - 0.031),
            float(fm[1]),
            float(max(float(tab_w0[2]) + 0.020, float(FLOOR_Z_BASE) + 0.029)),
        )
        res = solve_beak_ee_ik(
            BeakEECommand(tgt, target_pitch_rad=0.35, target_yaw_rad=0.0, beak_aperture_rad=-0.38, pinch_mode=True),
            w.data.qpos,
            mass="light",
            floor_z=FLOOR_Z_BASE,
        )
        assert res.beak_ee_err_m < 0.003, f"{kind} grip IK err {res.beak_ee_err_m*1000:.2f} mm >= 3 mm"

    # 2. Sai_001-style bilateral contact-gated slow close: smooth 0.60 s ramp, pauses lift until dual_now verified
    w_c = V3CPUCargoWorld(kind="standard", mass="light", pose=CargoPose(x=0.48, y=0.0, yaw=0.0))
    w_c.reset()
    tab_w = w_c.data.xpos[w_c.cargo.body] + w_c.data.xmat[w_c.cargo.body].reshape(3, 3) @ np.asarray(TAB_LOCAL_OFFSETS[0])
    foot_mid = np.mean([w_c.data.xipos[b] for b in w_c.feet_ids], axis=0)[:2]
    planner = WbcCargoPlanner("standard")
    planner.phase = "REACH_PINCH"
    planner.reach_ticks = 79  # enter pinch close ramp immediately on tick 1
    aps: list[float] = []
    for _ in range(planner.close_ticks_total):
        cmd_p, _ = planner.step(
            qpos=w_c.data.qpos,
            torso_rot=w_c.data.xmat[w_c.torso_id].reshape(3, 3),
            torso_com=w_c.data.subtree_com[w_c.torso_id],
            foot_mid_xy=foot_mid,
            beak_tip_world=w_c.data.site_xpos[w_c.model.site("beak_tip").id],
            grip_world=tab_w.copy(),
            cargo_com=w_c.data.xipos[w_c.cargo.body],
            tab_world=tab_w,
            cargo_clr=0.0,
            cargo_mass_kg=0.10,
            zone_xy=np.array([0.8, 0.0]),
            dual_now=False,
            picked_up=False,
            place_done=False,
            mass="light",
        )
        aps.append(float(cmd_p[V3_BEAK_CMD_IDX]))
        assert planner.phase == "REACH_PINCH"  # NEVER lifts without bilateral pad contact!
    assert aps[0] < -0.35 and aps[len(aps) // 2] > -0.25 and aps[-1] == pytest.approx(planner.close_aperture, abs=1e-4)
    assert all(aps[i + 1] >= aps[i] - 1e-6 for i in range(len(aps) - 1))

    # After 3 consecutive verified dual_now ticks, planner transitions to LIFT_HOLD
    for _ in range(planner.dual_confirm_ticks):
        planner.step(
            qpos=w_c.data.qpos,
            torso_rot=w_c.data.xmat[w_c.torso_id].reshape(3, 3),
            torso_com=w_c.data.subtree_com[w_c.torso_id],
            foot_mid_xy=foot_mid,
            beak_tip_world=w_c.data.site_xpos[w_c.model.site("beak_tip").id],
            grip_world=tab_w.copy(),
            cargo_com=w_c.data.xipos[w_c.cargo.body],
            tab_world=tab_w,
            cargo_clr=0.0,
            cargo_mass_kg=0.10,
            zone_xy=np.array([0.8, 0.0]),
            dual_now=True,
            picked_up=False,
            place_done=False,
            mass="light",
        )
    assert planner.phase == "LIFT_HOLD" and planner.lift_latched is True

    # 3. Opt-in 1.5 N contact-gated breakaway assist: strictly gated on dual_now, phase, jaw distance, <=1.5 N, Newton's 3rd law
    grip_id = int(w_c.model.site("grip").id)
    head_id = int(w_c.model.body("head_roll").id)
    g_pos = w_c.data.site_xpos[grip_id].copy()
    tab_inside = g_pos - np.array([0.025, 0.0, 0.015])
    tab_far = g_pos - np.array([0.10, 0.0, 0.0])
    assert _compute_breakaway_assist_wrench(w_c, grip_site_id=grip_id, head_body_id=head_id, tab_world=tab_inside, dual_now=False, phase="LIFT_HOLD") is None
    assert _compute_breakaway_assist_wrench(w_c, grip_site_id=grip_id, head_body_id=head_id, tab_world=tab_inside, dual_now=True, phase="APPROACH") is None
    assert _compute_breakaway_assist_wrench(w_c, grip_site_id=grip_id, head_body_id=head_id, tab_world=tab_inside, dual_now=True, phase="LOWER_RELEASE") is None
    assert _compute_breakaway_assist_wrench(w_c, grip_site_id=grip_id, head_body_id=head_id, tab_world=tab_far, dual_now=True, phase="LIFT_HOLD") is None
    wr = _compute_breakaway_assist_wrench(w_c, grip_site_id=grip_id, head_body_id=head_id, tab_world=tab_inside, dual_now=True, phase="LIFT_HOLD")
    assert wr is not None
    f_c = wr[w_c.cargo.body, :3]
    f_h = wr[head_id, :3]
    assert float(np.linalg.norm(f_c)) <= 1.5 + 1e-6
    assert np.allclose(f_c + f_h, 0.0, atol=1e-9)

    # 4. 0.060 rad soft knee-FLEXION ROM barrier before +-1.99 rad + straight-bwd anti-spin + 10..150 g cargo DR + --arch
    world = _FakeTerrainWorld(num_envs=8)
    task = V3LocoManipTask(world, episode_s=6.0, init_curr_level=1.0, seed=55)
    task.reset(torch.ones(8, dtype=torch.bool))
    task.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("flat_micro")
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = task.base_qpos_by_mass[task.env_mass_id, 2]
    world.torso_com[:, :2] = 0.0
    world.foot_pos[:, :, 0] = 0.0
    world.torso_rot[:] = torch.eye(3).unsqueeze(0).expand(8, 3, 3)
    world.raw_height_scan[:] = (FLOOR_Z_BASE - world.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
    task.prev_com.copy_(world.torso_com)
    task.com_xy_hist[:] = 0.0
    world.thermal[:] = 0.0
    task.in_stand[:] = True
    task.cmd_vel[:] = 0.0
    task._refresh_command()
    world.qvel[:] = 0.0
    zero_act = torch.zeros((8, V3_N_JOINTS))

    def _step_at_knee(k_val: float) -> float:
        snap = task.snapshot()
        qpos_bk = world.qpos.clone()
        q_k = task.center.clone()
        q_k[9] = k_val
        q_k[15] = -k_val
        enc_k = task.actions.encode(q_k).unsqueeze(0).expand(8, -1)
        task.previous[:] = enc_k
        task.history[:, -1, 42:60] = enc_k
        task.last_target[:] = q_k.unsqueeze(0).expand(8, -1)
        world.qpos[:, task.qadr[9]] = k_val
        world.qpos[:, task.qadr[15]] = -k_val
        # Raw action keeping knees at k_val
        raw_k = torch.zeros((8, V3_N_JOINTS))
        raw_k[:, 9] = (k_val - float(task.center[9].item())) / max(1e-6, float(task.actions.scale[9].item()))
        raw_k[:, 15] = (-k_val - float(task.center[15].item())) / max(1e-6, float(task.actions.scale[15].item()))
        _, _, rew, _, _, _ = task.step(raw_k)
        val = float(rew[0].item())
        world.qpos.copy_(qpos_bk)
        task.restore(snap)
        return val

    r_knee_safe = _step_at_knee(1.88)
    r_knee_barrier = _step_at_knee(1.975)  # 0.015 rad inside 1.99 -> fires 0.060 rad flexion barrier strongly
    assert r_knee_safe - r_knee_barrier > 2.0, f"0.060 rad knee flexion barrier too weak: {r_knee_safe - r_knee_barrier:.2f}"

    # Straight backward walk penalizes spinning cheat (wz != 0 when cmd_wz == 0)
    task.in_stand[:] = False
    task.cmd_vel[:, 0] = -0.25
    task.cmd_vel[:, 1] = 0.0
    task.cmd_vel[:, 2] = 0.0
    task.cmd_height[:] = WBC_NOMINAL_COM_H
    task.cmd_height_target[:] = WBC_NOMINAL_COM_H
    task.cmd_pitch[:] = 0.0
    task.cmd_pitch_target[:] = 0.0
    task._refresh_command()
    task.age[:] = 12
    task.seg_steps[:] = 12
    snap_b = task.snapshot()
    qpos_b = world.qpos.clone()
    world.qvel[:] = 0.0
    world.qvel[:, 0] = -0.25
    task.filtered_vel[:] = torch.tensor([-0.25, 0.0, 0.0])
    task.com_xy_hist[:, 0, 0] = world.torso_com[:, 0] + 0.25 * 10.0 * V3_POLICY_DT
    _, _, r_bwd_straight, _, _, _ = task.step(zero_act)
    world.qpos.copy_(qpos_b)
    task.restore(snap_b)
    world.qvel[:] = 0.0
    world.qvel[:, 0] = -0.25
    world.qvel[:, 5] = 1.0
    task.filtered_vel[:] = torch.tensor([-0.25, 0.0, 1.0])
    task.com_xy_hist[:, 0, 0] = world.torso_com[:, 0] + 0.25 * 10.0 * V3_POLICY_DT
    _, _, r_bwd_spin, _, _, _ = task.step(zero_act)
    assert float((r_bwd_straight[0] - r_bwd_spin[0]).item()) > 1.5

    # Bimodal 10..150 g mouth-carried payload DR representation
    w512 = _FakeTerrainWorld(num_envs=512)
    t512 = V3LocoManipTask(w512, episode_s=6.0, init_curr_level=1.0, seed=67)
    t512._sample_falcon_wrench(torch.arange(512))
    pay_n = t512.falcon_payload_n
    cargo_band_frac = float(((pay_n >= 0.09) & (pay_n <= 1.51)).float().mean().item())
    heavy_band_frac = float((pay_n > 1.51).float().mean().item())
    assert 0.25 <= cargo_band_frac <= 0.55, f"Expected ~38% 10..150 g cargo DR share, got {cargo_band_frac:.2f}"
    assert 0.30 <= heavy_band_frac <= 0.65, f"Expected ~47% heavy FALCON DR share, got {heavy_band_frac:.2f}"

    # train.py supports optional --arch perceptive_conv2d cleanly with actor_scan_init_scale=None
    hp_conv = wbc_train.resolve_wbc_hparams(wbc_train.build_parser().parse_args(["--arch", "perceptive_conv2d"]))
    assert hp_conv["actor_scan_init_scale"] is None


def test_v3_wbc_s5_calibrated_ik_tp110_deadzone_stall_and_straddle() -> None:
    """Verify Wave 8/9 (s5): calibrated virtual-torso IK tp<=1.10, fwd deadzone stall penalty, deep pitch [0.60,1.10], & straddle planner."""
    # 1. Calibrated virtual_torso_xipos_offsets analytical derivatives & <3 mm floor-straddle IK across light/heavy
    for mass in ("light", "heavy"):
        for tp in (-0.10, 0.0, 0.45, 0.85, 1.05, 1.10):
            xb, zo, dxb, dzo = virtual_torso_xipos_offsets(tp, mass)
            xb_p, zo_p, _, _ = virtual_torso_xipos_offsets(tp + 1e-5, mass)
            xb_m, zo_m, _, _ = virtual_torso_xipos_offsets(tp - 1e-5, mass)
            assert dxb == pytest.approx((xb_p - xb_m) / 2e-5, abs=1e-5)
            assert dzo == pytest.approx((zo_p - zo_m) / 2e-5, abs=1e-5)
            assert -0.08 < xb < 0.02 and 0.01 < zo < 0.09

        for k_idx, kind in enumerate(KINDS):
            w = V3CPUCargoWorld(kind=kind, mass=mass, pose=CargoPose(x=0.48, y=0.0, yaw=0.0))
            w.reset()
            fm = 0.5 * (
                w.data.site_xpos[w.model.site("right_foot_center").id]
                + w.data.site_xpos[w.model.site("left_foot_center").id]
            )
            res = solve_beak_ee_ik(
                BeakEECommand(
                    (float(fm[0] + 0.425), float(fm[1]), float(FLOOR_Z_BASE + 0.032)),
                    target_pitch_rad=0.35,
                    target_yaw_rad=0.0,
                    beak_aperture_rad=-0.26,
                    pinch_mode=True,
                ),
                w.data.qpos,
                mass=mass,
                floor_z=FLOOR_Z_BASE,
                ee_site="grip",
            )
            assert res.beak_ee_err_m < 0.003, f"{mass}/{kind} floor-straddle IK err {res.beak_ee_err_m*1000:.2f} mm"
            assert 0.178 <= res.target_com_height <= 0.210
            assert 0.85 <= res.target_torso_pitch <= 1.06

    # 2. Forward crawl deadzone (#436.1): >=70% of flat fwd commands in [0.16, 0.38] m/s, stalled at cmd_vx=0.25 earns <0
    w512 = _FakeTerrainWorld(num_envs=512)
    t512 = V3LocoManipTask(w512, episode_s=6.0, init_curr_level=1.0, seed=105)
    t512.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("flat_micro")
    t512._sample_command_segments(torch.ones(512, dtype=torch.bool))
    walk_m = ~t512.in_stand
    fwd_m = walk_m & (t512.cmd_vel[:, 0] > 0.10) & (t512.cmd_vel[:, 1].abs() < 1e-4) & (t512.cmd_vel[:, 2].abs() < 1e-4)
    assert int(fwd_m.sum().item()) > 40
    in_crawl = (t512.cmd_vel[fwd_m, 0] >= 0.16) & (t512.cmd_vel[fwd_m, 0] <= 0.38)
    assert float(in_crawl.float().mean().item()) >= 0.70

    # Deep-stand steep pitch (>0.85 rad) uses floor-safe horizontal upper-body poses (u3 <= -1.30, u1 >= 0.50)
    steep_m = t512.is_floor_reach & (t512.cmd_pitch_target > 0.85)
    assert int(steep_m.sum().item()) > 40
    assert float(t512.upper_base[steep_m, 1].min().item()) >= 0.50
    assert float(t512.upper_base[steep_m, 3].max().item()) <= -1.30
    assert float(t512.upper_amp[steep_m, 3].max().item()) <= 0.14

    # Stalled env at cmd_vx=0.25, seg_steps=40 earns strictly negative reward vs >+10 gap when moving
    w8 = _FakeTerrainWorld(num_envs=8)
    t8 = V3LocoManipTask(w8, episode_s=6.0, init_curr_level=1.0, seed=43)
    t8.reset(torch.ones(8, dtype=torch.bool))
    t8.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("flat_micro")
    w8.qpos[:, :2] = 0.0
    w8.qpos[:, 2] = t8.base_qpos_by_mass[t8.env_mass_id, 2]
    w8.torso_com[:, :2] = 0.0
    w8.foot_pos[:, :, 0] = 0.0
    w8.torso_rot[:] = torch.eye(3).unsqueeze(0).expand(8, 3, 3)
    w8.raw_height_scan[:] = (FLOOR_Z_BASE - w8.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
    t8.prev_com.copy_(w8.torso_com)
    t8.com_xy_hist[:] = 0.0
    w8.thermal[:] = 0.0
    t8.in_stand[:] = False
    t8.is_floor_reach[:] = False
    t8.cmd_height_target[:] = WBC_NOMINAL_COM_H
    t8.cmd_pitch_target[:] = 0.0
    t8.upper_base[:] = 0.0
    t8.upper_amp[:] = 0.0
    zero_act = torch.zeros((8, V3_N_JOINTS))

    def _eval_crawl(vx_a: float) -> float:
        snap = t8.snapshot()
        t8.cmd_vel[:, 0] = 0.25
        t8.cmd_vel[:, 1] = 0.0
        t8.cmd_vel[:, 2] = 0.0
        t8._refresh_command()
        t8.age[:] = 40
        t8.seg_steps[:] = 40
        t8.com_xy_hist[:, 0, 0] = w8.torso_com[:, 0] - vx_a * 10.0 * V3_POLICY_DT
        t8.prev_com[:, 0] = w8.torso_com[:, 0] - vx_a * V3_POLICY_DT
        t8.filtered_vel[:, 0] = vx_a
        t8.filtered_vel[:, 1:] = 0.0
        w8.qvel[:] = 0.0
        w8.qvel[:, 0] = vx_a
        _, _, rew, _, _, _ = t8.step(zero_act)
        val = float(rew[0].item())
        t8.restore(snap)
        return val

    r_move = _eval_crawl(0.25)
    r_stall = _eval_crawl(0.0)
    assert r_move > 5.0 and r_stall < 0.0 and (r_move - r_stall) > 10.0

    # 3. WbcCargoPlanner (#436.2 + #438.3): APPROACH vx cap, tightened at_standoff, hysteresis, closed pre-pose, LIFT_HOLD hysteresis
    w_p = V3CPUCargoWorld(kind="blue", mass="light", pose=CargoPose(x=0.60, y=0.0, yaw=0.0))
    w_p.reset()
    fm_p = np.mean([w_p.data.xipos[b] for b in w_p.feet_ids], axis=0)[:2]
    pl = WbcCargoPlanner("blue")
    assert pl.open_aperture == pytest.approx(-0.26)
    assert pl.close_aperture == pytest.approx(-0.015)

    def _step_pl(tab_x_rel: float, *, dy: float = 0.0, dual_now: bool = False) -> np.ndarray:
        tab_pt = np.array([float(fm_p[0] + tab_x_rel), float(fm_p[1] + dy), float(FLOOR_Z_BASE + 0.008)])
        cmd_out, _ = pl.step(
            qpos=w_p.data.qpos,
            torso_rot=np.eye(3, dtype=np.float64),
            torso_com=w_p.data.subtree_com[w_p.torso_id],
            foot_mid_xy=fm_p,
            beak_tip_world=w_p.data.site_xpos[w_p.model.site("beak_tip").id],
            grip_world=w_p.data.site_xpos[w_p.model.site("grip").id],
            cargo_com=tab_pt,
            tab_world=tab_pt,
            cargo_clr=0.0,
            cargo_mass_kg=0.012,
            zone_xy=np.array([0.8, 0.35]),
            dual_now=dual_now,
            picked_up=False,
            place_done=False,
            mass="light",
        )
        return cmd_out

    # Far target -> stays in APPROACH with vx capped <= 0.38; reverse target -> vx >= -0.26
    c_far = _step_pl(pl.standoff_r + 0.80)
    assert pl.phase == "APPROACH" and 0.30 <= float(c_far[0]) <= 0.38 + 1e-6
    c_near = _step_pl(pl.standoff_r - 0.35)
    assert pl.phase == "APPROACH" and -0.26 - 1e-6 <= float(c_near[0]) <= -0.20
    # 5 cm outside standoff does NOT enter DESCEND_ALIGN (tightened 0.035 m gate)
    _step_pl(pl.standoff_r + 0.05)
    assert pl.phase == "APPROACH"
    # Inside 0.035 m after walking enters STOP_SETTLE (15 ticks = 0.30 s upright brake), then DESCEND_ALIGN (beak == 0.0)
    c_stop = _step_pl(pl.standoff_r + 0.01)
    assert pl.phase == "STOP_SETTLE" and float(c_stop[0]) == 0.0 and float(c_stop[11]) == 1.0 and float(c_stop[V3_BEAK_CMD_IDX]) == 0.0
    for _ in range(pl.stop_settle_ticks):
        c_desc = _step_pl(pl.standoff_r + 0.01)
    assert pl.phase == "DESCEND_ALIGN" and float(c_desc[V3_BEAK_CMD_IDX]) == 0.0
    # Hysteresis: +0.07 m drift stays in DESCEND_ALIGN; +0.14 m retreats to APPROACH
    _step_pl(pl.standoff_r + 0.07)
    assert pl.phase == "DESCEND_ALIGN"
    _step_pl(pl.standoff_r + 0.14)
    assert pl.phase == "APPROACH"

    # LIFT_HOLD hysteresis: transient dual_now=False (< 15 ticks) preserves LIFT_HOLD; >= 15 ticks drops to REACH_PINCH
    pl.phase = "REACH_PINCH"
    pl.reach_ticks = 80
    pl.pinch_ticks = pl.close_ticks_total
    for _ in range(pl.dual_confirm_ticks):
        _step_pl(pl.standoff_r, dual_now=True)
    assert pl.phase == "LIFT_HOLD" and pl.lift_latched is True
    for _ in range(14):
        _step_pl(pl.standoff_r, dual_now=False)
    assert pl.phase == "LIFT_HOLD" and pl.lift_latched is True
    _step_pl(pl.standoff_r, dual_now=False)
    assert pl.phase == "REACH_PINCH" and pl.lift_latched is False


def test_v3_wbc_s6_deep_bow_precision_flat_hover_stop_settle_upright_carry_and_lvl_metric() -> None:
    """Verify Wave 10 (s6 #471): deep-bow pitch/torso_dx precision, lvl<0.90 primary_metric scaling, flat close-hover IK, & WbcCargoPlanner fixes."""
    # 1. task.py: deep_stand (cmd_pitch > 0.85) precision gradient + primary_metric curr_level scaling
    w8 = _FakeTerrainWorld(num_envs=8)
    t8 = V3LocoManipTask(w8, episode_s=6.0, init_curr_level=1.0, seed=106)
    t8.reset(torch.ones(8, dtype=torch.bool))
    t8.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("flat_micro")
    w8.raw_height_scan[:] = (FLOOR_Z_BASE - 0.184)
    w8.thermal[:] = 0.0
    w8.qvel[:] = 0.0
    t8.in_stand[:] = True
    t8.is_floor_reach[:] = True
    t8.cmd_vel[:] = 0.0
    t8.cmd_height[:] = 0.184
    t8.cmd_height_target[:] = 0.184
    t8.cmd_pitch[:] = 1.04
    t8.cmd_pitch_target[:] = 1.04
    t8.upper_base[:] = torch.tensor([0.0, 0.78, 0.02, -1.46, 0.0, 0.0])
    t8.upper_amp[:] = 0.0
    t8._refresh_command()
    zero_act = torch.zeros((8, V3_N_JOINTS))

    def _eval_bow(act_h: float, act_p: float, torso_dx_m: float, curr_lvl: float = 1.0) -> tuple[float, float]:
        snap = t8.snapshot()
        qpos_bk = w8.qpos.clone()
        t8.curr_level = float(curr_lvl)
        cp, sp = math.cos(act_p), math.sin(act_p)
        rot_p = torch.tensor([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=torch.float32)
        w8.torso_rot[:] = rot_p.unsqueeze(0).expand(8, 3, 3)
        w8.foot_pos[:, :, 0] = 0.0
        w8.foot_pos[:, :, 1] = torch.tensor([-0.06, 0.06]).unsqueeze(0)
        w8.torso_com[:, 0] = float(torso_dx_m)
        w8.torso_com[:, 1] = 0.0
        w8.torso_com[:, 2] = float(FLOOR_Z_BASE + act_h)
        w8.qpos[:, 0] = float(torso_dx_m)
        w8.qpos[:, 2] = float(FLOOR_Z_BASE + act_h)
        w8.raw_height_scan[:] = (FLOOR_Z_BASE - w8.qpos[:, 2:3]).expand(-1, V3_HEIGHT_SCAN_DIM)
        t8.prev_com.copy_(w8.torso_com)
        t8.stop_anchor_xy.copy_(w8.torso_com[:, :2])
        t8.com_xy_hist[:] = w8.torso_com[:, None, :2].expand(-1, 10, -1)
        t8.filtered_vel[:] = 0.0
        w8.qvel[:] = 0.0
        _, _, rew, _, _, st = t8.step(zero_act)
        r_val = float(rew[0].item())
        p_val = float(st["primary_metric_mean"][0].item())
        w8.qpos.copy_(qpos_bk)
        t8.restore(snap)
        return r_val, p_val

    r_target, p_lvl10 = _eval_bow(0.184, 1.035, +0.015, curr_lvl=1.00)
    r_s5_droop, _ = _eval_bow(0.192, 0.928, -0.014, curr_lvl=1.00)
    r_heel_back, _ = _eval_bow(0.184, 1.035, -0.014, curr_lvl=1.00)
    r_pitch_short, _ = _eval_bow(0.184, 0.950, +0.015, curr_lvl=1.00)
    _, p_lvl90 = _eval_bow(0.184, 1.035, +0.015, curr_lvl=0.90)
    _, p_lvl12 = _eval_bow(0.184, 1.035, +0.015, curr_lvl=0.12)

    assert r_target - r_s5_droop > 7.0, f"Deep-bow target vs s5-droop gap too small: {r_target - r_s5_droop:.2f}"
    assert r_target - r_heel_back > 2.0, f"Deep-bow torso_dx gap too small: {r_target - r_heel_back:.2f}"
    assert r_target - r_pitch_short > 4.0, f"Deep-bow pitch_shortfall gap too small: {r_target - r_pitch_short:.2f}"
    assert p_lvl10 == pytest.approx(1.0, abs=1e-5)
    assert p_lvl90 == pytest.approx(1.0, abs=1e-5)
    assert p_lvl12 == pytest.approx(0.25 + 0.75 * (0.12 / 0.90), abs=1e-5) and p_lvl12 < 0.40

    # 2. ik.py: close low hover (dx_e < 0.375 m) stays on the flat-beak branch (head_pitch < -1.45,
    #    no nose-down flip onto +0.81..+0.95 rad) while extended corridor (dx_e >= 0.43 m) stays sub-mm accurate.
    w_ik = V3CPUCargoWorld(kind="standard", mass="light", pose=CargoPose(x=0.45, y=0.0, yaw=0.0))
    w_ik.reset()
    fm_ik = np.mean([w_ik.data.xipos[b] for b in w_ik.feet_ids], axis=0)[:2]
    for dx_close in (0.345, 0.360):
        res_close = solve_beak_ee_ik(
            BeakEECommand(
                (float(fm_ik[0] + dx_close), float(fm_ik[1]), float(FLOOR_Z_BASE + 0.055)),
                target_pitch_rad=0.35,
                target_yaw_rad=0.0,
                beak_aperture_rad=0.0,
                pinch_mode=False,
            ),
            w_ik.data.qpos,
            mass="light",
            floor_z=FLOOR_Z_BASE,
            ee_site="grip",
        )
        assert float(res_close.upper_6dof_kinematic[3]) < -1.45, (
            f"Close hover (dx={dx_close}) flipped nose-down: head_p={res_close.upper_6dof_kinematic[3]:.3f}"
        )
        assert res_close.beak_pitch_err_rad < 0.30, (
            f"Close hover (dx={dx_close}) pitch err too large: bp_err={res_close.beak_pitch_err_rad:.3f}"
        )
    res_ext = solve_beak_ee_ik(
        BeakEECommand(
            (float(fm_ik[0] + 0.430), float(fm_ik[1]), float(FLOOR_Z_BASE + 0.055)),
            target_pitch_rad=0.35,
            target_yaw_rad=0.0,
            beak_aperture_rad=0.0,
            pinch_mode=True,
        ),
        w_ik.data.qpos,
        mass="light",
        floor_z=FLOOR_Z_BASE,
        ee_site="grip",
    )
    assert res_ext.beak_ee_err_m < 0.002 and res_ext.beak_pitch_err_rad < 0.06, (
        f"Extended corridor regressed: err={res_ext.beak_ee_err_m:.4f}, bp_err={res_ext.beak_pitch_err_rad:.3f}"
    )

    # 3. eval.py WbcCargoPlanner (#471.1): min-vel APPROACH floor, STOP_SETTLE abort, 0.88/0.95 DESCEND_ALIGN, upright LIFT_CARRY
    pl = WbcCargoPlanner("standard")
    fm_p = fm_ik.copy()

    def _call_pl(
        tab_x_rel: float,
        *,
        dy: float = 0.0,
        pitch: float = 0.0,
        com_h_rel: float = 0.326,
        grip_xyz: np.ndarray | None = None,
        picked_up: bool = False,
        zone_xy: np.ndarray | None = None,
    ) -> tuple[np.ndarray, Any]:
        cp, sp = math.cos(pitch), math.sin(pitch)
        rot_m = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
        t_com = np.array([float(fm_p[0]), float(fm_p[1]), float(FLOOR_Z_BASE + com_h_rel)], dtype=np.float64)
        tab_pt = np.array([float(fm_p[0] + tab_x_rel), float(fm_p[1] + dy), float(FLOOR_Z_BASE + 0.012)], dtype=np.float64)
        g_pt = w_ik.data.site_xpos[w_ik.model.site("grip").id] if grip_xyz is None else grip_xyz
        return pl.step(
            qpos=w_ik.data.qpos,
            torso_rot=rot_m,
            torso_com=t_com,
            foot_mid_xy=fm_p,
            beak_tip_world=w_ik.data.site_xpos[w_ik.model.site("beak_tip").id],
            grip_world=g_pt,
            cargo_com=tab_pt,
            tab_world=tab_pt,
            cargo_clr=0.10 if picked_up else 0.0,
            cargo_mass_kg=0.10,
            zone_xy=np.array([float(fm_p[0] + 0.80), float(fm_p[1])]) if zone_xy is None else zone_xy,
            dual_now=False,
            picked_up=picked_up,
            place_done=False,
            mass="light",
        )

    # Min-velocity floor eliminates -0.04 m/s micro-step deadzone
    c_micro, _ = _call_pl(pl.standoff_r - 0.045)
    assert pl.phase == "APPROACH" and float(c_micro[0]) <= -0.15 + 1e-6

    # STOP_SETTLE aborts back to APPROACH if momentum carries robot outside settled standoff
    _call_pl(pl.standoff_r + 0.01)
    assert pl.phase == "STOP_SETTLE"
    for _ in range(pl.stop_settle_ticks):
        _call_pl(pl.standoff_r + 0.065)
    assert pl.phase == "APPROACH"

    # DESCEND_ALIGN unlocks IK at actual_pitch=0.90 (after _cmd_pitch >= 0.995) and enters REACH_PINCH at 0.96
    pl.phase = "DESCEND_ALIGN"
    pl._cmd_pitch = 1.04
    pl._cmd_h = 0.184
    pl._z_hov_cur = 0.060
    hover_pt = np.array([float(fm_p[0] + pl.standoff_r - 0.056), float(fm_p[1]), float(FLOOR_Z_BASE + 0.056)])
    _, ik_90 = _call_pl(pl.standoff_r, pitch=0.90, com_h_rel=0.195, grip_xyz=hover_pt)
    assert ik_90 is not None and pl.phase == "DESCEND_ALIGN"
    for _ in range(10):
        _call_pl(pl.standoff_r, pitch=0.96, com_h_rel=0.195, grip_xyz=hover_pt)
    assert pl.phase == "REACH_PINCH"

    # LIFT_CARRY waits upright (actual_pitch < 0.22 -> mode="stand", vx=vy=vyaw=0) before walking
    c_pitched, _ = _call_pl(pl.standoff_r, pitch=0.55, com_h_rel=0.24, picked_up=True)
    assert pl.phase == "LIFT_CARRY" and float(c_pitched[11]) == 1.0 and float(c_pitched[0]) == 0.0 and float(c_pitched[1]) == 0.0
    c_upright, _ = _call_pl(pl.standoff_r, pitch=0.10, com_h_rel=0.326, picked_up=True)
    assert pl.phase == "LIFT_CARRY" and float(c_upright[12]) == 1.0 and float(c_upright[0]) >= 0.14

    # 4. train.py exact #471.4 s6 CLI flags resolve cleanly
    args_s6 = wbc_train.build_parser().parse_args(
        [
            "--init-weights", "Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/loco_manip_wbc/loco_manip_wbc_v3_s5/resume.pt",
            "--arch", "mlp",
            "--init-curr-level", "1.0",
            "--critic-warmup", "20",
            "--init-std", "0.038",
            "--max-std", "0.048",
            "--lr", "6.0e-5",
            "--updates", "700",
        ]
    )
    hp_s6 = wbc_train.resolve_wbc_hparams(args_s6)
    assert args_s6.arch == "mlp" and args_s6.updates == 700
    assert hp_s6["init_curr_level"] == pytest.approx(1.0)
    assert hp_s6["critic_warmup"] == 20
    assert hp_s6["init_std"] == pytest.approx(0.038)
    assert hp_s6["max_std"] == pytest.approx(0.048)
    assert hp_s6["lr"] == pytest.approx(6.0e-5)
