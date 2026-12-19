"""Unit & smoke tests for Goose V3 100 Hz Multi-Terrain Dynamic Running (`v3/run`)."""

from __future__ import annotations

import ast
import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
import torch

from experiments.goose_v03_ppo.plant import load_model, spec_for
from experiments.goose_v03_ppo.v3.abi import (
    V3_BEAK_AXIS,
    V3_COMMAND_SLICE,
    V3_EXTERO_AND_SCAN_SLICE,
    V3_EXTERO_VALID_SLICE,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HEIGHT_SCAN_SLICE,
    V3_N_JOINTS,
    V3_NON_CYCLIC_CLOCK,
    V3_OBS_DIM,
    V3_PHYSICS_DT,
    V3_SUBSTEPS,
    V3UnifiedTargets,
    make_v3_command,
    mirror_v3_actions,
)
from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
    V3PPOConfig,
    build_v3_ppo,
    enforce_v3_clamped_std,
    load_v3_weights,
)
from experiments.goose_v03_ppo.v3.run import colab_run, eval as run_eval, task as run_task, train as run_train, warmstart as run_warmstart
from experiments.goose_v03_ppo.v3.run.eval import (
    RUN_EVAL_CATEGORIES,
    RUN_EVAL_SPEEDS,
    score_v3_run_gait,
)
from experiments.goose_v03_ppo.v3.run.task import (
    RUN_ACTION_GAIN,
    RUN_CAPTURE_POINT_OMEGA,
    RUN_COURSE_COMPLETED_BONUS,
    RUN_CURR_FLIGHT_EMA_GATE,
    RUN_CURR_STEP_INC,
    RUN_CURR_SUBSTEP_FLIGHT_GATE,
    RUN_DECEL_MIN_TICKS,
    RUN_DECEL_SPEED_THRESH_MPS,
    RUN_FAIL_PENALTY,
    RUN_GAIT_EVENT_PEN_MAX,
    RUN_KINETIC_BRAKE_FRAC,
    RUN_KNEE_BEND,
    RUN_MID_OBSTACLE_SPAWN_PROB,
    RUN_MID_OBSTACLE_SPAWN_SPECS,
    RUN_PHASE_HZ,
    RUN_PRIVILEGED_DIM,
    RUN_SLIP_DIP_WEIGHT,
    RUN_SMOOTH_CLIFF_PENALTY,
    RUN_SMOOTH_CLIFF_RAD,
    RUN_SMOOTH_HINGE_RAD,
    RUN_SMOOTH_HINGE_WEIGHT,
    RUN_SPEED_LEVELS,
    RUN_STOP_DECEL_SMOOTH_SCALE,
    RUN_STOP_DECEL_SMOOTH_TICKS,
    RUN_TILE_SAFE_BOUNDS,
    RUN_TILE_SPAWN_SPECS,
    RUN_VAULT_BAD_PENALTY,
    V3RunTask,
    V3RunTaskConfig,
    _run_curriculum_cat_weights,
    mirror_run_actor_obs,
    mirror_run_privileged_obs,
    run_symmetry_augment,
)
from experiments.goose_v03_ppo.v3.run.warmstart import (
    collect_v3_run_teacher_demos,
    default_v2_run_teacher_onnx,
    initialize_run_extero_columns,
    train_v3_run_bc_warmstart,
)
from experiments.goose_v03_ppo.v3.terrain_arena import FLOOR_Z_BASE, V3_TERRAIN_CATEGORIES


class _MockRunWorld:
    """Minimal CPU tensor world matching V3DualMassTerrainWorld attributes for fast V3RunTask unit tests."""

    def __init__(self, num_envs: int = 8, categories: tuple[str, ...] = V3_TERRAIN_CATEGORIES) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device("cpu")
        self.spec = spec_for("light", load_model("light"))

        tiles = []
        tile_by_id = {}
        for idx, cid in enumerate(categories):
            cx = float((idx % 4) * 10.0)
            cy = float((idx // 4) * 10.0)
            t = SimpleNamespace(tile_id=cid, category=cid, center_xy=(cx, cy))
            tiles.append(t)
            tile_by_id[cid] = t
        self.layout = SimpleNamespace(tiles=tuple(tiles), tile_by_id=tile_by_id)

        self.env_mass_id = torch.arange(self.num_envs, dtype=torch.long) % 2
        self.env_corner_id = torch.arange(self.num_envs, dtype=torch.long) % 4
        self.env_kp_scale = torch.ones((self.num_envs, V3_N_JOINTS), dtype=torch.float32)
        self.env_friction_scale = torch.ones(self.num_envs, dtype=torch.float32)
        self.env_damping_scale = torch.ones(self.num_envs, dtype=torch.float32)
        self.sensor_dr = SimpleNamespace(env_blind=torch.zeros(self.num_envs, dtype=torch.bool))
        self.torso_id = 1
        self.xfrc_applied = torch.zeros((self.num_envs, 4, 6), dtype=torch.float32)

        n_qpos = len(self.spec.stand)
        n_qvel = int(self.spec.qvel_adr[-1]) + 1
        self.qpos = torch.as_tensor(self.spec.stand, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)
        self.qvel = torch.zeros((self.num_envs, n_qvel), dtype=torch.float32)
        self.torso_com = torch.zeros((self.num_envs, 3), dtype=torch.float32)
        self.torso_com[:, 2] = 0.34
        self.torso_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1, 1)
        self.foot_pos = torch.zeros((self.num_envs, 2, 3), dtype=torch.float32)
        self.foot_pos[:, 0, 1] = 0.08
        self.foot_pos[:, 1, 1] = -0.08
        self.foot_pos[:, :, 2] = 0.020
        self.foot_load_sub = torch.full((self.num_envs, V3_SUBSTEPS, 2), 25.0, dtype=torch.float32)
        self.foot_normal_sub = torch.full((self.num_envs, V3_SUBSTEPS, 2), 25.0, dtype=torch.float32)
        self.head_bill_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.other_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.self_pen_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.rom_excess_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), dtype=torch.float32)
        self.thermal = torch.zeros((self.num_envs, V3_N_JOINTS), dtype=torch.float32)
        self.invalid = torch.zeros(self.num_envs, dtype=torch.bool)
        self.overflow = torch.zeros(self.num_envs, dtype=torch.int32)
        self.raw_height_scan = torch.full((self.num_envs, V3_HEIGHT_SCAN_DIM), -0.34, dtype=torch.float32)

        # Optional per-step kinematics injection for deterministic SLIP/flight unit checks
        self.next_vx = 0.0
        self.next_foot_load_sub: torch.Tensor | None = None
        self.next_foot_z: torch.Tensor | None = None
        self.next_com_z: torch.Tensor | None = None

    def reset(
        self,
        mask: torch.Tensor,
        poses: torch.Tensor,
        vels: torch.Tensor,
        *,
        tile_ids: torch.Tensor | None = None,
    ) -> None:
        del tile_ids
        idx = mask.nonzero().flatten()
        if len(idx) == 0:
            return
        self.qpos[idx] = poses[idx]
        self.qvel[idx] = vels[idx]
        self.torso_com[idx, :2] = poses[idx, :2]
        self.torso_com[idx, 2] = 0.34
        self.foot_pos[idx, 0, 0] = poses[idx, 0]
        self.foot_pos[idx, 1, 0] = poses[idx, 0]
        self.foot_pos[idx, 0, 1] = poses[idx, 1] + 0.08
        self.foot_pos[idx, 1, 1] = poses[idx, 1] - 0.08
        self.foot_pos[idx, :, 2] = 0.020
        self.raw_height_scan[idx] = FLOOR_Z_BASE - self.qpos[idx, 2:3]

    def step(
        self,
        target: torch.Tensor,
        *,
        apply_sensor_dr: bool = True,
        apply_dynamic_perturb: bool = True,
        clear_wrench: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del apply_sensor_dr, apply_dynamic_perturb, clear_wrench
        qadr = torch.as_tensor(self.spec.qpos_adr, dtype=torch.long)
        self.qpos[:, qadr] = target
        self.qpos[:, 0] += float(self.next_vx) * 0.02
        self.torso_com[:, 0] = self.qpos[:, 0]
        self.torso_com[:, 1] = self.qpos[:, 1]
        if self.next_com_z is not None:
            self.torso_com[:, 2] = self.next_com_z
        self.foot_pos[:, :, 0] = self.qpos[:, 0:1]
        if self.next_foot_z is not None:
            self.foot_pos[:, :, 2] = self.next_foot_z
        if self.next_foot_load_sub is not None:
            self.foot_load_sub.copy_(self.next_foot_load_sub)
            self.foot_normal_sub.copy_(self.next_foot_load_sub)
        self.raw_height_scan[:] = FLOOR_Z_BASE - self.qpos[:, 2:3]
        valid = (~self.sensor_dr.env_blind).float().unsqueeze(-1)
        scan = torch.where(valid > 0.5, self.raw_height_scan, torch.zeros_like(self.raw_height_scan))
        return valid, scan


def test_v3_run_constants_and_abi_frozen() -> None:
    assert 1.8 <= RUN_PHASE_HZ <= 2.2
    assert math.isclose(RUN_PHASE_HZ, 1.85, abs_tol=1e-9)
    assert math.isclose(RUN_ACTION_GAIN, 0.60, abs_tol=1e-9)
    assert math.isclose(RUN_KNEE_BEND, 0.30, abs_tol=1e-9)
    assert RUN_SPEED_LEVELS == (0.0, 0.40, 0.55, 0.70, 0.80, 0.90, 1.00)
    assert RUN_PRIVILEGED_DIM == 229
    assert len(V3_TERRAIN_CATEGORIES) == 12
    assert RUN_EVAL_SPEEDS == (0.70, 0.80, 0.85, 0.95)
    assert "open_rough_flat" in RUN_EVAL_CATEGORIES
    assert default_v2_run_teacher_onnx().is_file()
    with pytest.raises(ValueError):
        V3RunTaskConfig(phase_hz=1.2)
    with pytest.raises(ValueError):
        V3RunTaskConfig(min_flight_substeps=1)


def test_v3_run_mirror_involution_and_clock_mode() -> None:
    rng = torch.Generator().manual_seed(42)
    obs = torch.randn((6, V3_OBS_DIM), generator=rng)
    obs[:, V3_COMMAND_SLICE] = 0.0
    # Half locomotion (mode=locomotion -> flip clock), half stand (mode=stand -> preserve (0, 1) clock)
    obs[:3, V3_COMMAND_SLICE.start + 12] = 1.0
    obs[3:, V3_COMMAND_SLICE.start + 11] = 1.0
    obs[3:, 60:62] = torch.tensor(V3_NON_CYCLIC_CLOCK)

    obs_m = mirror_run_actor_obs(obs)
    obs_mm = mirror_run_actor_obs(obs_m)
    torch.testing.assert_close(obs_mm, obs, atol=1e-6, rtol=1e-6)
    # Stand rows keep static (0, 1) clock invariant under mirroring
    torch.testing.assert_close(obs_m[3:, 60:62], obs[3:, 60:62], atol=1e-6, rtol=1e-6)

    priv = torch.randn((6, RUN_PRIVILEGED_DIM), generator=rng)
    priv_m = mirror_run_privileged_obs(priv)
    priv_mm = mirror_run_privileged_obs(priv_m)
    torch.testing.assert_close(priv_mm, priv, atol=1e-6, rtol=1e-6)

    act = torch.randn((6, V3_N_JOINTS), generator=rng)
    from tensordict import TensorDict

    td = TensorDict({"actor": obs, "privileged": priv}, batch_size=[6])
    aug_obs, aug_act = run_symmetry_augment(obs=td, actions=act)
    assert aug_obs is not None and aug_act is not None
    assert aug_obs["actor"].shape == (12, V3_OBS_DIM)
    assert aug_obs["privileged"].shape == (12, RUN_PRIVILEGED_DIM)
    assert aug_act.shape == (12, V3_N_JOINTS)
    torch.testing.assert_close(aug_act[6:], mirror_v3_actions(act), atol=1e-6, rtol=1e-6)


def test_v3_run_task_cpu_smoke_flight_slip_and_rough_mask() -> None:
    world = _MockRunWorld(num_envs=8)
    world.sensor_dr.env_blind[4:] = True
    task = V3RunTask(world, V3RunTaskConfig(init_curr_level=0.5, seed=7))
    obs = task.observe()
    assert obs["actor"].shape == (8, V3_OBS_DIM)
    assert obs["privileged"].shape == (8, RUN_PRIVILEGED_DIM)
    assert bool(torch.isfinite(obs["actor"]).all())
    assert bool(torch.isfinite(obs["privileged"]).all())

    # Verify blind rows strictly zero height scan
    blind_rows = obs["actor"][:, V3_EXTERO_VALID_SLICE.start] < 0.5
    assert int(blind_rows.sum().item()) == 4
    assert float(obs["actor"][blind_rows, V3_HEIGHT_SCAN_SLICE].abs().max().item()) == 0.0

    # Verify STOP_BRAKE STAND_SETTLE rows (seg_elapsed >= 35 & speed <= 0.15) carry exact V3_NON_CYCLIC_CLOCK (0, 1)
    task.bucket[:] = 0
    task.seg_elapsed[:] = RUN_DECEL_MIN_TICKS + 5
    world.qvel[:] = 0.0
    task._refresh_command()
    torch.testing.assert_close(
        task.clock,
        torch.tensor(V3_NON_CYCLIC_CLOCK, dtype=torch.float32).expand(8, 2),
        atol=1e-6,
        rtol=1e-6,
    )

    # Simulate an explicit 100 Hz left-stance -> >=20ms bilateral flight -> right-stance transfer
    # Env 0 on flat_micro (smooth_aerial), Env 1 on rough_cobbles (rough_balance_mask=True)
    flat_idx = task.active_categories.index("flat_micro")
    rough_idx = task.active_categories.index("rough_cobbles")
    task.env_cat_id[:] = flat_idx
    task.env_cat_id[1] = rough_idx
    world.qpos[:, :2] = task.cat_center_xy[task.env_cat_id]
    world.torso_com[:, :2] = world.qpos[:, :2]
    task.prev_com[:, :2] = world.qpos[:, :2]
    task.bucket[:] = 4  # 0.80 m/s run
    task.request[:, 0] = 0.80
    task.seg_from_rest[:] = False
    task.seg_elapsed[:] = 50
    task._refresh_command()
    world.next_vx = 0.80
    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    # Tick 1: firm left single stance (2 substeps >= 2, peak fz = 60 N > 0.35*W)
    world.next_foot_load_sub = torch.tensor([[[60.0, 0.0], [60.0, 0.0]]], dtype=torch.float32).repeat(8, 1, 1)
    world.next_foot_z = torch.tensor([[0.020, 0.060]], dtype=torch.float32).repeat(8, 1)
    world.next_com_z = torch.full((8,), 0.350, dtype=torch.float32)
    _, _, rew1, _, _, st1 = task.step(zeros)
    assert bool(torch.isfinite(rew1).all())
    assert bool(task.last_rough_balance_mask[0].item()) is False
    assert bool(task.last_rough_balance_mask[1].item()) is True

    # Tick 2: mid-stance SLIP dip (com drops 8 mm)
    world.next_com_z = torch.full((8,), 0.342, dtype=torch.float32)
    task.step(zeros)
    # Tick 3: push-off extension (com rises 7 mm)
    world.next_com_z = torch.full((8,), 0.349, dtype=torch.float32)
    task.step(zeros)

    # Tick 4: bilateral aerial flight for 2 substeps (20 ms) with 25 mm clearance (> 5 mm)
    world.next_foot_load_sub = torch.zeros((8, V3_SUBSTEPS, 2), dtype=torch.float32)
    world.next_foot_z = torch.full((8, 2), 0.045, dtype=torch.float32)
    world.next_com_z = torch.full((8,), 0.358, dtype=torch.float32)
    _, _, _, _, _, st4 = task.step(zeros)
    assert float(st4["flight_substeps"].item()) >= 16.0  # 8 envs * 2 substeps
    assert float(st4["slip_spring_pass"].item()) == 8.0
    assert float(st4["slip_vault_fail"].item()) == 0.0

    # Tick 5: opposite (right) single-foot touchdown -> clean >=20ms transfer confirmed!
    world.next_foot_load_sub = torch.tensor([[[0.0, 60.0], [0.0, 60.0]]], dtype=torch.float32).repeat(8, 1, 1)
    world.next_foot_z = torch.tensor([[0.060, 0.020]], dtype=torch.float32).repeat(8, 1)
    world.next_com_z = torch.full((8,), 0.350, dtype=torch.float32)
    next_obs, _, rew5, _, _, st5 = task.step(zeros)
    assert bool(torch.isfinite(rew5).all())
    assert bool(torch.isfinite(next_obs["actor"]).all())
    assert float(st5["clean_20ms_flights"].item()) == 8.0
    assert float(st5["opp_td_events"].item()) == 8.0
    assert float(st5["same_td_events"].item()) == 0.0


def _make_synthetic_run_trace(
    *,
    flight_substeps: int = 3,
    vaulting: bool = False,
    cycles: int = 8,
    mass_kg: float = 4.9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a 100 Hz synthetic bilateral running substep trace (with optional race-walk or vaulting)."""
    w_n = mass_kg * 9.81
    fz_rows: list[list[float]] = []
    clr_rows: list[list[float]] = []
    com_rows: list[list[float]] = []
    foot_z_rows: list[list[float]] = []

    stance_len = 12
    for cyc in range(cycles):
        side = cyc % 2
        for k in range(stance_len):
            u = k / max(1, stance_len - 1)
            fz = [0.0, 0.0]
            clr = [0.04, 0.04]
            foot_z = [0.06, 0.06]
            fz[side] = 1.15 * w_n
            clr[side] = 0.0
            foot_z[side] = 0.02
            if vaulting:
                # Stiff-legged inverted pendulum: CoM rises at mid-stance (+10 mm) with 0 compression
                dz = 0.010 * math.sin(math.pi * u)
            else:
                # Bird-leg SLIP spring-mass: CoM dips -8 mm at mid-stance then extends back up
                dz = -0.008 * math.sin(math.pi * u)
            fz_rows.append(fz)
            clr_rows.append(clr)
            com_rows.append([0.0, 0.0, 0.350 + dz])
            foot_z_rows.append(foot_z)
        for _ in range(flight_substeps):
            fz_rows.append([0.0, 0.0])
            clr_rows.append([0.025, 0.025])
            com_rows.append([0.0, 0.0, 0.358])
            foot_z_rows.append([0.045, 0.045])
        if flight_substeps == 0:
            # Double-support overlap (race-walk)
            for _ in range(2):
                fz_rows.append([0.6 * w_n, 0.6 * w_n])
                clr_rows.append([0.0, 0.0])
                com_rows.append([0.0, 0.0, 0.350])
                foot_z_rows.append([0.02, 0.02])

    return (
        np.asarray(fz_rows, dtype=np.float64),
        np.asarray(clr_rows, dtype=np.float64),
        np.asarray(com_rows, dtype=np.float64),
        np.asarray(foot_z_rows, dtype=np.float64),
    )


def test_score_v3_run_gait_distinguishes_slip_racewalk_vault_stall_and_rough() -> None:
    fz_ok, clr_ok, com_ok, fpos_ok = _make_synthetic_run_trace(flight_substeps=3, vaulting=False)
    res_ok = score_v3_run_gait(
        tile_id="open_rough_flat",
        target_speed_mps=0.85,
        actual_speed_mps=0.82,
        traversal_m=4.5,
        course_completed=False,
        survived=True,
        substep_fz=fz_ok,
        substep_clr=clr_ok,
        substep_com=com_ok,
        substep_foot_z=fpos_ok,
        mass_kg=4.9,
        stop_tested=True,
        stop_end_speed_mps=0.015,
        stop_end_up_z=0.995,
        stop_bilateral=True,
        run_duration_s=6.0,
        settle_s=0.0,
    )
    assert res_ok["gait_tier"] == "smooth_aerial"
    assert res_ok["aerial_ok"] is True
    assert res_ok["flights_ge_20ms_count"] >= 4
    assert res_ok["clean_20ms_transfers"] >= 4
    assert res_ok["vaulting_count"] == 0
    assert res_ok["spring_mass_stance_pct"] >= 90.0
    assert res_ok["stop_brake_ok"] is True
    assert res_ok["gait_pass"] is True

    # Zero-flight race-walk MUST FAIL smooth_aerial
    fz_rw, clr_rw, com_rw, fpos_rw = _make_synthetic_run_trace(flight_substeps=0, vaulting=False)
    res_rw = score_v3_run_gait(
        tile_id="flat",
        target_speed_mps=0.80,
        actual_speed_mps=0.78,
        traversal_m=3.0,
        course_completed=False,
        survived=True,
        substep_fz=fz_rw,
        substep_clr=clr_rw,
        substep_com=com_rw,
        substep_foot_z=fpos_rw,
        mass_kg=4.9,
        stop_tested=False,
        stop_end_speed_mps=0.0,
        stop_end_up_z=1.0,
        stop_bilateral=True,
        run_duration_s=4.0,
        settle_s=0.0,
    )
    assert res_rw["flight_fraction"] == 0.0
    assert res_rw["aerial_ok"] is False
    assert res_rw["gait_pass"] is False

    # Stiff-legged vaulting MUST FAIL smooth_aerial
    fz_v, clr_v, com_v, fpos_v = _make_synthetic_run_trace(flight_substeps=3, vaulting=True)
    res_v = score_v3_run_gait(
        tile_id="open_rough_flat",
        target_speed_mps=0.85,
        actual_speed_mps=0.82,
        traversal_m=4.5,
        course_completed=False,
        survived=True,
        substep_fz=fz_v,
        substep_clr=clr_v,
        substep_com=com_v,
        substep_foot_z=fpos_v,
        mass_kg=4.9,
        stop_tested=False,
        stop_end_speed_mps=0.0,
        stop_end_up_z=1.0,
        stop_bilateral=True,
        run_duration_s=6.0,
        settle_s=0.0,
    )
    assert res_v["vaulting_count"] > 0
    assert res_v["aerial_ok"] is False
    assert res_v["gait_pass"] is False

    # Rough-balance tier allows non-stalled stabilizing steps on rough_cobbles, but still rejects stalling!
    res_rough_ok = score_v3_run_gait(
        tile_id="rough_cobbles",
        target_speed_mps=0.75,
        actual_speed_mps=0.62,
        traversal_m=2.5,
        course_completed=False,
        survived=True,
        substep_fz=fz_rw,
        substep_clr=clr_rw,
        substep_com=com_rw,
        substep_foot_z=fpos_rw,
        mass_kg=4.9,
        stop_tested=False,
        stop_end_speed_mps=0.0,
        stop_end_up_z=1.0,
        stop_bilateral=True,
        run_duration_s=5.5,
        settle_s=0.0,
    )
    assert res_rough_ok["gait_tier"] == "rough_balance"
    assert res_rough_ok["gait_pass"] is True

    res_rough_stall = score_v3_run_gait(
        tile_id="rough_cobbles",
        target_speed_mps=0.75,
        actual_speed_mps=0.10,
        traversal_m=0.3,
        course_completed=False,
        survived=True,
        substep_fz=fz_rw,
        substep_clr=clr_rw,
        substep_com=com_rw,
        substep_foot_z=fpos_rw,
        mass_kg=4.9,
        stop_tested=False,
        stop_end_speed_mps=0.0,
        stop_end_up_z=1.0,
        stop_bilateral=True,
        run_duration_s=5.5,
        settle_s=0.0,
    )
    assert res_rough_stall["not_stalled"] is False
    assert res_rough_stall["gait_pass"] is False

    # Uncontrolled stop-brake MUST FAIL
    res_bad_stop = score_v3_run_gait(
        tile_id="open_rough_flat",
        target_speed_mps=0.85,
        actual_speed_mps=0.82,
        traversal_m=4.5,
        course_completed=False,
        survived=True,
        substep_fz=fz_ok,
        substep_clr=clr_ok,
        substep_com=com_ok,
        substep_foot_z=fpos_ok,
        mass_kg=4.9,
        stop_tested=True,
        stop_end_speed_mps=0.35,
        stop_end_up_z=0.99,
        stop_bilateral=True,
        run_duration_s=6.0,
        settle_s=0.0,
    )
    assert res_bad_stop["stop_brake_ok"] is False
    assert res_bad_stop["gait_pass"] is False

    # Mid-stance 1-substep non-airborne rocker contact blip (clr=1mm < 5mm) MUST stay merged as one stance
    fz_blip = fz_ok.copy()
    clr_blip = clr_ok.copy()
    for cyc in range(8):
        mid = cyc * 15 + 6
        fz_blip[mid] = [0.0, 0.0]
        clr_blip[mid, cyc % 2] = 0.001  # 1mm rocker transition, NOT airborne
    res_blip = score_v3_run_gait(
        tile_id="open_rough_flat",
        target_speed_mps=0.85,
        actual_speed_mps=0.82,
        traversal_m=4.5,
        course_completed=False,
        survived=True,
        substep_fz=fz_blip,
        substep_clr=clr_blip,
        substep_com=com_ok,
        substep_foot_z=fpos_ok,
        mass_kg=4.9,
        stop_tested=False,
        stop_end_speed_mps=0.0,
        stop_end_up_z=1.0,
        stop_bilateral=True,
        run_duration_s=6.0,
        settle_s=0.0,
    )
    assert res_blip["alternating_landing_pct"] == 100.0
    assert res_blip["clean_20ms_transfers"] >= 4
    assert res_blip["aerial_ok"] is True

    # Genuine same-foot pogo hopping (L -> 30ms AIR -> L -> 30ms AIR -> L) MUST FAIL alternating gate!
    fz_hop = np.zeros_like(fz_ok)
    clr_hop = clr_ok.copy()
    fz_hop[:, 0] = np.maximum(fz_ok[:, 0], fz_ok[:, 1])  # always land on LEFT foot only
    res_hop = score_v3_run_gait(
        tile_id="open_rough_flat",
        target_speed_mps=0.85,
        actual_speed_mps=0.82,
        traversal_m=4.5,
        course_completed=False,
        survived=True,
        substep_fz=fz_hop,
        substep_clr=clr_hop,
        substep_com=com_ok,
        substep_foot_z=fpos_ok,
        mass_kg=4.9,
        stop_tested=False,
        stop_end_speed_mps=0.0,
        stop_end_up_z=1.0,
        stop_bilateral=True,
        run_duration_s=6.0,
        settle_s=0.0,
    )
    assert res_hop["alternating_landing_pct"] == 0.0
    assert res_hop["aerial_ok"] is False
    assert res_hop["gait_pass"] is False


def test_v3_run_warmstart_collect_fit_extero_symmetry_and_ppo_load(tmp_path: Path) -> None:
    teacher = default_v2_run_teacher_onnx()
    bc_npz = tmp_path / "bc_smoke.npz"
    out_dir = tmp_path / "run_bc_smoke"

    c_sum = collect_v3_run_teacher_demos(
        teacher,
        bc_npz,
        n_episodes=2,
        tiles=("open_rough_flat", "flat"),
        masses=("light",),
        workers=1,
        seed=17,
    )
    assert c_sum["kept_episodes"] >= 1
    assert c_sum["samples"] >= 100
    assert c_sum["obs_dim"] == V3_OBS_DIM
    with np.load(bc_npz, allow_pickle=False) as d:
        obs_arr = d["obs"]
        tgt_arr = d["tgt"]
    assert float(np.max(np.abs(tgt_arr[:, V3_BEAK_AXIS]))) == 0.0
    blind_m = obs_arr[:, V3_EXTERO_VALID_SLICE.start] < 0.5
    perc_m = obs_arr[:, V3_EXTERO_VALID_SLICE.start] > 0.5
    assert bool(blind_m.any()) and bool(perc_m.any())
    assert float(np.max(np.abs(obs_arr[blind_m, V3_HEIGHT_SCAN_SLICE]))) == 0.0

    res = train_v3_run_bc_warmstart(
        bc_npz,
        out_dir,
        arch="mlp",
        epochs=2,
        batch_size=256,
        extero_init_scale=0.06,
        init_std=0.06,
        seed=17,
        device="cpu",
    )
    assert (out_dir / "init_weights.pt").is_file()
    assert (out_dir / "actor.onnx").is_file()
    assert (out_dir / "policy_v3.json").is_file()
    assert (out_dir / "warmstart_summary.json").is_file()
    assert res["max_beak_abs"] == 0.0
    assert res["extero_weight_std"] > 1e-4
    assert res["extero_scan_y_sym_max_diff"] < 1e-6
    assert res["max_perc_vs_blind_diff_rad"] > 0.0

    receipt = json.loads((out_dir / "policy_v3.json").read_text(encoding="utf-8"))
    assert receipt["metadata"]["skill"] == "run"
    assert math.isclose(receipt["metadata"]["phase_hz"], RUN_PHASE_HZ, abs_tol=1e-6)
    assert math.isclose(receipt["actor_contract"]["action_gain"], RUN_ACTION_GAIN, abs_tol=1e-6)
    assert math.isclose(receipt["actor_contract"]["knee_bend_rad"], RUN_KNEE_BEND, abs_tol=1e-6)
    assert receipt["quiet_beak_verified"] is True

    # Strict load into real build_v3_ppo (458-D actor + 229-D privileged critic + symmetry) via load_v3_weights
    from tensordict import TensorDict

    sample_td = TensorDict(
        {"actor": torch.zeros((4, V3_OBS_DIM)), "privileged": torch.zeros((4, RUN_PRIVILEGED_DIM))},
        batch_size=[4],
    )
    ppo = build_v3_ppo(
        None,
        V3PPOConfig(
            total_updates=5,
            horizon=4,
            device="cpu",
            skill="run",
            init_std=0.06,
            min_std=0.015,
            max_std=0.24,
            use_symmetry=True,
        ),
        sample_obs=sample_td,
        symmetry_fn=run_symmetry_augment,
    )
    load_v3_weights(
        ppo,
        out_dir / "init_weights.pt",
        actor_scan_init_scale=None,
        freeze_actor_extero=False,
    )
    first_lin = next(m for m in ppo.actor.mlp.modules() if isinstance(m, torch.nn.Linear) and m.in_features == V3_OBS_DIM)
    assert first_lin.weight.requires_grad is True
    assert float(first_lin.weight[:, V3_EXTERO_AND_SCAN_SLICE].std().item()) > 1e-4

    # Check ORT inference finite, quiet beak, and nonzero perceptive vs blind sensitivity
    sess = ort.InferenceSession(str(out_dir / "actor.onnx"), providers=["CPUExecutionProvider"])
    probe_p = obs_arr[perc_m][:4].astype(np.float32)
    probe_b = probe_p.copy()
    probe_b[:, V3_EXTERO_AND_SCAN_SLICE] = 0.0
    out_p = sess.run(["targets"], {"obs": probe_p})[0]
    out_b = sess.run(["targets"], {"obs": probe_b})[0]
    assert np.isfinite(out_p).all() and np.isfinite(out_b).all()
    assert float(np.max(np.abs(out_p[:, V3_BEAK_AXIS]))) == 0.0
    assert float(np.max(np.abs(out_p - out_b))) > 0.0


def test_v3_run_cli_parsers_and_colab_safety_guard() -> None:
    a_train = run_train.build_parser().parse_args(["--updates", "50", "--use-symmetry"])
    assert a_train.updates == 50
    assert a_train.use_symmetry is True
    assert math.isclose(a_train.phase_hz, RUN_PHASE_HZ)
    assert math.isclose(a_train.action_gain, RUN_ACTION_GAIN)
    assert math.isclose(a_train.knee_bend, RUN_KNEE_BEND)

    a_eval = run_eval.build_parser().parse_args(["--onnx", "dummy.onnx", "--suite", "speed_sweep"])
    assert a_eval.suite == "speed_sweep"
    assert tuple(a_eval.speeds) == RUN_EVAL_SPEEDS

    a_ws = run_warmstart.build_parser().parse_args(["--episodes", "10", "--epochs", "5"])
    assert a_ws.episodes == 10 and a_ws.epochs == 5
    assert a_ws.arch == "perceptive_conv2d"
    a_ws_mlp = run_warmstart.build_parser().parse_args(["--arch", "mlp"])
    assert a_ws_mlp.arch == "mlp"

    a_colab = colab_run.build_parser().parse_args(["--run-name", "run_v3_s1"])
    assert a_colab.run_name == "run_v3_s1"

    # Verify colab_run.py strictly passes stop_all_sessions=False so it never kills sibling Colab VMs
    tree = ast.parse(inspect.getsource(colab_run))
    found_call = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "run_colab_v3_job":
            found_call = True
            kw = {k.arg: k.value for k in node.keywords}
            assert "stop_all_sessions" in kw
            assert isinstance(kw["stop_all_sessions"], ast.Constant) and kw["stop_all_sessions"].value is False
    assert found_call is True


def test_v3_run_s2_rocker_blip_2tick_stance_start_stop_and_gated_curriculum() -> None:
    # (c) & (d): 0% start_stop resets across 64 envs, fail_penalty == -45.0 (Wave 6 hardened from -25.0)
    cfg = V3RunTaskConfig(init_curr_level=0.0, seed=11)
    assert math.isclose(cfg.fail_penalty, RUN_FAIL_PENALTY, abs_tol=1e-9)
    assert math.isclose(cfg.fail_penalty, -45.0, abs_tol=1e-9)

    w64 = _MockRunWorld(num_envs=64)
    t64 = V3RunTask(w64, cfg)
    assert int((t64.bucket == 0).sum().item()) == 0, "0% of resets may start in STOP_BRAKE!"

    # (a) 1-substep non-airborne rocker blip (clr=1mm <= 5mm) MUST yield 0 same_td_events!
    w = _MockRunWorld(num_envs=8)
    task = V3RunTask(w, V3RunTaskConfig(init_curr_level=0.0, seed=13))
    flat_idx = task.active_categories.index("flat_micro")
    task.env_cat_id[:] = flat_idx
    w.qpos[:, :2] = task.cat_center_xy[task.env_cat_id]
    w.torso_com[:, :2] = w.qpos[:, :2]
    task.prev_com[:, :2] = w.qpos[:, :2]
    task.bucket[:] = 4
    task.request[:, 0] = 0.80
    task.seg_from_rest[:] = False
    task.seg_elapsed[:] = 50
    task.ema_vel_course[:, 0] = 0.80
    task._refresh_command()
    w.next_vx = 0.80
    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    # Tick 1: firm left single stance (confirmed)
    w.next_foot_load_sub = torch.tensor([[[60.0, 0.0], [60.0, 0.0]]], dtype=torch.float32).repeat(8, 1, 1)
    w.next_foot_z = torch.tensor([[0.020, 0.060]], dtype=torch.float32).repeat(8, 1)
    w.next_com_z = torch.full((8,), 0.350, dtype=torch.float32)
    task.step(zeros)

    # Tick 2: substep 0 is 1-substep non-airborne rocker blip (fz=0, clr=1mm <= 5mm), substep 1 reloads left foot!
    w.next_foot_load_sub = torch.tensor([[[0.0, 0.0], [60.0, 0.0]]], dtype=torch.float32).repeat(8, 1, 1)
    w.next_foot_z = torch.tensor([[0.020, 0.060]], dtype=torch.float32).repeat(8, 1)
    w.next_com_z = torch.full((8,), 0.348, dtype=torch.float32)
    _, _, _, _, _, st_blip = task.step(zeros)
    assert float(st_blip["same_td_events"].item()) == 0.0

    # (b) Exit after exactly 2 ticks of single stance -> 0 slip_vault_fail (requires >= 3 ticks!)
    w.next_foot_load_sub = torch.zeros((8, V3_SUBSTEPS, 2), dtype=torch.float32)
    w.next_foot_z = torch.full((8, 2), 0.045, dtype=torch.float32)  # 25 mm clearance -> genuine bilateral air!
    w.next_com_z = torch.full((8,), 0.356, dtype=torch.float32)
    _, _, _, _, _, st_exit2 = task.step(zeros)
    assert float(st_exit2["slip_vault_fail"].item()) == 0.0

    # Genuine airborne same-foot hop (landing back on LEFT after 20 ms bilateral air) MUST trigger same_td_events == 8!
    w.next_foot_load_sub = torch.tensor([[[60.0, 0.0], [60.0, 0.0]]], dtype=torch.float32).repeat(8, 1, 1)
    w.next_foot_z = torch.tensor([[0.020, 0.060]], dtype=torch.float32).repeat(8, 1)
    w.next_com_z = torch.full((8,), 0.350, dtype=torch.float32)
    _, _, _, _, _, st_hop = task.step(zeros)
    assert float(st_hop["same_td_events"].item()) == 8.0

    # Genuine 3-tick convex vault (z rises +8 mm at tick 2, 0 compression) MUST trigger slip_vault_fail == 8!
    w.next_com_z = torch.full((8,), 0.358, dtype=torch.float32)
    task.step(zeros)
    w.next_com_z = torch.full((8,), 0.350, dtype=torch.float32)
    task.step(zeros)
    w.next_foot_load_sub = torch.zeros((8, V3_SUBSTEPS, 2), dtype=torch.float32)
    w.next_foot_z = torch.full((8, 2), 0.045, dtype=torch.float32)
    _, _, _, _, _, st_vlt = task.step(zeros)
    assert float(st_vlt["slip_vault_fail"].item()) == 8.0

    # (d) Wave 7 restores full 1.0x STOP_BRAKE reward scale (no 0.32x compression; stand-farming prevented by 0% start_stop)
    task.bucket[:] = 0
    task.request[:] = 0.0
    task.seg_elapsed[:] = 60
    task._refresh_command()
    w.next_vx = 0.0
    w.qvel[:] = 0.0
    w.next_foot_load_sub = torch.full((8, V3_SUBSTEPS, 2), 30.0, dtype=torch.float32)
    w.next_foot_z = torch.full((8, 2), 0.020, dtype=torch.float32)
    w.next_com_z = torch.full((8,), 0.3415, dtype=torch.float32)
    _, _, rew_stop, _, _, _ = task.step(zeros)
    assert float(rew_stop.mean().item()) > 1.8, "Wave 7 1.0x STAND_SETTLE reward must not be compressed by 0.32x/1.2!"

    # (e) Performance-gated curr_level: stays 0 when progress=1.0 & vx < 0.65; advances ONLY when Tier-0 cruise criteria hold
    task2 = V3RunTask(_MockRunWorld(num_envs=8), V3RunTaskConfig(init_curr_level=0.0, seed=19))
    task2.env_cat_id[:] = task2.active_categories.index("flat_micro")
    task2.world.qpos[:, :2] = task2.cat_center_xy[task2.env_cat_id]
    task2.world.torso_com[:, :2] = task2.world.qpos[:, :2]
    task2.prev_com[:, :2] = task2.world.qpos[:, :2]
    task2.bucket[:] = 4
    task2.request[:, 0] = 0.80
    task2.seg_from_rest[:] = False
    task2.seg_elapsed[:] = 40
    task2._refresh_command()
    task2.set_progress(1.0)
    assert task2.curr_level == 0.0, "set_progress must NOT blindly advance curr_level!"
    task2.world.next_vx = 0.20  # too slow (< 0.65)
    task2.flight_ema[:] = 0.20
    for _ in range(5):
        task2.step(zeros)
    assert task2.curr_level == 0.0, "curr_level must stay 0.0 when Tier-0 vx < 0.65!"

    # Once Tier-0 cruise EMA meets vx >= 0.65, up85 >= 0.90, flight_ema > 0.005 -> advances monotonically by RUN_CURR_STEP_INC (0.00018/tick)
    task2.world.next_vx = 0.80
    task2.tier0_vx_ema = 0.70
    task2.tier0_up85_ema = 0.98
    task2.tier0_flight_ema = 0.025
    task2.flight_ema[:] = 0.030
    lvl_before = task2.curr_level
    task2.step(zeros)
    assert math.isclose(task2.curr_level - lvl_before, RUN_CURR_STEP_INC, abs_tol=1e-9)


def test_v3_run_s2_train_defaults_and_extero_preservation() -> None:
    hp_train = run_train.resolve_run_train_hparams(
        run_train.build_parser().parse_args(["--init-weights", "dummy.pt", "--init-curr-level", "0.08"])
    )
    assert math.isclose(float(hp_train["init_std"]), 0.025, abs_tol=1e-9)
    assert math.isclose(float(hp_train["min_std"]), 0.015, abs_tol=1e-9)
    assert math.isclose(float(hp_train["max_std"]), 0.040, abs_tol=1e-9)
    assert math.isclose(float(hp_train["lr"]), 6.0e-5, abs_tol=1e-12)
    assert math.isclose(float(hp_train["init_curr_level"]), 0.08, abs_tol=1e-9)
    assert hp_train["scan_init_scale"] is None

    hp_polish = run_train.resolve_run_train_hparams(
        run_train.build_parser().parse_args(["--stage", "polish", "--resume", "dummy.pt"])
    )
    assert math.isclose(float(hp_polish["init_std"]), 0.022, abs_tol=1e-9)
    assert math.isclose(float(hp_polish["max_std"]), 0.040, abs_tol=1e-9)
    assert math.isclose(float(hp_polish["lr"]), 5.0e-5, abs_tol=1e-12)
    assert math.isclose(float(hp_polish["init_curr_level"]), 1.0, abs_tol=1e-9)
    assert hp_polish["scan_init_scale"] is None

    hp_fresh_conv = run_train.resolve_run_train_hparams(run_train.build_parser().parse_args([]))
    assert hp_fresh_conv["arch"] == "perceptive_conv2d"
    assert hp_fresh_conv["schedule"] == "fixed"
    assert math.isclose(float(hp_fresh_conv["init_std"]), 0.14, abs_tol=1e-9)
    assert math.isclose(float(hp_fresh_conv["min_std"]), 0.020, abs_tol=1e-9)
    assert math.isclose(float(hp_fresh_conv["max_std"]), 0.30, abs_tol=1e-9)
    assert math.isclose(float(hp_fresh_conv["lr"]), 3.0e-4, abs_tol=1e-12)
    assert hp_fresh_conv["critic_warmup"] == 0
    assert hp_fresh_conv["scan_init_scale"] is None

    hp_fresh_mlp = run_train.resolve_run_train_hparams(run_train.build_parser().parse_args(["--arch", "mlp"]))
    assert hp_fresh_mlp["arch"] == "mlp"
    assert math.isclose(float(hp_fresh_mlp["scan_init_scale"]), 0.06, abs_tol=1e-9)
    assert hp_fresh_mlp["critic_warmup"] == 25
    a = run_train.build_parser().parse_args([])
    assert a.arch == "perceptive_conv2d"
    assert a.include_micro_lips is True
    assert a.actor_scan_init_scale is None


def test_v3_run_s3_curriculum_unlock_smoothness_hinge_antivault_and_std_cap() -> None:
    assert math.isclose(RUN_CURR_FLIGHT_EMA_GATE, 0.005, abs_tol=1e-9)
    assert math.isclose(RUN_CURR_SUBSTEP_FLIGHT_GATE, 0.015, abs_tol=1e-9)
    assert math.isclose(RUN_CURR_STEP_INC, 0.00018, abs_tol=1e-9)
    assert math.isclose(RUN_VAULT_BAD_PENALTY, 5.50, abs_tol=1e-9)

    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    # 1) Curriculum stays locked below 0.005/0.015, unlocks at tier0_flight_ema > 0.005 OR substep flight > 0.015
    w = _MockRunWorld(num_envs=8)
    task = V3RunTask(w, V3RunTaskConfig(init_curr_level=0.08, seed=31))
    flat_idx = task.active_categories.index("flat_micro")
    task.env_cat_id[:] = flat_idx
    w.qpos[:, :2] = task.cat_center_xy[task.env_cat_id]
    w.torso_com[:, :2] = w.qpos[:, :2]
    task.prev_com[:, :2] = w.qpos[:, :2]
    task.bucket[:] = 4
    task.request[:, 0] = 0.80
    task.seg_from_rest[:] = False
    task.seg_elapsed[:] = 50
    task.ema_vel_course[:, 0] = 0.80
    task._refresh_command()
    w.next_vx = 0.80

    # restore() from a CUDA-saved s2 snapshot (curr_level=0.0, 16-byte RNG tensor) must preserve init_curr_level=0.08
    task.restore({"curr_level": 0.0, "progress": 1.0, "rng": torch.zeros(16, dtype=torch.uint8)})
    assert math.isclose(task.curr_level, 0.08, abs_tol=1e-9)

    # Below both gates (0.002 <= 0.005, 0.008 <= 0.015) -> must NOT advance
    task.tier0_vx_ema = 0.70
    task.tier0_up85_ema = 0.98
    task.tier0_flight_ema = 0.002
    task.tier0_substep_flight_ema = 0.008
    task.flight_ema[:] = 0.002
    w.next_foot_load_sub = torch.full((8, V3_SUBSTEPS, 2), 30.0, dtype=torch.float32)
    w.next_foot_z = torch.full((8, 2), 0.020, dtype=torch.float32)
    task.step(zeros)
    assert math.isclose(task.curr_level, 0.08, abs_tol=1e-9)

    # Above tier0_flight_ema gate (0.009 > 0.005) -> advances by exact 0.00018
    task.tier0_flight_ema = 0.009
    task.flight_ema[:] = 0.010
    task.step(zeros)
    assert math.isclose(task.curr_level, 0.08 + RUN_CURR_STEP_INC, abs_tol=1e-9)

    # Also unlocks via substep flight fraction > 0.015 even if event EMA is low
    lvl_pre_sub = task.curr_level
    task.tier0_flight_ema = 0.001
    task.flight_ema[:] = 0.001
    task.tier0_substep_flight_ema = 0.030
    w.next_foot_load_sub = torch.zeros((8, V3_SUBSTEPS, 2), dtype=torch.float32)
    w.next_foot_z = torch.full((8, 2), 0.045, dtype=torch.float32)
    _, _, _, _, _, st_sub = task.step(zeros)
    assert math.isclose(task.curr_level - lvl_pre_sub, RUN_CURR_STEP_INC, abs_tol=1e-9)
    assert "tier0_substep_flight_ema_mean" in st_sub
    assert "leg_max_delta_mean" in st_sub

    # 2) Explicit smoothness hinge penalty on leg_max_delta > 0.115 and > 0.145
    def _run_delta_probe(raw_leg_val: float) -> tuple[float, float]:
        pw = _MockRunWorld(num_envs=4)
        pt = V3RunTask(pw, V3RunTaskConfig(init_curr_level=0.0, seed=41))
        pt.env_cat_id[:] = pt.active_categories.index("flat_micro")
        pw.qpos[:, :2] = pt.cat_center_xy[pt.env_cat_id]
        pw.torso_com[:, :2] = pw.qpos[:, :2]
        pt.prev_com[:, :2] = pw.qpos[:, :2]
        pt.bucket[:] = 4
        pt.request[:, 0] = 0.80
        pt.seg_from_rest[:] = False
        pt.seg_elapsed[:] = 50
        pt._refresh_command()
        pw.next_vx = 0.80
        pw.next_foot_load_sub = torch.full((4, V3_SUBSTEPS, 2), 30.0, dtype=torch.float32)
        pw.next_foot_z = torch.full((4, 2), 0.020, dtype=torch.float32)
        pw.next_com_z = torch.full((4,), 0.345, dtype=torch.float32)
        act = torch.zeros((4, V3_N_JOINTS), dtype=torch.float32)
        pt.last_target.copy_(pt.center.expand(4, -1))
        pt.prev_target.copy_(pt.center.expand(4, -1))
        pt.previous.copy_(pt.encoded_center.expand(4, -1))
        pt.history[:, -1, 42:60] = pt.previous
        act[:, 7] = raw_leg_val  # right_hip_roll: isolated from foot_pitch / knee_abs / hard stops
        _, _, r, _, _, st = pt.step(act)
        return float(r.mean().item()), float(st["leg_max_delta_mean"].mean().item())

    r_small, d_small = _run_delta_probe(0.20)   # ~0.050 rad (< 0.132)
    r_mid, d_mid = _run_delta_probe(0.55)       # ~0.139 rad (in (0.132, 0.145))
    r_spike, d_spike = _run_delta_probe(0.75)   # ~0.189 rad (> 0.145, triggers +0.90 cliff + 10.0 hinge!)
    assert d_small < RUN_SMOOTH_HINGE_RAD < d_mid < RUN_SMOOTH_CLIFF_RAD < d_spike
    assert r_small - r_mid >= RUN_SMOOTH_HINGE_WEIGHT * (d_mid - RUN_SMOOTH_HINGE_RAD) - 1e-3
    assert r_mid - r_spike >= RUN_SMOOTH_CLIFF_PENALTY + RUN_SMOOTH_HINGE_WEIGHT * (d_spike - d_mid) - 1e-3

    # 3) Vaulting penalty (2.20) vs clean SLIP spring-mass stance on smooth_aerial 0.80 m/s
    def _run_stance_probe(vault: bool) -> tuple[float, float]:
        vw = _MockRunWorld(num_envs=4)
        vt = V3RunTask(vw, V3RunTaskConfig(init_curr_level=0.0, seed=51))
        vt.env_cat_id[:] = vt.active_categories.index("flat_micro")
        vw.qpos[:, :2] = vt.cat_center_xy[vt.env_cat_id]
        vw.torso_com[:, :2] = vw.qpos[:, :2]
        vt.prev_com[:, :2] = vw.qpos[:, :2]
        vt.bucket[:] = 4
        vt.request[:, 0] = 0.80
        vt.seg_from_rest[:] = False
        vt.seg_elapsed[:] = 50
        vt.desired_yaw[:] = 0.0
        vt.ema_vel_course[:, 0] = 0.80
        vt._refresh_command()
        vw.next_vx = 0.80
        z4 = torch.zeros((4, V3_N_JOINTS), dtype=torch.float32)
        vw.next_foot_load_sub = torch.tensor([[[60.0, 0.0], [60.0, 0.0]]], dtype=torch.float32).repeat(4, 1, 1)
        vw.next_foot_z = torch.tensor([[0.020, 0.060]], dtype=torch.float32).repeat(4, 1)
        vw.next_com_z = torch.full((4,), 0.350, dtype=torch.float32)
        vt.step(z4)
        vw.next_com_z = torch.full((4,), 0.358 if vault else 0.342, dtype=torch.float32)
        vt.step(z4)
        vw.next_com_z = torch.full((4,), 0.350, dtype=torch.float32)
        vt.step(z4)
        vw.next_foot_load_sub = torch.zeros((4, V3_SUBSTEPS, 2), dtype=torch.float32)
        vw.next_foot_z = torch.full((4, 2), 0.045, dtype=torch.float32)
        vw.next_com_z = torch.full((4,), 0.358, dtype=torch.float32)
        _, _, r_exit, _, _, st_exit = vt.step(z4)
        return float(r_exit.mean().item()), float(st_exit["slip_vault_fail"].item())

    r_slip, v_slip = _run_stance_probe(vault=False)
    r_vault, v_vault = _run_stance_probe(vault=True)
    assert v_slip == 0.0 and v_vault == 4.0
    assert r_slip - r_vault > 4.0  # boosted spring_ok + 2.20 vault_bad gap

    # 4) Resumed log_std cap strictly enforces std <= 0.040
    from tensordict import TensorDict

    sample_td = TensorDict(
        {"actor": torch.zeros((4, V3_OBS_DIM)), "privileged": torch.zeros((4, RUN_PRIVILEGED_DIM))},
        batch_size=[4],
    )
    ppo = build_v3_ppo(
        None,
        V3PPOConfig(total_updates=2, horizon=4, device="cpu", skill="run", init_std=0.025, min_std=0.015, max_std=0.040, use_symmetry=True),
        sample_obs=sample_td,
        symmetry_fn=run_symmetry_augment,
    )
    with torch.no_grad():
        ppo.actor.distribution.log_std_param.fill_(math.log(0.09))
    enforce_v3_clamped_std(ppo, 0.015, 0.040)
    assert float(ppo.actor.distribution.log_std_param.exp().max().item()) <= 0.040 + 1e-6


def test_v3_run_s4_wave6_stop_brake_mid_spawns_clearance_and_primary_metric() -> None:
    import mujoco
    from experiments.goose_v03_ppo.direct_locomotion import preserve_footprint, resting_center
    from experiments.goose_v03_ppo.v3.terrain_arena import V3CPUTerrainWorld

    # 1) Smooth/Tier-0 allocation >= 38% even at curr_level=1.0, and 12% kinetic braking episodes with 0% start_stop
    w_lvl1 = _run_curriculum_cat_weights(1.0, V3_TERRAIN_CATEGORIES)
    tier0_cats = {"flat_micro", "friction_compliance", "sensor_actuator_dr"}
    tier0_weight = sum(w for c, w in zip(V3_TERRAIN_CATEGORIES, w_lvl1) if c in tier0_cats)
    assert tier0_weight >= 0.38 - 1e-9, f"Expected >= 0.38 smooth/Tier-0 weight at curr=1.0, got {tier0_weight}"
    assert math.isclose(RUN_KINETIC_BRAKE_FRAC, 0.30, abs_tol=1e-9)
    assert math.isclose(RUN_FAIL_PENALTY, -45.0, abs_tol=1e-9)
    assert math.isclose(RUN_COURSE_COMPLETED_BONUS, 30.0, abs_tol=1e-9)
    assert math.isclose(RUN_MID_OBSTACLE_SPAWN_PROB, 0.50, abs_tol=1e-9)

    w256 = _MockRunWorld(num_envs=256)
    t256 = V3RunTask(w256, V3RunTaskConfig(init_curr_level=1.0, seed=71))
    assert int((t256.bucket == 0).sum().item()) == 0, "start_stop must remain strictly 0%!"
    kb_mask = t256.episode_mode == 3
    kb_frac = float(kb_mask.float().mean().item())
    assert 0.20 <= kb_frac <= 0.40, f"Expected ~30% kinetic brake episodes, got {kb_frac:.3f}"
    kb_dur_s = t256.seg_ticks_left[kb_mask].float() * 0.02
    assert float(kb_dur_s.min().item()) >= 1.38 and float(kb_dur_s.max().item()) <= 2.12
    assert float(t256.request[kb_mask, 0].min().item()) >= 0.34
    assert float(t256.request[kb_mask, 0].max().item()) <= 0.96
    # Verify turning arcs are active on a subset of kinetic braking episodes
    assert bool((t256.request[kb_mask, 2].abs() > 0.05).any().item())
    # Advancing kinetic brake from stage 0 -> stage 1 enters STOP_BRAKE (bucket == 0)
    kb_idx = kb_mask.nonzero().flatten()[:4]
    t256._configure_segment(kb_idx, stage=1)
    assert bool((t256.bucket[kb_idx] == 0).all().item())

    # 2) STOP_BRAKE decel transient (is_stop & seg_elapsed < 35) softens hinge by 0.5x while keeping >0.145 cliff intact!
    def _stop_smooth_probe(raw_leg_val: float, seg_elapsed: int) -> tuple[float, float]:
        sw = _MockRunWorld(num_envs=4)
        st_task = V3RunTask(sw, V3RunTaskConfig(init_curr_level=0.0, seed=73))
        st_task.env_cat_id[:] = st_task.active_categories.index("flat_micro")
        sw.qpos[:, :2] = st_task.cat_center_xy[st_task.env_cat_id]
        sw.torso_com[:, :2] = sw.qpos[:, :2]
        st_task.prev_com[:, :2] = sw.qpos[:, :2]
        st_task.bucket[:] = 0
        st_task.request[:] = 0.0
        st_task.seg_elapsed[:] = seg_elapsed
        st_task._refresh_command()
        sw.next_vx = 0.0
        sw.qvel[:] = 0.0
        sw.next_foot_load_sub = torch.full((4, V3_SUBSTEPS, 2), 30.0, dtype=torch.float32)
        sw.next_foot_z = torch.full((4, 2), 0.020, dtype=torch.float32)
        sw.next_com_z = torch.full((4,), 0.3415, dtype=torch.float32)
        st_task.last_target.copy_(st_task.center.expand(4, -1))
        st_task.prev_target.copy_(st_task.center.expand(4, -1))
        st_task.previous.copy_(st_task.encoded_center.expand(4, -1))
        st_task.history[:, -1, 42:60] = st_task.previous
        act = torch.zeros((4, V3_N_JOINTS), dtype=torch.float32)
        act[:, 7] = raw_leg_val
        _, _, r, _, _, st = st_task.step(act)
        return float(r.mean().item()), float(st["leg_max_delta_mean"].mean().item())

    r_dec_small, d_dec_s = _stop_smooth_probe(0.20, seg_elapsed=10)
    r_dec_mid, d_dec_m = _stop_smooth_probe(0.54, seg_elapsed=10)
    r_dec_spike, d_dec_k = _stop_smooth_probe(0.75, seg_elapsed=10)
    r_late_small, _ = _stop_smooth_probe(0.20, seg_elapsed=45)
    r_late_mid, _ = _stop_smooth_probe(0.54, seg_elapsed=45)
    assert d_dec_s < RUN_SMOOTH_HINGE_RAD < d_dec_m < RUN_SMOOTH_CLIFF_RAD < d_dec_k
    # During decel transient (<35 ticks), penalty jump from small->mid is strictly smaller (~0.5x) than late stop (>=35)
    pen_decel_mid = r_dec_small - r_dec_mid
    pen_late_mid = r_late_small - r_late_mid
    assert pen_decel_mid < 0.70 * pen_late_mid
    # Hard > 0.145 cliff (+1.50) remains intact even during STOP_BRAKE decel transient!
    assert (r_dec_mid - r_dec_spike) >= RUN_SMOOTH_CLIFF_PENALTY + RUN_STOP_DECEL_SMOOTH_SCALE * RUN_SMOOTH_HINGE_WEIGHT * (d_dec_k - d_dec_m) - 1e-3

    # 3) Eval index-0 invariance + real-MuJoCo validation of EVERY RUN_MID_OBSTACLE_SPAWN_SPECS coordinate (0 pen, 0 void)
    assert RUN_TILE_SPAWN_SPECS["slopes_multi"][0][:3] == (-0.35, 0.0, FLOOR_Z_BASE)
    assert RUN_TILE_SPAWN_SPECS["curbs_dropoffs"][0][:3] == (-0.35, 0.0, FLOOR_Z_BASE)
    assert RUN_TILE_SPAWN_SPECS["gaps_trenches"][0][:3] == (-0.35, 0.0, FLOOR_Z_BASE)
    assert RUN_TILE_SPAWN_SPECS["rough_cobbles"][0][:3] == (0.0, 0.0, FLOOR_Z_BASE)
    for tile in ("slopes_multi", "curbs_dropoffs", "gaps_trenches", "rough_cobbles"):
        assert tile in RUN_MID_OBSTACLE_SPAWN_SPECS and len(RUN_MID_OBSTACLE_SPAWN_SPECS[tile]) >= 4
        bnds = RUN_TILE_SAFE_BOUNDS[tile]
        for mass in ("light", "heavy"):
            cw = V3CPUTerrainWorld(mass=mass, tile_id=tile, hot=False, arena=False, seed=9001)
            flex_q = preserve_footprint(cw.spec, mass, resting_center(cw.spec, RUN_KNEE_BEND))
            tgt_flex = resting_center(cw.spec, RUN_KNEE_BEND).astype(np.float32)
            for lx, ly, tz, yaw, _, jxy in RUN_MID_OBSTACLE_SPAWN_SPECS[tile]:
                assert bnds[0] <= lx - jxy and lx + jxy <= bnds[1]
                assert bnds[2] <= ly - jxy and ly + jxy <= bnds[3]
                q = flex_q.copy()
                q[0], q[1], q[2] = lx, ly, float(flex_q[2]) + tz
                q[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
                cw.reset(tile_id=tile, qpos=q, qvel=np.zeros(cw.model.nv))
                mujoco.mj_forward(cw.model, cw.data)
                min_dist = min((float(cw.data.contact[ci].dist) for ci in range(int(cw.data.ncon))), default=0.0)
                assert min_dist >= -1e-4, f"{tile} {mass} ({lx},{ly},{tz}) world pen={min_dist}"
                sc = cw.query_height_scan(extero_valid=1.0).reshape(V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
                patch = sc[3:6, 4:7]
                assert float((patch <= -0.95).mean()) <= 0.25, f"{tile} {mass} ({lx},{ly}) void under feet"
                out = cw.step(tgt_flex, substeps=2)
                assert float(out["self_penetration_min_m"]) >= -1e-6
                assert float(out["torso_rot"][2, 2]) >= 0.95

    # 4) +30.0 forward course_completed bonus (anti-backward-exit!) + honest rough_surv_rate_mean & rough_comp_rate_mean
    def _course_exit_probe(forward_exit: bool) -> tuple[float, float, float]:
        cw = _MockRunWorld(num_envs=4)
        ct = V3RunTask(cw, V3RunTaskConfig(init_curr_level=1.0, seed=79))
        rc_idx = ct.active_categories.index("rough_cobbles")
        ct.env_cat_id[:] = rc_idx
        cx, cy = ct.cat_center_xy[rc_idx]
        ct.spawn_xy[:, 0] = cx
        ct.spawn_xy[:, 1] = cy
        ct.spawn_dir[:, 0] = 1.0
        ct.spawn_dir[:, 1] = 0.0
        # Place right past +x max bound (+1.90 -> forward_disp=+1.90) vs -x min bound (-0.95 -> forward_disp=-0.95)
        x_pos = float(cx) + (1.92 if forward_exit else -0.95)
        cw.qpos[:, 0] = x_pos
        cw.qpos[:, 1] = float(cy)
        cw.torso_com[:, 0] = x_pos
        cw.torso_com[:, 1] = float(cy)
        ct.prev_com[:, 0] = x_pos - 0.016
        ct.prev_com[:, 1] = float(cy)
        ct.bucket[:] = 4
        ct.request[:, 0] = 0.80
        ct.seg_from_rest[:] = False
        ct.seg_elapsed[:] = 50
        ct._refresh_command()
        cw.next_vx = 0.80
        cw.next_foot_load_sub = torch.full((4, V3_SUBSTEPS, 2), 30.0, dtype=torch.float32)
        cw.next_foot_z = torch.full((4, 2), 0.020, dtype=torch.float32)
        cw.next_com_z = torch.full((4,), 0.345, dtype=torch.float32)
        _, _, r, done, _, st = ct.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        assert bool(done.all().item())
        return float(r.mean().item()), float(st["rough_surv_rate_mean"].mean().item()), float(st["rough_comp_rate_mean"].mean().item())

    r_fwd, rsurv_fwd, rcomp_fwd = _course_exit_probe(forward_exit=True)
    r_bwd, rsurv_bwd, rcomp_bwd = _course_exit_probe(forward_exit=False)
    assert r_fwd - r_bwd >= RUN_COURSE_COMPLETED_BONUS - 1.0
    assert math.isclose(rsurv_fwd, 1.0, abs_tol=1e-6) and math.isclose(rcomp_fwd, 1.0, abs_tol=1e-6)
    assert math.isclose(rsurv_bwd, 1.0, abs_tol=1e-6) and math.isclose(rcomp_bwd, 0.0, abs_tol=1e-6)

    # 5) Height-scan-coupled swing-foot clearance boost when ahead_step > 0.03
    def _clearance_probe(swing_foot_z: float) -> float:
        qw = _MockRunWorld(num_envs=4)
        qt = V3RunTask(qw, V3RunTaskConfig(init_curr_level=1.0, seed=83))
        qt.env_cat_id[:] = qt.active_categories.index("curbs_dropoffs")
        qw.qpos[:, :2] = qt.cat_center_xy[qt.env_cat_id]
        qw.torso_com[:, :2] = qw.qpos[:, :2]
        qt.prev_com[:, :2] = qw.qpos[:, :2]
        qt.bucket[:] = 4
        qt.request[:, 0] = 0.75
        qt.seg_from_rest[:] = False
        qt.seg_elapsed[:] = 50
        qt.desired_yaw[:] = 0.0
        qt.ema_vel_course[:, 0] = 0.75
        qt._refresh_command()
        qw.next_vx = 0.75
        # Left stance, right unweighted swing foot at swing_foot_z
        qw.next_foot_load_sub = torch.tensor([[[60.0, 0.0], [60.0, 0.0]]], dtype=torch.float32).repeat(4, 1, 1)
        qw.next_foot_z = torch.tensor([[0.020, swing_foot_z]], dtype=torch.float32).repeat(4, 1)
        qw.next_com_z = torch.full((4,), 0.345, dtype=torch.float32)

        orig_step = qw.step

        def _step_with_curb(target: torch.Tensor, **kwargs: Any):
            v, sc = orig_step(target, **kwargs)
            grid = qw.raw_height_scan.view(4, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
            grid[:, 6:11, 2:9] += 0.12  # +12 cm curb directly ahead!
            return v, sc

        qw.step = _step_with_curb  # type: ignore[method-assign]
        _, _, r, _, _, _ = qt.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        return float(r.mean().item())

    r_low_clr = _clearance_probe(0.030)   # 10 mm clearance -> toe hits curb
    r_high_clr = _clearance_probe(0.150)  # 130 mm clearance -> clears +12 cm curb!
    assert r_high_clr - r_low_clr >= 0.45

    # 6) Fixed primary_metric: rough envs ignore bilat_air_sym/slip and scale with (0.5 + 0.5 * curr_level)
    def _prim_probe(cat_name: str, curr_lvl: float, air_sym: float) -> float:
        mw = _MockRunWorld(num_envs=4)
        mt = V3RunTask(mw, V3RunTaskConfig(init_curr_level=curr_lvl, seed=89))
        mt.env_cat_id[:] = mt.active_categories.index(cat_name)
        mw.qpos[:, :2] = mt.cat_center_xy[mt.env_cat_id]
        mw.torso_com[:, :2] = mw.qpos[:, :2]
        mt.prev_com[:, :2] = mw.qpos[:, :2]
        mt.bucket[:] = 4
        mt.request[:, 0] = 0.80
        mt.seg_from_rest[:] = False
        mt.seg_elapsed[:] = 50
        mt.desired_yaw[:] = 0.0
        mt.ema_vel_course[:, 0] = 0.80
        mt.air_l_ema[:] = air_sym
        mt.air_r_ema[:] = air_sym
        mt.slip_l_ema[:] = air_sym
        mt.slip_r_ema[:] = air_sym
        mt._refresh_command()
        mw.next_vx = 0.80
        mw.next_foot_load_sub = torch.full((4, V3_SUBSTEPS, 2), 30.0, dtype=torch.float32)
        mw.next_foot_z = torch.full((4, 2), 0.020, dtype=torch.float32)
        mw.next_com_z = torch.full((4,), 0.345, dtype=torch.float32)
        _, _, _, _, _, st = mt.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        return float(st["primary_metric_mean"].mean().item())

    p_rough_air0 = _prim_probe("rough_cobbles", curr_lvl=0.65, air_sym=0.0)
    p_rough_air1 = _prim_probe("rough_cobbles", curr_lvl=0.65, air_sym=0.95)
    p_rough_lvl1 = _prim_probe("rough_cobbles", curr_lvl=1.00, air_sym=0.0)
    assert math.isclose(p_rough_air0, p_rough_air1, abs_tol=1e-5), "Rough primary_metric must NOT depend on bilat_air_sym/slip!"
    assert math.isclose(p_rough_lvl1 / p_rough_air0, 1.0 / (0.5 + 0.5 * 0.65), rel_tol=1e-4)

    p_smooth_air0 = _prim_probe("flat_micro", curr_lvl=0.65, air_sym=0.0)
    p_smooth_air1 = _prim_probe("flat_micro", curr_lvl=0.65, air_sym=0.95)
    assert p_smooth_air1 - p_smooth_air0 >= 0.40, "Smooth primary_metric must still reward bilat_air_sym & slip!"

    # 7) Warm-start from run_v3_s3/resume.pt with --init-curr-level 0.65 --max-std 0.040 --lr 5e-5
    hp_ws = run_train.resolve_run_train_hparams(
        run_train.build_parser().parse_args(
            ["--init-weights", "run_v3_s3/resume.pt", "--init-curr-level", "0.65", "--max-std", "0.040", "--lr", "5e-5"]
        )
    )
    assert math.isclose(float(hp_ws["init_curr_level"]), 0.65, abs_tol=1e-9)
    assert hp_ws["override_curr_level"] is True
    assert math.isclose(float(hp_ws["max_std"]), 0.040, abs_tol=1e-9)
    assert math.isclose(float(hp_ws["lr"]), 5e-5, abs_tol=1e-12)
    assert hp_ws["scan_init_scale"] is None

    rw = _MockRunWorld(num_envs=4)
    rt = V3RunTask(rw, V3RunTaskConfig(init_curr_level=0.65, override_curr_level=True, seed=97))
    rt.restore({"curr_level": 1.0, "progress": 1.0, "rng": torch.zeros(16, dtype=torch.uint8)})
    assert math.isclose(rt.curr_level, 0.65, abs_tol=1e-9)


def test_v3_run_s5_wave7_conv2d_capture_point_braking_antitrip_and_eval(tmp_path: Path) -> None:
    import time
    from tensordict import TensorDict
    from experiments.goose_v03_ppo.v3.abi import export_v3_onnx
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import V3PerceptiveConvActor

    # 1) Two-phase Capture-Point braking: cyclic clock in DECEL_CATCH, static (0,1) in STAND_SETTLE,
    #    no tick-0 unilateral penalty in DECEL_CATCH, Capture-Point catch-step reward, and 1.0x scale
    def _brake_probe(
        *,
        speed_x: float,
        seg_elapsed: int,
        foot_front_x: float,
        bilateral: bool,
        com_z: float = 0.3165,
        peak_run_vx: float = 0.80,
    ) -> tuple[float, torch.Tensor]:
        bw = _MockRunWorld(num_envs=4)
        bt = V3RunTask(bw, V3RunTaskConfig(init_curr_level=0.0, seed=101, stumble_dr_enabled=False))
        bt.env_cat_id[:] = bt.active_categories.index("flat_micro")
        cx, cy = bt.cat_center_xy[bt.env_cat_id[0]]
        bw.qpos[:, 0] = float(cx)
        bw.qpos[:, 1] = float(cy)
        bw.qvel[:, 0] = float(speed_x)
        bw.torso_com[:, 0] = float(cx)
        bw.torso_com[:, 1] = float(cy)
        bt.prev_com[:, 0] = float(cx)
        bt.prev_com[:, 1] = float(cy)
        bt.bucket[:] = 0
        bt.request[:] = 0.0
        bt.seg_elapsed[:] = seg_elapsed
        bt.peak_run_vx[:] = float(peak_run_vx)
        bt.phase[:] = 0.75  # non-trivial cyclic phase (sin != 0)
        bt._refresh_command()
        bw.next_vx = speed_x
        fz_row = [[30.0, 30.0], [30.0, 30.0]] if bilateral else [[60.0, 0.0], [60.0, 0.0]]
        bw.next_foot_load_sub = torch.tensor([fz_row], dtype=torch.float32).repeat(4, 1, 1)
        bw.next_foot_z = torch.full((4, 2), 0.020, dtype=torch.float32)
        bw.next_com_z = torch.full((4,), com_z, dtype=torch.float32)
        next_cx = float(cx) + float(speed_x) * 0.02
        bw.foot_pos[:, 0, 1] = float(cy) + 0.08
        bw.foot_pos[:, 1, 1] = float(cy) - 0.08
        bt.prev_foot_xy[:, 0, 0] = next_cx + float(foot_front_x)
        bt.prev_foot_xy[:, 1, 0] = next_cx - 0.02
        bt.prev_foot_xy[:, 0, 1] = float(cy) + 0.08
        bt.prev_foot_xy[:, 1, 1] = float(cy) - 0.08
        bt.last_target.copy_(bt.center.expand(4, -1))
        bt.prev_target.copy_(bt.center.expand(4, -1))
        bt.previous.copy_(bt.encoded_center.expand(4, -1))

        orig_step = bw.step

        def _step_custom(target: torch.Tensor, **kwargs: Any):
            v, sc = orig_step(target, **kwargs)
            bw.foot_pos[:, 0, 0] = bw.torso_com[:, 0] + float(foot_front_x)
            bw.foot_pos[:, 1, 0] = bw.torso_com[:, 0] - 0.02
            bw.foot_pos[:, 0, 1] = bw.torso_com[:, 1] + 0.08
            bw.foot_pos[:, 1, 1] = bw.torso_com[:, 1] - 0.08
            bw.qvel[:, 0] = float(speed_x)
            return v, sc

        bw.step = _step_custom  # type: ignore[method-assign]
        _, _, r, _, _, _ = bt.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        return float(r.mean().item()), bt.clock[0].clone()

    # DECEL_CATCH at speed=0.80 m/s (cp_offset = 0.80 / 5.54 = 0.144 m): cyclic clock active!
    r_cp_good, clk_decel = _brake_probe(speed_x=0.80, seg_elapsed=5, foot_front_x=0.144, bilateral=False)
    r_cp_behind, _ = _brake_probe(speed_x=0.80, seg_elapsed=5, foot_front_x=-0.05, bilateral=False)
    r_cp_bilat, _ = _brake_probe(speed_x=0.80, seg_elapsed=5, foot_front_x=0.144, bilateral=True)
    assert abs(float(clk_decel[0].item())) > 0.1, f"DECEL_CATCH must keep cyclic clock active, got {clk_decel}"
    assert r_cp_good - r_cp_behind > 0.65, "Capture-Point catch-step foot placement must be strongly rewarded!"
    # No tick-0 -1.00 * (~bilateral_st) penalty during DECEL_CATCH!
    assert abs(r_cp_good - r_cp_bilat) < 0.05, f"DECEL_CATCH must not penalize unilateral catch-step: {r_cp_good} vs {r_cp_bilat}"

    # STAND_SETTLE (speed=0.0 <= 0.15 & seg_elapsed >= 35 & CoM inside support): static (0,1) clock & bilateral penalty active!
    r_settle_bi, clk_settle = _brake_probe(speed_x=0.0, seg_elapsed=45, foot_front_x=0.02, bilateral=True, com_z=0.3415)
    r_settle_uni, _ = _brake_probe(speed_x=0.0, seg_elapsed=45, foot_front_x=0.02, bilateral=False, com_z=0.3415)
    torch.testing.assert_close(clk_settle, torch.tensor(V3_NON_CYCLIC_CLOCK, dtype=torch.float32), atol=1e-6, rtol=1e-6)
    assert r_settle_bi > 2.5, f"1.0x STAND_SETTLE reward should be > 2.5, got {r_settle_bi}"
    assert r_settle_bi - r_settle_uni >= 1.60, "STAND_SETTLE must strongly prefer bilateral stance (+0.70 vs -1.00)!"

    # Mirror involution holds for cyclic DECEL_CATCH (stand mode + nonzero sin clock)
    rng = torch.Generator().manual_seed(123)
    obs_dc = torch.randn((4, V3_OBS_DIM), generator=rng)
    obs_dc[:, V3_COMMAND_SLICE] = 0.0
    obs_dc[:, V3_COMMAND_SLICE.start + 11] = 1.0  # stand mode
    obs_dc[:, 60:62] = torch.tensor([math.sin(0.9), math.cos(0.9)])
    obs_dc_m = mirror_run_actor_obs(obs_dc)
    torch.testing.assert_close(obs_dc_m[:, 60:62], -obs_dc[:, 60:62], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mirror_run_actor_obs(obs_dc_m), obs_dc, atol=1e-6, rtol=1e-6)

    # 2) Anti-tripping: exact sole toe/heel clearance, pen_stumble (foot_horiz_force), swing dorsiflexion,
    #    swing-foot stumble impulse DR (10-25 N, 2-3 ticks), and all-18 smoothness (j1 neck_pitch cliff)
    def _antitrip_probe(*, swing_horiz_force_n: float = 0.0, sole_pitch_rad: float = 0.175, upper_whip: float = 0.0) -> tuple[float, dict[str, Any]]:
        aw = _MockRunWorld(num_envs=4)
        aw.foot_horiz_force = torch.tensor([[9.0, float(swing_horiz_force_n)]], dtype=torch.float32).repeat(4, 1)
        aw.left_foot_body = 2
        aw.right_foot_body = 3

        def _sole_clr(*, use_height_scan: bool = False) -> dict[str, torch.Tensor]:
            del use_height_scan
            return {
                "min_clear": torch.tensor([[0.0, 0.04]], dtype=torch.float32).repeat(4, 1),
                "toe_clear": torch.tensor([[0.0, 0.05]], dtype=torch.float32).repeat(4, 1),
                "heel_clear": torch.tensor([[0.0, 0.04]], dtype=torch.float32).repeat(4, 1),
                "toe_valid": torch.ones((4, 2), dtype=torch.bool),
                "heel_valid": torch.ones((4, 2), dtype=torch.bool),
                "sole_pitch_rad": torch.tensor([[0.0, float(sole_pitch_rad)]], dtype=torch.float32).repeat(4, 1),
            }

        aw.compute_sole_clearance = _sole_clr  # type: ignore[attr-defined]
        at = V3RunTask(aw, V3RunTaskConfig(init_curr_level=0.0, seed=107, stumble_dr_enabled=False))
        at.env_cat_id[:] = at.active_categories.index("flat_micro")
        aw.qpos[:, :2] = at.cat_center_xy[at.env_cat_id]
        aw.torso_com[:, :2] = aw.qpos[:, :2]
        at.prev_com[:, :2] = aw.qpos[:, :2]
        at.bucket[:] = 4
        at.request[:, 0] = 0.80
        at.seg_from_rest[:] = False
        at.seg_elapsed[:] = 50
        at.desired_yaw[:] = 0.0
        at.ema_vel_course[:, 0] = 0.80
        at._refresh_command()
        aw.next_vx = 0.80
        aw.next_foot_load_sub = torch.tensor([[[60.0, 0.0], [60.0, 0.0]]], dtype=torch.float32).repeat(4, 1, 1)
        aw.next_foot_z = torch.tensor([[0.020, 0.060]], dtype=torch.float32).repeat(4, 1)
        aw.next_com_z = torch.full((4,), 0.345, dtype=torch.float32)
        at.last_target.copy_(at.center.expand(4, -1))
        at.prev_target.copy_(at.center.expand(4, -1))
        at.previous.copy_(at.encoded_center.expand(4, -1))
        act = torch.zeros((4, V3_N_JOINTS), dtype=torch.float32)
        act[:, 1] = upper_whip  # neck_pitch (upper body joint!)
        _, _, r, _, _, st = at.step(act)
        return float(r.mean().item()), st

    r_clean, st_clean = _antitrip_probe(swing_horiz_force_n=0.0, sole_pitch_rad=0.175)
    r_stub, st_stub = _antitrip_probe(swing_horiz_force_n=120.0, sole_pitch_rad=0.175)
    r_plantar, _ = _antitrip_probe(swing_horiz_force_n=0.0, sole_pitch_rad=-0.20)
    r_whip, st_whip = _antitrip_probe(swing_horiz_force_n=0.0, sole_pitch_rad=0.175, upper_whip=0.80)
    assert float(st_clean["stumble_events"].item()) == 0.0
    assert float(st_stub["stumble_events"].item()) == 4.0
    assert r_clean - r_stub > 1.0, "pen_stumble must strongly penalize 120 N swing-foot horizontal stub!"
    assert r_clean - r_plantar > 0.20, "Toe-up swing dorsiflexion (+10 deg) must beat toe-down plantarflexion (-11 deg)!"
    assert float(st_whip["all_max_delta_mean"].mean().item()) > RUN_SMOOTH_CLIFF_RAD
    assert r_clean - r_whip > RUN_SMOOTH_CLIFF_PENALTY, "All-18 smoothness cliff must penalize upper-body j1 head-whip!"

    # Verify swing-foot backward stumble impulse DR injects 10-25 N backward onto swing foot for 2-3 ticks then clears
    dw = _MockRunWorld(num_envs=16)
    dw.left_foot_body = 2
    dw.right_foot_body = 3
    dt = V3RunTask(
        dw,
        V3RunTaskConfig(
            init_curr_level=0.0,
            seed=109,
            stumble_dr_enabled=True,
            stumble_dr_prob_per_tick=1.0,
            stumble_dr_force_range_n=(10.0, 25.0),
            stumble_dr_ticks_range=(2, 3),
        ),
    )
    dt.age[:] = 30
    dt.bucket[:] = 4
    dw.foot_load_sub = torch.tensor([[[60.0, 0.0], [60.0, 0.0]]], dtype=torch.float32).repeat(16, 1, 1)
    dw.foot_normal_sub = dw.foot_load_sub.clone()
    dt._apply_swing_stumble_dr()
    rf_xy = dw.xfrc_applied[:, 3, :2]
    lf_xy = dw.xfrc_applied[:, 2, :2]
    assert float(lf_xy.abs().max().item()) == 0.0  # stance foot untouched
    assert float(rf_xy[:, 0].max().item()) <= -10.0 + 1e-4  # backward (-X) impulse >= 10 N
    assert float(rf_xy[:, 0].min().item()) >= -25.0 - 1e-4  # <= 25 N
    assert float(dw.xfrc_applied[:, dw.torso_id, :].abs().max().item()) == 0.0  # torso wrench untouched
    # Step 3 more times with prob=0 so impulse expires cleanly back to 0
    dt.cfg = V3RunTaskConfig(init_curr_level=0.0, seed=109, stumble_dr_enabled=True, stumble_dr_prob_per_tick=0.0)
    for _ in range(3):
        dt._apply_swing_stumble_dr()
    assert float(dw.xfrc_applied[:, 3, :2].abs().max().item()) == 0.0

    # 3) Fresh arch="perceptive_conv2d" PPO + ONNX opset-17 export parity (<1e-5) + latency (<1.5 ms) + Perceptive==Blind at u=0
    cw = _MockRunWorld(num_envs=8)
    ct = V3RunTask(cw, V3RunTaskConfig(init_curr_level=0.0, seed=113, stumble_dr_enabled=False))
    obs0 = ct.observe()
    ppo = build_v3_ppo(
        ct,
        V3PPOConfig(
            total_updates=2,
            horizon=4,
            device="cpu",
            skill="run",
            arch="perceptive_conv2d",
            init_std=0.14,
            min_std=0.020,
            max_std=0.30,
            use_symmetry=True,
        ),
        sample_obs=obs0,
        symmetry_fn=run_symmetry_augment,
    )
    assert isinstance(ppo.actor, V3PerceptiveConvActor)
    onnx_p = tmp_path / "run_conv2d.onnx"
    export_v3_onnx(ppo.actor, ct.actions, onnx_p, obs0["actor"], metadata={"skill": "run", "arch": "perceptive_conv2d"})
    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    probe_obs = obs0["actor"][:1].clone()
    probe_obs[:, V3_EXTERO_VALID_SLICE.start] = 1.0
    probe_obs[:, V3_HEIGHT_SCAN_SLICE] = 0.25
    probe_blind = probe_obs.clone()
    probe_blind[:, V3_EXTERO_AND_SCAN_SLICE] = 0.0
    ppo.actor.eval()
    with torch.no_grad():
        td_p = TensorDict({"actor": probe_obs}, batch_size=[1])
        td_b = TensorDict({"actor": probe_blind}, batch_size=[1])
        pt_p = ct.actions(ppo.actor(td_p, stochastic_output=False), probe_obs).numpy()
        pt_b = ct.actions(ppo.actor(td_b, stochastic_output=False), probe_blind).numpy()
    ort_p = sess.run(["targets"], {"obs": probe_obs.numpy()})[0]
    ort_b = sess.run(["targets"], {"obs": probe_blind.numpy()})[0]
    assert float(np.max(np.abs(pt_p - ort_p))) < 1e-5
    assert float(np.max(np.abs(ort_p - ort_b))) < 1e-6, "Zero-init residual must satisfy Perceptive == Blind at update 0!"
    t0 = time.perf_counter()
    for _ in range(50):
        sess.run(["targets"], {"obs": probe_obs.numpy()})
    lat_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    assert lat_ms < 1.5, f"Expected CPU ORT latency < 1.5 ms, got {lat_ms:.3f} ms"

    # 4) Verify v3/run/eval.py source enforces stop_tested on stop_ran_ticks >= 1 and cyclic braking clock (> 0.15 m/s)
    eval_src = inspect.getsource(run_eval.run_v3_run_trial)
    assert "stop_ran_ticks >= 1" in eval_src
    assert "speed_xy_now > 0.15" in eval_src
    assert "seed=int(seed)" in inspect.getsource(run_eval.evaluate_v3_run_onnx)


def test_v3_run_s6_fixed_lr_peak_vx_gate_smooth_bridge_and_kb_timing() -> None:
    # 1) Fresh perceptive_conv2d strictly uses fixed lr=3e-4 (no adaptive KL collapse) with init/min/max std = 0.14/0.020/0.30
    hp = run_train.resolve_run_train_hparams(run_train.build_parser().parse_args([]))
    assert hp["arch"] == "perceptive_conv2d"
    assert hp["schedule"] == "fixed"
    assert math.isclose(float(hp["lr"]), 3.0e-4, abs_tol=1e-12)
    assert math.isclose(float(hp["init_std"]), 0.14, abs_tol=1e-9)
    assert math.isclose(float(hp["min_std"]), 0.020, abs_tol=1e-9)
    assert math.isclose(float(hp["max_std"]), 0.30, abs_tol=1e-9)

    # 2) Episode mode fractions sum to 1.0 (0.28 / 0.18 / 0.24 / 0.30) and kb_dur lies in [1.40, 2.10] s with 0.65 s ramp
    cfg = V3RunTaskConfig(init_curr_level=0.0, seed=131, stumble_dr_enabled=False)
    assert math.isclose(cfg.direct_stand_frac, 0.28, abs_tol=1e-9)
    assert math.isclose(cfg.walk_ramp_frac, 0.18, abs_tol=1e-9)
    assert math.isclose(cfg.sustained_run_frac, 0.24, abs_tol=1e-9)
    assert math.isclose(cfg.kinetic_brake_frac, 0.30, abs_tol=1e-9)
    assert math.isclose(cfg.kb_acc_ramp_s, 0.65, abs_tol=1e-9)
    assert math.isclose(cfg.acc_ramp_s, 1.2, abs_tol=1e-9)
    assert math.isclose(cfg.min_run_gate_speed, 0.18, abs_tol=1e-9)

    w128 = _MockRunWorld(num_envs=128)
    t128 = V3RunTask(w128, cfg)
    kb_m = t128.episode_mode == 3
    assert bool(kb_m.any())
    kb_dur_s = t128.seg_ticks_left[kb_m].float() * 0.02
    assert float(kb_dur_s.min().item()) >= 1.40 - 0.02
    assert float(kb_dur_s.max().item()) <= 2.10 + 0.02
    assert bool(t128.seg_from_rest[kb_m].all().item())

    # 3) peak_run_vx tracks max running vx, survives stage 0 -> stage 1 STOP_BRAKE, resets ONLY on stage 0 / reset()
    w = _MockRunWorld(num_envs=4)
    t = V3RunTask(w, V3RunTaskConfig(init_curr_level=0.0, seed=137, stumble_dr_enabled=False))
    assert float(t.peak_run_vx.abs().max().item()) == 0.0
    t.env_cat_id[:] = t.active_categories.index("flat_micro")
    t.episode_mode[:] = 3
    t._configure_segment(torch.arange(4, dtype=torch.long), stage=0)
    cx, cy = t.cat_center_xy[t.env_cat_id[0]]
    w.qpos[:, 0] = float(cx)
    w.qpos[:, 1] = float(cy)
    w.torso_com[:, 0] = float(cx)
    w.torso_com[:, 1] = float(cy)
    t.prev_com[:, 0] = float(cx)
    t.prev_com[:, 1] = float(cy)
    t.desired_yaw[:] = 0.0
    t.ema_vel_course[:, 0] = 0.62
    t.bucket[:] = 4
    t.request[:, 0] = 0.75
    t._refresh_command()
    w.next_vx = 0.65
    w.next_foot_load_sub = torch.tensor([[[60.0, 0.0], [60.0, 0.0]]], dtype=torch.float32).repeat(4, 1, 1)
    w.next_foot_z = torch.tensor([[0.020, 0.060]], dtype=torch.float32).repeat(4, 1)
    w.next_com_z = torch.full((4,), 0.345, dtype=torch.float32)
    z4 = torch.zeros((4, V3_N_JOINTS), dtype=torch.float32)
    t.step(z4)
    peak_after_run = float(t.peak_run_vx.mean().item())
    assert peak_after_run >= 0.62, f"Expected peak_run_vx >= 0.62 during run, got {peak_after_run}"
    # Transition stage 0 -> stage 1 (STOP_BRAKE): peak_run_vx MUST NOT reset!
    t._configure_segment(torch.arange(4, dtype=torch.long), stage=1)
    assert bool((t.bucket == 0).all().item())
    assert math.isclose(float(t.peak_run_vx.mean().item()), peak_after_run, abs_tol=1e-6)
    # New stage 0 segment or reset(mask) MUST reset peak_run_vx back to 0.0
    t._configure_segment(torch.tensor([0, 1], dtype=torch.long), stage=0)
    assert float(t.peak_run_vx[:2].abs().max().item()) == 0.0
    assert math.isclose(float(t.peak_run_vx[2].item()), peak_after_run, abs_tol=1e-6)
    t.reset(torch.tensor([False, False, True, True]))
    assert float(t.peak_run_vx.abs().max().item()) == 0.0

    # 4) run_earned gates stop_reward: genuine run (>=0.50 m/s) keeps full 1.0x (>2.5), 0.25 m/s idle capped at 0.15x
    def _settle_by_peak(peak_vx: float) -> float:
        sw = _MockRunWorld(num_envs=4)
        st = V3RunTask(sw, V3RunTaskConfig(init_curr_level=0.0, seed=139, stumble_dr_enabled=False))
        st.env_cat_id[:] = st.active_categories.index("flat_micro")
        scx, scy = st.cat_center_xy[st.env_cat_id[0]]
        sw.qpos[:, 0] = float(scx)
        sw.qpos[:, 1] = float(scy)
        sw.qvel[:] = 0.0
        sw.torso_com[:, 0] = float(scx)
        sw.torso_com[:, 1] = float(scy)
        st.prev_com[:, 0] = float(scx)
        st.prev_com[:, 1] = float(scy)
        st.bucket[:] = 0
        st.request[:] = 0.0
        st.seg_elapsed[:] = 45
        st.peak_run_vx[:] = float(peak_vx)
        st._refresh_command()
        sw.next_vx = 0.0
        sw.next_foot_load_sub = torch.full((4, V3_SUBSTEPS, 2), 30.0, dtype=torch.float32)
        sw.next_foot_z = torch.full((4, 2), 0.020, dtype=torch.float32)
        sw.next_com_z = torch.full((4,), 0.3415, dtype=torch.float32)
        sw.foot_pos[:, 0, 1] = float(scy) + 0.08
        sw.foot_pos[:, 1, 1] = float(scy) - 0.08
        st.prev_foot_xy[:, :, 0] = float(scx)
        st.prev_foot_xy[:, 0, 1] = float(scy) + 0.08
        st.prev_foot_xy[:, 1, 1] = float(scy) - 0.08
        st.last_target.copy_(st.center.expand(4, -1))
        st.prev_target.copy_(st.center.expand(4, -1))
        st.previous.copy_(st.encoded_center.expand(4, -1))
        _, _, r, _, _, _ = st.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        return float(r.mean().item())

    r_idle = _settle_by_peak(0.25)
    r_mid = _settle_by_peak(0.375)
    r_earned = _settle_by_peak(0.75)
    assert r_earned > 2.5, f"Genuine run (>=0.50 m/s) must keep full 1.0x STAND_SETTLE reward > 2.5, got {r_earned}"
    assert r_idle < 0.75, f"0.25 m/s idle must be capped at 0.15x stop_reward, got {r_idle}"
    assert r_idle < r_mid < r_earned and (r_earned - r_idle) > 2.5

    # 5) Smooth 0.18..0.35 m/s acceleration bridge (forward_gate > 0 at vx=0.26, run_pen_gate == 0 below 0.30)
    def _bridge_probe(*, vx_val: float, airborne: bool) -> float:
        gw = _MockRunWorld(num_envs=4)
        gt = V3RunTask(gw, V3RunTaskConfig(init_curr_level=0.0, seed=149, stumble_dr_enabled=False))
        gt.env_cat_id[:] = gt.active_categories.index("flat_micro")
        gcx, gcy = gt.cat_center_xy[gt.env_cat_id[0]]
        gw.qpos[:, 0] = float(gcx)
        gw.qpos[:, 1] = float(gcy)
        gw.torso_com[:, 0] = float(gcx)
        gw.torso_com[:, 1] = float(gcy)
        gt.prev_com[:, 0] = float(gcx)
        gt.prev_com[:, 1] = float(gcy)
        gt.desired_yaw[:] = 0.0
        gt.ema_vel_course[:, 0] = float(vx_val)
        gt.bucket[:] = 4
        gt.request[:, 0] = 0.75
        gt.seg_from_rest[:] = False
        gt.seg_elapsed[:] = 20
        gt.phase[:] = 0.0  # crossing_air window (sin_ph == 0 -> w_air == 1)
        gt._refresh_command()
        gw.next_vx = float(vx_val)
        if airborne:
            gw.next_foot_load_sub = torch.zeros((4, V3_SUBSTEPS, 2), dtype=torch.float32)
            gw.next_foot_z = torch.full((4, 2), 0.050, dtype=torch.float32)
        else:
            gw.next_foot_load_sub = torch.full((4, V3_SUBSTEPS, 2), 30.0, dtype=torch.float32)
            gw.next_foot_z = torch.full((4, 2), 0.020, dtype=torch.float32)
        gw.next_com_z = torch.full((4,), 0.345, dtype=torch.float32)
        gt.last_target.copy_(gt.center.expand(4, -1))
        gt.prev_target.copy_(gt.center.expand(4, -1))
        gt.previous.copy_(gt.encoded_center.expand(4, -1))
        _, _, r, _, _, _ = gt.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        return float(r.mean().item())

    # At vx=0.26 and vx=0.32 m/s (inside the 0.18..0.35 bridge, both < old 0.35 cliff):
    # forward_gate scales smoothly upward so aerial crossing beats double-support more than at vx=0.10 (forward_gate==0)!
    r_32_air = _bridge_probe(vx_val=0.32, airborne=True)
    r_32_ds = _bridge_probe(vx_val=0.32, airborne=False)
    r_26_air = _bridge_probe(vx_val=0.26, airborne=True)
    r_26_ds = _bridge_probe(vx_val=0.26, airborne=False)
    r_10_air = _bridge_probe(vx_val=0.10, airborne=True)
    r_10_ds = _bridge_probe(vx_val=0.10, airborne=False)
    d32 = r_32_air - r_32_ds
    d26 = r_26_air - r_26_ds
    d10 = r_10_air - r_10_ds
    assert d26 - d10 > 0.05, f"Smooth 0.18..0.35 bridge must unlock flight reward at vx=0.26 vs vx=0.10: d26={d26:.4f}, d10={d10:.4f}"
    assert d32 > d26 > d10, f"Smooth 0.18..0.35 bridge must be strictly monotonic: d32={d32:.4f}, d26={d26:.4f}, d10={d10:.4f}"


def test_v3_run_warmstart_perceptive_conv2d_zero_init_ppo_load_and_onnx_parity(tmp_path: Path) -> None:
    from tensordict import TensorDict
    from experiments.goose_v03_ppo.v3.abi import V3_PROPRIO_DIM
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import V3PerceptiveConvActor

    teacher = default_v2_run_teacher_onnx()
    bc_npz = tmp_path / "bc_conv2d_smoke.npz"
    out_dir = tmp_path / "run_bc_conv2d_smoke"

    c_sum = collect_v3_run_teacher_demos(
        teacher,
        bc_npz,
        n_episodes=2,
        tiles=("open_rough_flat", "flat"),
        masses=("light",),
        workers=1,
        seed=19,
    )
    assert c_sum["kept_episodes"] >= 1
    with np.load(bc_npz, allow_pickle=False) as d:
        obs_arr = d["obs"]

    res = train_v3_run_bc_warmstart(
        bc_npz,
        out_dir,
        arch="perceptive_conv2d",
        epochs=2,
        batch_size=256,
        init_std=0.05,
        seed=19,
        device="cpu",
    )
    assert res["arch"] == "perceptive_conv2d"
    assert res["max_beak_abs"] == 0.0
    assert res["extero_weight_std"] == 0.0
    assert res["extero_weight_max_abs"] == 0.0
    assert res["max_perc_vs_blind_diff_rad"] == 0.0
    assert (out_dir / "init_weights.pt").is_file()
    assert (out_dir / "actor.onnx").is_file()
    assert (out_dir / "policy_v3.json").is_file()

    receipt = json.loads((out_dir / "policy_v3.json").read_text(encoding="utf-8"))
    assert receipt["metadata"]["arch"] == "perceptive_conv2d"
    assert receipt["ort_parity_max_abs_rad"]["overall"] < 1e-5
    assert receipt["quiet_beak_verified"] is True

    # Strict load into build_v3_ppo(..., arch="perceptive_conv2d") + verify 256-D proprio-only normalizer & zero extero_proj
    sample_td = TensorDict(
        {"actor": torch.zeros((4, V3_OBS_DIM)), "privileged": torch.zeros((4, RUN_PRIVILEGED_DIM))},
        batch_size=[4],
    )
    ppo = build_v3_ppo(
        None,
        V3PPOConfig(
            total_updates=5,
            horizon=4,
            device="cpu",
            skill="run",
            arch="perceptive_conv2d",
            init_std=0.05,
            min_std=0.015,
            max_std=0.24,
            use_symmetry=True,
        ),
        sample_obs=sample_td,
        symmetry_fn=run_symmetry_augment,
    )
    assert isinstance(ppo.actor, V3PerceptiveConvActor)
    load_v3_weights(
        ppo,
        out_dir / "init_weights.pt",
        actor_scan_init_scale=None,
        freeze_actor_extero=False,
    )
    assert tuple(ppo.actor.obs_normalizer._mean.shape) == (1, V3_PROPRIO_DIM)
    assert float(ppo.actor.extero_proj.weight.abs().max().item()) == 0.0
    assert float(ppo.actor.extero_proj.bias.abs().max().item()) == 0.0
    assert ppo.actor.extero_proj.weight.requires_grad is True

    # Verify ONNX export parity < 1e-5 against PyTorch actor AND bit-exact Blind == Perceptive at u=0
    spec = spec_for("light", load_model("light"))
    tgt_map = V3UnifiedTargets(spec, action_gain=RUN_ACTION_GAIN, knee_bend=RUN_KNEE_BEND)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_dir / "actor.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    perc_m = obs_arr[:, V3_EXTERO_VALID_SLICE.start] > 0.5
    probe_p = obs_arr[perc_m][:4].astype(np.float32)
    probe_p[:, V3_HEIGHT_SCAN_SLICE] = -1.0  # harsh void cells must still yield exact 0.0 diff at u=0
    probe_b = probe_p.copy()
    probe_b[:, V3_EXTERO_AND_SCAN_SLICE] = 0.0

    ppo.actor.eval()
    with torch.no_grad():
        t_p = torch.from_numpy(probe_p)
        pt_p = tgt_map(ppo.actor(TensorDict({"actor": t_p}, batch_size=[4]), stochastic_output=False), t_p).numpy()
    ort_p = sess.run(["targets"], {"obs": probe_p})[0]
    ort_b = sess.run(["targets"], {"obs": probe_b})[0]
    assert np.isfinite(ort_p).all() and np.isfinite(ort_b).all()
    assert float(np.max(np.abs(pt_p - ort_p))) < 1e-5
    assert float(np.max(np.abs(ort_p - ort_b))) == 0.0
    assert float(np.max(np.abs(ort_p[:, V3_BEAK_AXIS]))) == 0.0


def test_v3_run_s8_tier0_cruise_gate_antivault_smooth_and_decel_tilt() -> None:
    # 1) Exact s8/s9 constants (eval.py strict <= 0.15 smoothness gate stays untouched)
    assert math.isclose(RUN_CURR_FLIGHT_EMA_GATE, 0.005, abs_tol=1e-9)
    assert math.isclose(RUN_CURR_SUBSTEP_FLIGHT_GATE, 0.015, abs_tol=1e-9)
    assert math.isclose(RUN_VAULT_BAD_PENALTY, 5.50, abs_tol=1e-9)
    assert math.isclose(RUN_SLIP_DIP_WEIGHT, 2.00, abs_tol=1e-9)
    assert math.isclose(RUN_GAIT_EVENT_PEN_MAX, 7.50, abs_tol=1e-9)
    assert math.isclose(RUN_SMOOTH_HINGE_RAD, 0.132, abs_tol=1e-9)
    assert math.isclose(RUN_SMOOTH_CLIFF_RAD, 0.145, abs_tol=1e-9)
    assert math.isclose(RUN_SMOOTH_CLIFF_PENALTY, 0.90, abs_tol=1e-9)

    zeros = torch.zeros((8, V3_N_JOINTS), dtype=torch.float32)

    # 2) tier0_cruise excludes rest-ramps (seg_elapsed < 35) and low-speed jogs (v_tgt < 0.72) from diluting Tier-0 EMAs
    w = _MockRunWorld(num_envs=8)
    task = V3RunTask(w, V3RunTaskConfig(init_curr_level=0.45, seed=83))
    flat_idx = task.active_categories.index("flat_micro")
    task.env_cat_id[:] = flat_idx
    w.qpos[:, :2] = task.cat_center_xy[task.env_cat_id]
    w.torso_com[:, :2] = w.qpos[:, :2]
    task.prev_com[:, :2] = w.qpos[:, :2]
    task.tier0_vx_ema = 0.78
    task.tier0_up85_ema = 0.98
    task.tier0_flight_ema = 0.020
    task.tier0_substep_flight_ema = 0.050
    task.flight_ema[:] = 0.0
    w.next_foot_load_sub = torch.full((8, V3_SUBSTEPS, 2), 30.0, dtype=torch.float32)
    w.next_foot_z = torch.full((8, 2), 0.020, dtype=torch.float32)

    # (a) Rest-ramp (seg_elapsed=10 < 35) at vx=0.20 must NOT dilute tier0_vx_ema or tier0_flight_ema!
    task.bucket[:] = 4
    task.request[:, 0] = 0.85
    task.seg_from_rest[:] = True
    task.seg_elapsed[:] = 10
    task._refresh_command()
    w.next_vx = 0.20
    task.step(zeros)
    assert math.isclose(task.tier0_vx_ema, 0.78, abs_tol=1e-9)
    assert math.isclose(task.tier0_flight_ema, 0.020, abs_tol=1e-9)
    assert math.isclose(task.curr_level, 0.45, abs_tol=1e-9)

    # (b) Slow jog (bucket=2, request=0.55 -> v_tgt=0.58 < 0.72, even with seg_elapsed=50) must NOT dilute Tier-0 EMAs!
    task.bucket[:] = 2
    task.request[:, 0] = 0.55
    task.seg_from_rest[:] = False
    task.seg_elapsed[:] = 50
    task._refresh_command()
    w.next_vx = 0.45
    task.step(zeros)
    assert math.isclose(task.tier0_vx_ema, 0.78, abs_tol=1e-9)
    assert math.isclose(task.tier0_flight_ema, 0.020, abs_tol=1e-9)
    assert math.isclose(task.curr_level, 0.45, abs_tol=1e-9)

    # (c) Genuine Tier-0 cruise (v_tgt >= 0.72, seg_elapsed >= 35): locked below vx=0.65, unlocks at vx>=0.65 & flt>0.005!
    task.bucket[:] = 4
    task.request[:, 0] = 0.80
    task.seg_from_rest[:] = False
    task.seg_elapsed[:] = 45
    task._refresh_command()
    w.next_vx = 0.58
    task.tier0_vx_ema = 0.60
    task.tier0_flight_ema = 0.020
    task.flight_ema[:] = 0.020
    task.step(zeros)
    assert task.tier0_vx_ema < 0.65
    assert math.isclose(task.curr_level, 0.45, abs_tol=1e-9)

    w.next_vx = 0.80
    task.tier0_vx_ema = 0.72
    task.tier0_up85_ema = 0.96
    task.tier0_flight_ema = 0.008
    task.flight_ema[:] = 0.010
    task.step(zeros)
    assert math.isclose(task.curr_level, 0.45 + RUN_CURR_STEP_INC, abs_tol=1e-9)

    # 3) Raised anti-vault penalty (3.80) produces strong separation vs clean SLIP spring-mass stance
    def _stance_gap(vault: bool) -> tuple[float, float]:
        vw = _MockRunWorld(num_envs=4)
        vt = V3RunTask(vw, V3RunTaskConfig(init_curr_level=0.0, seed=85))
        vt.env_cat_id[:] = vt.active_categories.index("flat_micro")
        vw.qpos[:, :2] = vt.cat_center_xy[vt.env_cat_id]
        vw.torso_com[:, :2] = vw.qpos[:, :2]
        vt.prev_com[:, :2] = vw.qpos[:, :2]
        vt.bucket[:] = 4
        vt.request[:, 0] = 0.80
        vt.seg_from_rest[:] = False
        vt.seg_elapsed[:] = 50
        vt.desired_yaw[:] = 0.0
        vt.ema_vel_course[:, 0] = 0.80
        vt._refresh_command()
        vw.next_vx = 0.80
        z4 = torch.zeros((4, V3_N_JOINTS), dtype=torch.float32)
        vw.next_foot_load_sub = torch.tensor([[[60.0, 0.0], [60.0, 0.0]]], dtype=torch.float32).repeat(4, 1, 1)
        vw.next_foot_z = torch.tensor([[0.020, 0.060]], dtype=torch.float32).repeat(4, 1)
        vw.next_com_z = torch.full((4,), 0.350, dtype=torch.float32)
        vt.step(z4)
        vw.next_com_z = torch.full((4,), 0.358 if vault else 0.342, dtype=torch.float32)
        vt.step(z4)
        vw.next_com_z = torch.full((4,), 0.350, dtype=torch.float32)
        vt.step(z4)
        vw.next_foot_load_sub = torch.zeros((4, V3_SUBSTEPS, 2), dtype=torch.float32)
        vw.next_foot_z = torch.full((4, 2), 0.045, dtype=torch.float32)
        vw.next_com_z = torch.full((4,), 0.358, dtype=torch.float32)
        _, _, r_exit, _, _, st_exit = vt.step(z4)
        return float(r_exit.mean().item()), float(st_exit["slip_vault_fail"].item())

    r_slip, v_slip = _stance_gap(vault=False)
    r_vault, v_vault = _stance_gap(vault=True)
    assert v_slip == 0.0 and v_vault == 4.0
    assert r_slip - r_vault > 5.5  # spring_ok (+2.20) + RUN_VAULT_BAD_PENALTY (3.80) gap

    # 4) Stronger DECEL_CATCH sin_tilt penalty (-6.00) strongly penalizes forward pitch faceplants during braking
    def _decel_tilt_probe(pitch_deg: float) -> float:
        dw = _MockRunWorld(num_envs=4)
        dt = V3RunTask(dw, V3RunTaskConfig(init_curr_level=0.0, seed=87))
        dt.env_cat_id[:] = dt.active_categories.index("flat_micro")
        dw.qpos[:, :2] = dt.cat_center_xy[dt.env_cat_id]
        dw.torso_com[:, :2] = dw.qpos[:, :2]
        dt.prev_com[:, :2] = dw.qpos[:, :2]
        dt.bucket[:] = 0
        dt.request[:] = 0.0
        dt.peak_run_vx[:] = 0.85  # full 1.0x run_earned braking scale
        dt.seg_elapsed[:] = 5  # inside DECEL_CATCH (< 35)
        dt._refresh_command()
        dw.next_vx = 0.65
        dw.qvel[:, 0] = 0.65
        rad = math.radians(pitch_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float32)
        dw.torso_rot[:] = rot
        dw.next_foot_load_sub = torch.full((4, V3_SUBSTEPS, 2), 30.0, dtype=torch.float32)
        dw.next_foot_z = torch.full((4, 2), 0.020, dtype=torch.float32)
        dw.next_com_z = torch.full((4,), 0.3165, dtype=torch.float32)
        _, _, r_dec, _, _, _ = dt.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        return float(r_dec.mean().item())

    r_upright = _decel_tilt_probe(0.0)
    r_pitched = _decel_tilt_probe(20.0)  # up_cos=0.940 (>0.70 healthy), sin_tilt=0.342
    # -6.00 * sin(20 deg) = -2.052 linear + Gaussian + up_cos bonus drop > 2.65
    assert r_upright - r_pitched > 2.60

    # 5) Exact s8 CLI flag parsing & hparam resolution on v3.run.train
    s8_args = run_train.build_parser().parse_args(
        [
            "--init-weights",
            "Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/run/run_v3_s7/resume.pt",
            "--arch",
            "perceptive_conv2d",
            "--init-curr-level",
            "0.45",
            "--blind-dropout",
            "0.40",
            "--init-std",
            "0.045",
            "--max-std",
            "0.080",
            "--lr",
            "8.0e-5",
            "--critic-warmup",
            "20",
        ]
    )
    hp_s8 = run_train.resolve_run_train_hparams(s8_args)
    assert hp_s8["arch"] == "perceptive_conv2d"
    assert hp_s8["schedule"] == "fixed"
    assert math.isclose(float(hp_s8["init_curr_level"]), 0.45, abs_tol=1e-9)
    assert hp_s8["override_curr_level"] is True
    assert math.isclose(float(s8_args.blind_dropout), 0.40, abs_tol=1e-9)
    assert math.isclose(float(hp_s8["init_std"]), 0.045, abs_tol=1e-9)
    assert math.isclose(float(hp_s8["max_std"]), 0.080, abs_tol=1e-9)
    assert math.isclose(float(hp_s8["lr"]), 8.0e-5, abs_tol=1e-12)
    assert hp_s8["critic_warmup"] == 20
    assert hp_s8["scan_init_scale"] is None


def test_v3_run_s9_unclipped_antivault_550_spring_dip_200_and_cli() -> None:
    # 1) Verify full -5.50 vault_bad penalty lands UNCLIPPED (not truncated at legacy 3.0 clamp!)
    def _stance_exit_probe(mid_z: float) -> tuple[float, float, float]:
        vw = _MockRunWorld(num_envs=4)
        vt = V3RunTask(vw, V3RunTaskConfig(init_curr_level=0.0, seed=91))
        vt.env_cat_id[:] = vt.active_categories.index("flat_micro")
        vw.qpos[:, :2] = vt.cat_center_xy[vt.env_cat_id]
        vw.torso_com[:, :2] = vw.qpos[:, :2]
        vt.prev_com[:, :2] = vw.qpos[:, :2]
        vt.bucket[:] = 4
        vt.request[:, 0] = 0.80
        vt.seg_from_rest[:] = False
        vt.seg_elapsed[:] = 50
        vt.desired_yaw[:] = 0.0
        vt.ema_vel_course[:, 0] = 0.80
        vt._refresh_command()
        vw.next_vx = 0.80
        z4 = torch.zeros((4, V3_N_JOINTS), dtype=torch.float32)
        vw.next_foot_load_sub = torch.tensor([[[60.0, 0.0], [60.0, 0.0]]], dtype=torch.float32).repeat(4, 1, 1)
        vw.next_foot_z = torch.tensor([[0.020, 0.060]], dtype=torch.float32).repeat(4, 1)
        vw.next_com_z = torch.full((4,), 0.350, dtype=torch.float32)
        vt.step(z4)
        vw.next_com_z = torch.full((4,), mid_z, dtype=torch.float32)
        _, _, r_mid, _, _, _ = vt.step(z4)
        vw.next_com_z = torch.full((4,), 0.350, dtype=torch.float32)
        vt.step(z4)
        vw.next_foot_load_sub = torch.zeros((4, V3_SUBSTEPS, 2), dtype=torch.float32)
        vw.next_foot_z = torch.full((4, 2), 0.045, dtype=torch.float32)
        vw.next_com_z = torch.full((4,), 0.358, dtype=torch.float32)
        _, _, r_exit, _, _, st_exit = vt.step(z4)
        return float(r_mid.mean().item()), float(r_exit.mean().item()), float(st_exit["slip_vault_fail"].item())

    r_mid_flat, r_exit_flat, v_flat = _stance_exit_probe(0.350)  # flat stance: neither spring_ok nor vault_bad
    r_mid_dip, r_exit_slip, v_slip = _stance_exit_probe(0.342)   # -8mm dip: early_dip (2.00) + spring_ok
    _, r_exit_vault, v_vault = _stance_exit_probe(0.358)         # +8mm convex peak: triggers vault_bad (-5.50!)
    assert v_flat == 0.0 and v_slip == 0.0 and v_vault == 4.0
    # Full -5.50 vault penalty must NOT be clipped to -3.00 (vault vs flat delta must be ~5.50!)
    assert (r_exit_flat - r_exit_vault) >= 5.35, f"Vault penalty clipped! flat-vault={r_exit_flat - r_exit_vault:.3f}"
    # Combined spring_ok + unclipped vault_bad gap must exceed 8.0
    assert (r_exit_slip - r_exit_vault) >= 8.0, f"Expected >= 8.0 SLIP vs vault gap, got {r_exit_slip - r_exit_vault:.3f}"
    # Mid-stance compression dip bonus (2.00 * slip_boost) must exceed legacy 1.55 (> 1.85 delta over flat stance)
    assert (r_mid_dip - r_mid_flat) >= 1.85, f"Expected >= 1.85 mid-stance dip bonus, got {r_mid_dip - r_mid_flat:.3f}"

    # 2) Exact s9 CLI flag parsing & hparam resolution on v3.run.train
    s9_args = run_train.build_parser().parse_args(
        [
            "--stage",
            "train",
            "--arch",
            "perceptive_conv2d",
            "--init-weights",
            "Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/run/run_v3_s8/best_resume.pt",
            "--init-curr-level",
            "0.70",
            "--blind-dropout",
            "0.40",
            "--init-std",
            "0.038",
            "--max-std",
            "0.065",
            "--lr",
            "6.0e-5",
            "--critic-warmup",
            "20",
            "--updates",
            "600",
        ]
    )
    hp_s9 = run_train.resolve_run_train_hparams(s9_args)
    assert hp_s9["arch"] == "perceptive_conv2d"
    assert hp_s9["schedule"] == "fixed"
    assert math.isclose(float(hp_s9["init_curr_level"]), 0.70, abs_tol=1e-9)
    assert hp_s9["override_curr_level"] is True
    assert math.isclose(float(s9_args.blind_dropout), 0.40, abs_tol=1e-9)
    assert math.isclose(float(hp_s9["init_std"]), 0.038, abs_tol=1e-9)
    assert math.isclose(float(hp_s9["max_std"]), 0.065, abs_tol=1e-9)
    assert math.isclose(float(hp_s9["lr"]), 6.0e-5, abs_tol=1e-12)
    assert hp_s9["critic_warmup"] == 20
    assert int(s9_args.updates) == 600
    assert hp_s9["scan_init_scale"] is None





