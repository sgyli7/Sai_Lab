"""Goose V3 100 Hz Implicit-PD 3-Cargo Pickup GPU PPO Task (458-D -> 18-D)."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Sequence

import numpy as np
from tensordict import TensorDict
import torch
from torch import Tensor

from ...cargo import CargoPose, KINDS, PickupGrader
from ...direct_locomotion import resting_center
from ...pickup import close_linkage, joint_qadr, supported_torque
from ...plant import load_model, spec_for
from ...policy import body_vector
from ..abi import (
    V3_BEAK_AXIS,
    V3_BEAK_CMD_IDX,
    V3_BEAK_MAX_RAD,
    V3_BEAK_MIN_RAD,
    V3_COMMAND_DIM,
    V3_COMMAND_SLICE,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_FRAME_DIM,
    V3_HISTORY,
    V3_MODES,
    V3_NON_CYCLIC_CLOCK,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_PHYSICS_DT,
    V3_POLICY_DT,
    V3_SUBSTEPS,
    V3UnifiedTargets,
    make_v3_observation,
    mirror_v3_actions,
    mirror_v3_actor_obs,
    v3_proprio_frame,
)
from .world import V3CPUCargoWorld

V3_PICKUP_KNEE_BEND = 0.30
V3_PICKUP_ACTION_GAIN = 0.18
V3_PICKUP_PHASE_HZ = 1.0
V3_PICKUP_NOMINAL_COM_H = 0.326
V3_PICKUP_SQUAT_COM_H = 0.148
V3_PICKUP_FLOOR_Z = -0.001
V3_PICKUP_STANDOFF_OFFSET = 0.024
V3_PICKUP_PRIVILEGED_DIM = 46

# Covers full upright 0.326 m stand/walk AND deep horizontal squat (head_pitch=-1.534, knee=1.931, beak=-0.65)
V3_PICKUP_SCALE: tuple[float, ...] = (
    0.45, 1.00, 0.42, 1.60, 0.45, 0.65,
    0.42, 0.42, 2.20, 1.85, 0.90, 0.40,
    0.42, 0.42, 2.20, 1.85, 0.90, 0.40,
)

# Cargo tab centers in cargo body local coordinates: standard, blue, red
TAB_LOCAL_OFFSETS: tuple[tuple[float, float, float], ...] = (
    (-0.031, 0.0, 0.003),
    (-0.028, 0.0, 0.001),
    (-0.040, 0.0, 0.001),
)

STAND_MODE_CMD_IDX = 11 + V3_MODES.index("stand")
LOCO_MODE_CMD_IDX = 11 + V3_MODES.index("locomotion")

STAGE_CARRY_PLACE = 0
STAGE_SQUAT_APPROACH = 1
STAGE_FULL_STAND = 2
STAGE_STAND_ONLY = 3

# Privileged indices that negate under XZ plane mirror (y, wx, wz components)
_PRIV_NEGATE_INDICES: tuple[int, ...] = (6, 8, 10, 12, 15, 18, 30)


def make_v3_pickup_action_map(
    spec: Any,
    *,
    action_gain: float = V3_PICKUP_ACTION_GAIN,
    knee_bend: float = V3_PICKUP_KNEE_BEND,
) -> V3UnifiedTargets:
    """Create V3UnifiedTargets action map covering upright carry/walk and full squat reach."""
    return V3UnifiedTargets(
        spec,
        action_gain=float(action_gain),
        knee_bend=float(knee_bend),
        scale=V3_PICKUP_SCALE,
        beak_range=(V3_BEAK_MIN_RAD, V3_BEAK_MAX_RAD),
    )


def _quat_mul_wxyz(q1: Tensor, q2: Tensor) -> Tensor:
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def _rotate_xy(xy: Tensor, yaw: Tensor) -> Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((xy[..., 0] * c - xy[..., 1] * s, xy[..., 0] * s + xy[..., 1] * c), dim=-1)


def _body_frame_xy(vec_world_xy: Tensor, torso_rot: Tensor) -> Tensor:
    fwd = torso_rot[..., :2, 0]
    fwd = fwd / torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
    vx = (vec_world_xy * fwd).sum(dim=-1)
    vy = -vec_world_xy[..., 0] * fwd[..., 1] + vec_world_xy[..., 1] * fwd[..., 0]
    return torch.stack((vx, vy), dim=-1)


@lru_cache(maxsize=1)
def build_pickup_seed_banks() -> dict[str, Any]:
    """Generate 100 Hz implicit-PD verified stand_grasped (per kind) and squat_ready seeds."""
    import mujoco

    stand_grasped_qpos: list[np.ndarray] = []
    stand_grasped_tgt: list[np.ndarray] = []

    stand_cands = {
        "standard": [(-0.35, -0.005, -0.025), (-0.35, -0.002, -0.025), (-0.35, -0.008, -0.030)],
        "blue": [(-0.22, -0.002, -0.075), (-0.18, -0.004, -0.065), (-0.25, -0.002, -0.075)],
        "red": [(-0.35, +0.002, -0.025), (-0.35, 0.000, -0.025), (-0.35, -0.005, -0.025)],
    }

    for kind in KINDS:
        saved_q: np.ndarray | None = None
        saved_t: np.ndarray | None = None
        last_err = ""
        for open_b, off_x, bk_hold in stand_cands[kind]:
            w = V3CPUCargoWorld(kind=kind, mass="light")
            tgt = w.spec.neutral.copy()
            tgt[V3_BEAK_AXIS] = open_b
            for _ in range(15):
                w.step(tgt)

            lo_f = w.cargo.pads[w.model.geom("lower_grip_cassette_pad__grip_plane").id]
            up_f = w.cargo.pads[w.model.geom("upper_grip_cassette_pad__grip_plane").id]
            lo_v = lo_f.polygon_world(w.data)
            up_v = up_f.polygon_world(w.data)
            mid = 0.5 * (lo_v.mean(axis=0) + up_v.mean(axis=0))
            tip = 0.5 * (lo_v[np.argmax(lo_v[:, 0])] + up_v[np.argmax(up_v[:, 0])])
            tab_gid = min(w.cargo.geoms, key=lambda g: float(w.model.geom_pos[g, 0]))
            tab_x = float(w.model.geom_pos[tab_gid, 0])
            tab_z = float(w.model.geom_pos[tab_gid, 2])
            if kind == "standard":
                cx, cz = tip[0] + 0.026 + off_x, tip[2] - tab_z
            elif kind == "blue":
                cx, cz = tip[0] + 0.025 + off_x, tip[2] - tab_z
            else:
                cx, cz = mid[0] - tab_x + off_x, mid[2] - tab_z

            q0 = w.data.qpos.copy()
            q0[27:30] = [cx, mid[1], cz]
            q0[30:34] = [1.0, 0.0, 0.0, 0.0]
            w.reset(qpos=q0)
            for k in range(15):
                w.data.xfrc_applied[:] = 0.0
                w.data.xfrc_applied[w.cargo.body, 2] = w.cargo.weight
                wrench = w.data.xfrc_applied.copy()
                tgt[V3_BEAK_AXIS] = open_b + (bk_hold - open_b) * min(1.0, k / 10.0)
                w.step(tgt, wrench=wrench)
            w.data.xfrc_applied[:] = 0.0

            gr = PickupGrader(w)
            for _ in range(10):
                w.step(tgt, observer=lambda _w, pre, rec: gr(_w, pre, rec))
            q_cand = w.data.qpos.copy()
            q_cand[27:30] -= [q_cand[0], q_cand[1], 0.0]
            q_cand[0:2] = 0.0
            lo_q, hi_q = w.spec.hard_ranges.T
            q_j = q_cand[w.spec.qpos_adr]
            if np.any((q_j < lo_q + 0.0005) | (q_j > hi_q - 0.0005)):
                last_err = f"rom excess on {kind} open={open_b} off_x={off_x}"
                continue

            ok_both = True
            for chk_mass in ("light", "heavy"):
                wm = V3CPUCargoWorld(kind=kind, mass=chk_mass)
                wm.reset(qpos=q_cand)
                gchk = PickupGrader(wm)
                for _ in range(25):
                    out = wm.step(tgt, observer=lambda _w, pre, rec: gchk(_w, pre, rec))
                    if out["rom_excess_all18"] > 0.001:
                        ok_both = False
                        last_err = f"100Hz ROM {out['rom_excess_all18']} on {kind}/{chk_mass}"
                        break
                s_c = gchk.sample
                if (
                    not ok_both
                    or s_c is None
                    or not s_c["dual"]
                    or wm.cargo.clearance(wm.model, wm.data) < 0.45
                    or min(s_c["pad_force_n"]) < 0.5
                    or s_c["non_bill_cargo_n"] > 0.02
                ):
                    ok_both = False
                    last_err = f"100Hz hold fail on {kind}/{chk_mass}: {s_c}"
                    break
            if ok_both:
                saved_q = q_cand.astype(np.float32)
                saved_t = tgt.astype(np.float32)
                break
        if saved_q is None or saved_t is None:
            raise RuntimeError(f"Failed to synthesize 100 Hz V3 stand_grasped seed for {kind}: {last_err}")
        stand_grasped_qpos.append(saved_q)
        stand_grasped_tgt.append(saved_t)

    # Balanced deep horizontal squat_ready pose verified at 100 Hz implicit-PD
    w = V3CPUCargoWorld(kind="standard", mass="light")
    m = w.model
    d = mujoco.MjData(m)
    lo_b, hi_b = w.spec.command_ranges.T
    lo_pad_gid = int(m.geom("lower_grip_cassette_pad__grip_plane").id)
    l_sole = int(m.geom("left_flat_rounded_sole").id)
    r_sole = int(m.geom("right_flat_rounded_sole").id)
    mid_s = int(m.geom_dataid[l_sole])
    s_a = int(m.mesh_vertadr[mid_s])
    sole_v = m.mesh_vert[s_a : s_a + int(m.mesh_vertnum[mid_s])]

    sol_sq_x = np.array(
        [
            0.59,
            -0.0814947114107219,
            0.8002248,
            0.95,
            0.1383871,
            -1.5336312,
            -1.6226125,
            1.9310346,
            0.5297608,
        ],
        dtype=np.float64,
    )
    tx, tz, tp_, np_, mp, hp, hip, knee, ank = sol_sq_x
    d.qpos[:] = m.qpos0
    d.qpos[0:3] = [tx, 0.0, tz]
    d.qpos[3:7] = [math.cos(tp_ / 2.0), 0.0, math.sin(tp_ / 2.0), 0.0]
    d.qpos[w.spec.qpos_adr[1]] = np_
    d.qpos[w.spec.qpos_adr[2]] = mp
    d.qpos[w.spec.qpos_adr[3]] = hp
    d.qpos[w.spec.qpos_adr[V3_BEAK_AXIS]] = -0.50
    close_linkage(m, d.qpos)
    d.qpos[w.spec.qpos_adr[8]] = hip
    d.qpos[w.spec.qpos_adr[14]] = -hip
    d.qpos[w.spec.qpos_adr[9]] = knee
    d.qpos[w.spec.qpos_adr[15]] = -knee
    d.qpos[w.spec.qpos_adr[10]] = ank
    d.qpos[w.spec.qpos_adr[16]] = -ank
    q_sq = d.qpos.copy()
    close_linkage(m, q_sq)
    q_sq[27:30] = [1.5, 0.0, 0.01]
    w.reset(qpos=q_sq)
    tgt_sq = np.clip(q_sq[w.spec.qpos_adr] + supported_torque(w) / w.drive.kp, lo_b, hi_b)
    tgt_sq[1] = float(np.clip(tgt_sq[1] - 0.056, lo_b[1] + 1e-4, hi_b[1] - 1e-4))
    tgt_sq[V3_BEAK_AXIS] = -0.62
    for _ in range(20):
        w.step(tgt_sq)
    q_settled = w.data.qpos.copy()
    w.reset(qpos=q_settled)
    gr_sq = PickupGrader(w)
    tgt_check = tgt_sq.copy()
    tgt_check[V3_BEAK_AXIS] = -0.64
    for _ in range(18):
        w.step(tgt_check, observer=lambda _w, pre, rec: gr_sq(_w, pre, rec))
    if gr_sq.collisions:
        raise RuntimeError(f"100 Hz squat_ready seed hit floor: {gr_sq.collisions}")

    lo_wf = w.cargo.pads[lo_pad_gid]
    lo_vs = lo_wf.vertices[
        np.any(np.abs(lo_wf.vertices @ lo_wf.planes[lo_wf.inner, :3].T + lo_wf.planes[lo_wf.inner, 3]) < 3e-8, axis=1)
    ]
    tip_loc = lo_vs[lo_vs[:, 2] >= float(np.quantile(lo_vs[:, 2], 0.65))].mean(axis=0)
    tip_world = w.data.geom_xmat[lo_pad_gid].reshape(3, 3) @ tip_loc + w.data.geom_xpos[lo_pad_gid]
    pad_xy_local = tip_world[:2] - w.data.qpos[:2]
    foot_mid_sq = 0.5 * (w.data.geom_xpos[l_sole, :2] + w.data.geom_xpos[r_sole, :2])
    squat_foot_dist = float(np.linalg.norm(tip_world[:2] - foot_mid_sq))
    q_sq_robot = w.data.qpos[:27].copy()
    q_sq_robot[0:2] = 0.0

    # Mid-squat bridge seed (~0.16m pad height, up~0.82) verified at 100 Hz implicit-PD
    mhp, mkp, map_, mnp, mhdp = (
        -0.5984023714287405,
        1.772235719101464,
        -0.5633411230873221,
        0.7608210247322714,
        -0.30000000000000004,
    )
    mtp = mhp + mkp + map_
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0.0
    d.qpos[3:7] = [math.cos(0.5 * mtp), 0.0, math.sin(0.5 * mtp), 0.0]
    qm18 = w.spec.neutral.copy()
    qm18[1], qm18[2], qm18[3], qm18[V3_BEAK_AXIS] = mnp, 0.0, mhdp, -0.50
    qm18[8], qm18[9], qm18[10] = mhp, mkp, map_
    qm18[14], qm18[15], qm18[16] = -mhp, -mkp, -map_
    d.qpos[w.spec.qpos_adr] = qm18
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    swm = sole_v @ d.geom_xmat[l_sole].reshape(3, 3).T + d.geom_xpos[l_sole]
    d.qpos[2] -= float(swm[:, 2].min()) + 0.001
    qm = d.qpos.copy()
    close_linkage(m, qm)
    qm[27:30] = [1.5, 0.0, 0.01]
    w.reset(qpos=qm)
    mid_squat_tgt = np.clip(qm[w.spec.qpos_adr] + supported_torque(w) / w.drive.kp, lo_b, hi_b)
    mid_squat_tgt[V3_BEAK_AXIS] = -0.50
    for _ in range(20):
        w.step(mid_squat_tgt)
    qm_settled = w.data.qpos.copy()
    w.reset(qpos=qm_settled)
    gr_mid = PickupGrader(w)
    for _ in range(18):
        w.step(mid_squat_tgt, observer=lambda _w, pre, rec: gr_mid(_w, pre, rec))
    if gr_mid.collisions:
        raise RuntimeError(f"100 Hz mid_squat seed hit floor: {gr_mid.collisions}")
    foot_mid_m = 0.5 * (w.data.geom_xpos[l_sole, :2] + w.data.geom_xpos[r_sole, :2])
    q_mid_robot = w.data.qpos[:27].copy()
    q_mid_robot[0:2] = 0.0

    return {
        "stand_grasped_qpos": np.stack(stand_grasped_qpos),  # (3, 34)
        "stand_grasped_tgt": np.stack(stand_grasped_tgt),  # (3, 18)
        "squat_robot_qpos": q_sq_robot.astype(np.float32),  # (27,)
        "squat_robot_tgt": tgt_sq.astype(np.float32),  # (18,)
        "mid_squat_qpos": q_mid_robot.astype(np.float32),  # (27,)
        "mid_squat_tgt": mid_squat_tgt.astype(np.float32),  # (18,)
        "mid_squat_foot_xy": (foot_mid_m[:2] - w.data.qpos[:2]).astype(np.float32),  # (2,)
        "squat_pad_xy": pad_xy_local.astype(np.float32),  # (2,)
        "squat_foot_dist": squat_foot_dist,  # float (~0.52m)
        "cargo_floor_z": np.array([0.0091, 0.0061, 0.0061], dtype=np.float32),
    }


def mirror_pickup_actor_obs(obs: Tensor) -> Tensor:
    """Mirror (..., 458) V3 pickup actor obs, flipping gait clock ONLY when mode_locomotion==1."""
    mirrored_static = mirror_v3_actor_obs(obs, flip_gait_clock=False)
    is_loco = obs[..., V3_COMMAND_SLICE.start + 12] > 0.5
    if not bool(is_loco.any()):
        return mirrored_static
    mirrored_cyclic = mirror_v3_actor_obs(obs, flip_gait_clock=True)
    return torch.where(is_loco.unsqueeze(-1), mirrored_cyclic, mirrored_static)


def mirror_pickup_privileged_obs(priv: Tensor) -> Tensor:
    """Mirror a (..., 46) Pickup privileged observation across the XZ symmetry plane."""
    if priv.shape[-1] != V3_PICKUP_PRIVILEGED_DIM:
        raise ValueError(f"Expected {V3_PICKUP_PRIVILEGED_DIM}-D Pickup privileged obs, got {priv.shape[-1]}")
    mir = priv.clone()
    for idx in _PRIV_NEGATE_INDICES:
        mir[..., idx] = -mir[..., idx]
    return mir


def pickup_symmetry_augment(
    env: Any = None,
    obs: TensorDict | Tensor | None = None,
    actions: Tensor | None = None,
) -> tuple[TensorDict | Tensor | None, Tensor | None]:
    """Bilateral XZ-mirror augmentation callback compatible with RSL-RL PPO symmetry_cfg."""
    del env
    out_obs: TensorDict | Tensor | None = None
    out_act: Tensor | None = None
    if obs is not None:
        if isinstance(obs, TensorDict):
            data: dict[str, Tensor] = {"actor": mirror_pickup_actor_obs(obs["actor"])}
            if "privileged" in obs.keys():
                data["privileged"] = mirror_pickup_privileged_obs(obs["privileged"])
            mirror_td = TensorDict(data, batch_size=obs.batch_size, device=obs.device)
            out_obs = torch.cat([obs, mirror_td], dim=0)
        else:
            out_obs = torch.cat([obs, mirror_pickup_actor_obs(obs)], dim=0)
    if actions is not None:
        out_act = torch.cat([actions, mirror_v3_actions(actions)], dim=0)
    return out_obs, out_act


def compute_pickup_v3_command(
    *,
    root_pos: Tensor,
    root_quat: Tensor,
    torso_rot: Tensor,
    torso_com_z: Tensor,
    foot_mid_xy: Tensor,
    pad_tip_mid: Tensor,
    cargo_com: Tensor,
    tab_world: Tensor,
    cargo_clr: Tensor,
    cargo_gf: Tensor,
    cargo_weight: Tensor,
    zone_xy: Tensor,
    dual_now: Tensor,
    picked_up: Tensor,
    place_done: Tensor,
    is_stand_only: Tensor,
    standoff_r: float,
    floor_z: float = V3_PICKUP_FLOOR_Z,
    body_vel_norm: Tensor | None = None,
    squat_committed: Tensor | None = None,
    release_committed: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Shared closed-loop planner mapping pickup state -> canonical 14-D V3 command & locomotion mask.

    Strictly obeys V3_COMMAND_NAMES and V3UnifiedTargets quiet-beak gating:
    - cmd[9] == 0.0 during approach walk, stand-only, and post-place quiet stand (forces beak = 0.0).
    - cmd[9] == -0.62 during open/align/release; cmd[9] == -0.05 during pinch/lift/carry.
    """
    n = int(root_pos.shape[0])
    dev = root_pos.device
    cmd = torch.zeros((n, V3_COMMAND_DIM), dtype=torch.float32, device=dev)

    in_stand_final = is_stand_only | place_done
    active_tr = ~in_stand_final
    com_h = torso_com_z - float(floor_z)

    fwd_xy = torso_rot[:, :2, 0]
    fwd_xy = fwd_xy / torch.linalg.norm(fwd_xy, dim=-1, keepdim=True).clamp_min(1e-6)

    obj_b = body_vector(root_quat, cargo_com - root_pos)
    d_foot_obj_xy = torch.linalg.norm(cargo_com[:, :2] - foot_mid_xy, dim=-1)
    dir_obj_x = obj_b[:, 0] / torch.linalg.norm(obj_b[:, :2], dim=-1).clamp_min(1e-3)

    d_pad_tab = torch.linalg.norm(tab_world - pad_tip_mid, dim=-1)
    d_pad_obj = torch.linalg.norm(cargo_com - pad_tip_mid, dim=-1)
    d_pad_target = torch.minimum(d_pad_tab, d_pad_obj)
    target_pt = torch.where((d_pad_tab <= d_pad_obj + 0.015).unsqueeze(-1), tab_world, cargo_com)

    d_pt = target_pt - pad_tip_mid
    dx_e = d_pt[:, 0] * fwd_xy[:, 0] + d_pt[:, 1] * fwd_xy[:, 1]
    dy_e = -d_pt[:, 0] * fwd_xy[:, 1] + d_pt[:, 1] * fwd_xy[:, 0]
    dz_e = d_pt[:, 2]

    # Pre-grasp approach -> upright brake/settle at standoff -> squat/pinch/rise
    pre_pick = active_tr & (~picked_up)
    already_low = (
        (com_h < 0.22)
        & (d_foot_obj_xy >= standoff_r - 0.10)
        & (d_foot_obj_xy <= standoff_r + 0.16)
    ) | (
        (pad_tip_mid[:, 2] < 0.14)
        & (d_pad_target < 0.16)
        & (d_foot_obj_xy >= standoff_r - 0.10)
    )
    at_standoff_enter = (
        ((d_foot_obj_xy - standoff_r).abs() <= 0.050)
        & (obj_b[:, 1].abs() <= 0.045)
        & (dir_obj_x >= 0.96)
    )
    at_standoff_hold = (
        (d_foot_obj_xy >= standoff_r - 0.10)
        & (d_foot_obj_xy <= standoff_r + 0.16)
        & (obj_b[:, 1].abs() <= 0.10)
        & (dir_obj_x >= 0.85)
    )
    at_standoff = (
        at_standoff_enter
        if squat_committed is None
        else torch.where(squat_committed, at_standoff_hold, at_standoff_enter)
    )
    settled_vel = torch.ones_like(com_h, dtype=torch.bool) if body_vel_norm is None else (body_vel_norm <= 0.09)
    vel_or_committed = settled_vel if squat_committed is None else (settled_vel | squat_committed)
    carrying_pre_latch = (cargo_clr > 0.025) & (d_pad_target < 0.10)
    do_approach = pre_pick & (~dual_now) & (~at_standoff) & (~already_low) & (~carrying_pre_latch)
    in_settle_stand = pre_pick & (~dual_now) & at_standoff & (~already_low) & (~vel_or_committed) & (~carrying_pre_latch)

    yaw_err_obj = torch.atan2(obj_b[:, 1], obj_b[:, 0])
    dist_err_obj = d_foot_obj_xy - standoff_r
    aligned_obj = yaw_err_obj.abs() <= 0.45
    app_vx_aligned = (0.95 * dist_err_obj).clamp(-0.28, 0.36)
    app_vx_aligned = torch.where(
        dist_err_obj < -0.050,
        app_vx_aligned.clamp_max(-0.18),
        torch.where(dist_err_obj > 0.050, app_vx_aligned.clamp_min(0.18), app_vx_aligned),
    )
    app_vx = torch.where(
        aligned_obj,
        app_vx_aligned,
        (0.20 * dist_err_obj).clamp(-0.08, 0.15),
    )
    app_vy = (0.9 * obj_b[:, 1]).clamp(-0.20, 0.20)
    app_vyaw = (1.6 * yaw_err_obj).clamp(-0.75, 0.75)

    # Squat Jacobian-based servo for upper_6dof (keeps bill elevated above floor until com_h <= 0.21 m)
    ready_to_pinch = (d_pad_target < 0.036) & (pad_tip_mid[:, 2] < 0.025)
    descending = com_h > 0.21
    neck_yaw_sq = (2.2 * dy_e).clamp(-0.45, 0.45)
    dp_trim = (5.5 * dx_e - 4.8 * dz_e).clamp(-0.18, 0.05)
    dm_trim = (-8.0 * dx_e + 3.8 * dz_e).clamp(-0.45, 0.06)
    dhp_trim = (-(dp_trim + dm_trim)).clamp(-0.06, 0.18)

    np_sq = torch.where(descending, torch.full_like(com_h, 0.76), (0.95 + dp_trim).clamp(-0.435, 0.975))
    mp_sq = torch.where(descending, torch.zeros_like(com_h), (0.138 + dm_trim).clamp(-0.425, 0.175))
    hp_sq = torch.where(descending, torch.full_like(com_h, -0.35), (-1.534 + dhp_trim).clamp(-1.575, 0.475))
    beak_sq = torch.where(ready_to_pinch, torch.full_like(com_h, -0.05), torch.full_like(com_h, -0.62))

    # Carry-to-zone vs lower-release
    in_carry = active_tr & picked_up
    d_cargo_zone = torch.linalg.norm(cargo_com[:, :2] - zone_xy, dim=-1)
    z_vec = zone_xy - cargo_com[:, :2]
    zx_b = z_vec[:, 0] * fwd_xy[:, 0] + z_vec[:, 1] * fwd_xy[:, 1]
    zy_b = -z_vec[:, 0] * fwd_xy[:, 1] + z_vec[:, 1] * fwd_xy[:, 0]
    near_zone_enter = d_cargo_zone <= 0.11
    near_zone_hold = d_cargo_zone <= 0.19
    near_zone = (
        near_zone_enter
        if release_committed is None
        else torch.where(release_committed, near_zone_hold, near_zone_enter)
    )
    do_carry_walk = in_carry & (~near_zone)

    yaw_err_z = torch.atan2(zy_b, zx_b)
    car_vyaw = torch.where(d_cargo_zone > 0.22, (1.5 * yaw_err_z).clamp(-0.70, 0.70), torch.zeros_like(zx_b))
    car_vx = torch.where(
        yaw_err_z.abs() <= 0.55,
        (1.25 * zx_b).clamp(-0.18, 0.42),
        (0.25 * zx_b).clamp(-0.06, 0.16),
    )
    car_vy = (0.9 * zy_b).clamp(-0.20, 0.20)

    on_floor_goal = (d_cargo_zone <= 0.065) & (cargo_clr < 0.035) & (cargo_gf >= 0.45 * cargo_weight)
    open_release = on_floor_goal | (cargo_clr < 0.045)

    # Assemble commands cleanly
    in_loco = do_approach | do_carry_walk
    vx = torch.where(do_approach, app_vx, torch.where(do_carry_walk, car_vx, torch.zeros_like(app_vx)))
    vy = torch.where(do_approach, app_vy, torch.where(do_carry_walk, car_vy, torch.zeros_like(app_vy)))
    vyaw = torch.where(do_approach, app_vyaw, torch.where(do_carry_walk, car_vyaw, torch.zeros_like(app_vyaw)))

    # Height target
    h_pre = torch.where(
        do_approach | in_settle_stand | dual_now,
        torch.full_like(com_h, V3_PICKUP_NOMINAL_COM_H),
        torch.full_like(com_h, V3_PICKUP_SQUAT_COM_H),
    )
    h_rel = torch.where(on_floor_goal, torch.full_like(com_h, 0.30), torch.full_like(com_h, 0.22))
    h_carry = torch.where(do_carry_walk, torch.full_like(com_h, V3_PICKUP_NOMINAL_COM_H), h_rel)
    target_h = torch.where(in_stand_final, torch.full_like(com_h, V3_PICKUP_NOMINAL_COM_H), torch.where(picked_up, h_carry, h_pre))

    # Upper 6-DOF (smoothly release squat posture as CoM rises during early dual contact, avoiding 1-tick flicker snaps)
    in_squat_reach = pre_pick & (~do_approach) & (~in_settle_stand) & (~dual_now)
    in_prepick_dual = pre_pick & (~do_approach) & (~in_settle_stand) & dual_now
    rise_alpha = ((com_h - 0.17) / 0.14).clamp(0.0, 1.0)
    sq_w = torch.where(in_squat_reach, torch.ones_like(com_h), torch.where(in_prepick_dual, 1.0 - rise_alpha, torch.zeros_like(com_h)))
    in_release = in_carry & near_zone

    u_ny = sq_w * neck_yaw_sq
    u_np = torch.where(
        in_squat_reach | in_prepick_dual,
        sq_w * np_sq,
        torch.where(in_release, torch.where(on_floor_goal, torch.full_like(com_h, 0.25), torch.full_like(com_h, 0.70)), torch.zeros_like(com_h)),
    )
    u_mp = torch.where(
        in_squat_reach | in_prepick_dual,
        sq_w * mp_sq,
        torch.where(in_release, torch.where(on_floor_goal, torch.zeros_like(com_h), torch.full_like(com_h, 0.05)), torch.zeros_like(com_h)),
    )
    u_hp = torch.where(
        in_squat_reach | in_prepick_dual,
        sq_w * hp_sq,
        torch.where(in_release, torch.where(on_floor_goal, torch.full_like(com_h, -0.20), torch.full_like(com_h, -0.65)), torch.zeros_like(com_h)),
    )
    u_hr = torch.zeros_like(com_h)
    u_bk = torch.where(
        in_stand_final | do_approach | in_settle_stand,
        torch.zeros_like(com_h),
        torch.where(
            in_squat_reach,
            beak_sq,
            torch.where(
                in_release & open_release,
                torch.full_like(com_h, -0.62),
                torch.full_like(com_h, -0.05),
            ),
        ),
    )

    cmd[:, 0] = vx
    cmd[:, 1] = vy
    cmd[:, 2] = vyaw
    cmd[:, 3] = target_h
    cmd[:, 4] = u_ny
    cmd[:, 5] = u_np
    cmd[:, 6] = u_mp
    cmd[:, 7] = u_hp
    cmd[:, 8] = u_hr
    cmd[:, 9] = u_bk
    cmd[:, 10] = 0.0
    cmd[:, STAND_MODE_CMD_IDX] = (~in_loco).float()
    cmd[:, LOCO_MODE_CMD_IDX] = in_loco.float()
    return cmd, in_loco


class V3PickupTask:
    """Vectorized 458-D -> 18-D V3 100 Hz Implicit-PD 3-Cargo Pickup GPU PPO Task."""

    def __init__(
        self,
        world: Any,
        *,
        episode_s: float = 19.0,
        action_gain: float = V3_PICKUP_ACTION_GAIN,
        knee_bend: float = V3_PICKUP_KNEE_BEND,
        phase_hz: float = V3_PICKUP_PHASE_HZ,
        seed: int = 17,
    ) -> None:
        self.world = world
        self.dev = torch.device(world.device)
        self.num_envs = int(world.num_envs)
        self.max_episode_s = float(episode_s)
        self.phase_hz = float(phase_hz)
        self.rng = torch.Generator(device=self.dev).manual_seed(int(seed))
        self.progress = 0.0

        self.actions = make_v3_pickup_action_map(
            world.spec, action_gain=float(action_gain), knee_bend=float(knee_bend)
        ).to(self.dev)
        self.neutral = self.actions.neutral
        self.center = self.actions.center
        self.stand_robot_q = torch.as_tensor(world.spec.stand, dtype=torch.float32, device=self.dev)
        self.qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long, device=self.dev)
        self.vadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long, device=self.dev)
        self.hard_lo = torch.as_tensor(world.spec.hard_ranges[:, 0], dtype=torch.float32, device=self.dev)
        self.hard_hi = torch.as_tensor(world.spec.hard_ranges[:, 1], dtype=torch.float32, device=self.dev)

        self.kind_ids = world.kind_ids.to(dtype=torch.long, device=self.dev)
        self.kind_onehot = torch.nn.functional.one_hot(self.kind_ids, num_classes=len(KINDS)).float()
        self.tab_local = torch.tensor(TAB_LOCAL_OFFSETS, dtype=torch.float32, device=self.dev)[self.kind_ids]
        self.cargo_weights = world.cargo_weights.to(dtype=torch.float32, device=self.dev)
        self.dual_thresh = torch.maximum(
            torch.full_like(self.cargo_weights, 0.03),
            0.08 * self.cargo_weights,
        )
        self.env_mass_id = world.env_mass_id.to(dtype=torch.long, device=self.dev)
        self.env_hot_mask = getattr(world, "env_hot_mask", torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)).to(self.dev)

        banks = build_pickup_seed_banks()
        self.bank_stand_q = torch.as_tensor(banks["stand_grasped_qpos"], device=self.dev, dtype=torch.float32)
        self.bank_stand_tgt = torch.as_tensor(banks["stand_grasped_tgt"], device=self.dev, dtype=torch.float32)
        self.bank_squat_q = torch.as_tensor(banks["squat_robot_qpos"], device=self.dev, dtype=torch.float32)
        self.bank_squat_tgt = torch.as_tensor(banks["squat_robot_tgt"], device=self.dev, dtype=torch.float32)
        self.bank_squat_pad_xy = torch.as_tensor(banks["squat_pad_xy"], device=self.dev, dtype=torch.float32)
        self.bank_cargo_z = torch.as_tensor(banks["cargo_floor_z"], device=self.dev, dtype=torch.float32)
        self.standoff_r = float(banks["squat_foot_dist"]) + V3_PICKUP_STANDOFF_OFFSET

        n = self.num_envs
        d = self.dev
        self.encoded_center = self.actions.encode(self.center)
        self.history = torch.zeros((n, V3_HISTORY, V3_FRAME_DIM), dtype=torch.float32, device=d)
        self.command = torch.zeros((n, V3_COMMAND_DIM), dtype=torch.float32, device=d)
        self.in_loco = torch.zeros(n, dtype=torch.bool, device=d)
        self.phase = torch.zeros(n, dtype=torch.float32, device=d)
        self.clock = torch.tensor(V3_NON_CYCLIC_CLOCK, dtype=torch.float32, device=d).repeat(n, 1)
        self.previous = self.actions.encode(self.neutral).unsqueeze(0).expand(n, -1).clone()
        self.last_target = self.neutral.unsqueeze(0).expand(n, -1).clone()
        self.prev_target_delta = torch.zeros((n, V3_N_JOINTS), dtype=torch.float32, device=d)
        self.prev_raw_action = torch.zeros((n, V3_N_JOINTS), dtype=torch.float32, device=d)
        self.extero_valid = torch.ones((n, 1), dtype=torch.float32, device=d)
        self.actor_scan = torch.zeros((n, 187), dtype=torch.float32, device=d)

        self.zone_xy = torch.zeros((n, 2), dtype=torch.float32, device=d)
        self.stand_anchor_xy = torch.zeros((n, 2), dtype=torch.float32, device=d)
        self.ep_stage = torch.full((n,), STAGE_FULL_STAND, dtype=torch.long, device=d)
        self.elapsed_s = torch.zeros(n, dtype=torch.float32, device=d)
        self.timeout_s = torch.full((n,), self.max_episode_s, dtype=torch.float32, device=d)
        self.hold_s = torch.zeros(n, dtype=torch.float32, device=d)
        self.placed_s = torch.zeros(n, dtype=torch.float32, device=d)
        self.stand_hold_s = torch.zeros(n, dtype=torch.float32, device=d)
        self.carry_drop_s = torch.zeros(n, dtype=torch.float32, device=d)
        self.picked_up = torch.zeros(n, dtype=torch.bool, device=d)
        self.ever_dual = torch.zeros(n, dtype=torch.bool, device=d)
        self.ever_lifted = torch.zeros(n, dtype=torch.bool, device=d)
        self.place_done = torch.zeros(n, dtype=torch.bool, device=d)
        self.is_stand_only = torch.zeros(n, dtype=torch.bool, device=d)
        self.squat_committed = torch.zeros(n, dtype=torch.bool, device=d)
        self.release_committed = torch.zeros(n, dtype=torch.bool, device=d)

        self.phi_foot = torch.zeros(n, dtype=torch.float32, device=d)
        self.phi_yaw = torch.zeros(n, dtype=torch.float32, device=d)
        self.phi_reach = torch.zeros(n, dtype=torch.float32, device=d)
        self.phi_squat = torch.zeros(n, dtype=torch.float32, device=d)
        self.phi_pinch = torch.zeros(n, dtype=torch.float32, device=d)
        self.phi_lift = torch.zeros(n, dtype=torch.float32, device=d)
        self.phi_zone = torch.zeros(n, dtype=torch.float32, device=d)
        self.phi_lower = torch.zeros(n, dtype=torch.float32, device=d)
        self.best_standoff_err = torch.zeros(n, dtype=torch.float32, device=d)
        self.best_pad_tab_d = torch.zeros(n, dtype=torch.float32, device=d)
        self.best_zone_d = torch.zeros(n, dtype=torch.float32, device=d)

        self.prev_com = torch.zeros((n, 3), dtype=torch.float32, device=d)
        self.com_vel_world = torch.zeros((n, 3), dtype=torch.float32, device=d)
        self.filtered_vel = torch.zeros((n, 2), dtype=torch.float32, device=d)
        self.com_xy_hist = torch.zeros((n, 10, 2), dtype=torch.float32, device=d)
        self.loco_steps = torch.zeros(n, dtype=torch.long, device=d)
        self.prev_foot_load = torch.zeros((n, 2), dtype=torch.float32, device=d)
        self.hb_streak = torch.zeros(n, dtype=torch.long, device=d)
        self.step_counter = 0

        self.reset(torch.ones(n, dtype=torch.bool, device=d))

    def set_progress(self, frac: float) -> None:
        self.progress = float(min(1.0, max(0.0, frac)))

    def _curriculum_weights(self) -> tuple[float, float, float, float]:
        p = self.progress
        if p < 0.25:
            return (0.26, 0.34, 0.32, 0.08)
        if p < 0.75:
            t = (p - 0.25) / 0.50
            cp = 0.26 - 0.10 * t
            sq = 0.34 - 0.14 * t
            fl = 0.92 - cp - sq
            return (cp, sq, fl, 0.08)
        return (0.16, 0.20, 0.56, 0.08)

    def _rand_u(self, n: int, lo: float, hi: float) -> Tensor:
        return lo + (hi - lo) * torch.rand((n,), device=self.dev, generator=self.rng)

    def _tab_world(self) -> Tensor:
        return self.world.cargo_pos + torch.einsum("nij,nj->ni", self.world.cargo_rot, self.tab_local)

    def _current_blind_mask(self) -> Tensor:
        if hasattr(self.world, "env_blind"):
            return self.world.env_blind
        return self.world.sensor_dr.env_blind

    def _compute_sensors(self) -> tuple[Tensor, Tensor, Tensor]:
        w = self.world
        pforce = w.pad_force_sub
        pnorm = w.pad_normal_sub
        n0, n1 = pnorm[:, :, 0], pnorm[:, :, 1]
        cos_opp = (n0 * n1).sum(dim=-1) / (n0.norm(dim=-1) * n1.norm(dim=-1)).clamp_min(1e-9)
        dual_sub = (pforce.min(dim=-1).values >= self.dual_thresh[:, None]) & (cos_opp < -0.5)
        forb_sub = w.forbidden_sub
        clean_sub = (
            (w.cargo_ground_force_sub <= 0.02)
            & (w.non_bill_cargo_force_sub <= 0.02)
            & (forb_sub <= 0.01)
        )
        lifted_sub = dual_sub & clean_sub & (w.cargo_clearance_sub >= 0.030)
        forb_max = forb_sub.amax(dim=1)
        return dual_sub, lifted_sub, forb_max

    def _refresh_command(self, dual_now: Tensor) -> None:
        w = self.world
        tab_world = self._tab_world()
        foot_mid_xy = w.foot_pos[:, :, :2].mean(dim=1)
        pad_tip_mid = w.pad_tip_pos.mean(dim=1)
        cmd, in_loco = compute_pickup_v3_command(
            root_pos=w.qpos[:, :3],
            root_quat=w.qpos[:, 3:7],
            torso_rot=w.torso_rot,
            torso_com_z=w.torso_com[:, 2],
            foot_mid_xy=foot_mid_xy,
            pad_tip_mid=pad_tip_mid,
            cargo_com=w.cargo_com,
            tab_world=tab_world,
            cargo_clr=w.cargo_clearance_sub[:, -1],
            cargo_gf=w.cargo_ground_force_sub[:, -1],
            cargo_weight=self.cargo_weights,
            zone_xy=self.zone_xy,
            dual_now=dual_now,
            picked_up=self.picked_up,
            place_done=self.place_done,
            is_stand_only=self.is_stand_only,
            standoff_r=self.standoff_r,
            body_vel_norm=torch.linalg.norm(w.qvel[:, :2], dim=-1),
            squat_committed=self.squat_committed,
            release_committed=self.release_committed,
        )
        foot_d_now = torch.linalg.norm(w.cargo_com[:, :2] - foot_mid_xy, dim=-1)
        stay_zone = (
            (foot_d_now >= self.standoff_r - 0.10)
            & (foot_d_now <= self.standoff_r + 0.16)
            & (~self.picked_up)
            & (~self.place_done)
            & (~self.is_stand_only)
        )
        self.squat_committed.copy_(stay_zone & (self.squat_committed | (cmd[:, V3_BEAK_CMD_IDX] != 0.0)))
        d_zone_now = torch.linalg.norm(w.cargo_com[:, :2] - self.zone_xy, dim=-1)
        active_carry = self.picked_up & (~self.place_done) & (~self.is_stand_only)
        self.release_committed.copy_(
            active_carry & (d_zone_now <= 0.19) & (self.release_committed | (d_zone_now <= 0.11))
        )
        self.command.copy_(cmd)
        self.in_loco.copy_(in_loco)
        loco_clk = torch.stack((torch.sin(self.phase), torch.cos(self.phase)), dim=-1)
        stat_clk = self.clock.new_tensor(V3_NON_CYCLIC_CLOCK).expand(self.num_envs, 2)
        self.clock.copy_(torch.where(in_loco[:, None], loco_clk, stat_clk))

    def _frame(self) -> Tensor:
        w = self.world
        fc = (
            torch.maximum(w.foot_load_sub[:, -1, :], w.foot_normal_sub[:, -1, :])
            > V3_FOOT_CONTACT_FORCE_THRESHOLD_N
        ).float()
        return v3_proprio_frame(
            w.qpos[:, :27],
            w.qvel[:, :26],
            self.previous,
            self.qadr,
            self.vadr,
            self.neutral,
            gait_clock=self.clock,
            foot_contact=fc,
        )

    def actor_obs(self) -> Tensor:
        return make_v3_observation(
            self.history,
            self.command,
            extero_valid=self.extero_valid,
            height_scan=self.actor_scan,
        ).nan_to_num()

    def _build_privileged(
        self,
        dual_now: Tensor,
        lifted_now: Tensor,
        released_now: Tensor,
    ) -> Tensor:
        w = self.world
        quat = w.qpos[:, 3:7]
        origin = w.qpos[:, :3]
        linv_b = body_vector(quat, w.qvel[:, :3])
        angv_b = w.qvel[:, 3:6]
        up = w.torso_rot[:, 2, 2:3]
        tz = w.qpos[:, 2:3]

        pad_pos = w.pad_tip_pos
        pad_mid = pad_pos.mean(dim=1)
        pad_mid_b = body_vector(quat, pad_mid - origin)
        pad_to_obj_b = body_vector(quat, w.cargo_com - pad_mid)
        pad_to_tab_b = body_vector(quat, self._tab_world() - pad_mid)
        pad_gap = (torch.linalg.norm(pad_pos[:, 0] - pad_pos[:, 1], dim=-1, keepdim=True) / 0.03).clamp(0.0, 2.0)

        c_clr = w.cargo_clearance_sub[:, -1:].clamp(-0.05, 0.6)
        c_gf = (w.cargo_ground_force_sub.amax(dim=1, keepdim=True) / 5.0).clamp(0.0, 2.0)
        r_cf = (w.robot_cargo_force_sub.amax(dim=1, keepdim=True) / 10.0).clamp(0.0, 2.0)
        pad_f = (w.pad_force_sub.mean(dim=1) / 10.0).clamp(0.0, 2.0)

        zone_world = torch.cat((self.zone_xy, self.bank_cargo_z[self.kind_ids].unsqueeze(-1)), dim=-1)
        obj_to_zone_b = body_vector(quat, zone_world - w.cargo_com)
        z_dist = torch.linalg.norm(w.cargo_com[:, :2] - self.zone_xy, dim=-1, keepdim=True).clamp(0.0, 2.0)

        in_stand = (self.is_stand_only | self.place_done).float().unsqueeze(-1)
        not_st = ~(self.is_stand_only | self.place_done)
        stg = torch.zeros((self.num_envs, 4), device=self.dev, dtype=torch.float32)
        stg[:, 0] = (not_st & ~self.picked_up).float()
        stg[:, 1] = (not_st & dual_now & ~self.picked_up).float()
        stg[:, 2] = (not_st & self.picked_up).float()
        stg[:, 3] = in_stand.squeeze(-1)

        hold_f = (self.hold_s / 1.0).clamp(0.0, 1.0).unsqueeze(-1)
        placed_f = (self.placed_s / 2.0).clamp(0.0, 1.0).unsqueeze(-1)
        elap_f = (self.elapsed_s / 15.0).clamp(0.0, 1.5).unsqueeze(-1)
        mass_col = self.env_mass_id.float().unsqueeze(-1)
        hot_col = self.env_hot_mask.float().unsqueeze(-1)
        kp_mean = w.env_kp_scale.mean(dim=-1, keepdim=True) if hasattr(w, "env_kp_scale") else torch.ones((self.num_envs, 1), device=self.dev)
        dr_scales = torch.cat((kp_mean, w.env_friction_scale[:, None], w.env_damping_scale[:, None]), dim=-1)

        return torch.cat(
            (
                self.kind_onehot,                  # 0:3
                up,                                # 3:4
                tz,                                # 4:5
                linv_b,                            # 5:8 (6=y)
                angv_b,                            # 8:11 (8=wx, 10=wz)
                pad_mid_b,                         # 11:14 (12=y)
                pad_to_obj_b,                      # 14:17 (15=y)
                pad_to_tab_b,                      # 17:20 (18=y)
                pad_gap,                           # 20:21
                c_clr,                             # 21:22
                c_gf,                              # 22:23
                r_cf,                              # 23:24
                pad_f,                             # 24:26
                dual_now.float().unsqueeze(-1),    # 26:27
                lifted_now.float().unsqueeze(-1),  # 27:28
                released_now.float().unsqueeze(-1),# 28:29
                obj_to_zone_b,                     # 29:32 (30=y)
                z_dist,                            # 32:33
                in_stand,                          # 33:34
                stg,                               # 34:38
                hold_f,                            # 38:39
                placed_f,                          # 39:40
                elap_f,                            # 40:41
                mass_col,                          # 41:42
                hot_col,                           # 42:43
                dr_scales,                         # 43:46
            ),
            dim=-1,
        ).nan_to_num()

    def observe(self) -> TensorDict:
        dual_sub, lifted_sub, _ = self._compute_sensors()
        dual_now = dual_sub[:, -1]
        lifted_now = lifted_sub[:, -1]
        released_now = self.world.robot_cargo_force_sub.amax(dim=1) <= 0.02
        return TensorDict(
            {
                "actor": self.actor_obs(),
                "privileged": self._build_privileged(dual_now, lifted_now, released_now),
            },
            batch_size=[self.num_envs],
        )

    @torch.no_grad()
    def reset(self, mask: Tensor) -> None:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.dev)
        if not bool(mask.any()):
            return
        idx = mask.nonzero().flatten()
        m = int(idx.numel())

        w_cp, w_sq, w_fl, _ = self._curriculum_weights()
        u = torch.rand((m,), device=self.dev, generator=self.rng)
        stage = torch.full((m,), STAGE_STAND_ONLY, device=self.dev, dtype=torch.long)
        stage[u < (w_cp + w_sq + w_fl)] = STAGE_FULL_STAND
        stage[u < (w_cp + w_sq)] = STAGE_SQUAT_APPROACH
        stage[u < w_cp] = STAGE_CARRY_PLACE

        q0 = torch.zeros((m, self.world.nq), device=self.dev, dtype=torch.float32)
        q0[:, :27] = self.stand_robot_q
        init_targets = self.neutral.unsqueeze(0).expand(m, -1).clone()

        robot_yaw = self._rand_u(m, -math.pi, math.pi)
        q_yaw = torch.stack(
            (torch.cos(0.5 * robot_yaw), torch.zeros_like(robot_yaw), torch.zeros_like(robot_yaw), torch.sin(0.5 * robot_yaw)),
            dim=-1,
        )
        cargo_yaw = self._rand_u(m, -math.pi, math.pi)
        q_cyaw = torch.stack(
            (torch.cos(0.5 * cargo_yaw), torch.zeros_like(cargo_yaw), torch.zeros_like(cargo_yaw), torch.sin(0.5 * cargo_yaw)),
            dim=-1,
        )

        d_obj = self._rand_u(m, 0.28, 0.62)
        lat_obj = self._rand_u(m, -0.14, 0.14)
        fs_m = stage == STAGE_FULL_STAND
        if bool(fs_m.any()):
            n_fs = int(fs_m.sum().item())
            fs_widen = min(1.0, max(0.0, (self.progress - 0.25) / 0.40))
            fs_lo_init = max(0.28, self.standoff_r - 0.12)
            fs_hi_init = min(0.62, self.standoff_r + 0.12)
            fs_lo = fs_lo_init + (0.28 - fs_lo_init) * fs_widen
            fs_hi = fs_hi_init + (0.62 - fs_hi_init) * fs_widen
            fs_lat = 0.08 + (0.14 - 0.08) * fs_widen
            d_obj[fs_m] = self._rand_u(n_fs, fs_lo, fs_hi)
            lat_obj[fs_m] = self._rand_u(n_fs, -fs_lat, fs_lat)
        obj_local = torch.stack((d_obj, lat_obj), dim=-1)

        d_zone = self._rand_u(m, 0.24, 0.55)
        lat_zone = self._rand_u(m, -0.32, 0.32)
        zone_local = torch.stack((d_zone, lat_zone), dim=-1)
        too_close = torch.linalg.norm(zone_local - obj_local, dim=-1) < 0.20
        for _ in range(12):
            k_close = int(too_close.sum().item())
            if k_close == 0:
                break
            zone_local[too_close] = torch.stack(
                (self._rand_u(k_close, 0.24, 0.55), self._rand_u(k_close, -0.32, 0.32)),
                dim=-1,
            )
            too_close = torch.linalg.norm(zone_local - obj_local, dim=-1) < 0.20

        kinds_sub = self.kind_ids[idx]
        floor_z = self.bank_cargo_z[kinds_sub]

        jitter = (2.0 * torch.rand((m, V3_N_JOINTS), device=self.dev, generator=self.rng) - 1.0) * 0.008
        jitter[:, V3_BEAK_AXIS] = 0.0
        q_joints = (q0[:, self.qadr] + jitter).clamp(self.hard_lo + 0.001, self.hard_hi - 0.001)
        q_joints[:, V3_BEAK_AXIS] = 0.0
        q0[:, self.qadr] = q_joints
        q0[:, 3:7] = _quat_mul_wxyz(q_yaw, q0[:, 3:7])
        q0[:, 27:29] = _rotate_xy(obj_local, robot_yaw)
        q0[:, 29] = floor_z + 0.0001
        q0[:, 30:34] = q_cyaw

        sq_m = stage == STAGE_SQUAT_APPROACH
        if bool(sq_m.any()):
            n_sq = int(sq_m.sum().item())
            sq_q = self.bank_squat_q.unsqueeze(0).expand(n_sq, -1).clone()
            sq_q[:, :2] = _rotate_xy(sq_q[:, :2], robot_yaw[sq_m])
            sq_q[:, 3:7] = _quat_mul_wxyz(q_yaw[sq_m], sq_q[:, 3:7])
            sq_jit = (2.0 * torch.rand((n_sq, V3_N_JOINTS), device=self.dev, generator=self.rng) - 1.0) * 0.0025
            sq_jit[:, V3_BEAK_AXIS] = 0.0
            sq_q[:, self.qadr] = (sq_q[:, self.qadr] + sq_jit).clamp(self.hard_lo + 0.002, self.hard_hi - 0.002)
            sq_q[:, self.qadr[V3_BEAK_AXIS]] = -0.62
            q0[sq_m, :27] = sq_q
            init_targets[sq_m] = self.bank_squat_tgt.unsqueeze(0).expand(n_sq, -1).clone()
            init_targets[sq_m, V3_BEAK_AXIS] = -0.62

            sq_t_w = min(1.0, max(0.0, (self.progress - 0.10) / 0.35))
            sq_kinds = kinds_sub[sq_m]
            is_blue = sq_kinds == 1
            is_red = sq_kinds == 2
            dx_lo = torch.full((n_sq,), 0.026 - 0.004 * sq_t_w, device=self.dev)
            dx_hi = torch.full((n_sq,), 0.036 + 0.004 * sq_t_w, device=self.dev)
            dx_lo = torch.where(is_blue, torch.full_like(dx_lo, 0.020 - 0.002 * sq_t_w), dx_lo)
            dx_hi = torch.where(is_blue, torch.full_like(dx_hi, 0.023 + 0.004 * sq_t_w), dx_hi)
            dx_lo = torch.where(is_red, torch.full_like(dx_lo, 0.0256 - 0.002 * sq_t_w), dx_lo)
            dx_hi = torch.where(is_red, torch.full_like(dx_hi, 0.0268 + 0.002 * sq_t_w), dx_hi)
            dy_max = torch.full((n_sq,), 0.004 + 0.008 * sq_t_w, device=self.dev)
            dy_max = torch.where(is_blue, torch.full_like(dy_max, 0.003 + 0.005 * sq_t_w), dy_max)
            dy_max = torch.where(is_red, torch.full_like(dy_max, 0.002 + 0.003 * sq_t_w), dy_max)

            reach_dx = dx_lo + (dx_hi - dx_lo) * torch.rand((n_sq,), device=self.dev, generator=self.rng)
            reach_dy = (2.0 * torch.rand((n_sq,), device=self.dev, generator=self.rng) - 1.0) * dy_max
            sq_cargo_xy = self.bank_squat_pad_xy.unsqueeze(0) + torch.stack((reach_dx, reach_dy), dim=-1)
            q0[sq_m, 27:29] = _rotate_xy(sq_cargo_xy, robot_yaw[sq_m])
            q0[sq_m, 29] = floor_z[sq_m] + 0.0001
            yaw_max = torch.full((n_sq,), 0.18 + 0.32 * sq_t_w, device=self.dev)
            yaw_max = torch.where(is_blue, torch.full_like(yaw_max, 0.14 + 0.22 * sq_t_w), yaw_max)
            yaw_max = torch.where(is_red, torch.full_like(yaw_max, 0.08 + 0.14 * sq_t_w), yaw_max)
            sq_cyaw = (2.0 * torch.rand((n_sq,), device=self.dev, generator=self.rng) - 1.0) * yaw_max + robot_yaw[sq_m]
            q0[sq_m, 30:34] = torch.stack(
                (torch.cos(0.5 * sq_cyaw), torch.zeros_like(sq_cyaw), torch.zeros_like(sq_cyaw), torch.sin(0.5 * sq_cyaw)),
                dim=-1,
            )
            zx_lo = 1.05 - 0.65 * min(1.0, max(0.0, (self.progress - 0.30) / 0.40))
            sq_zloc = torch.stack((self._rand_u(n_sq, zx_lo, 1.45), self._rand_u(n_sq, -0.35, 0.35)), dim=-1)
            too_near_sq = torch.linalg.norm(sq_zloc - sq_cargo_xy, dim=-1) < 0.32
            for _ in range(8):
                k_ns = int(too_near_sq.sum().item())
                if k_ns == 0:
                    break
                sq_zloc[too_near_sq] = torch.stack(
                    (self._rand_u(k_ns, 1.05, 1.45), self._rand_u(k_ns, -0.35, 0.35)),
                    dim=-1,
                )
                too_near_sq = torch.linalg.norm(sq_zloc - sq_cargo_xy, dim=-1) < 0.32
            zone_local[sq_m] = sq_zloc

        cp_m = stage == STAGE_CARRY_PLACE
        if bool(cp_m.any()):
            cp_kinds = kinds_sub[cp_m]
            cp_q = self.bank_stand_q[cp_kinds].clone()
            cp_q[:, :2] = _rotate_xy(cp_q[:, :2], robot_yaw[cp_m])
            cp_q[:, 3:7] = _quat_mul_wxyz(q_yaw[cp_m], cp_q[:, 3:7])
            cp_q[:, 27:29] = _rotate_xy(cp_q[:, 27:29], robot_yaw[cp_m])
            cp_q[:, 30:34] = _quat_mul_wxyz(q_yaw[cp_m], cp_q[:, 30:34])
            q0[cp_m] = cp_q
            init_targets[cp_m] = self.bank_stand_tgt[cp_kinds]
            n_cp = int(cp_m.sum().item())
            cp_zx = self._rand_u(n_cp, 0.38, 0.78)
            cp_zy = self._rand_u(n_cp, -0.34, 0.34)
            too_near = ((cp_zx - 0.22) ** 2 + cp_zy ** 2) < (0.28 ** 2)
            for _ in range(8):
                if not bool(too_near.any()):
                    break
                k_n = int(too_near.sum().item())
                cp_zx[too_near] = self._rand_u(k_n, 0.38, 0.78)
                cp_zy[too_near] = self._rand_u(k_n, -0.34, 0.34)
                too_near = ((cp_zx - 0.22) ** 2 + cp_zy ** 2) < (0.28 ** 2)
            zone_local[cp_m] = torch.stack((cp_zx, cp_zy), dim=-1)

        st_m = stage == STAGE_STAND_ONLY
        if bool(st_m.any()):
            n_st = int(st_m.sum().item())
            far_local = torch.stack((torch.full((n_st,), 1.2, device=self.dev), torch.zeros((n_st,), device=self.dev)), dim=-1)
            q0[st_m, 27:29] = _rotate_xy(far_local, robot_yaw[st_m])

        zone_world_xy = _rotate_xy(zone_local, robot_yaw)
        qpos_full = self.world.qpos.clone()
        qpos_full[idx] = q0
        self.world.reset(mask, qpos=qpos_full)

        self.ep_stage[idx] = stage
        self.zone_xy[idx] = zone_world_xy
        self.stand_anchor_xy[idx] = self.world.torso_pos[idx, :2]
        self.elapsed_s[idx] = 0.0
        self.hold_s[idx] = 0.0
        self.placed_s[idx] = 0.0
        self.stand_hold_s[idx] = 0.0
        self.carry_drop_s[idx] = 0.0
        self.picked_up[idx] = stage == STAGE_CARRY_PLACE
        self.ever_dual[idx] = stage == STAGE_CARRY_PLACE
        self.ever_lifted[idx] = stage == STAGE_CARRY_PLACE
        self.place_done[idx] = False
        self.is_stand_only[idx] = st_m
        self.squat_committed[idx] = False
        self.release_committed[idx] = False
        self.hb_streak[idx] = 0

        tout = torch.full((m,), self.max_episode_s, device=self.dev, dtype=torch.float32)
        tout[cp_m] = 12.0
        tout[sq_m] = 12.0
        tout[st_m] = 8.0
        self.timeout_s[idx] = tout

        enc_prev = self.actions.encode(init_targets)
        self.previous[idx] = enc_prev
        self.last_target[idx] = init_targets
        self.prev_target_delta[idx] = 0.0
        self.prev_raw_action[idx] = 0.0
        self.prev_com[idx] = self.world.torso_com[idx]
        self.com_vel_world[idx] = 0.0
        self.filtered_vel[idx] = 0.0
        self.com_xy_hist[idx] = self.world.torso_com[idx, :2].unsqueeze(1).expand(-1, 10, -1)
        self.loco_steps[idx] = 0
        self.prev_foot_load[idx] = torch.maximum(
            self.world.foot_load_sub[idx, -1, :], self.world.foot_normal_sub[idx, -1, :]
        )
        self.phase[idx] = torch.where(
            torch.rand(m, device=self.dev, generator=self.rng) < 0.5,
            torch.zeros(m, device=self.dev),
            torch.full((m,), math.pi, device=self.dev),
        )

        blind = self._current_blind_mask()
        valid_now = (~blind).float().unsqueeze(-1)
        scan_now = torch.where(valid_now > 0.5, self.world.raw_height_scan, torch.zeros_like(self.world.raw_height_scan))
        self.extero_valid[idx] = valid_now[idx]
        self.actor_scan[idx] = scan_now[idx]

        dual_sub0, lifted_sub0, _ = self._compute_sensors()
        dual_now0 = dual_sub0.any(dim=1)
        self._refresh_command(dual_now0)
        frames = self._frame()
        self.history[idx] = frames[idx, None]

        # Initialize potentials
        tab_w = self._tab_world()[idx]
        pad_tip_mid = self.world.pad_tip_pos[idx].mean(dim=1)
        foot_mid_xy = self.world.foot_pos[idx, :, :2].mean(dim=1)
        d_foot_obj_xy = torch.linalg.norm(self.world.cargo_com[idx, :2] - foot_mid_xy, dim=-1)
        d_tip_tab = torch.linalg.norm(tab_w - pad_tip_mid, dim=-1)
        d_tip_obj = torch.linalg.norm(self.world.cargo_com[idx] - pad_tip_mid, dim=-1)
        d_zone = torch.linalg.norm(self.world.cargo_com[idx, :2] - zone_world_xy, dim=-1)
        obj_b0 = body_vector(self.world.qpos[idx, 3:7], self.world.cargo_com[idx] - self.world.qpos[idx, :3])
        dir_x0 = obj_b0[:, 0] / torch.linalg.norm(obj_b0[:, :2], dim=-1).clamp_min(1e-3)
        c_clr0 = self.world.cargo_clearance_sub[idx, -1]
        dual0 = dual_sub0[idx].any(dim=1)
        lifted0 = lifted_sub0[idx, -1]
        up0 = self.world.torso_rot[idx, 2, 2]
        pf0 = self.world.pad_force_sub[idx, -1].min(dim=-1).values
        clean0 = (self.world.cargo_ground_force_sub[idx, -1] <= 0.02) & (self.world.non_bill_cargo_force_sub[idx, -1] <= 0.02)

        self.phi_foot[idx] = 0.65 * (1.0 - ((d_foot_obj_xy - self.standoff_r).abs() / 0.85).clamp(0.0, 1.0)) + 0.35 * torch.exp(-6.0 * (d_foot_obj_xy - self.standoff_r).abs())
        self.phi_yaw[idx] = 0.5 * (1.0 + dir_x0)
        self.phi_reach[idx] = 0.55 * (1.0 - (d_tip_obj / 0.85).clamp(0.0, 1.0)) + 0.45 * torch.exp(-8.0 * torch.minimum(d_tip_tab, d_tip_obj))
        self.phi_squat[idx] = (1.0 - (pad_tip_mid[:, 2] - 0.012) / 0.60).clamp(0.0, 1.0)
        self.phi_pinch[idx] = 0.5 * (pf0 / self.dual_thresh[idx]).clamp(0.0, 1.0) + 0.5 * dual0.float()
        self.phi_lift[idx] = 0.55 * (c_clr0 / 0.45).clamp(0.0, 1.0) * (dual0 & clean0).float() + 0.45 * ((up0 - 0.65) / 0.33).clamp(0.0, 1.0) * lifted0.float()
        self.phi_zone[idx] = 1.0 - (d_zone / 0.90).clamp(0.0, 1.0)
        self.phi_lower[idx] = (1.0 - (c_clr0 / 0.65).clamp(0.0, 1.0)) * (d_zone <= 0.14).float()
        self.best_standoff_err[idx] = (d_foot_obj_xy - self.standoff_r).abs() + 0.25 * (1.0 - dir_x0)
        self.best_pad_tab_d[idx] = torch.minimum(d_tip_tab, d_tip_obj)
        self.best_zone_d[idx] = d_zone

    @torch.no_grad()
    def step(self, raw: Tensor):
        w = self.world
        self.step_counter += 1
        raw_clamped = raw.clamp(-1.0, 1.0)
        target = self.actions(raw_clamped, self.actor_obs()).detach()
        delta = target - self.last_target
        delta2 = delta - self.prev_target_delta
        self.prev_target_delta.copy_(delta)
        self.last_target.copy_(target)

        extero_valid, actor_scan = w.step(target, apply_sensor_dr=True)
        self.extero_valid.copy_(extero_valid)
        self.actor_scan.copy_(actor_scan)
        self.previous.copy_(self.actions.encode(target))

        self.elapsed_s += V3_POLICY_DT
        self.com_vel_world.copy_(((w.torso_com - self.prev_com) / V3_POLICY_DT).nan_to_num())
        self.prev_com.copy_(w.torso_com)
        disp_vel_world = (w.torso_com[:, :2] - self.com_xy_hist[:, 0]) / (10.0 * V3_POLICY_DT)
        self.com_xy_hist[:, :-1] = self.com_xy_hist[:, 1:].clone()
        self.com_xy_hist[:, -1] = w.torso_com[:, :2]
        self.disp_vel_b = _body_frame_xy(disp_vel_world, w.torso_rot)

        # Evaluate 2-substep (100 Hz) PickupGrader + V3 hardware invariants
        dual_sub, lifted_sub, forb_max = self._compute_sensors()
        active_tr = ~(self.is_stand_only | self.place_done)
        was_picked = self.picked_up.clone()
        was_ever_dual = self.ever_dual.clone()
        was_ever_lifted = self.ever_lifted.clone()

        hb_fault = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        for s in range(V3_SUBSTEPS):
            self.hold_s = torch.where(active_tr & lifted_sub[:, s], self.hold_s + V3_PHYSICS_DT, torch.zeros_like(self.hold_s))
            self.picked_up |= active_tr & (self.hold_s >= 1.0 - 1e-6) & (self.elapsed_s <= 15.0)
            self.ever_dual |= active_tr & dual_sub[:, s]
            self.ever_lifted |= active_tr & lifted_sub[:, s]
            hb_bad = w.head_bill_force_sub[:, s] >= 5.0
            self.hb_streak = torch.where(hb_bad, self.hb_streak + 1, 0)
            hb_fault |= self.hb_streak >= 5

        just_dual = (~was_ever_dual) & self.ever_dual
        just_picked = (~was_picked) & self.picked_up
        just_lifted = (~was_ever_lifted) & self.ever_lifted

        dual_now = dual_sub.any(dim=1)
        lifted_now = lifted_sub[:, -1]
        cgf_last = w.cargo_ground_force_sub[:, -1]
        rcf_max = w.robot_cargo_force_sub.amax(dim=1)
        cargo_lin_v = torch.linalg.norm(w.qvel[:, w.cargo_dadr : w.cargo_dadr + 3], dim=-1)
        cargo_ang_v = torch.linalg.norm(w.qvel[:, w.cargo_dadr + 3 : w.cargo_dadr + 6], dim=-1)
        d_cargo_zone = torch.linalg.norm(w.cargo_com[:, :2] - self.zone_xy, dim=-1)
        at_goal = d_cargo_zone <= 0.065
        settled_now = (
            (cgf_last >= 0.5 * self.cargo_weights)
            & (rcf_max <= 0.02)
            & (cargo_lin_v <= 0.02)
            & (cargo_ang_v <= 0.20)
            & (forb_max <= 0.01)
        )
        self.placed_s = torch.where(
            active_tr & self.picked_up & at_goal & settled_now,
            self.placed_s + V3_POLICY_DT,
            torch.zeros_like(self.placed_s),
        )
        just_placed = active_tr & self.picked_up & (~self.place_done) & (self.placed_s >= 2.0 - 1e-6) & (self.elapsed_s < 15.0)
        if bool(just_placed.any()):
            self.place_done |= just_placed
            self.stand_anchor_xy[just_placed] = w.torso_pos[just_placed, :2]
            self.stand_hold_s[just_placed] = 0.0
            self.timeout_s[just_placed] = torch.maximum(self.timeout_s[just_placed], self.elapsed_s[just_placed] + 3.2)

        in_stand_final = self.is_stand_only | self.place_done
        self.stand_hold_s = torch.where(in_stand_final, self.stand_hold_s + V3_POLICY_DT, torch.zeros_like(self.stand_hold_s))

        # Safety invariants across all 18 joints
        q_j = w.qpos[:, self.qadr]
        qd = w.qvel[:, self.vadr]
        ex_j = torch.maximum(self.hard_lo[None, :] - q_j, q_j - self.hard_hi[None, :])
        rom_max = torch.maximum(ex_j.amax(dim=1), w.rom_excess_sub.amax(dim=1)).clamp_min(0.0)
        self_pen_min = w.self_pen_sub.amin(dim=1)
        power_max = w.pos_power_sub.amax(dim=1)
        thermal_max = w.thermal.float().amax(dim=1)
        max_delta = delta.abs().amax(dim=1)
        hb_max = w.head_bill_force_sub.amax(dim=1)
        torso_up = w.torso_rot[:, 2, 2]
        torso_z = w.qpos[:, 2]

        t_tight = 0.0 if self.progress < 0.25 else min(1.0, (self.progress - 0.25) / 0.50)
        rom_limit = 0.14 - 0.1350 * t_tight  # soften termination cliff to 0.005 rad; penalty/stats enforce <= 0.001
        forb_limit = 15.0 - 14.55 * t_tight
        sp_limit = -0.004 + 0.003999 * t_tight  # -> -1e-6 m strict
        up_limit = 0.42 + 0.03 * t_tight  # keep <= 0.45 matching eval.py so squat pitch (~0.80 rad) never false-faults

        fault_rom = rom_max > rom_limit
        fault_forb = forb_max > forb_limit
        fault_hb = hb_fault & (self.progress >= 0.25)
        fault_sp = self_pen_min < sp_limit
        fault_fall = torso_up < up_limit
        nonfinite_state = (
            w.invalid
            | (w.overflow != 0)
            | (~torch.isfinite(w.qpos).all(dim=-1))
            | (~torch.isfinite(w.qvel).all(dim=-1))
            | (~torch.isfinite(w.cargo_com).all(dim=-1))
            | (~torch.isfinite(w.torso_rot.reshape(self.num_envs, -1)).all(dim=-1))
            | (~torch.isfinite(w.pad_force_sub.reshape(self.num_envs, -1)).all(dim=-1))
        )
        fault = nonfinite_state | fault_rom | fault_forb | fault_hb | fault_sp | fault_fall
        timeout = (
            (self.is_stand_only & (self.elapsed_s >= 8.0))
            | (self.place_done & (self.stand_hold_s >= 3.2))
            | ((~self.place_done) & (~self.is_stand_only) & (self.elapsed_s >= self.timeout_s))
        ) & (~fault)
        done = fault | timeout

        # Rewards
        tab_world = self._tab_world()
        pad_tip_mid = w.pad_tip_pos.mean(dim=1)
        d_pad_tab = torch.linalg.norm(tab_world - pad_tip_mid, dim=-1)
        d_pad_obj = torch.linalg.norm(w.cargo_com - pad_tip_mid, dim=-1)
        quat = w.qpos[:, 3:7]
        obj_body = body_vector(quat, w.cargo_com - w.qpos[:, :3])
        foot_mid_xy = w.foot_pos[:, :, :2].mean(dim=1)
        d_foot_obj_xy = torch.linalg.norm(w.cargo_com[:, :2] - foot_mid_xy, dim=-1)
        dir_obj_x = obj_body[:, 0] / torch.linalg.norm(obj_body[:, :2], dim=-1).clamp_min(1e-3)
        c_clr = w.cargo_clearance_sub[:, -1]
        pad_f_min_now = w.pad_force_sub[:, -1].min(dim=-1).values
        clean_all = (
            (w.cargo_ground_force_sub[:, -1] <= 0.02)
            & (w.non_bill_cargo_force_sub[:, -1] <= 0.02)
            & (forb_max <= 0.01)
        )

        phi_foot_next = 0.65 * (1.0 - ((d_foot_obj_xy - self.standoff_r).abs() / 0.85).clamp(0.0, 1.0)) + 0.35 * torch.exp(-6.0 * (d_foot_obj_xy - self.standoff_r).abs())
        phi_yaw_next = 0.5 * (1.0 + dir_obj_x)
        phi_reach_next = 0.55 * (1.0 - (d_pad_obj / 0.85).clamp(0.0, 1.0)) + 0.45 * torch.exp(-8.0 * torch.minimum(d_pad_tab, d_pad_obj))
        phi_squat_next = (1.0 - (pad_tip_mid[:, 2] - 0.012) / 0.60).clamp(0.0, 1.0)
        phi_pinch_next = 0.5 * (pad_f_min_now / self.dual_thresh).clamp(0.0, 1.0) + 0.5 * dual_now.float()
        phi_lift_next = (
            0.55 * (c_clr / 0.45).clamp(0.0, 1.0) * (dual_now & clean_all).float()
            + 0.45 * ((torso_up - 0.65) / 0.33).clamp(0.0, 1.0) * lifted_now.float()
        )
        phi_zone_next = 1.0 - (d_cargo_zone / 0.90).clamp(0.0, 1.0)
        phi_lower_next = (1.0 - (c_clr / 0.65).clamp(0.0, 1.0)) * (d_cargo_zone <= 0.14).float()

        reward = torch.zeros(self.num_envs, device=self.dev, dtype=torch.float32)

        # V3 command tracking (zero-baseline EMA velocity during loco, CoM height, upper 5-DOF) + strict V3 safety penalties
        vel_inst_b = _body_frame_xy(0.5 * (self.com_vel_world[:, :2] + w.qvel[:, :2]), w.torso_rot)
        self.filtered_vel.copy_(0.86 * self.filtered_vel + 0.14 * vel_inst_b)
        vel_eff_b = torch.where((self.loco_steps >= 10)[:, None], 0.5 * (self.filtered_vel + self.disp_vel_b), self.filtered_vel)
        cmd_xy = self.command[:, 0:2]
        cmd_xy_norm = torch.linalg.norm(cmd_xy, dim=-1)
        cmd_xy_norm_sq = cmd_xy.square().sum(dim=-1)
        wz_b = w.qvel[:, 5]
        lin_err_sq = (vel_eff_b - cmd_xy).square().sum(dim=-1)
        yaw_err_sq = (wz_b - self.command[:, 2]).square()
        com_h = w.torso_com[:, 2] - V3_PICKUP_FLOOR_Z
        h_err = (com_h - self.command[:, 3]).abs()
        upper_err = ((q_j[:, :5] - self.command[:, 4:9]) / torch.tensor((0.45, 0.95, 0.42, 1.50, 0.35), device=self.dev)).square().mean(dim=-1)

        along_cmd = (vel_eff_b * cmd_xy).sum(dim=-1) / cmd_xy_norm.clamp_min(1e-3)
        motion_fit = (along_cmd / cmd_xy_norm.clamp_min(0.08)).clamp(0.0, 1.0)
        moving_cmd = self.in_loco & (cmd_xy_norm > 0.10)
        self.loco_steps = torch.where(moving_cmd, self.loco_steps + 1, torch.zeros_like(self.loco_steps))

        s0_mask = (~in_stand_final) & (~self.picked_up)
        r_lin_zero = (torch.exp(-lin_err_sq / (0.22 ** 2)) - torch.exp(-cmd_xy_norm_sq / (0.22 ** 2))).clamp_min(0.0)
        yaw_cmd_active = self.command[:, 2].abs() > 0.08
        r_yaw_zero = torch.where(
            yaw_cmd_active,
            (torch.exp(-yaw_err_sq / (0.45 ** 2)) - torch.exp(-(self.command[:, 2] ** 2) / (0.45 ** 2))).clamp_min(0.0),
            0.35 * torch.exp(-yaw_err_sq / (0.35 ** 2)),
        )
        startup_loco = self.loco_steps < 18
        fit_w = torch.where(
            startup_loco,
            0.40 + 0.60 * motion_fit,
            torch.where(motion_fit >= 0.65, motion_fit, 0.15 * motion_fit),
        )
        loco_posture_gate = torch.where(
            moving_cmd,
            fit_w,
            torch.where(s0_mask & (~dual_now), torch.zeros_like(com_h), torch.ones_like(com_h)),
        )
        r_lin_eff = torch.where(moving_cmd, fit_w * r_lin_zero, r_lin_zero)
        r_yaw_eff = torch.where(moving_cmd, fit_w * r_yaw_zero, r_yaw_zero)
        r_cmd = (
            loco_posture_gate * (0.20 * torch.exp(-(h_err / 0.05) ** 2) + 0.15 * torch.exp(-upper_err / 0.20))
            + torch.where(self.in_loco, 0.55 * r_lin_eff + 0.15 * r_yaw_eff, torch.zeros_like(com_h))
        )
        reward += r_cmd

        act_rate = (raw_clamped - self.prev_raw_action).pow(2).mean(dim=-1).clamp(0.0, 2.0)
        qd_norm = w.qvel[:, :26].pow(2).mean(dim=-1).clamp(0.0, 50.0)
        foot_supp = torch.maximum(w.foot_load_sub[:, -1, :], w.foot_normal_sub[:, -1, :])
        foot_min_load = foot_supp.min(dim=-1).values
        airborne_both = foot_supp.max(dim=-1).values < 0.5
        lin_v_xy = torch.linalg.norm(w.qvel[:, :2], dim=-1)

        unload_l = (1.0 - (foot_supp[:, 0] / 3.0).clamp(0.0, 1.0)) * (foot_supp[:, 1] > 3.0).float()
        unload_r = (1.0 - (foot_supp[:, 1] / 3.0).clamp(0.0, 1.0)) * (foot_supp[:, 0] > 3.0).float()
        r_step = 0.25 * (unload_l + unload_r) * fit_w * moving_cmd.float()
        stall_pen = torch.zeros_like(com_h)
        self.prev_foot_load.copy_(foot_supp)
        reward += r_step - stall_pen

        stop_dist = torch.minimum(q_j - self.hard_lo[None, :], self.hard_hi[None, :] - q_j)
        non_beak_stop = torch.cat((stop_dist[:, :V3_BEAK_AXIS], stop_dist[:, V3_BEAK_AXIS + 1 :]), dim=1)
        near_stop = ((0.012 - non_beak_stop).clamp_min(0.0) / 0.012).sum(dim=1)
        rom_scale = 0.10 + 0.90 * t_tight
        reward -= 0.015 * act_rate + 0.001 * qd_norm + 0.25 * airborne_both.float()
        reward -= rom_scale * (2.0 * (rom_max / 0.02).clamp(0.0, 1.0) + 0.15 * (rom_max > 0.0009).float()) + 0.15 * near_stop.clamp_max(2.0)
        reward -= 1.2 * (forb_max / 1.0).clamp(0.0, 1.0) + 0.08 * (hb_max > 1.5).float()
        reward -= 1.5 * ((-self_pen_min - 1e-6).clamp_min(0.0) / 0.005).clamp(0.0, 1.0)
        reward -= 2.5 * (max_delta - 0.10).clamp_min(0.0).clamp_max(0.50)
        reward -= 0.40 * ((power_max - 600.0).clamp_min(0.0) / 150.0) + 0.80 * (thermal_max - 0.72).clamp_min(0.0)

        # Stage 0: Approach -> Squat -> Grasp -> Lift
        s0 = (~in_stand_final) & (~self.picked_up)
        if bool(s0.any()):
            pre_grasp = (~dual_now).float()
            too_far = d_foot_obj_xy > (self.standoff_r + 0.055)
            too_close = d_foot_obj_xy < (self.standoff_r - 0.055)
            lat_err_ok = obj_body[:, 1].abs() < 0.045
            already_low = (pad_tip_mid[:, 2] < 0.16) & (d_pad_obj < 0.16)
            need_walk = (too_far | too_close | (dir_obj_x < 0.96) | (~lat_err_ok)) & (~already_low)
            in_reach_zone = (((~need_walk) & (torso_up >= 0.55)) | already_low).float()
            d_pad_target = torch.minimum(d_pad_tab, d_pad_obj)

            cur_standoff_err = (d_foot_obj_xy - self.standoff_r).abs() + 0.25 * (1.0 - dir_obj_x)
            prog_standoff = (self.best_standoff_err - cur_standoff_err).clamp(0.0, 0.15) * need_walk.float() * pre_grasp
            prog_reach = (self.best_pad_tab_d - d_pad_target).clamp(0.0, 0.15) * in_reach_zone * pre_grasp
            upd_s0 = s0 & (~dual_now)
            self.best_standoff_err = torch.where(upd_s0, torch.minimum(self.best_standoff_err, cur_standoff_err), self.best_standoff_err)
            self.best_pad_tab_d = torch.where(upd_s0, torch.minimum(self.best_pad_tab_d, d_pad_target), self.best_pad_tab_d)

            r_foot_diff = 5.0 * (phi_foot_next - self.phi_foot) * pre_grasp
            r_yaw_diff = 2.0 * (phi_yaw_next - self.phi_yaw) * pre_grasp
            r_reach_diff = 4.0 * (phi_reach_next - self.phi_reach) * in_reach_zone * pre_grasp
            r_squat_diff = 5.0 * (phi_squat_next - self.phi_squat) * in_reach_zone * pre_grasp
            r_pinch_diff = 16.0 * (phi_pinch_next - self.phi_pinch)
            r_lift_diff = 24.0 * (phi_lift_next - self.phi_lift)
            r_walk = (8.0 * prog_standoff + 4.0 * prog_reach) * pre_grasp
            r_posture = (-1.2 * (0.55 - torso_up).clamp(0.0, 0.20)) * pre_grasp

            qb = q_j[:, V3_BEAK_AXIS]
            beak_cue_err = (qb - self.command[:, V3_BEAK_CMD_IDX]).abs()
            beak_open_ok = torch.where(
                (self.command[:, V3_BEAK_CMD_IDX] < -0.20) & (com_h < 0.28),
                0.08 * torch.exp(-6.0 * beak_cue_err),
                torch.zeros_like(qb),
            )
            kick_pen = 0.5 * (cargo_lin_v - 0.35).clamp(0.0, 2.0) * pre_grasp
            height_posture_gate = (c_clr / 0.15).clamp(0.0, 1.0) * ((torso_up - 0.50) / 0.35).clamp(0.0, 1.0)
            r_grasp = (
                r_pinch_diff
                + r_lift_diff
                + 1.50 * dual_now.float()
                + 2.50 * lifted_now.float() * height_posture_gate
                + 2.50 * (self.hold_s * lifted_now.float() * (torso_up > 0.55).float())
            )
            r_reach_attr = 0.15 * torch.exp(-8.0 * d_pad_target) * in_reach_zone * pre_grasp
            in_squat_servo = (
                (~dual_now)
                & (~moving_cmd)
                & (in_reach_zone > 0.5)
                & (com_h < 0.28)
                & (self.command[:, V3_BEAK_CMD_IDX] < -0.02)
            )
            r_squat_servo = torch.where(
                in_squat_servo,
                0.25 * torch.exp(-(h_err / 0.05) ** 2) + 0.35 * torch.exp(-upper_err / 0.15),
                torch.zeros_like(com_h),
            )
            r_alive_s0 = torch.zeros_like(com_h)
            time_cost_s0 = 0.015 * pre_grasp
            r0 = (
                r_foot_diff
                + r_yaw_diff
                + r_reach_diff
                + r_squat_diff
                + r_walk
                + r_posture
                + beak_open_ok
                + r_reach_attr
                + r_squat_servo
                - kick_pen
                - time_cost_s0
                + r_alive_s0
                + r_grasp
            )
            reward = torch.where(s0, reward + r0, reward)

        # Stage 2: Carry to placement zone -> lower -> release -> stand
        s2 = (~in_stand_final) & self.picked_up
        dropped_early = s2 & (d_cargo_zone > 0.14) & (~dual_now) & (c_clr < 0.020) & (cgf_last > 0.2 * self.cargo_weights)
        self.carry_drop_s = torch.where(dropped_early, self.carry_drop_s + V3_POLICY_DT, torch.zeros_like(self.carry_drop_s))
        revoke_pick = self.carry_drop_s >= 0.20
        if bool(revoke_pick.any()):
            self.picked_up[revoke_pick] = False
            self.hold_s[revoke_pick] = 0.0
            self.carry_drop_s[revoke_pick] = 0.0
            self.best_standoff_err[revoke_pick] = (d_foot_obj_xy[revoke_pick] - self.standoff_r).abs() + 0.25 * (1.0 - dir_obj_x[revoke_pick])
            self.best_pad_tab_d[revoke_pick] = torch.minimum(d_pad_tab[revoke_pick], d_pad_obj[revoke_pick])
        if bool(s2.any()):
            far_from_zone = d_cargo_zone > 0.14
            on_floor_at_goal = at_goal & (cgf_last >= 0.5 * self.cargo_weights)
            qb = q_j[:, V3_BEAK_AXIS]
            open_frac = (-qb / 0.65).clamp(0.0, 1.0)
            holding_cargo = (dual_now | (c_clr > 0.03)).float()

            prog_zone = (self.best_zone_d - d_cargo_zone).clamp(0.0, 0.15) * holding_cargo
            self.best_zone_d = torch.where(s2 & holding_cargo.bool(), torch.minimum(self.best_zone_d, d_cargo_zone), self.best_zone_d)

            r_carry_diff = 20.0 * (phi_zone_next - self.phi_zone) * holding_cargo
            r_lower_diff = 14.0 * (phi_lower_next - self.phi_lower)
            r_far = (
                30.0 * prog_zone
                + 0.12 * holding_cargo * (torso_up > 0.72).float()
                + 0.20 * phi_zone_next * holding_cargo * motion_fit
                + 0.20 * motion_fit * moving_cmd.float()
                - 2.5 * (0.72 - torso_up).clamp(0.0, 0.30)
                - 0.08
                - 0.80 * dropped_early.float()
                - 4.00 * revoke_pick.float()
            )
            near_z = (d_cargo_zone <= 0.14).float()
            r_lower = near_z * (
                0.15 * torch.exp(-10.0 * d_cargo_zone)
                + 0.45 * (1.0 - c_clr / 0.50).clamp(0.0, 1.0)
                + 0.12 * at_goal.float()
                + 0.15 * open_frac * (c_clr < 0.04).float() * (d_cargo_zone <= 0.10).float()
                - 0.02
            )
            r_settled = (
                0.15 * torch.exp(-14.0 * d_cargo_zone)
                + 3.50 * settled_now.float()
                + 0.25 * settled_now.float()
                + 0.35 * (self.placed_s * settled_now.float())
            )
            r_zone_stage = torch.where(far_from_zone, r_far, torch.where(on_floor_at_goal, r_settled, r_lower))
            reward = torch.where(s2, reward + r_carry_diff + r_lower_diff + r_zone_stage, reward)

        # Stage 3: Quiet upright STAND (cmd[9]==0 forces beak=0.0 via V3UnifiedTargets)
        if bool(in_stand_final.any()):
            drift = torch.linalg.norm(w.torso_pos[:, :2] - self.stand_anchor_xy, dim=-1)
            qb_abs = q_j[:, V3_BEAK_AXIS].abs()
            lin_xy = lin_v_xy.clamp(0.0, 3.0)
            ang_norm = torch.linalg.norm(w.qvel[:, 3:6], dim=-1).clamp(0.0, 8.0)
            r_st = (
                0.20 * torch.exp(-25.0 * (torso_z - float(self.stand_robot_q[2])).abs())
                + 0.15 * torch.exp(-35.0 * (1.0 - torso_up))
                + 0.10 * torch.exp(-20.0 * drift)
                + 0.05 * (foot_min_load > 0.5).float()
                + 0.05 * torch.exp(-20.0 * qb_abs)
                - 0.35 * lin_xy
                - 0.10 * ang_norm
            )
            reward = torch.where(in_stand_final, reward + r_st, reward)

        quiet_stand_done = (
            self.place_done
            & (~fault)
            & (self.stand_hold_s >= (3.2 - 0.5 * V3_POLICY_DT))
        )
        rem_ticks = ((self.timeout_s - self.elapsed_s) / V3_POLICY_DT).clamp_min(0.0)
        placed_bonus = (160.0 + 0.35 * rem_ticks).clamp_max(300.0)
        quiet_stand_bonus = (60.0 + 0.40 * rem_ticks).clamp_max(200.0)
        reward += (
            20.0 * just_dual.float()
            + 35.0 * just_lifted.float()
            + 80.0 * just_picked.float()
            + placed_bonus * just_placed.float()
            + quiet_stand_bonus * quiet_stand_done.float()
        )
        reward -= 35.0 * fault.float()
        clean_fin = ~nonfinite_state
        reward = torch.where(clean_fin & torch.isfinite(reward), reward, torch.full_like(reward, -35.0))
        reward = reward.clamp(-60.0, 420.0)

        self.phi_foot.copy_(torch.where(clean_fin & torch.isfinite(phi_foot_next), phi_foot_next, self.phi_foot))
        self.phi_yaw.copy_(torch.where(clean_fin & torch.isfinite(phi_yaw_next), phi_yaw_next, self.phi_yaw))
        self.phi_reach.copy_(torch.where(clean_fin & torch.isfinite(phi_reach_next), phi_reach_next, self.phi_reach))
        self.phi_squat.copy_(torch.where(clean_fin & torch.isfinite(phi_squat_next), phi_squat_next, self.phi_squat))
        self.phi_pinch.copy_(torch.where(clean_fin & torch.isfinite(phi_pinch_next), phi_pinch_next, self.phi_pinch))
        self.phi_lift.copy_(torch.where(clean_fin & torch.isfinite(phi_lift_next), phi_lift_next, self.phi_lift))
        self.phi_zone.copy_(torch.where(clean_fin & torch.isfinite(phi_zone_next), phi_zone_next, self.phi_zone))
        self.phi_lower.copy_(torch.where(clean_fin & torch.isfinite(phi_lower_next), phi_lower_next, self.phi_lower))
        self.prev_raw_action.copy_(raw_clamped)

        # Advance gait clock, refresh V3 command & history BEFORE terminal_obs
        self.phase = torch.where(
            self.in_loco,
            (self.phase + math.tau * self.phase_hz * V3_POLICY_DT) % math.tau,
            self.phase,
        )
        self._refresh_command(dual_now)
        self.history = torch.cat((self.history[:, 1:], self._frame()[:, None]), dim=1)
        terminal_obs = self.observe()
        bad_term = (
            nonfinite_state
            | (~torch.isfinite(terminal_obs["actor"]).all(dim=-1))
            | (~torch.isfinite(terminal_obs["privileged"]).all(dim=-1))
        )
        if bool(bad_term.any()):
            fault |= bad_term
            timeout &= ~fault
            done = fault | timeout
            reward = torch.where(bad_term, torch.full_like(reward, -25.0), reward)
            terminal_obs["actor"] = torch.nan_to_num(terminal_obs["actor"], nan=0.0, posinf=0.0, neginf=0.0)
            terminal_obs["privileged"] = torch.nan_to_num(terminal_obs["privileged"], nan=0.0, posinf=0.0, neginf=0.0)

        healthy = ~fault
        upright_ok = healthy & (torso_up >= 0.80)
        safe_ok = (
            healthy
            & (rom_max <= 0.001)
            & (self_pen_min >= -1e-6)
            & (~hb_fault)
            & (max_delta <= 0.15)
            & (power_max <= 750.0)
            & (thermal_max < 0.85)
        )
        not_stand = (~self.is_stand_only).float()
        is_full = (self.ep_stage == STAGE_FULL_STAND).float()
        stage_prog = (
            0.10 * (1.0 - (d_foot_obj_xy - self.standoff_r).abs().clamp(0.0, 0.50) / 0.50)
            + 0.15 * dual_now.float()
            + 0.15 * lifted_now.float()
            + 0.25 * self.picked_up.float()
            + 0.15 * self.picked_up.float() * phi_zone_next
            + 0.20 * self.place_done.float()
        ) * not_stand
        primary_metric = 0.05 * upright_ok.float() + 0.10 * safe_ok.float() + 0.85 * stage_prog

        stats: dict[str, Tensor] = {
            k: torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
            for k, v in {
                "primary_metric_mean": primary_metric,
                "up85_rate_mean": (healthy & (torso_up >= 0.85)).float(),
                "curr_stand_rate_mean": upright_ok.float(),
                "stand_rate_mean": safe_ok.float(),
                "stage_progress_mean": stage_prog,
                "full_prog_mean": stage_prog * is_full,
                "dual_rate_mean": dual_now.float() * not_stand,
                "lifted_rate_mean": lifted_now.float() * not_stand,
                "picked_up_frac_mean": self.picked_up.float() * not_stand,
                "placed_frac_mean": self.place_done.float() * not_stand,
                "pad_tab_dist_mean": d_pad_tab * not_stand,
                "cargo_zone_dist_mean": d_cargo_zone * not_stand,
                "hb_faults": hb_fault.float(),
                "rom_faults": (rom_max > 0.001).float(),
                "sp_faults": (self_pen_min < -1e-6).float(),
                "fall_faults": fault_fall.float(),
                "picked_events": just_picked.float(),
                "placed_events": just_placed.float(),
                "overflow_faults": (w.overflow != 0).float(),
            }.items()
        }

        if bool(done.any()):
            self.reset(done)
        obs_after = self.observe()
        obs_after["actor"] = torch.nan_to_num(obs_after["actor"], nan=0.0, posinf=0.0, neginf=0.0)
        obs_after["privileged"] = torch.nan_to_num(obs_after["privileged"], nan=0.0, posinf=0.0, neginf=0.0)
        return obs_after, terminal_obs, reward, done, timeout, stats

    def snapshot(self) -> dict[str, Any]:
        fields = (
            "history",
            "command",
            "in_loco",
            "phase",
            "clock",
            "previous",
            "last_target",
            "prev_target_delta",
            "prev_raw_action",
            "extero_valid",
            "actor_scan",
            "zone_xy",
            "stand_anchor_xy",
            "ep_stage",
            "elapsed_s",
            "timeout_s",
            "hold_s",
            "placed_s",
            "stand_hold_s",
            "carry_drop_s",
            "picked_up",
            "ever_dual",
            "ever_lifted",
            "place_done",
            "is_stand_only",
            "squat_committed",
            "release_committed",
            "phi_foot",
            "phi_yaw",
            "phi_reach",
            "phi_squat",
            "phi_pinch",
            "phi_lift",
            "phi_zone",
            "phi_lower",
            "best_standoff_err",
            "best_pad_tab_d",
            "best_zone_d",
            "prev_com",
            "com_vel_world",
            "filtered_vel",
            "com_xy_hist",
            "loco_steps",
            "prev_foot_load",
            "hb_streak",
        )
        return {
            "world": self.world.snapshot(),
            "progress": self.progress,
            "step_counter": self.step_counter,
            "rng": self.rng.get_state(),
            **{k: getattr(self, k).clone() for k in fields},
        }

    @torch.no_grad()
    def restore(self, state: dict[str, Any]) -> None:
        self.world.restore(state["world"])
        self.progress = float(state["progress"])
        self.step_counter = int(state.get("step_counter", 0))
        self.rng.set_state(state["rng"].cpu())
        for k, val in state.items():
            if k in ("world", "progress", "step_counter", "rng"):
                continue
            getattr(self, k).copy_(val)
