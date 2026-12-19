"""GPU PPO task for 3-cargo fast squat grasp-carry-place (`<15s`) + quiet stand under V2 266->18 ABI."""

from __future__ import annotations

import copy
from functools import lru_cache
import math
from typing import Any

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

from ...cargo import CargoWorld, KINDS, PickupGrader, cargo_model
from ...pickup import close_linkage, joint_qadr, supported_torque
from ...plant import PHYSICS_DT, POLICY_DT, SUBSTEPS
from ...policy import (
    BEAK_AXIS,
    COMMAND_DIM,
    COMMAND_NAMES,
    FRAME_DIM,
    HISTORY,
    MODES,
    N_JOINTS,
    OBS_DIM,
    body_vector,
    student_frame,
)
from ..common.abi import (
    BEAK_MAX_RAD,
    BEAK_MIN_RAD,
    NON_CYCLIC_CLOCK,
    UnifiedTargets,
    make_v2_observation,
)
from .gpu_world import CargoFastWorld

# Unlock full legal neck_pitch (+1.00 rad), head_pitch (-1.60 rad), hip_pitch (±2.85 rad),
# knee_pitch (±1.99 rad), and ankle limits inside spec.command_ranges while keeping V2 UnifiedTargets ABI.
PICKUP_SCALE: tuple[float, ...] = (
    0.45, 1.05, 0.45, 1.65, 0.45, 0.65,
    0.65, 0.55, 1.75, 1.72, 0.90, 0.52,
    0.65, 0.55, 1.75, 1.72, 0.90, 0.52,
)

# Cargo tab centers in cargo body local coordinates (aligned with cargo.py / scene.py):
#   standard: box body 20mm + 4mm tab at x=[-0.045, -0.017], z=+0.003
#   blue:     cyl body 14mm + 4mm tab at x=[-0.040, -0.020], z=+0.001
#   red:      ellip body 14mm + 4mm handle at x=[-0.075, -0.017], z=+0.001
TAB_LOCAL_OFFSETS: tuple[tuple[float, float, float], ...] = (
    (-0.031, 0.0, 0.003),  # standard
    (-0.028, 0.0, 0.001),  # blue (slightly favors body-rim + tab edge)
    (-0.040, 0.0, 0.001),  # red
)

# Command vector indices
_MODE_STAND = MODES.index("stand")
_MODE_TRANSPORT = MODES.index("transport")
_CMD_IDX = {name: idx for idx, name in enumerate(COMMAND_NAMES)}
_OBJ_SLICE = slice(_CMD_IDX["object_x"], _CMD_IDX["object_z"] + 1)
_ZONE_SLICE = slice(_CMD_IDX["zone_x"], _CMD_IDX["zone_z"] + 1)
_OBJ_PRESENT = _CMD_IDX["object_present"]
_ZONE_PRESENT = _CMD_IDX["zone_present"]

# Exact L/R sagittal mirror tables verified against Goose R3 model.jnt_axis
_MIRROR_PERM_18 = (0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 6, 7, 8, 9, 10, 11)
_MIRROR_SIGN_18 = (
    -1.0, 1.0, 1.0, 1.0, -1.0, 1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
)
_CMD_NEGATE_INDICES = (
    _CMD_IDX["body_vy"],
    _CMD_IDX["body_yaw_rate"],
    _CMD_IDX["look_yaw"],
    _CMD_IDX["neck_yaw"],
    _CMD_IDX["head_roll"],
    _CMD_IDX["object_y"],
    _CMD_IDX["zone_y"],
)

PRIVILEGED_DIM = 41
STAGE_CARRY_PLACE = 0
STAGE_SQUAT_APPROACH = 1
STAGE_FULL_STAND = 2
STAGE_STAND_ONLY = 3


def make_pickup_action_map(spec: Any, *, action_gain: float = 0.55, knee_bend: float = 0.30) -> UnifiedTargets:
    """Create the V2 UnifiedTargets action map with full legal Goose pickup neck/squat reach."""
    return UnifiedTargets(
        spec,
        skill="pickup",
        action_gain=action_gain,
        knee_bend=knee_bend,
        scale=PICKUP_SCALE,
        beak_range=(BEAK_MIN_RAD, BEAK_MAX_RAD),
    )


def _quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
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


def _rotate_xy(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((xy[..., 0] * c - xy[..., 1] * s, xy[..., 0] * s + xy[..., 1] * c), dim=-1)


def _cf_cpu_world(kind: str, mass: str) -> CargoWorld:
    cargo_model.cache_clear()
    w = CargoWorld(kind=kind, mass=mass)
    w.model = copy.copy(w.model)
    w.data = mujoco.MjData(w.model)
    b_dof = int(w.spec.qvel_adr[BEAK_AXIS])
    w.model.dof_damping[b_dof] = 0.001 + float(w.drive.kd[BEAK_AXIS])
    w.drive.kd[BEAK_AXIS] = 0.0
    cargo_model.cache_clear()
    return w


@lru_cache(maxsize=1)
def _build_seed_banks() -> dict[str, Any]:
    """Generate physics-verified stand_grasped (per kind) and balanced squat_ready pose seeds once."""
    stand_grasped_qpos: list[np.ndarray] = []
    stand_grasped_tgt: list[np.ndarray] = []

    stand_cands = {
        "standard": [(-0.35, -0.005, -0.025), (-0.35, -0.002, -0.025), (-0.35, -0.008, -0.030)],
        "blue": [(-0.22, -0.002, -0.075), (-0.18, -0.004, -0.065), (-0.25, -0.002, -0.075)],
        "red": [(-0.35, +0.002, -0.025), (-0.35, 0.000, -0.025), (-0.35, -0.005, -0.025), (-0.35, +0.004, -0.020)],
    }

    for kind in KINDS:
        saved_q: np.ndarray | None = None
        saved_t: np.ndarray | None = None
        last_err = ""
        for open_b, off_x, bk_hold in stand_cands[kind]:
            w = _cf_cpu_world(kind=kind, mass="light")
            w.reset()
            tgt = w.spec.neutral.copy()
            tgt[BEAK_AXIS] = open_b
            for _ in range(30):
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
                cx, cz = tip[0] + 0.008 + 0.018 + off_x, tip[2] - tab_z
            elif kind == "blue":
                cx, cz = tip[0] + 0.025 + off_x, tip[2] - tab_z
            else:
                cx, cz = mid[0] - tab_x + off_x, mid[2] - tab_z

            q0 = w.data.qpos.copy()
            q0[27:30] = [cx, mid[1], cz]
            q0[30:34] = [1.0, 0.0, 0.0, 0.0]
            w.reset(qpos=q0)
            for k in range(30):
                w.data.xfrc_applied[:] = 0.0
                w.data.xfrc_applied[w.cargo.body, 2] = w.cargo.weight
                tgt[BEAK_AXIS] = open_b + (bk_hold - open_b) * min(1.0, k / 20.0)
                w.step(tgt)
            w.data.xfrc_applied[:] = 0.0

            gr = PickupGrader(w)
            for _ in range(15):
                w.step(tgt, observer=gr)
            q_cand = w.data.qpos.copy()
            q_cand[27:30] -= [q_cand[0], q_cand[1], 0.0]
            q_cand[0:2] = 0.0
            # Verify q_cand holds dual pad force cleanly with zero ROM excess across both light & heavy masses
            lo_q, hi_q = w.spec.hard_ranges.T
            q_j = q_cand[w.spec.qpos_adr]
            if np.any((q_j < lo_q + 0.0005) | (q_j > hi_q - 0.0005)):
                last_err = f"rom excess on {kind} open={open_b} off_x={off_x} bk={float(q_j[BEAK_AXIS]):+.4f}"
                continue
            ok_both = True
            for chk_mass in ("light", "heavy"):
                wm = _cf_cpu_world(kind=kind, mass=chk_mass)
                wm.reset(qpos=q_cand)
                gchk = PickupGrader(wm)
                for _ in range(45):
                    wm.step(tgt, observer=gchk)
                s_c = gchk.sample
                if (
                    s_c is None
                    or not s_c["dual"]
                    or wm.cargo.clearance(wm.model, wm.data) < 0.45
                    or min(s_c["pad_force_n"]) < 0.5
                    or s_c["non_bill_cargo_n"] > 0.02
                ):
                    ok_both = False
                    last_err = f"open={open_b} off_x={off_x} {chk_mass} sample={s_c}"
                    break
            if ok_both:
                saved_q = q_cand.astype(np.float32)
                saved_t = tgt.astype(np.float32)
                break
        if saved_q is None or saved_t is None:
            raise RuntimeError(f"Failed to synthesize stand_grasped seed for {kind}: {last_err}")
        stand_grasped_qpos.append(saved_q)
        stand_grasped_tgt.append(saved_t)

    # Balanced deep horizontal squat_ready pose (col=set(), beak open -0.62, floor-clear > 2 mm, d_foot ~ 0.52 m)
    w = _cf_cpu_world(kind="standard", mass="light")
    w.reset()
    m = w.model
    d = mujoco.MjData(m)
    lo_b, hi_b = w.spec.command_ranges.T
    hinge_q = joint_qadr(m, "beak_hinge")
    coup_q = joint_qadr(m, "beak_coupler_link")
    lo_pad_gid = m.geom("lower_grip_cassette_pad__grip_plane").id
    lo_shell_gid = m.geom("lower_bill_shell").id
    l_sole = m.geom("left_flat_rounded_sole").id
    r_sole = m.geom("right_flat_rounded_sole").id

    def _verts(gid: int) -> np.ndarray:
        mid_s = int(m.geom_dataid[gid])
        s_a = int(m.mesh_vertadr[mid_s])
        return m.mesh_vert[s_a : s_a + int(m.mesh_vertnum[mid_s])]

    sole_v = _verts(l_sole)
    lo_sv = _verts(lo_shell_gid)
    def _eval_q(x: np.ndarray) -> None:
        tx, tz, tp_, np_, mp, hp, hip, knee, ank = x
        d.qpos[:] = m.qpos0
        d.qpos[0:3] = [tx, 0.0, tz]
        d.qpos[3:7] = [math.cos(tp_ / 2.0), 0.0, math.sin(tp_ / 2.0), 0.0]
        d.qpos[w.spec.qpos_adr[1]] = np_
        d.qpos[w.spec.qpos_adr[2]] = mp
        d.qpos[w.spec.qpos_adr[3]] = hp
        d.qpos[w.spec.qpos_adr[BEAK_AXIS]] = -0.50
        close_linkage(m, d.qpos)
        d.qpos[w.spec.qpos_adr[8]] = hip
        d.qpos[w.spec.qpos_adr[14]] = -hip
        d.qpos[w.spec.qpos_adr[9]] = knee
        d.qpos[w.spec.qpos_adr[15]] = -knee
        d.qpos[w.spec.qpos_adr[10]] = ank
        d.qpos[w.spec.qpos_adr[16]] = -ank
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)

    # Deterministic ROM-safe & clearance-safe equilibrium squat solution (knee=1.931 -> 0.059 rad ROM margin, lo_shell_z~2.2mm)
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
    _eval_q(sol_sq_x)
    q_sq = d.qpos.copy()
    close_linkage(m, q_sq)
    q_sq[27:30] = [1.5, 0.0, 0.01]
    w.reset(qpos=q_sq)
    w.drive.kd[BEAK_AXIS] = 0.0
    tgt_sq = np.clip(q_sq[w.spec.qpos_adr] + supported_torque(w) / w.drive.kp, lo_b, hi_b)
    tgt_sq[1] = float(np.clip(tgt_sq[1] - 0.044, lo_b[1] + 1e-4, hi_b[1] - 1e-4))
    tgt_sq[BEAK_AXIS] = -0.62
    for _ in range(40):
        w.step(tgt_sq)
    q_settled = w.data.qpos.copy()
    w.reset(qpos=q_settled)
    gr_sq = PickupGrader(w)
    tgt_check = tgt_sq.copy()
    tgt_check[BEAK_AXIS] = -0.64
    for _ in range(35):
        w.step(tgt_check, observer=gr_sq)
    if gr_sq.collisions:
        raise RuntimeError(f"squat_ready seed hit floor: {gr_sq.collisions}")
    lo_wf = w.cargo.pads[lo_pad_gid]
    lo_vs = lo_wf.vertices[np.any(np.abs(lo_wf.vertices @ lo_wf.planes[lo_wf.inner, :3].T + lo_wf.planes[lo_wf.inner, 3]) < 3e-8, axis=1)]
    tip_loc = lo_vs[lo_vs[:, 2] >= float(np.quantile(lo_vs[:, 2], 0.65))].mean(axis=0)
    tip_world = w.data.geom_xmat[lo_pad_gid].reshape(3, 3) @ tip_loc + w.data.geom_xpos[lo_pad_gid]
    pad_xy_local = tip_world[:2] - w.data.qpos[:2]
    foot_mid_sq = 0.5 * (w.data.geom_xpos[l_sole, :2] + w.data.geom_xpos[r_sole, :2])
    squat_foot_dist = float(np.linalg.norm(tip_world[:2] - foot_mid_sq))
    q_sq_robot = w.data.qpos[:27].copy()
    q_sq_robot[0:2] = 0.0

    # Solve statically balanced mid-squat (~0.16m pad height, up~0.82) as a clean descent bridge
    def _eval_mid(xm: np.ndarray) -> np.ndarray:
        mhp, mkp, map_, mnp, mhdp = xm
        mtp = mhp + mkp + map_
        d.qpos[:] = m.qpos0
        d.qvel[:] = 0.0
        d.qpos[3:7] = [math.cos(0.5 * mtp), 0.0, math.sin(0.5 * mtp), 0.0]
        qm18 = w.spec.neutral.copy()
        qm18[1] = mnp
        qm18[2] = 0.0
        qm18[3] = mhdp
        qm18[BEAK_AXIS] = -0.50
        qm18[8] = mhp
        qm18[9] = mkp
        qm18[10] = map_
        qm18[14] = -mhp
        qm18[15] = -mkp
        qm18[16] = -map_
        d.qpos[w.spec.qpos_adr] = qm18
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        swm = sole_v @ d.geom_xmat[l_sole].reshape(3, 3).T + d.geom_xpos[l_sole]
        d.qpos[2] -= float(swm[:, 2].min()) + 0.001
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        fxm = 0.5 * float(swm[:, 0].min() + swm[:, 0].max())
        cxm = float(d.subtree_com[w.cargo.torso, 0])
        pzm = float(d.geom_xpos[lo_pad_gid, 2])
        return np.array([30.0 * (cxm - fxm), 15.0 * (pzm - 0.16), 3.0 * (mtp - 0.58), 2.0 * (mkp - 1.75), 1.0 * (mnp - 0.55)])

    sol_mid_x = np.array(
        [
            -0.5984023714287405,
            1.772235719101464,
            -0.5633411230873221,
            0.7608210247322714,
            -0.30000000000000004,
        ],
        dtype=np.float64,
    )
    _eval_mid(sol_mid_x)
    qm = d.qpos.copy()
    close_linkage(m, qm)
    qm[27:30] = [1.5, 0.0, 0.01]
    w.reset(qpos=qm)
    w.drive.kd[BEAK_AXIS] = 0.0
    mid_squat_tgt = np.clip(qm[w.spec.qpos_adr] + supported_torque(w) / w.drive.kp, lo_b, hi_b)
    mid_squat_tgt[BEAK_AXIS] = -0.50
    for _ in range(40):
        w.step(mid_squat_tgt)
    qm_settled = w.data.qpos.copy()
    w.reset(qpos=qm_settled)
    gr_mid = PickupGrader(w)
    for _ in range(35):
        w.step(mid_squat_tgt, observer=gr_mid)
    if gr_mid.collisions:
        raise RuntimeError(f"mid_squat seed hit floor: {gr_mid.collisions}")
    foot_mid_m = 0.5 * (w.data.geom_xpos[l_sole, :2] + w.data.geom_xpos[r_sole, :2])
    q_mid_robot = w.data.qpos[:27].copy()
    q_mid_robot[0:2] = 0.0

    return {
        "stand_grasped_qpos": np.stack(stand_grasped_qpos),  # (3, 34)
        "stand_grasped_tgt": np.stack(stand_grasped_tgt),    # (3, 18)
        "squat_robot_qpos": q_sq_robot.astype(np.float32),   # (27,)
        "squat_robot_tgt": tgt_sq.astype(np.float32),        # (18,)
        "mid_squat_qpos": q_mid_robot.astype(np.float32),    # (27,)
        "mid_squat_tgt": mid_squat_tgt.astype(np.float32),   # (18,)
        "mid_squat_foot_xy": (foot_mid_m[:2] - w.data.qpos[:2]).astype(np.float32),  # (2,)
        "squat_pad_xy": pad_xy_local.astype(np.float32),     # (2,)
        "squat_foot_dist": squat_foot_dist,                  # float (~0.52m)
        "cargo_floor_z": np.array([0.0091, 0.0061, 0.0061], dtype=np.float32),
    }


def pickup_symmetry_fn(
    env: Any,
    obs: TensorDict | None,
    actions: torch.Tensor | None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Sagittal y -> -y augmentation for V2 266-D pickup observations and 18-D actions."""
    device = actions.device if actions is not None else obs.device
    perm18 = torch.tensor(_MIRROR_PERM_18, device=device, dtype=torch.long)
    sign18 = torch.tensor(_MIRROR_SIGN_18, device=device, dtype=torch.float32)

    out_obs: TensorDict | None = None
    if obs is not None:
        actor = obs["actor"]
        bsz = actor.shape[0]
        hist = actor[:, : HISTORY * FRAME_DIM].view(bsz, HISTORY, FRAME_DIM).clone()
        # Each 60-D frame: [grav(3), angvel(3), q_rel(18), qd(18), prev(18)]
        hist[:, :, 1] *= -1.0
        hist[:, :, 3] *= -1.0
        hist[:, :, 5] *= -1.0
        hist[:, :, 6:24] = hist[:, :, 6:24].index_select(-1, perm18) * sign18
        hist[:, :, 24:42] = hist[:, :, 24:42].index_select(-1, perm18) * sign18
        hist[:, :, 42:60] = hist[:, :, 42:60].index_select(-1, perm18) * sign18

        cmd = actor[:, HISTORY * FRAME_DIM : OBS_DIM].clone()
        for idx in _CMD_NEGATE_INDICES:
            cmd[:, idx] *= -1.0
        mir_actor = torch.cat((hist.reshape(bsz, HISTORY * FRAME_DIM), cmd, actor[:, OBS_DIM:]), dim=-1)

        mir_dict: dict[str, torch.Tensor] = {"actor": torch.cat((actor, mir_actor), dim=0)}
        if "privileged" in obs.keys():
            priv = obs["privileged"]
            mir_priv = priv.clone()
            # Privileged y/angvel/foot_load mirroring matches layout in PickupTask._build_privileged
            # [kind(3), up(1), z(1), linv(3), angv(3), pad_mid(3), pad_to_obj(3), pad_to_tab(3),
            #  pad_gap(1), c_clr(1), c_gf(1), r_cf(1), pad_f(2), dual(1), lifted(1), rel(1),
            #  c_to_z(3), z_dist(1), stand_flg(1), stg(4), hold(1), placed(1), elapsed(1)] ->Wait check exact indices!
            mir_priv[:, 6] *= -1.0   # torso_linvel_y
            mir_priv[:, 8] *= -1.0   # torso_angvel_x
            mir_priv[:, 10] *= -1.0  # torso_angvel_z
            mir_priv[:, 12] *= -1.0  # pad_mid_body_y
            mir_priv[:, 15] *= -1.0  # pad_to_obj_y
            mir_priv[:, 18] *= -1.0  # pad_to_tab_y
            mir_priv[:, 30] *= -1.0  # obj_to_zone_y
            mir_dict["privileged"] = torch.cat((priv, mir_priv), dim=0)
        out_obs = TensorDict(mir_dict, batch_size=[2 * bsz])

    out_act: torch.Tensor | None = None
    if actions is not None:
        mir_act = actions.index_select(-1, perm18) * sign18
        out_act = torch.cat((actions, mir_act), dim=0)

    return out_obs, out_act


class PickupTask:
    """GPU PPO pickup environment wrapping CargoFastWorld(cf_implicit_beak_kd=True)."""

    def __init__(
        self,
        num_envs: int = 3072,
        device: str = "cuda:0",
        *,
        cf_implicit_beak_kd: bool = True,
        seed: int = 17,
        max_episode_s: float = 19.0,
        action_gain: float = 0.18,
        knee_bend: float = 0.30,
        nconmax: int = 96,
        njmax: int = 512,
    ) -> None:
        self.world = CargoFastWorld(
            num_envs=num_envs,
            device=device,
            kinds=KINDS,
            nconmax=nconmax,
            njmax=njmax,
            cf_implicit_beak_kd=cf_implicit_beak_kd,
        )
        self.num_envs = self.world.num_envs
        self.device = self.world.device
        self.spec = self.world.spec
        self.max_episode_s = float(max_episode_s)

        self.action_map = make_pickup_action_map(
            self.spec, action_gain=action_gain, knee_bend=knee_bend
        ).to(self.device)
        self.neutral = torch.as_tensor(self.spec.neutral, device=self.device, dtype=torch.float32)
        self.stand_robot_q = torch.as_tensor(self.spec.stand, device=self.device, dtype=torch.float32)
        self.stand_targets = self.neutral.clone()
        self.qadr = torch.as_tensor(self.spec.qpos_adr, device=self.device, dtype=torch.long)
        self.qdadr = torch.as_tensor(self.spec.qvel_adr, device=self.device, dtype=torch.long)
        self.hard_lo = torch.as_tensor(self.spec.hard_ranges[:, 0], device=self.device, dtype=torch.float32)
        self.hard_hi = torch.as_tensor(self.spec.hard_ranges[:, 1], device=self.device, dtype=torch.float32)
        self.clock = torch.tensor(NON_CYCLIC_CLOCK, device=self.device, dtype=torch.float32)
        self.kind_onehot = torch.nn.functional.one_hot(self.world.kind_ids, num_classes=len(KINDS)).float()
        self.tab_local = torch.tensor(TAB_LOCAL_OFFSETS, device=self.device, dtype=torch.float32)[self.world.kind_ids]
        self.dual_thresh = torch.maximum(
            torch.full_like(self.world.cargo_weights, 0.03),
            0.08 * self.world.cargo_weights,
        )

        # Pre-seed pose banks
        banks = _build_seed_banks()
        self.bank_stand_q = torch.as_tensor(banks["stand_grasped_qpos"], device=self.device)
        self.bank_stand_tgt = torch.as_tensor(banks["stand_grasped_tgt"], device=self.device)
        self.bank_squat_q = torch.as_tensor(banks["squat_robot_qpos"], device=self.device)
        self.bank_squat_tgt = torch.as_tensor(banks["squat_robot_tgt"], device=self.device)
        self.bank_mid_q = torch.as_tensor(banks["mid_squat_qpos"], device=self.device)
        self.bank_mid_tgt = torch.as_tensor(banks["mid_squat_tgt"], device=self.device)
        self.bank_mid_foot_xy = torch.as_tensor(banks["mid_squat_foot_xy"], device=self.device)
        self.bank_squat_pad_xy = torch.as_tensor(banks["squat_pad_xy"], device=self.device)
        self.bank_cargo_z = torch.as_tensor(banks["cargo_floor_z"], device=self.device)
        # +0.015m centers reach onto the verified dx=+0.01..+0.035m grasp basin across standard/blue/red
        self.standoff_r = float(banks["squat_foot_dist"]) + 0.015

        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.progress = 0.0

        # Episode state buffers
        n = self.num_envs
        d = self.device
        self.history = torch.zeros((n, HISTORY, FRAME_DIM), device=d, dtype=torch.float32)
        self.prev_action = torch.zeros((n, N_JOINTS), device=d, dtype=torch.float32)
        self.prev_raw_action = torch.zeros((n, N_JOINTS), device=d, dtype=torch.float32)
        self.zone_xy = torch.zeros((n, 2), device=d, dtype=torch.float32)
        self.stand_anchor_xy = torch.zeros((n, 2), device=d, dtype=torch.float32)
        self.ep_stage = torch.full((n,), STAGE_FULL_STAND, device=d, dtype=torch.long)
        self.elapsed_s = torch.zeros((n,), device=d, dtype=torch.float32)
        self.timeout_s = torch.full((n,), self.max_episode_s, device=d, dtype=torch.float32)
        self.hold_s = torch.zeros((n,), device=d, dtype=torch.float32)
        self.placed_s = torch.zeros((n,), device=d, dtype=torch.float32)
        self.stand_hold_s = torch.zeros((n,), device=d, dtype=torch.float32)
        self.carry_drop_s = torch.zeros((n,), device=d, dtype=torch.float32)
        self.picked_up = torch.zeros((n,), device=d, dtype=torch.bool)
        self.ever_dual = torch.zeros((n,), device=d, dtype=torch.bool)
        self.ever_lifted = torch.zeros((n,), device=d, dtype=torch.bool)
        self.place_done = torch.zeros((n,), device=d, dtype=torch.bool)
        self.is_stand_only = torch.zeros((n,), device=d, dtype=torch.bool)
        self.phi_foot = torch.zeros((n,), device=d, dtype=torch.float32)
        self.phi_yaw = torch.zeros((n,), device=d, dtype=torch.float32)
        self.phi_reach = torch.zeros((n,), device=d, dtype=torch.float32)
        self.phi_squat = torch.zeros((n,), device=d, dtype=torch.float32)
        self.phi_pinch = torch.zeros((n,), device=d, dtype=torch.float32)
        self.phi_lift = torch.zeros((n,), device=d, dtype=torch.float32)
        self.phi_zone = torch.zeros((n,), device=d, dtype=torch.float32)
        self.phi_lower = torch.zeros((n,), device=d, dtype=torch.float32)
        self.best_standoff_err = torch.zeros((n,), device=d, dtype=torch.float32)
        self.best_pad_tab_d = torch.zeros((n,), device=d, dtype=torch.float32)
        self.best_zone_d = torch.zeros((n,), device=d, dtype=torch.float32)
        self.step_counter = 0

        self.reset(torch.ones((n,), device=d, dtype=torch.bool))

    def set_progress(self, frac: float) -> None:
        self.progress = float(min(1.0, max(0.0, frac)))

    def _curriculum_weights(self) -> tuple[float, float, float, float]:
        """Return (carry_place, squat_approach, full_from_stand, stand_only) probabilities."""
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

    def _rand_u(self, n: int, lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand((n,), device=self.device, generator=self.rng)

    @torch.no_grad()
    def reset(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        m = int(idx.numel())
        if m == 0:
            return

        w_cp, w_sq, w_fl, _ = self._curriculum_weights()
        u = torch.rand((m,), device=self.device, generator=self.rng)
        stage = torch.full((m,), STAGE_STAND_ONLY, device=self.device, dtype=torch.long)
        stage[u < (w_cp + w_sq + w_fl)] = STAGE_FULL_STAND
        stage[u < (w_cp + w_sq)] = STAGE_SQUAT_APPROACH
        stage[u < w_cp] = STAGE_CARRY_PLACE

        q0 = torch.zeros((m, self.world.nq), device=self.device, dtype=torch.float32)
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

        # Default full_from_stand & stand_only matching build_pickup_scenario [0.28, 0.54] + mid [0.54, 0.62]
        widen_t = min(1.0, self.progress / 0.45)
        d_obj_lo = 0.30 - 0.02 * widen_t
        d_obj_hi = 0.62 - 0.06 * widen_t
        d_obj = self._rand_u(m, d_obj_lo, d_obj_hi)
        lat_lim = 0.14
        lat_obj = self._rand_u(m, -lat_lim, lat_lim)
        obj_local = torch.stack((d_obj, lat_obj), dim=-1)

        d_zone = self._rand_u(m, 0.24, 0.55)
        lat_zone = self._rand_u(m, -0.32, 0.32)
        zone_local = torch.stack((d_zone, lat_zone), dim=-1)
        # Ensure min 0.20 m separation between initial cargo and zone (resampling violating subset)
        too_close = torch.linalg.norm(zone_local - obj_local, dim=-1) < 0.20
        for _ in range(12):
            k_close = int(too_close.sum().item())
            if k_close == 0:
                break
            dz2 = self._rand_u(k_close, 0.24, 0.55)
            lz2 = self._rand_u(k_close, -0.32, 0.32)
            zone_local[too_close] = torch.stack((dz2, lz2), dim=-1)
            too_close = torch.linalg.norm(zone_local - obj_local, dim=-1) < 0.20

        kinds_sub = self.world.kind_ids[idx]
        floor_z = self.bank_cargo_z[kinds_sub]

        # Apply base orientation and jitter to robot joints (matching eval_pickup, zero beak jitter!)
        jitter = (2.0 * torch.rand((m, N_JOINTS), device=self.device, generator=self.rng) - 1.0) * 0.010
        jitter[:, BEAK_AXIS] = 0.0
        q_joints = (q0[:, self.qadr] + jitter).clamp(self.hard_lo + 0.001, self.hard_hi - 0.001)
        q_joints[:, BEAK_AXIS] = 0.0
        q0[:, self.qadr] = q_joints
        q0[:, 3:7] = _quat_mul_wxyz(q_yaw, q0[:, 3:7])
        q0[:, 27:29] = _rotate_xy(obj_local, robot_yaw)
        q0[:, 29] = floor_z + 0.0001
        q0[:, 30:34] = q_cyaw

        # Stage: SQUAT_APPROACH (verified low-squat grasp pockets matched per cargo kind, widening with progress)
        sq_m = stage == STAGE_SQUAT_APPROACH
        if bool(sq_m.any()):
            n_sq = int(sq_m.sum().item())
            sq_q = self.bank_squat_q.unsqueeze(0).expand(n_sq, -1).clone()
            sq_q[:, :2] = _rotate_xy(sq_q[:, :2], robot_yaw[sq_m])
            sq_q[:, 3:7] = _quat_mul_wxyz(q_yaw[sq_m], sq_q[:, 3:7])
            # Tiny safe ±0.0025 jitter (zero beak & tight ankle tolerance prevents step-0 ground collision)
            sq_jit = (2.0 * torch.rand((n_sq, N_JOINTS), device=self.device, generator=self.rng) - 1.0) * 0.0025
            sq_jit[:, BEAK_AXIS] = 0.0
            sq_q[:, self.qadr] = (sq_q[:, self.qadr] + sq_jit).clamp(self.hard_lo + 0.002, self.hard_hi - 0.002)
            sq_q[:, self.qadr[BEAK_AXIS]] = -0.62
            q0[sq_m, :27] = sq_q
            sq_t = self.bank_squat_tgt.unsqueeze(0).expand(n_sq, -1).clone()
            init_targets[sq_m] = sq_t

            sq_t_w = min(1.0, max(0.0, (self.progress - 0.10) / 0.35))
            sq_kinds = kinds_sub[sq_m]
            is_blue = sq_kinds == 1
            is_red = sq_kinds == 2

            dx_lo = torch.full((n_sq,), 0.024 - 0.004 * sq_t_w, device=self.device)
            dx_hi = torch.full((n_sq,), 0.042 + 0.002 * sq_t_w, device=self.device)
            dx_lo = torch.where(is_blue, torch.full_like(dx_lo, 0.0225 - 0.003 * sq_t_w), dx_lo)
            dx_hi = torch.where(is_blue, torch.full_like(dx_hi, 0.0260 + 0.004 * sq_t_w), dx_hi)
            dx_lo = torch.where(is_red, torch.full_like(dx_lo, 0.024 - 0.004 * sq_t_w), dx_lo)
            dx_hi = torch.where(is_red, torch.full_like(dx_hi, 0.028 + 0.003 * sq_t_w), dx_hi)

            dy_max = torch.full((n_sq,), 0.004 + 0.008 * sq_t_w, device=self.device)
            dy_max = torch.where(is_blue, torch.full_like(dy_max, 0.003 + 0.005 * sq_t_w), dy_max)
            dy_max = torch.where(is_red, torch.full_like(dy_max, 0.002 + 0.003 * sq_t_w), dy_max)

            u_dx = torch.rand((n_sq,), device=self.device, generator=self.rng)
            reach_dx = dx_lo + (dx_hi - dx_lo) * u_dx
            reach_dy = (2.0 * torch.rand((n_sq,), device=self.device, generator=self.rng) - 1.0) * dy_max
            sq_cargo_xy = self.bank_squat_pad_xy.unsqueeze(0) + torch.stack((reach_dx, reach_dy), dim=-1)
            q0[sq_m, 27:29] = _rotate_xy(sq_cargo_xy, robot_yaw[sq_m])
            q0[sq_m, 29] = floor_z[sq_m] + 0.0001

            yaw_max = torch.full((n_sq,), 0.18 + 0.32 * sq_t_w, device=self.device)
            yaw_max = torch.where(is_blue, torch.full_like(yaw_max, 0.14 + 0.22 * sq_t_w), yaw_max)
            yaw_max = torch.where(is_red, torch.full_like(yaw_max, 0.08 + 0.14 * sq_t_w), yaw_max)
            sq_cyaw = (2.0 * torch.rand((n_sq,), device=self.device, generator=self.rng) - 1.0) * yaw_max + robot_yaw[sq_m]
            q0[sq_m, 30:34] = torch.stack(
                (torch.cos(0.5 * sq_cyaw), torch.zeros_like(sq_cyaw), torch.zeros_like(sq_cyaw), torch.sin(0.5 * sq_cyaw)),
                dim=-1,
            )
            # Keep zone >= 0.35 m clear of cargo ahead/around (avoiding false pre-grasp release)
            zx_lo = 1.05 - 0.70 * min(1.0, max(0.0, (self.progress - 0.30) / 0.40))
            sq_zx = self._rand_u(n_sq, zx_lo, 1.45)
            sq_zy = self._rand_u(n_sq, -0.35, 0.35)
            sq_zloc = torch.stack((sq_zx, sq_zy), dim=-1)
            too_near_sq = torch.linalg.norm(sq_zloc - sq_cargo_xy, dim=-1) < 0.32
            for _ in range(8):
                k_ns = int(too_near_sq.sum().item())
                if k_ns == 0:
                    break
                sq_zloc[too_near_sq] = torch.stack(
                    (self._rand_u(k_ns, 1.05, 1.45), self._rand_u(k_ns, -0.35, 0.35)), dim=-1
                )
                too_near_sq = torch.linalg.norm(sq_zloc - sq_cargo_xy, dim=-1) < 0.32
            zone_local[sq_m] = sq_zloc

        # Stage: CARRY_PLACE (robot upright holding cargo cleanly pinched in beak, walking to zone & placing)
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
            # Place zone >=0.28m away from held cargo (~+0.20, 0) so dropping in place cannot score free placement
            cp_zx = self._rand_u(n_cp, 0.38, 0.78)
            cp_zy = self._rand_u(n_cp, -0.34, 0.34)
            too_near = ((cp_zx - 0.20) ** 2 + cp_zy ** 2) < (0.28 ** 2)
            for _ in range(8):
                if not bool(too_near.any()):
                    break
                k_n = int(too_near.sum().item())
                cp_zx[too_near] = self._rand_u(k_n, 0.38, 0.78)
                cp_zy[too_near] = self._rand_u(k_n, -0.34, 0.34)
                too_near = ((cp_zx - 0.20) ** 2 + cp_zy ** 2) < (0.28 ** 2)
            zone_local[cp_m] = torch.stack((cp_zx, cp_zy), dim=-1)

        # Stage: STAND_ONLY (cargo safely far away at 1.2m so robot just holds STAND)
        st_m = stage == STAGE_STAND_ONLY
        if bool(st_m.any()):
            n_st = int(st_m.sum().item())
            far_local = torch.stack((torch.full((n_st,), 1.2, device=self.device), torch.zeros((n_st,), device=self.device)), dim=-1)
            q0[st_m, 27:29] = _rotate_xy(far_local, robot_yaw[st_m])

        zone_world_xy = _rotate_xy(zone_local, robot_yaw)

        qpos_full = self.world.qpos.clone()
        qpos_full[idx] = q0
        self.world.reset(mask, qpos=qpos_full)

        # Reset task bookkeeping on selected envs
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

        tout = torch.full((m,), self.max_episode_s, device=self.device, dtype=torch.float32)
        tout[cp_m] = 12.0
        tout[sq_m] = 12.0
        tout[st_m] = 8.0
        self.timeout_s[idx] = tout

        enc_prev = self.action_map.position.encode(init_targets)
        self.prev_action[idx] = enc_prev
        self.prev_raw_action[idx] = 0.0
        frames = student_frame(
            self.world.qpos[idx, :27],
            self.world.qvel[idx, :26],
            enc_prev,
            self.qadr,
            self.qdadr,
            self.neutral,
        )
        self.history[idx] = frames.unsqueeze(1).expand(-1, HISTORY, -1)

        tab_world = self._tab_world()[idx]
        pad_tip_mid = self.world.pad_tip_pos[idx].mean(dim=1)
        foot_mid_xy = self.world.foot_pos[idx, :, :2].mean(dim=1)
        d_foot_obj_xy = torch.linalg.norm(self.world.cargo_com[idx, :2] - foot_mid_xy, dim=-1)
        d_tip_tab = torch.linalg.norm(tab_world - pad_tip_mid, dim=-1)
        d_tip_obj = torch.linalg.norm(self.world.cargo_com[idx] - pad_tip_mid, dim=-1)
        d_zone = torch.linalg.norm(self.world.cargo_com[idx, :2] - zone_world_xy, dim=-1)
        obj_b0 = body_vector(self.world.qpos[idx, 3:7], self.world.cargo_com[idx] - self.world.qpos[idx, :3])
        dir_x0 = obj_b0[:, 0] / torch.linalg.norm(obj_b0[:, :2], dim=-1).clamp_min(1e-3)
        c_clr0 = self.world.cargo_clearance[idx].min(dim=1).values
        dual_sub0, lifted_sub0, _ = self._compute_sensors()
        dual0 = dual_sub0[idx].any(dim=1)
        lifted0 = lifted_sub0[idx, -1]
        up0 = self.world.torso_rot[idx, 2, 2]
        pf0 = self.world.pad_force[idx, -1].min(dim=-1).values
        clean0 = (self.world.cargo_ground_force[idx, -1] <= 0.02) & (self.world.non_bill_cargo_force[idx, -1] <= 0.02)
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

    def _tab_world(self) -> torch.Tensor:
        return self.world.cargo_pos + torch.einsum("nij,nj->ni", self.world.cargo_rot, self.tab_local)

    def _build_command(self) -> torch.Tensor:
        cmd = torch.zeros((self.num_envs, COMMAND_DIM), device=self.device, dtype=torch.float32)
        in_stand = self.is_stand_only | self.place_done
        quat = self.world.qpos[:, 3:7]
        origin = self.world.qpos[:, :3]
        obj_body = body_vector(quat, self.world.cargo_com - origin)
        zone_world = torch.cat(
            (self.zone_xy, self.bank_cargo_z[self.world.kind_ids].unsqueeze(-1)),
            dim=-1,
        )
        zone_body = body_vector(quat, zone_world - origin)

        cmd[:, _MODE_STAND] = in_stand.float()
        active_tr = ~in_stand
        cmd[:, _MODE_TRANSPORT] = active_tr.float()
        mask_tr = active_tr.unsqueeze(-1)
        cmd[:, _OBJ_SLICE] = torch.where(mask_tr, obj_body, torch.zeros_like(obj_body))
        cmd[:, _ZONE_SLICE] = torch.where(mask_tr, zone_body, torch.zeros_like(zone_body))
        cmd[:, _OBJ_PRESENT] = active_tr.float()
        cmd[:, _ZONE_PRESENT] = active_tr.float()
        return cmd

    def _build_privileged(
        self,
        dual_now: torch.Tensor,
        lifted_now: torch.Tensor,
        released_now: torch.Tensor,
        forb_max: torch.Tensor,
    ) -> torch.Tensor:
        quat = self.world.qpos[:, 3:7]
        origin = self.world.qpos[:, :3]
        linv_b = body_vector(quat, self.world.qvel[:, :3])
        angv_b = self.world.qvel[:, 3:6]
        up = self.world.torso_rot[:, 2, 2:3]
        tz = self.world.qpos[:, 2:3]

        pad_pos = self.world.pad_tip_pos
        pad_mid = pad_pos.mean(dim=1)
        pad_mid_b = body_vector(quat, pad_mid - origin)
        pad_to_obj_b = body_vector(quat, self.world.cargo_com - pad_mid)
        pad_to_tab_b = body_vector(quat, self._tab_world() - pad_mid)
        pad_gap = (torch.linalg.norm(pad_pos[:, 0] - pad_pos[:, 1], dim=-1, keepdim=True) / 0.03).clamp(0.0, 2.0)

        c_clr = self.world.cargo_clearance.min(dim=1).values.unsqueeze(-1).clamp(-0.05, 0.6)
        c_gf = (self.world.cargo_ground_force.max(dim=1).values / 5.0).clamp(0.0, 2.0).unsqueeze(-1)
        r_cf = (self.world.robot_cargo_force.max(dim=1).values / 10.0).clamp(0.0, 2.0).unsqueeze(-1)
        pad_f = (self.world.pad_force.mean(dim=1) / 10.0).clamp(0.0, 2.0)

        zone_world = torch.cat(
            (self.zone_xy, self.bank_cargo_z[self.world.kind_ids].unsqueeze(-1)),
            dim=-1,
        )
        obj_to_zone_b = body_vector(quat, zone_world - self.world.cargo_com)
        z_dist = torch.linalg.norm(self.world.cargo_com[:, :2] - self.zone_xy, dim=-1, keepdim=True).clamp(0.0, 2.0)

        in_stand = (self.is_stand_only | self.place_done).float().unsqueeze(-1)
        stg = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        stg[:, 0] = (~in_stand.bool().squeeze(-1) & ~self.picked_up).float()
        stg[:, 1] = (~in_stand.bool().squeeze(-1) & dual_now & ~self.picked_up).float()
        stg[:, 2] = (~in_stand.bool().squeeze(-1) & self.picked_up).float()
        stg[:, 3] = in_stand.squeeze(-1)

        hold_f = (self.hold_s / 1.0).clamp(0.0, 1.0).unsqueeze(-1)
        placed_f = (self.placed_s / 2.0).clamp(0.0, 1.0).unsqueeze(-1)
        elap_f = (self.elapsed_s / 15.0).clamp(0.0, 1.5).unsqueeze(-1)
        # Note indices 0..40 match pickup_symmetry_fn signs cleanly (length = 41)
        return torch.cat(
            (
                self.kind_onehot,                  # 0:3
                up,                                # 3:4
                tz,                                # 4:5
                linv_b,                            # 5:8  (6=y)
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
            ),
            dim=-1,
        )

    def _compute_sensors(self):
        pforce = self.world.pad_force
        pnorm = self.world.pad_normal
        n0, n1 = pnorm[:, :, 0], pnorm[:, :, 1]
        cos_opp = (n0 * n1).sum(dim=-1) / (n0.norm(dim=-1) * n1.norm(dim=-1)).clamp_min(1e-9)
        dual_sub = (pforce.min(dim=-1).values >= self.dual_thresh[:, None]) & (cos_opp < -0.5)
        forb_sub = self.world.forbidden
        clean_sub = (
            (self.world.cargo_ground_force <= 0.02)
            & (self.world.non_bill_cargo_force <= 0.02)
            & (forb_sub <= 0.01)
        )
        lifted_sub = dual_sub & clean_sub & (self.world.cargo_clearance >= 0.030)
        forb_max = forb_sub.max(dim=1).values
        return dual_sub, lifted_sub, forb_max

    def _build_actor_obs(self) -> torch.Tensor:
        cmd = self._build_command()
        clk = self.clock.unsqueeze(0).expand(self.num_envs, -1)
        return make_v2_observation(self.history, cmd, clk)

    def observe(self) -> TensorDict:
        actor = self._build_actor_obs()
        dual_sub, lifted_sub, forb_max = self._compute_sensors()
        dual_now = dual_sub[:, -1]
        lifted_now = lifted_sub[:, -1]
        released_now = self.world.robot_cargo_force.max(dim=1).values <= 0.02
        priv = self._build_privileged(dual_now, lifted_now, released_now, forb_max)
        return TensorDict({"actor": actor, "privileged": priv}, batch_size=[self.num_envs])

    @torch.no_grad()
    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, TensorDict, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self.step_counter += 1
        raw_clamped = actions.clamp(-1.0, 1.0)
        targets = self.action_map(raw_clamped, self._build_actor_obs())
        self.world.advance(targets, None)

        self.elapsed_s += POLICY_DT
        enc_targets = self.action_map.position.encode(targets)
        self.prev_action.copy_(enc_targets)

        frame = student_frame(
            self.world.qpos[:, :27],
            self.world.qvel[:, :26],
            self.prev_action,
            self.qadr,
            self.qdadr,
            self.neutral,
        )
        self.history[:, :-1] = self.history[:, 1:].clone()
        self.history[:, -1] = frame

        # Evaluate 4-substep PickupGrader logic
        dual_sub, lifted_sub, forb_max = self._compute_sensors()
        active_tr = ~(self.is_stand_only | self.place_done)
        was_picked = self.picked_up.clone()
        was_ever_dual = self.ever_dual.clone()
        was_ever_lifted = self.ever_lifted.clone()

        for s in range(SUBSTEPS):
            self.hold_s = torch.where(active_tr & lifted_sub[:, s], self.hold_s + PHYSICS_DT, torch.zeros_like(self.hold_s))
            self.picked_up |= active_tr & (self.hold_s >= 1.0 - 1e-6) & (self.elapsed_s <= 15.0)
            self.ever_dual |= (active_tr & dual_sub[:, s])
            self.ever_lifted |= (active_tr & lifted_sub[:, s])
        just_dual = (~was_ever_dual) & self.ever_dual
        just_picked = (~was_picked) & self.picked_up
        just_lifted = (~was_ever_lifted) & self.ever_lifted

        dual_now = dual_sub.any(dim=1)
        lifted_now = lifted_sub[:, -1]
        cgf_last = self.world.cargo_ground_force[:, -1]
        rcf_max = self.world.robot_cargo_force.max(dim=1).values
        cargo_lin_v = torch.linalg.norm(self.world.qvel[:, self.world.cargo_dadr : self.world.cargo_dadr + 3], dim=-1)
        cargo_ang_v = torch.linalg.norm(self.world.qvel[:, self.world.cargo_dadr + 3 : self.world.cargo_dadr + 6], dim=-1)
        d_cargo_zone = torch.linalg.norm(self.world.cargo_com[:, :2] - self.zone_xy, dim=-1)
        at_goal = d_cargo_zone <= 0.065
        settled_now = (
            (cgf_last >= 0.5 * self.world.cargo_weights)
            & (rcf_max <= 0.02)
            & (cargo_lin_v <= 0.02)
            & (cargo_ang_v <= 0.20)
            & (forb_max <= 0.01)
        )
        self.placed_s = torch.where(
            active_tr & self.picked_up & at_goal & settled_now,
            self.placed_s + POLICY_DT,
            torch.zeros_like(self.placed_s),
        )
        just_placed = active_tr & self.picked_up & (~self.place_done) & (self.placed_s >= 2.0 - 1e-6) & (self.elapsed_s < 15.0)
        if bool(just_placed.any()):
            self.place_done |= just_placed
            self.stand_anchor_xy[just_placed] = self.world.torso_pos[just_placed, :2]
            self.stand_hold_s[just_placed] = 0.0
            # Give full 3.2s for quiet stand hold after late placement
            self.timeout_s[just_placed] = torch.maximum(self.timeout_s[just_placed], self.elapsed_s[just_placed] + 3.2)

        in_stand = self.is_stand_only | self.place_done
        self.stand_hold_s = torch.where(in_stand, self.stand_hold_s + POLICY_DT, torch.zeros_like(self.stand_hold_s))

        # Safety & fault checks matching suite.py + PickupGrader (curriculum-tightened to strict eval thresholds)
        rom_max = self.world.rom_excess.max(dim=1).values
        self_pen_min = self.world.self_pen.min(dim=1).values
        torso_up = self.world.torso_rot[:, 2, 2]
        torso_z = self.world.qpos[:, 2]
        torso_com_z = self.world.torso_com[:, 2]
        t_tight = 0.0 if self.progress < 0.25 else min(1.0, (self.progress - 0.25) / 0.50)
        rom_limit = 0.18 - 0.1790 * t_tight
        forb_limit = 15.0 - 14.55 * t_tight
        sp_limit = -0.005 + 0.004999 * t_tight
        up_limit = 0.42 + 0.22 * t_tight
        fault_rom = rom_max > rom_limit
        fault_forb = forb_max > forb_limit
        fault_sp = self_pen_min < sp_limit
        fault_fall = torso_up < up_limit
        nonfinite_state = (
            self.world.invalid
            | (~torch.isfinite(self.world.qpos).all(dim=-1))
            | (~torch.isfinite(self.world.qvel).all(dim=-1))
            | (~torch.isfinite(self.world.cargo_com).all(dim=-1))
            | (~torch.isfinite(self.world.torso_rot.reshape(self.num_envs, -1)).all(dim=-1))
            | (~torch.isfinite(self.world.pad_force.reshape(self.num_envs, -1)).all(dim=-1))
        )
        fault = nonfinite_state | fault_rom | fault_forb | fault_sp | fault_fall

        timeout = (
            (self.is_stand_only & (self.elapsed_s >= 8.0))
            | (self.place_done & (self.stand_hold_s >= 3.2))
            | ((~self.place_done) & (~self.is_stand_only) & (self.elapsed_s >= self.timeout_s))
        ) & (~fault)
        done = fault | timeout

        # Dense multi-stage reward (beak pinch tip tracks cargo tab without forcing lower_bill_shell into floor)
        tab_world = self._tab_world()
        pad_tip_mid = self.world.pad_tip_pos.mean(dim=1)
        d_pad_tab = torch.linalg.norm(tab_world - pad_tip_mid, dim=-1)
        d_pad_obj = torch.linalg.norm(self.world.cargo_com - pad_tip_mid, dim=-1)

        quat = self.world.qpos[:, 3:7]
        obj_body = body_vector(quat, self.world.cargo_com - self.world.qpos[:, :3])
        zone_world = torch.cat(
            (self.zone_xy, self.bank_cargo_z[self.world.kind_ids].unsqueeze(-1)),
            dim=-1,
        )
        zone_body = body_vector(quat, zone_world - self.world.qpos[:, :3])
        foot_mid_xy = self.world.foot_pos[:, :, :2].mean(dim=1)
        d_foot_obj_xy = torch.linalg.norm(self.world.cargo_com[:, :2] - foot_mid_xy, dim=-1)

        dir_obj_x = obj_body[:, 0] / torch.linalg.norm(obj_body[:, :2], dim=-1).clamp_min(1e-3)
        c_clr = self.world.cargo_clearance[:, -1]
        pad_f_min_now = self.world.pad_force[:, -1].min(dim=-1).values
        clean_all = (
            (self.world.cargo_ground_force[:, -1] <= 0.02)
            & (self.world.non_bill_cargo_force[:, -1] <= 0.02)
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

        reward = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)

        # Common smoothness & safety penalties (no global stand rent or squat up<0.68 penalty during transport)
        act_rate = (raw_clamped - self.prev_raw_action).pow(2).mean(dim=-1).clamp(0.0, 2.0)
        qd_norm = self.world.qvel[:, :26].pow(2).mean(dim=-1).clamp(0.0, 50.0)
        foot_min_load = self.world.foot_load[:, -1].min(dim=-1).values
        airborne_both = self.world.foot_load[:, -1].max(dim=-1).values < 0.5
        lin_v_xy = torch.linalg.norm(self.world.qvel[:, :2], dim=-1)
        reward -= 0.015 * act_rate + 0.001 * qd_norm + 0.25 * airborne_both.float()
        reward -= 2.0 * (rom_max / 0.02).clamp(0.0, 1.0) + 0.15 * (rom_max > 0.0009).float()
        reward -= 1.2 * (forb_max / 1.0).clamp(0.0, 1.0) + 0.08 * (forb_max > 0.35).float()
        reward -= 1.5 * ((-self_pen_min) / 0.005).clamp(0.0, 1.0)

        # Stage 0: Walk/turn to standoff -> balanced descent -> potential pinch -> lift & rise
        s0 = (~in_stand) & (~self.picked_up)
        if bool(s0.any()):
            pre_grasp = (~dual_now).float()
            too_far = d_foot_obj_xy > (self.standoff_r + 0.055)
            too_close = d_foot_obj_xy < (self.standoff_r - 0.055)
            lat_err_ok = obj_body[:, 1].abs() < 0.045
            already_low = (pad_tip_mid[:, 2] < 0.16) & (d_pad_obj < 0.16)
            need_walk = (too_far | too_close | (dir_obj_x < 0.96) | (~lat_err_ok)) & (~already_low)
            in_reach_zone = (((~need_walk) & (torso_up >= 0.68)) | already_low).float()
            d_pad_target = torch.minimum(d_pad_tab, d_pad_obj)

            # Strictly bounded high-water-mark + potential shaping (max pre-grasp total <= +10 << -25 fault penalty)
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
            r_pinch_diff = 12.0 * (phi_pinch_next - self.phi_pinch)
            r_lift_diff = 24.0 * (phi_lift_next - self.phi_lift)

            r_walk = (6.0 * prog_standoff + 4.0 * prog_reach) * pre_grasp
            r_posture = (-0.015 - 2.0 * (0.62 - torso_up).clamp(0.0, 0.20)) * pre_grasp

            # Cue open beak softly at close range and strongly reward lifting & holding cargo upright
            qb = self.world.qpos[:, self.qadr[BEAK_AXIS]]
            open_frac = (-qb / 0.65).clamp(0.0, 1.0)
            pad_f_max = self.world.pad_force[:, -1].max(dim=-1).values
            near_ready = (d_pad_target < 0.085) & (pad_tip_mid[:, 2] < 0.095) & (pad_f_max < 0.08) & (~dual_now)
            r_beak = torch.where(near_ready, 0.06 * open_frac, torch.zeros_like(qb))
            kick_pen = 0.5 * (cargo_lin_v - 0.35).clamp(0.0, 2.0) * pre_grasp

            height_posture_gate = (c_clr / 0.15).clamp(0.0, 1.0) * ((torso_up - 0.68) / 0.22).clamp(0.0, 1.0)
            r_grasp = (
                r_pinch_diff
                + r_lift_diff
                + 1.5 * lifted_now.float() * height_posture_gate
                + 2.0 * (self.hold_s * lifted_now.float() * (torso_up > 0.72).float())
            )
            r0 = r_foot_diff + r_yaw_diff + r_reach_diff + r_squat_diff + r_walk + r_posture + r_beak - kick_pen + r_grasp
            reward = torch.where(s0, reward + r0, reward)

        # Stage 2: Carry to placement zone -> smooth lower -> release -> stand upright
        s2 = (~in_stand) & self.picked_up
        dropped_early = s2 & (d_cargo_zone > 0.14) & (~dual_now) & (c_clr < 0.020) & (cgf_last > 0.2 * self.world.cargo_weights)
        self.carry_drop_s = torch.where(dropped_early, self.carry_drop_s + POLICY_DT, torch.zeros_like(self.carry_drop_s))
        revoke_pick = self.carry_drop_s >= 0.20
        if bool(revoke_pick.any()):
            self.picked_up[revoke_pick] = False
            self.hold_s[revoke_pick] = 0.0
            self.carry_drop_s[revoke_pick] = 0.0
            self.best_standoff_err[revoke_pick] = (d_foot_obj_xy[revoke_pick] - self.standoff_r).abs() + 0.25 * (1.0 - dir_obj_x[revoke_pick])
            self.best_pad_tab_d[revoke_pick] = torch.minimum(d_pad_tab[revoke_pick], d_pad_obj[revoke_pick])
        if bool(s2.any()):
            far_from_zone = d_cargo_zone > 0.14
            on_floor_at_goal = at_goal & (cgf_last >= 0.5 * self.world.cargo_weights)
            qb = self.world.qpos[:, self.qadr[BEAK_AXIS]]
            open_frac = (-qb / 0.65).clamp(0.0, 1.0)
            holding_cargo = (dual_now | (c_clr > 0.03)).float()

            prog_zone = (self.best_zone_d - d_cargo_zone).clamp(0.0, 0.15) * holding_cargo
            self.best_zone_d = torch.where(s2 & holding_cargo.bool(), torch.minimum(self.best_zone_d, d_cargo_zone), self.best_zone_d)

            r_carry_diff = 16.0 * (phi_zone_next - self.phi_zone) * holding_cargo
            r_lower_diff = 14.0 * (phi_lower_next - self.phi_lower)
            r_far = (
                24.0 * prog_zone
                + 0.25 * lifted_now.float() * (torso_up > 0.78).float()
                - 2.5 * (0.82 - torso_up).clamp(0.0, 0.30)
                - 0.02
                - 0.80 * dropped_early.float()
                - 4.00 * revoke_pick.float()
            )
            # Keep ongoing lower/settle per-step rewards strictly below post-place stand so policy completes release
            near_z = (d_cargo_zone <= 0.14).float()
            r_lower = near_z * (
                0.15 * torch.exp(-10.0 * d_cargo_zone)
                + 0.12 * at_goal.float()
                + 0.15 * open_frac * (c_clr < 0.04).float() * (d_cargo_zone <= 0.10).float()
                - 0.02
            )
            r_settled = (
                0.15 * torch.exp(-14.0 * d_cargo_zone)
                + 0.25 * settled_now.float()
                + 0.35 * (self.placed_s * settled_now.float())
            )
            r_zone_stage = torch.where(
                far_from_zone,
                r_far,
                torch.where(on_floor_at_goal, r_settled, r_lower),
            )
            reward = torch.where(s2, reward + r_carry_diff + r_lower_diff + r_zone_stage, reward)

        # Stage 3: Quiet upright STAND (strictly higher than stalling in lower/settle)
        if bool(in_stand.any()):
            drift = torch.linalg.norm(self.world.torso_pos[:, :2] - self.stand_anchor_xy, dim=-1)
            qb_abs = self.world.qpos[:, self.qadr[BEAK_AXIS]].abs()
            lin_xy = lin_v_xy.clamp(0.0, 3.0)
            ang_norm = torch.linalg.norm(self.world.qvel[:, 3:6], dim=-1).clamp(0.0, 8.0)
            r_st = (
                0.20 * torch.exp(-25.0 * (torso_z - float(self.stand_robot_q[2])).abs())
                + 0.15 * torch.exp(-35.0 * (1.0 - torso_up))
                + 0.10 * torch.exp(-20.0 * drift)
                + 0.05 * (foot_min_load > 0.5).float()
                + 0.05 * torch.exp(-20.0 * qb_abs)
                - 0.35 * lin_xy
                - 0.10 * ang_norm
            )
            reward = torch.where(in_stand, reward + r_st, reward)

        # Non-repeatable milestone bonuses + safety termination penalty (-25 prevents suicide-harvesting shaping)
        reward += 15.0 * just_dual.float() + 25.0 * just_lifted.float() + 60.0 * just_picked.float() + 140.0 * just_placed.float()
        reward -= 25.0 * fault.float()

        clean_fin = ~nonfinite_state
        reward = torch.where(clean_fin & torch.isfinite(reward), reward, torch.full_like(reward, -25.0))
        reward = reward.clamp(-60.0, 220.0)

        self.phi_foot.copy_(torch.where(clean_fin & torch.isfinite(phi_foot_next), phi_foot_next, self.phi_foot))
        self.phi_yaw.copy_(torch.where(clean_fin & torch.isfinite(phi_yaw_next), phi_yaw_next, self.phi_yaw))
        self.phi_reach.copy_(torch.where(clean_fin & torch.isfinite(phi_reach_next), phi_reach_next, self.phi_reach))
        self.phi_squat.copy_(torch.where(clean_fin & torch.isfinite(phi_squat_next), phi_squat_next, self.phi_squat))
        self.phi_pinch.copy_(torch.where(clean_fin & torch.isfinite(phi_pinch_next), phi_pinch_next, self.phi_pinch))
        self.phi_lift.copy_(torch.where(clean_fin & torch.isfinite(phi_lift_next), phi_lift_next, self.phi_lift))
        self.phi_zone.copy_(torch.where(clean_fin & torch.isfinite(phi_zone_next), phi_zone_next, self.phi_zone))
        self.phi_lower.copy_(torch.where(clean_fin & torch.isfinite(phi_lower_next), phi_lower_next, self.phi_lower))
        self.prev_raw_action.copy_(raw_clamped)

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

        # Task metrics (keys ending in _mean are normalized by transitions_per_update in run_ppo_loop)
        not_stand = (~self.is_stand_only).float()
        is_full = (self.ep_stage == STAGE_FULL_STAND).float()
        stage_prog = (
            0.20 * torch.exp(-6.0 * d_pad_tab)
            + 0.25 * dual_now.float()
            + 0.25 * self.picked_up.float()
            + 0.15 * self.picked_up.float() * phi_zone_next
            + 0.15 * self.place_done.float()
        ) * not_stand
        stats: dict[str, torch.Tensor] = {
            k: torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
            for k, v in {
                "stage_progress_mean": stage_prog,
                "full_prog_mean": stage_prog * is_full,
                "dual_rate_mean": dual_now.float() * not_stand,
                "lifted_rate_mean": lifted_now.float() * not_stand,
                "picked_up_frac_mean": self.picked_up.float() * not_stand,
                "placed_frac_mean": self.place_done.float() * not_stand,
                "pad_tab_dist_mean": d_pad_tab * not_stand,
                "cargo_zone_dist_mean": d_cargo_zone * not_stand,
                "rom_faults": fault_rom.float(),
                "forb_faults": fault_forb.float(),
                "sp_faults": fault_sp.float(),
                "fall_faults": fault_fall.float(),
                "picked_events": just_picked.float(),
                "placed_events": just_placed.float(),
                "overflow": (self.world.overflow != 0).float(),
            }.items()
        }

        if bool(done.any()):
            self.reset(done)
        obs_after = self.observe()
        obs_after["actor"] = torch.nan_to_num(obs_after["actor"], nan=0.0, posinf=0.0, neginf=0.0)
        obs_after["privileged"] = torch.nan_to_num(obs_after["privileged"], nan=0.0, posinf=0.0, neginf=0.0)
        return obs_after, terminal_obs, reward, done, timeout, stats

    def snapshot(self) -> dict[str, Any]:
        return {
            "progress": self.progress,
            "step_counter": self.step_counter,
            "world": self.world.snapshot(),
            "rng": self.rng.get_state(),
            "buffers": {
                name: getattr(self, name).clone()
                for name in (
                    "history",
                    "prev_action",
                    "prev_raw_action",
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
                )
            },
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.progress = float(state["progress"])
        self.step_counter = int(state["step_counter"])
        self.world.restore(state["world"])
        self.rng.set_state(state["rng"])
        for name, val in state["buffers"].items():
            getattr(self, name).copy_(val)
