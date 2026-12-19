"""Behavior cloning warmstart for V2 266->18 pickup policy using CargoWorld physics demonstrations."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
from tensordict import TensorDict
import torch
import torch.nn.functional as F

from ...cargo import CargoPose, KINDS, cargo_model
from ...pickup import close_linkage, supported_torque
from ...plant import POLICY_DT
from ...policy import (
    BEAK_AXIS,
    COMMAND_DIM,
    FRAME_DIM,
    HISTORY,
    MODES,
    N_JOINTS,
    body_vector,
    student_frame,
)
from ...qualification import CMD
from ..common.abi import (
    NON_CYCLIC_CLOCK,
    export_v2_onnx,
    make_v2_observation,
    shared_artifacts_root,
)
from ..common.ppo_loop import PPOConfig, build_v2_ppo
from ..eval.gait_checks import CFImplicitBeakCargoWorld
from .task import (
    PICKUP_SCALE,
    PickupTask,
    TAB_LOCAL_OFFSETS,
    _build_seed_banks,
    make_pickup_action_map,
    pickup_symmetry_fn,
)


class _WalkTeacherActor:
    """Lightweight CPU ORT runner for read-only walk teacher without importing eval.suite."""

    def __init__(self, world: CFImplicitBeakCargoWorld, actor_path: Path, policy_json: Path) -> None:
        self.world = world
        receipt = json.loads(policy_json.read_text(encoding="utf-8"))
        self.phase_hz = float(receipt.get("phase_hz", 1.2))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(actor_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.prev = np.zeros(N_JOINTS, dtype=np.float32)
        self.history: np.ndarray | None = None
        self.phase = 0.0

    def reset(self) -> None:
        self.prev.fill(0.0)
        self.history = None
        self.phase = 0.0

    def __call__(self, command_24: np.ndarray) -> np.ndarray:
        d, s = self.world.data, self.world.spec
        qpos_bk = d.qpos[12:15].copy()
        qvel_bk = d.qvel[11:14].copy()
        d.qpos[12:15] = 0.0
        d.qvel[11:14] = 0.0
        prev_masked = self.prev.copy()
        prev_masked[BEAK_AXIS] = 0.0
        w, x, y, z = d.qpos[3:7].astype(np.float32)
        gravity = np.array([2.0 * (w * y - x * z), -2.0 * (w * x + y * z), 2.0 * (x * x + y * y) - 1.0], np.float32)
        angvel = d.qvel[3:6].astype(np.float32)
        frame = np.concatenate((gravity, angvel, d.qpos[s.qpos_adr] - s.neutral, d.qvel[s.qvel_adr], prev_masked)).astype(np.float32)
        d.qpos[12:15] = qpos_bk
        d.qvel[11:14] = qvel_bk
        if self.history is None:
            self.history = np.tile(frame, (4, 1))
        else:
            self.history[:-1] = self.history[1:].copy()
            self.history[-1] = frame
        clock = np.array([math.sin(self.phase), math.cos(self.phase)], dtype=np.float32)
        self.phase = (self.phase + math.tau * self.phase_hz * POLICY_DT) % math.tau
        obs = np.concatenate((self.history.ravel(), command_24, clock))[None, :].astype(np.float32)
        targets = self.session.run(["targets"], {"obs": obs})[0][0]
        lo, hi = s.command_ranges.astype(np.float32).T
        neutral = s.neutral.astype(np.float32)
        offset = targets - neutral
        span = np.maximum(np.where(offset < 0.0, neutral - lo, hi - neutral), 1e-8)
        self.prev = np.clip(offset / span, -1.0, 1.0)
        self.prev[BEAK_AXIS] = 0.0
        return targets


def resolve_walk_teacher(explicit: Path | str | None = None) -> tuple[Path, Path]:
    """Locate read-only V2 locomotion walk teacher ONNX and policy.json."""
    onnx_names = ("locomotion_walk.onnx", "actor.onnx")
    if explicit is not None:
        base = Path(explicit)
        if base.suffix == ".onnx":
            json_p = base.with_name("policy.json")
            if base.is_file() and json_p.is_file():
                return base, json_p
        else:
            json_p = base / "policy.json"
            for nm in onnx_names:
                onnx_p = base / nm
                if onnx_p.is_file() and json_p.is_file():
                    return onnx_p, json_p

    repo_root = Path(__file__).resolve().parents[4]
    local_shared = Path.home() / "Projects/Sai_Lab/Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v2_20261211"
    candidates = (
        repo_root / "teacher_walk",
        shared_artifacts_root() / "walk" / "best_v5_03875",
        shared_artifacts_root() / "walk" / "stage2_terrain_v46",
        local_shared / "walk" / "best_v5_03875",
        local_shared / "walk" / "stage2_terrain_v46",
        shared_artifacts_root() / "walk" / "stage1_stately_v8",
        local_shared / "walk" / "stage1_stately_v8",
    )
    for cand in candidates:
        json_p = cand / "policy.json"
        if not json_p.is_file():
            continue
        for nm in onnx_names:
            onnx_p = cand / nm
            if onnx_p.is_file():
                return onnx_p, json_p
    raise FileNotFoundError(f"Could not find walk teacher ONNX/policy.json in {candidates}")


def _invert_raw_action(
    action_map: Any,
    target_rad: np.ndarray,
    prev_rad: np.ndarray,
    in_transport: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unclamped raw target and clamped feasible next target under UnifiedTargets."""
    gain = float(action_map.action_gain)
    center = action_map.center.detach().cpu().numpy()
    scale = action_map.scale.detach().cpu().numpy()
    lower = action_map.lower.detach().cpu().numpy()
    upper = action_map.upper.detach().cpu().numpy()

    desired = prev_rad + (target_rad - prev_rad) / gain
    raw = np.clip((desired - center) / scale, -1.0, 1.0).astype(np.float32)

    if in_transport:
        wished_b = np.clip(prev_rad[BEAK_AXIS] + (target_rad[BEAK_AXIS] - prev_rad[BEAK_AXIS]) / gain, action_map.beak_min, action_map.beak_max)
        # Push slightly positive (+0.05) when closed so Gaussian exploration doesn't chatter beak open
        raw[BEAK_AXIS] = float(0.05 if wished_b >= -0.01 else np.clip(wished_b / scale[BEAK_AXIS], -1.0, 0.0))
    else:
        raw[BEAK_AXIS] = 0.0

    des_clamped = np.clip(center + scale * np.clip(raw, -1.0, 1.0), lower, upper)
    applied = prev_rad + gain * (des_clamped - prev_rad)
    if in_transport:
        wb = np.clip(scale[BEAK_AXIS] * np.clip(raw[BEAK_AXIS], -1.0, 1.0), action_map.beak_min, action_map.beak_max)
        applied[BEAK_AXIS] = float(np.clip(prev_rad[BEAK_AXIS] + gain * (wb - prev_rad[BEAK_AXIS]), action_map.beak_min, action_map.beak_max))
    else:
        applied[BEAK_AXIS] = 0.0
    applied = np.clip(applied, lower, upper).astype(np.float32)
    return raw, applied


class _StudentObsTracker:
    """Tracks 4x60 proprio history + 24-D transport/stand command + [0,1] clock on CPU CargoWorld."""

    def __init__(self, world: CFImplicitBeakCargoWorld, action_map: Any) -> None:
        self.world = world
        self.action_map = action_map
        self.qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
        self.qdadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
        self.neutral = torch.as_tensor(world.spec.neutral, dtype=torch.float32)
        self.clock = torch.tensor(NON_CYCLIC_CLOCK, dtype=torch.float32).unsqueeze(0)
        self.history = torch.zeros((1, HISTORY, FRAME_DIM), dtype=torch.float32)
        self.prev_target = world.spec.neutral.copy().astype(np.float32)

    def reset(self, init_target: np.ndarray | None = None) -> None:
        tgt = self.world.spec.neutral if init_target is None else init_target
        self.prev_target = np.asarray(tgt, dtype=np.float32).copy()
        enc = self.action_map.position.encode(torch.from_numpy(self.prev_target).unsqueeze(0))
        frame = student_frame(
            torch.as_tensor(self.world.data.qpos[:27], dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(self.world.data.qvel[:26], dtype=torch.float32).unsqueeze(0),
            enc,
            self.qadr,
            self.qdadr,
            self.neutral,
        )
        self.history = frame.unsqueeze(1).expand(-1, HISTORY, -1).clone()

    def build_obs(self, zone_xy: tuple[float, float], *, in_stand: bool = False) -> np.ndarray:
        cmd = torch.zeros((1, COMMAND_DIM), dtype=torch.float32)
        if in_stand:
            cmd[0, MODES.index("stand")] = 1.0
        else:
            quat = torch.as_tensor(self.world.data.qpos[3:7], dtype=torch.float32)
            origin = torch.as_tensor(self.world.data.qpos[:3], dtype=torch.float32)
            obj_w = torch.as_tensor(self.world.data.xipos[self.world.cargo.body], dtype=torch.float32)
            zone_w = torch.tensor([zone_xy[0], zone_xy[1], self.world.cargo.floor], dtype=torch.float32)
            cmd[0, MODES.index("transport")] = 1.0
            cmd[0, CMD["object_x"] : CMD["object_z"] + 1] = body_vector(quat, obj_w - origin)
            cmd[0, CMD["zone_x"] : CMD["zone_z"] + 1] = body_vector(quat, zone_w - origin)
            cmd[0, CMD["object_present"]] = 1.0
            cmd[0, CMD["zone_present"]] = 1.0
        obs = make_v2_observation(self.history, cmd, self.clock)
        return obs.squeeze(0).numpy()

    def push_step(self, applied_target: np.ndarray) -> None:
        self.prev_target = np.asarray(applied_target, dtype=np.float32).copy()
        enc = self.action_map.position.encode(torch.from_numpy(self.prev_target).unsqueeze(0))
        frame = student_frame(
            torch.as_tensor(self.world.data.qpos[:27], dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(self.world.data.qvel[:26], dtype=torch.float32).unsqueeze(0),
            enc,
            self.qadr,
            self.qdadr,
            self.neutral,
        )
        self.history[:, :-1] = self.history[:, 1:].clone()
        self.history[:, -1] = frame


def _foot_mid_xy(world: CFImplicitBeakCargoWorld) -> np.ndarray:
    l_id = world.model.geom("left_flat_rounded_sole").id
    r_id = world.model.geom("right_flat_rounded_sole").id
    return 0.5 * (world.data.geom_xpos[l_id, :2] + world.data.geom_xpos[r_id, :2])


def _walk_cmd_vec(mode: str, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> np.ndarray:
    cmd = np.zeros(COMMAND_DIM, dtype=np.float32)
    cmd[MODES.index(mode)] = 1.0
    if mode == "velocity":
        cmd[CMD["body_vx"]] = float(vx)
        cmd[CMD["body_vy"]] = float(vy)
        cmd[CMD["body_yaw_rate"]] = float(wz)
    return cmd


def _closed_loop_walk_cmd(
    world: CFImplicitBeakCargoWorld,
    target_xy: np.ndarray,
    stop_dist: float,
    *,
    tol_dist: float = 0.045,
    tol_lat: float = 0.045,
    tol_yaw: float = 0.22,
) -> tuple[np.ndarray, bool]:
    """Steer V2 walk teacher toward target_xy maintaining stop_dist standoff ahead of torso."""
    rm = world.data.xmat[world.cargo.torso].reshape(3, 3)
    fx, fy = float(rm[0, 0]), float(rm[1, 0])
    fn = max(1e-6, math.hypot(fx, fy))
    fx, fy = fx / fn, fy / fn
    origin = world.data.qpos[:2]
    d_w = target_xy[:2] - origin
    dx_b = float(d_w[0] * fx + d_w[1] * fy)
    dy_b = float(-d_w[0] * fy + d_w[1] * fx)
    yaw_err = math.atan2(dy_b, dx_b) if (abs(dx_b) + abs(dy_b)) > 1e-4 else 0.0
    if abs(dx_b - stop_dist) <= tol_dist and abs(dy_b) <= tol_lat and abs(yaw_err) <= tol_yaw:
        return _walk_cmd_vec("stand"), True
    wz = float(np.clip(1.6 * yaw_err, -0.75, 0.75))
    dist_err = dx_b - stop_dist
    if abs(yaw_err) <= 0.45:
        vx = float(np.clip(1.25 * dist_err, -0.14, 0.36))
    else:
        vx = float(np.clip(0.18 * dist_err, -0.05, 0.14))
    vy = float(np.clip(0.9 * dy_b, -0.18, 0.18))
    return _walk_cmd_vec("velocity", vx, vy, wz), False


def _pad_forces_cpu(world: CFImplicitBeakCargoWorld) -> tuple[float, float]:
    m, d = world.model, world.data
    ug = m.geom("upper_grip_cassette_pad__grip_plane").id
    lg = m.geom("lower_grip_cassette_pad__grip_plane").id
    cids = set(world.cargo.geoms)
    uf = lf = 0.0
    wrench = np.zeros(6, dtype=np.float64)
    import mujoco  # local import keeps module load tidy

    for i in range(int(d.ncon)):
        con = d.contact[i]
        g1, g2 = int(con.geom1), int(con.geom2)
        if g1 in cids or g2 in cids:
            other = g2 if g1 in cids else g1
            if other == ug or other == lg:
                mujoco.mj_contactForce(m, d, i, wrench)
                fn = abs(float(wrench[0]))
                if other == ug:
                    uf += fn
                else:
                    lf += fn
    return uf, lf


def _max_floor_forb_cpu(world: CFImplicitBeakCargoWorld) -> float:
    """Return peak floor contact force (N) on forbidden non-sole robot geoms."""
    m, d = world.model, world.data
    import mujoco

    forb = 0.0
    wrench = np.zeros(6, dtype=np.float64)
    for i in range(int(d.ncon)):
        con = d.contact[i]
        g1, g2 = int(con.geom1), int(con.geom2)
        if g1 == 0 or g2 == 0:
            og = g2 if g1 == 0 else g1
            ob = int(m.geom_bodyid[og])
            gn = m.geom(og).name or ""
            if "sole" not in gn and "payload" not in gn and ob != world.cargo.body:
                mujoco.mj_contactForce(m, d, i, wrench)
                forb = max(forb, float(np.linalg.norm(wrench[:3])))
    return forb


def _com_fwd_rel(world: CFImplicitBeakCargoWorld, sole_verts: np.ndarray) -> tuple[float, float]:
    """Return (com_f - foot_center_f, forward_vel) along torso heading across both feet."""
    r_mat = world.data.xmat[world.cargo.torso].reshape(3, 3)
    fx, fy = float(r_mat[0, 0]), float(r_mat[1, 0])
    fn = math.hypot(fx, fy)
    fwd = np.array([fx / fn, fy / fn], dtype=np.float64) if fn > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
    l_sole = world.model.geom("left_flat_rounded_sole").id
    r_sole = world.model.geom("right_flat_rounded_sole").id
    sw_l = sole_verts @ world.data.geom_xmat[l_sole].reshape(3, 3).T + world.data.geom_xpos[l_sole]
    sw_r = sole_verts @ world.data.geom_xmat[r_sole].reshape(3, 3).T + world.data.geom_xpos[r_sole]
    sole_f = np.concatenate((sw_l[:, :2], sw_r[:, :2]), axis=0) @ fwd
    foot_f = 0.5 * float(sole_f.min() + sole_f.max())
    com_f = float(world.data.subtree_com[world.cargo.torso, :2] @ fwd)
    vf = float(world.data.qvel[:2] @ fwd)
    return com_f - foot_f, vf


def _sole_com_ankle_fb(
    world: CFImplicitBeakCargoWorld,
    sole_verts: np.ndarray,
    *,
    d_ref: float = -0.035,
    gain: float = 0.50,
    max_corr: float = 0.06,
) -> float:
    """Yaw-invariant ankle pitch feedback along torso forward heading using both feet (+x shifts CoM ahead)."""
    cf, vf = _com_fwd_rel(world, sole_verts)
    corr = -gain * (1.4 * (cf - d_ref) + 0.16 * vf)
    return float(np.clip(corr, -max_corr, max_corr))


def _make_cf_world(
    kind: str = "standard",
    mass: str = "light",
    pose: CargoPose | None = None,
    hot: bool = False,
) -> CFImplicitBeakCargoWorld:
    """Construct CFImplicitBeakCargoWorld with fresh cached MjModel (prevents +=kd accumulation)."""
    cargo_model.cache_clear()
    if pose is None:
        return CFImplicitBeakCargoWorld(kind=kind, mass=mass, hot=hot)
    return CFImplicitBeakCargoWorld(kind=kind, pose=pose, mass=mass, hot=hot)


def _kind_grasp_params(kind: str) -> tuple[float, float, float, float]:
    """Unified (np_dip, ap_d, delta_b, bk_cap) verified across standard, blue, and red."""
    return (-0.002, 0.003, 0.14 if kind == "red" else 0.11, -0.074 if kind == "blue" else -0.055)


def _kind_grasp_dx_range(kind: str) -> tuple[float, float]:
    if kind == "blue":
        return (0.0225, 0.0248)
    if kind == "red":
        return (0.023, 0.029)
    return (0.022, 0.042)


def _build_descent_waypoints(
    ref_world: CFImplicitBeakCargoWorld,
    tgt_sq: np.ndarray,
    sole_v: np.ndarray,
) -> list[tuple[np.ndarray, float]]:
    """Build static-equilibrium waypoints (stand -> w1 -> w2 -> w3 -> tgt_sq_safe) with min_up>=0.65 & cols=set()."""
    m = ref_world.model
    d = mujoco.MjData(m)
    lo_b, hi_b = ref_world.spec.command_ranges.T

    def _solve_wp(tp_tgt: float, knee_tgt: float, d_com: float, np_tgt: float, hp_tgt: float, x_init: list[float]) -> np.ndarray:
        _ = (tp_tgt, knee_tgt, d_com)
        hp, kp, ap = x_init
        tp = hp + kp + ap
        d.qpos[:] = m.qpos0
        d.qvel[:] = 0.0
        d.qpos[3:7] = [math.cos(0.5 * tp), 0.0, math.sin(0.5 * tp), 0.0]
        q18 = ref_world.spec.neutral.copy()
        q18[1], q18[3], q18[BEAK_AXIS] = np_tgt, hp_tgt, -0.62
        q18[8], q18[9], q18[10] = hp, kp, ap
        q18[14], q15, q18[16] = -hp, -kp, -ap
        q18[15] = q15
        d.qpos[ref_world.spec.qpos_adr] = q18
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        q = d.qpos.copy()
        close_linkage(m, q)
        q[27:30] = [1.5, 0.0, 0.01]
        ref_world.reset(qpos=q)
        ref_world.drive.kd[BEAK_AXIS] = 0.0
        t18 = np.clip(q[ref_world.spec.qpos_adr] + supported_torque(ref_world) / ref_world.drive.kp, lo_b, hi_b)
        t18[BEAK_AXIS] = -0.62
        return t18.astype(np.float32)

    tgt_sq_safe = tgt_sq.copy()
    tgt_sq_safe[1] -= 0.002
    t_st = ref_world.spec.neutral.copy()
    t_st[BEAK_AXIS] = 0.0
    return [
        (t_st.astype(np.float32), 0.010),
        (_solve_wp(0.22, 0.80, 0.010, 0.05, -0.15, [-0.37279789836110044, 0.8000000000000023, -0.20720210163890387]), 0.010),
        (_solve_wp(0.45, 1.45, 0.022, 0.25, -0.55, [-0.7674442052730912, 1.450000000000001, -0.2325557947269109]), 0.022),
        (_solve_wp(0.64, 1.82, 0.048, 0.50, -1.05, [-1.2022739955577513, 1.82, 0.022273995557751353]), 0.048),
        (tgt_sq_safe.astype(np.float32), 0.070),
    ]


def _teacher_2u_target(
    world: CFImplicitBeakCargoWorld,
    t: int,
    kind: str,
    tgt_sq: np.ndarray,
    mid_tgt: np.ndarray,
    sole_v: np.ndarray,
    lo_b: np.ndarray,
    hi_b: np.ndarray,
    pinched_q: float | None,
) -> tuple[np.ndarray, float | None]:
    """Compute 2-stage zero-floor-collision pinch->rise target and updated pinched_q at step t."""
    _, ap_d, delta_b, bk_cap = _kind_grasp_params(kind)
    np_d = 0.010
    hp_d = -0.006
    t_pre = 4
    t_pinch_end = 21
    qb = float(world.data.qpos[world.spec.qpos_adr[BEAK_AXIS]])
    uf, lf = _pad_forces_cpu(world)
    if t < t_pinch_end:
        if t < t_pre:
            bk_t = -0.62 + (-0.45 - (-0.62)) * ((t + 1) / float(t_pre))
        else:
            a_c = min(1.0, (t - t_pre + 1) / float(19 - t_pre))
            s_c = a_c * a_c * (3.0 - 2.0 * a_c)
            bk_t = -0.45 * (1.0 - s_c) + (-0.055) * s_c
        d_sc = max(0.0, min(1.0, (t - 2) / 10.0))
        tgt = tgt_sq.copy()
        tgt[1] = float(np.clip(tgt_sq[1] + np_d * d_sc, lo_b[1] + 1e-4, hi_b[1] - 1e-4))
        tgt[3] = float(np.clip(tgt_sq[3] + hp_d * d_sc, lo_b[3] + 1e-4, hi_b[3] - 1e-4))
        if pinched_q is None and min(uf, lf) >= 2.0 and t >= t_pre + 1:
            pinched_q = qb
        if pinched_q is not None:
            bk_t = min(bk_t, pinched_q + 0.18)
        tgt[BEAK_AXIS] = bk_t
        d_ref = 0.072
        ap_term = ap_d
    else:
        a = min(1.0, (t - t_pinch_end + 1) / 60.0)
        s_b = a * a * (3.0 - 2.0 * a)
        if s_b < 0.5:
            u = s_b * 2.0
            tgt = (1.0 - u) * tgt_sq + u * mid_tgt
        else:
            u = (s_b - 0.5) * 2.0
            tgt = (1.0 - u) * mid_tgt + u * world.spec.neutral
        tgt[1] = float(np.clip((tgt_sq[1] + np_d) * (1.0 - s_b), lo_b[1] + 1e-4, hi_b[1] - 1e-4))
        tgt[3] = float(np.clip((tgt_sq[3] + hp_d) * (1.0 - s_b**3) + (-0.08) * (s_b**3), lo_b[3] + 1e-4, hi_b[3] - 1e-4))
        pq_ref = pinched_q if pinched_q is not None else qb
        db = 0.20 if pq_ref < -0.40 else delta_b
        tgt[BEAK_AXIS] = min(bk_cap, max(pq_ref, qb) + db)
        d_ref = (1.0 - s_b) * 0.040 + s_b * 0.004
        ap_term = ap_d * (1.0 - s_b)
        bal = _sole_com_ankle_fb(world, sole_v, d_ref=d_ref, gain=0.62, max_corr=0.10)
        tgt[10] = float(np.clip(tgt[10] + bal + ap_term, lo_b[10] + 1e-4, hi_b[10] - 1e-4))
        tgt[16] = float(np.clip(-tgt[10], lo_b[16] + 1e-4, hi_b[16] - 1e-4))
        return tgt, pinched_q
    bal = _sole_com_ankle_fb(world, sole_v, d_ref=d_ref, gain=0.50)
    tgt[10] = float(np.clip(tgt[10] + bal + ap_term, lo_b[10] + 1e-4, hi_b[10] - 1e-4))
    tgt[16] = float(np.clip(-tgt[10], lo_b[16] + 1e-4, hi_b[16] - 1e-4))
    return tgt, pinched_q


def _teacher_2d_stand_target(
    world: CFImplicitBeakCargoWorld,
    t: int,
    kind: str,
    wps: list[tuple[np.ndarray, float]],
    sole_v: np.ndarray,
    lo_b: np.ndarray,
    hi_b: np.ndarray,
    n_desc: int = 72,
    state_sync: bool = False,
    tp_refs: tuple[float, ...] | None = None,
) -> np.ndarray:
    """Compute balanced 4-stage static-equilibrium stand->squat target with open beak=-0.62."""
    np_d, ap_d, _, _ = _kind_grasp_params(kind)
    u = min(1.0, (t + 1) / float(n_desc))
    if state_sync:
        kp_cur = float(world.data.qpos[world.spec.qpos_adr[9]])
        u_knee = float(np.clip(kp_cur / 1.92, 0.0, 1.0))
        u = min(u, min(1.0, u_knee + 0.14))
    sv = (u * u * (3.0 - 2.0 * u)) * (len(wps) - 1)
    idx = min(len(wps) - 2, int(sv))
    frac = sv - idx
    tgt = ((1.0 - frac) * wps[idx][0] + frac * wps[idx + 1][0]).copy()
    d_ref = (1.0 - frac) * wps[idx][1] + frac * wps[idx + 1][1]
    tgt[1] = float(np.clip(tgt[1] + np_d * (u**2), lo_b[1] + 1e-4, hi_b[1] - 1e-4))
    tgt[BEAK_AXIS] = -0.62
    if tp_refs is not None:
        tp_ref = (1.0 - frac) * tp_refs[idx] + frac * tp_refs[idx + 1]
        qw, qx, qy, qz = world.data.qpos[3:7]
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
        pv = float(world.data.qvel[4])
        bal = _sole_com_ankle_fb(world, sole_v, d_ref=d_ref, gain=0.55, max_corr=0.10)
        bal = float(np.clip(bal - 0.50 * (pitch - tp_ref) - 0.05 * pv, -0.14, 0.14))
        hc = float(np.clip(-0.15 * (pitch - tp_ref) - 0.06 * pv, -0.15, 0.15))
        tgt[8] = float(np.clip(tgt[8] + hc, lo_b[8] + 1e-4, hi_b[8] - 1e-4))
        tgt[14] = float(np.clip(-tgt[8], lo_b[14] + 1e-4, hi_b[14] - 1e-4))
    else:
        bal = _sole_com_ankle_fb(world, sole_v, d_ref=d_ref, gain=0.45, max_corr=0.06)
    tgt[10] = float(np.clip(tgt[10] + bal + ap_d * (u**2), lo_b[10] + 1e-4, hi_b[10] - 1e-4))
    tgt[16] = float(np.clip(-tgt[10], lo_b[16] + 1e-4, hi_b[16] - 1e-4))
    return tgt


def generate_bc_dataset(
    walk_onnx: Path,
    walk_json: Path,
    *,
    seed: int = 17,
    action_gain: float = 0.18,
    knee_bend: float = 0.30,
    scale_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate physics-verified (obs_266, raw_tgt_18, loss_weights) BC demonstrations across 4 non-conflicting streams."""
    rng = np.random.default_rng(seed)
    banks = _build_seed_banks()
    ref_world = _make_cf_world(kind="standard", mass="light", hot=False)
    action_map = make_pickup_action_map(ref_world.spec, action_gain=action_gain, knee_bend=knee_bend)
    lo_b, hi_b = ref_world.spec.command_ranges.T
    l_sole = ref_world.model.geom("left_flat_rounded_sole").id
    mid_s = int(ref_world.model.geom_dataid[l_sole])
    s_a = int(ref_world.model.mesh_vertadr[mid_s])
    sole_v = ref_world.model.mesh_vert[s_a : s_a + int(ref_world.model.mesh_vertnum[mid_s])].copy()

    sq_q = banks["squat_robot_qpos"].copy()
    tgt_sq = banks["squat_robot_tgt"].copy()
    mid_q = banks["mid_squat_qpos"].copy()
    mid_tgt = banks["mid_squat_tgt"].copy()
    mid_fxy = banks["mid_squat_foot_xy"].copy()
    sq_pad_xy = banks["squat_pad_xy"].copy()
    standoff_r = float(banks["squat_foot_dist"]) + 0.015
    descent_cargo_r = 0.0483 + float(banks["squat_foot_dist"])
    wps = _build_descent_waypoints(ref_world, tgt_sq, sole_v)
    tgt_sq_safe = wps[-1][0]

    obs_list: list[np.ndarray] = []
    raw_list: list[np.ndarray] = []
    wt_list: list[float] = []

    def _record_step(
        tracker: _StudentObsTracker,
        world: CFImplicitBeakCargoWorld,
        zone_xy: tuple[float, float],
        desired_tgt: np.ndarray,
        *,
        in_stand: bool = False,
        weight: float = 1.0,
    ) -> None:
        obs_vec = tracker.build_obs(zone_xy, in_stand=in_stand)
        raw, applied = _invert_raw_action(action_map, desired_tgt, tracker.prev_target, in_transport=not in_stand)
        obs_list.append(obs_vec)
        raw_list.append(raw)
        wt_list.append(weight)
        world.step(applied)
        tracker.push_step(applied)

    n_app = max(24, int(round(72 * scale_factor)))
    n_sq = max(12, int(round(96 * scale_factor)))
    n_sq_up_stride = 1  # Include all std/blue/red grasp pockets evenly without skipping red
    n_carry = max(24, int(round(84 * scale_factor)))
    n_st = max(2, int(round(18 * scale_factor)))
    tgt_sq_walk_d = tgt_sq_safe.copy()
    tgt_sq_walk_d[BEAK_AXIS] = -0.62

    # 1. Stream 1: Closed-loop WalkTeacher approach across both +/-y, y=0, and eval close [0.28, 0.62] + far [0.62, 1.25]
    for ep in range(n_app):
        kind = KINDS[ep % 3]
        mass = "heavy" if (ep % 2 == 1) else "light"
        hot = bool((ep // 2) % 2)
        do_descent = (ep % 2 == 0)
        if ep % 2 == 0:
            d0 = float(rng.uniform(0.28, 0.44)) if (ep % 4 == 0) else float(rng.uniform(0.38, 0.62))
            lat0 = 0.0 if (ep % 8 == 0) else float(rng.uniform(-0.16, 0.16))
        else:
            d0 = float(rng.uniform(0.62, 1.25))
            lat0 = 0.0 if (ep % 8 == 1) else float(rng.uniform(-0.26, 0.26))
        ryaw = float(rng.uniform(-math.pi, math.pi))
        cyaw = float(rng.uniform(-math.pi, math.pi))
        ox = d0 * math.cos(ryaw) - lat0 * math.sin(ryaw)
        oy = d0 * math.sin(ryaw) + lat0 * math.cos(ryaw)
        dz = float(rng.uniform(0.65, 1.35)) if (ep % 4 < 2) else float(rng.uniform(0.24, 0.65))
        lz = float(rng.uniform(-0.30, 0.30))
        zxy = (dz * math.cos(ryaw) - lz * math.sin(ryaw), dz * math.sin(ryaw) + lz * math.cos(ryaw))

        w = _make_cf_world(kind=kind, pose=CargoPose(x=ox, y=oy, yaw=cyaw), mass=mass, hot=hot)
        q0 = w.data.qpos.copy()
        q0[3:7] = [math.cos(ryaw * 0.5), 0.0, 0.0, math.sin(ryaw * 0.5)]
        jit = rng.uniform(-0.020, 0.020, size=N_JOINTS)
        jit[BEAK_AXIS] = 0.0
        q0[w.spec.qpos_adr] = np.clip(q0[w.spec.qpos_adr] + jit, w.spec.hard_ranges[:, 0] + 0.002, w.spec.hard_ranges[:, 1] - 0.002)
        q0[w.spec.qpos_adr[BEAK_AXIS]] = 0.0
        w.reset(qpos=q0)

        walk_actor = _WalkTeacherActor(w, walk_onnx, walk_json)
        walk_actor.reset()
        tracker = _StudentObsTracker(w, action_map)
        tracker.reset(w.spec.neutral)

        obj_xy = np.array([ox, oy], dtype=np.float64)
        arrived_steps = 0
        settled_stand = False
        for _ in range(130):
            d_cur = float(np.linalg.norm(obj_xy - _foot_mid_xy(w)))
            wcmd, arrived = _closed_loop_walk_cmd(w, obj_xy, standoff_r + 0.02)
            if arrived:
                arrived_steps += 1
            else:
                arrived_steps = 0
            tgt = walk_actor(_walk_cmd_vec("stand") if arrived_steps > 0 else wcmd).copy()
            # Keep beak closed while walking/settling standing straight; open beak smoothly only alongside squat descent
            tgt[BEAK_AXIS] = 0.0
            _record_step(tracker, w, zxy, tgt, weight=1.40)
            if float(w.data.xmat[w.cargo.torso, 8]) < 0.78:
                break
            lv_s = float(np.linalg.norm(w.data.qvel[:2]))
            av_s = float(np.linalg.norm(w.data.qvel[3:6]))
            if arrived_steps >= 22 and lv_s < 0.045 and av_s < 0.25 and float(w.data.xmat[w.cargo.torso, 8]) >= 0.96:
                settled_stand = True
                break
        if do_descent and settled_stand and float(w.data.xmat[w.cargo.torso, 8]) >= 0.95:
            t_st = tracker.prev_target.copy()
            t_st[BEAK_AXIS] = 0.0
            cf0_est, _ = _com_fwd_rel(w, sole_v)
            wps_w = [(t_st, max(0.010, cf0_est)), (wps[1][0], 0.010), (wps[2][0], 0.022), (wps[3][0], 0.048), (tgt_sq_walk_d, 0.070)]
            tp_w = (0.0, 0.22, 0.45, 0.64, 0.75)
            d_obs: list[np.ndarray] = []
            d_raw: list[np.ndarray] = []
            d_wt: list[float] = []
            max_forb_s1 = 0.0
            for td in range(74):
                tgt = _teacher_2d_stand_target(w, td, kind, wps_w, sole_v, lo_b, hi_b, n_desc=86, tp_refs=tp_w)
                bk_f = min(1.0, (td + 1) / 28.0)
                tgt[BEAK_AXIS] = -0.62 * (bk_f * bk_f * (3.0 - 2.0 * bk_f))
                ob_d = tracker.build_obs(zxy, in_stand=False)
                rw_d, app_d = _invert_raw_action(action_map, tgt, tracker.prev_target, in_transport=True)
                w.step(app_d)
                tracker.push_step(app_d)
                forb_s1 = _max_floor_forb_cpu(w)
                max_forb_s1 = max(max_forb_s1, forb_s1)
                if forb_s1 > 0.45 or float(w.data.xmat[w.cargo.torso, 8]) < 0.65:
                    break
                d_obs.append(ob_d)
                d_raw.append(rw_d)
                d_wt.append(1.30)
            if max_forb_s1 <= 0.45 and len(d_obs) >= 40:
                obs_list.extend(d_obs)
                raw_list.extend(d_raw)
                wt_list.extend(d_wt)

    # 2. Stream 2: 2u verified pinch+rise (balanced std/blue/red & light/heavy!) + 2d descent
    for ep in range(n_sq):
        kind = KINDS[ep % 3]
        mass = "heavy" if ((ep // 6) % 2 == 1) else "light"
        hot = bool((ep // 12) % 2)
        np0, ap_d, _, _ = _kind_grasp_params(kind)
        dx_lo, dx_hi = _kind_grasp_dx_range(kind)
        ryaw = float(rng.uniform(-math.pi, math.pi))
        zxy = (0.0, 0.0)
        dx, dy = 0.5 * (dx_lo + dx_hi), 0.0
        for _try in range(6):
            if kind == "red":
                rel_yaw = float(rng.uniform(-0.04, 0.04)) if _try < 4 else 0.0
                dx = float(rng.uniform(0.0245, 0.0275)) if _try < 4 else 0.026
                dy = float(rng.uniform(-0.0012, 0.0012)) if _try < 4 else 0.0
                jit_scale = 0.0010 if _try < 3 else 0.0
            elif kind == "blue":
                rel_yaw = float(rng.uniform(-0.05, 0.05)) if _try < 3 else 0.0
                dx = float(rng.uniform(0.0226, 0.0246)) if _try < 3 else 0.0236
                dy = float(rng.uniform(-0.0014, 0.0014)) if _try < 3 else 0.0
                jit_scale = 0.0014 if _try < 3 else 0.0
            else:
                rel_yaw = float(rng.uniform(-0.14, 0.14)) if _try < 4 else 0.0
                dx = float(rng.uniform(0.024, 0.042)) if _try < 4 else 0.032
                dy = float(rng.uniform(-0.0030, 0.0030)) if _try < 4 else 0.0
                jit_scale = 0.0022 if (_try < 3 and ep % 4 == 0) else 0.0012
            cyaw = ryaw + rel_yaw
            c_loc = sq_pad_xy + np.array([dx, dy])
            ox = float(c_loc[0] * math.cos(ryaw) - c_loc[1] * math.sin(ryaw))
            oy = float(c_loc[0] * math.sin(ryaw) + c_loc[1] * math.cos(ryaw))
            z_dist = float(rng.uniform(0.35, 0.50)) if (ep % 4 == 0) else float(rng.uniform(0.85, 1.35))
            lz_u = float(rng.uniform(-0.24, 0.24)) if (ep % 4 != 0) else float(rng.uniform(-0.04, 0.04))
            zxy = (
                ox + z_dist * math.cos(ryaw) - lz_u * math.sin(ryaw),
                oy + z_dist * math.sin(ryaw) + lz_u * math.cos(ryaw),
            )

            # 2u: Squat -> pinch -> balanced standup -> Walk("stand") upright handoff
            if ep % n_sq_up_stride != 0:
                continue
            w = _make_cf_world(kind=kind, pose=CargoPose(x=ox, y=oy, yaw=cyaw), mass=mass, hot=hot)
            q0 = w.data.qpos.copy()
            q0[:27] = sq_q[:27]
            q0[0:2] = 0.0
            c, s = math.cos(ryaw * 0.5), math.sin(ryaw * 0.5)
            qw, qx, qy, qz = q0[3:7]
            q0[3:7] = [c * qw - s * qz, c * qx - s * qy, c * qy + s * qx, c * qz + s * qw]
            jit = rng.uniform(-jit_scale, jit_scale, size=N_JOINTS)
            jit[BEAK_AXIS] = 0.0
            q0[w.spec.qpos_adr] = np.clip(q0[w.spec.qpos_adr] + jit, w.spec.hard_ranges[:, 0] + 0.003, w.spec.hard_ranges[:, 1] - 0.003)
            q0[w.spec.qpos_adr[BEAK_AXIS]] = -0.62
            w.reset(qpos=q0)

            tracker = _StudentObsTracker(w, action_map)
            t_init = tgt_sq.copy()
            t_init[BEAK_AXIS] = -0.62
            tracker.reset(t_init)

            pinched_q: float | None = None
            ep_obs: list[np.ndarray] = []
            ep_raw: list[np.ndarray] = []
            ep_wt: list[float] = []
            dual_s_ep = 0.0
            for t in range(81):
                tgt, pinched_q = _teacher_2u_target(w, t, kind, tgt_sq, mid_tgt, sole_v, lo_b, hi_b, pinched_q)
                obs_vec = tracker.build_obs(zxy, in_stand=False)
                raw_v, app_v = _invert_raw_action(action_map, tgt, tracker.prev_target, in_transport=True)
                ep_obs.append(obs_vec)
                ep_raw.append(raw_v)
                if t < 21:
                    ep_wt.append(2.6 if kind == "red" else 2.1)
                else:
                    ep_wt.append(1.8 if kind == "red" else 1.7)
                w.step(app_v)
                tracker.push_step(app_v)
                uf, lf = _pad_forces_cpu(w)
                if min(uf, lf) >= 0.03:
                    dual_s_ep += 0.02
                if _max_floor_forb_cpu(w) > 0.45 or float(w.data.xmat[w.cargo.torso, 8]) < 0.64:
                    break
            if dual_s_ep >= 1.15 and _max_floor_forb_cpu(w) <= 0.45 and float(w.cargo.clearance(w.model, w.data)) >= 0.48 and float(w.data.xmat[w.cargo.torso, 8]) >= 0.90:
                obs_list.extend(ep_obs)
                raw_list.extend(ep_raw)
                wt_list.extend(ep_wt)
                walk_handoff = _WalkTeacherActor(w, walk_onnx, walk_json)
                walk_handoff.reset()
                bk_hold = -0.055 if kind == "blue" else -0.025
                z_arr_u = np.array(zxy, dtype=np.float64)
                for _ in range(22 if z_dist > 0.55 else 8):
                    if z_dist > 0.55:
                        wcmd_u, arr_u = _closed_loop_walk_cmd(w, z_arr_u, stop_dist=0.40, tol_dist=0.05, tol_lat=0.05)
                        tgt_h = walk_handoff(_walk_cmd_vec("stand") if arr_u else wcmd_u).copy()
                    else:
                        tgt_h = walk_handoff(_walk_cmd_vec("stand")).copy()
                    tgt_h[BEAK_AXIS] = min(bk_hold, float(tgt[BEAK_AXIS]))
                    obs_vec = tracker.build_obs(zxy, in_stand=False)
                    raw_v, app_v = _invert_raw_action(action_map, tgt_h, tracker.prev_target, in_transport=True)
                    obs_list.append(obs_vec)
                    raw_list.append(raw_v)
                    wt_list.append(1.50 if z_dist > 0.55 else 1.20)
                    w.step(app_v)
                    tracker.push_step(app_v)
                    if float(w.data.xmat[w.cargo.torso, 8]) < 0.85:
                        break
                break

        # 2d: Open-beak (-0.62) 4-stage static-eq stand->squat & mid_squat->squat (stops pre-pinch to avoid 2u conflict)
        if ep % 2 == 0:
            near_sq = (ep % 6 == 0)
            dx_d = 0.028 if near_sq else float(rng.uniform(0.045, 0.080))
            d_c = np.array([descent_cargo_r + dx_d, dy])
            mx = float(d_c[0] * math.cos(ryaw) - d_c[1] * math.sin(ryaw))
            my = float(d_c[0] * math.sin(ryaw) + d_c[1] * math.cos(ryaw))
            wd = _make_cf_world(kind=kind, pose=CargoPose(x=mx, y=my, yaw=cyaw), mass=mass, hot=hot)
            qm = wd.data.qpos.copy()
            qm[3:7] = [math.cos(ryaw * 0.5), 0.0, 0.0, math.sin(ryaw * 0.5)]
            if ep % 4 == 2:
                jit_2d = rng.uniform(-0.008, 0.008, size=N_JOINTS)
                jit_2d[BEAK_AXIS] = 0.0
                qm[wd.spec.qpos_adr] = np.clip(
                    qm[wd.spec.qpos_adr] + jit_2d,
                    wd.spec.hard_ranges[:, 0] + 0.002,
                    wd.spec.hard_ranges[:, 1] - 0.002,
                )
            qm[wd.spec.qpos_adr[BEAK_AXIS]] = -0.62
            wd.reset(qpos=qm)
            tr_d = _StudentObsTracker(wd, action_map)
            st_open = wd.spec.neutral.copy()
            st_open[BEAK_AXIS] = -0.62
            tr_d.reset(st_open)
            n_desc_2d = (78, 84, 90)[(ep // 2) % 3]
            n_stop_2d = int(round((0.78 if near_sq else 0.90) * n_desc_2d))
            for t in range(n_stop_2d):
                tgt = _teacher_2d_stand_target(wd, t, kind, wps, sole_v, lo_b, hi_b, n_desc=n_desc_2d)
                _record_step(tr_d, wd, zxy, tgt, weight=1.50)
                if _max_floor_forb_cpu(wd) > 0.45 or float(wd.data.xmat[wd.cargo.torso, 8]) < 0.64:
                    break
        else:
            m_loc = mid_fxy + np.array([standoff_r + float(rng.uniform(0.02, 0.05)), float(rng.uniform(-0.015, 0.015))])
            m_ox = float(m_loc[0] * math.cos(ryaw) - m_loc[1] * math.sin(ryaw))
            m_oy = float(m_loc[0] * math.sin(ryaw) + m_loc[1] * math.cos(ryaw))
            wd = _make_cf_world(kind=kind, pose=CargoPose(x=m_ox, y=m_oy, yaw=cyaw), mass=mass, hot=hot)
            qm = wd.data.qpos.copy()
            qm[:27] = mid_q[:27]
            qm[0:2] = 0.0
            mqw, mqx, mqy, mqz = qm[3:7]
            qm[3:7] = [c * mqw - s * mqz, c * mqx - s * mqy, c * mqy + s * mqx, c * mqz + s * mqw]
            qm[wd.spec.qpos_adr[BEAK_AXIS]] = -0.62
            wd.reset(qpos=qm)
            tr_d = _StudentObsTracker(wd, action_map)
            mt_open = mid_tgt.copy()
            mt_open[BEAK_AXIS] = -0.62
            tr_d.reset(mt_open)
            for t in range(23):
                a = min(1.0, (t + 1) / 26.0)
                s_b = a * a * (3.0 - 2.0 * a)
                tgt = (1.0 - s_b) * mid_tgt + s_b * tgt_sq_safe
                tgt[1] += np0 * s_b
                tgt[BEAK_AXIS] = -0.62
                d_ref = (1.0 - s_b) * 0.005 + s_b * 0.072
                bal = _sole_com_ankle_fb(wd, sole_v, d_ref=d_ref, gain=0.48)
                tgt[10] = float(np.clip(tgt[10] + bal + ap_d * s_b, lo_b[10] + 1e-4, hi_b[10] - 1e-4))
                tgt[16] = float(np.clip(-tgt[10], lo_b[16] + 1e-4, hi_b[16] - 1e-4))
                _record_step(tr_d, wd, zxy, tgt, weight=1.10)
                if float(wd.data.xmat[wd.cargo.torso, 8]) < 0.65:
                    break

    # 3. Stream 3: Closed-loop carry walk -> stop -> stable w2 + deep-neck release -> quiet STAND
    rng_s3 = np.random.default_rng(seed + 303)
    for ep in range(n_carry):
        kind = KINDS[ep % 3]
        ki = KINDS.index(kind)
        mass = "heavy" if ((ep // 3) % 2 == 1) else "light"
        hot = bool((ep // 6) % 2)
        at_zone_ep = (ep % 4 == 0)
        dz = float(rng_s3.uniform(0.32, 0.56)) if at_zone_ep else float(rng_s3.uniform(0.60, 1.45))
        lz = (0.0 if ep % 8 == 0 else float(rng_s3.uniform(-0.14, 0.14))) if at_zone_ep else (0.0 if ep % 8 == 1 else float(rng_s3.uniform(-0.28, 0.28)))
        zxy = (dz, lz)

        w = _make_cf_world(kind=kind, mass=mass, hot=hot)
        q0 = banks["stand_grasped_qpos"][ki].copy()
        w.reset(qpos=q0)
        init_t = banks["stand_grasped_tgt"][ki].copy()
        bk_hold = -0.055 if kind == "blue" else -0.020
        walk_actor = _WalkTeacherActor(w, walk_onnx, walk_json)
        walk_actor.reset()
        tracker = _StudentObsTracker(w, action_map)
        tracker.reset(init_t)

        z_arr = np.array([dz, lz], dtype=np.float64)
        arrived_steps = 0
        settled_at_zone = False
        for _ in range(95):
            wcmd, arrived = _closed_loop_walk_cmd(w, z_arr, stop_dist=0.34, tol_dist=0.04, tol_lat=0.04)
            arrived_steps = arrived_steps + 1 if arrived else 0
            tgt = walk_actor(_walk_cmd_vec("stand") if (at_zone_ep and arrived_steps > 0) else wcmd).copy()
            tgt[BEAK_AXIS] = bk_hold
            _record_step(tracker, w, zxy, tgt, in_stand=False, weight=1.65)
            if float(w.data.xmat[w.cargo.torso, 8]) < 0.72:
                break
            if at_zone_ep and arrived_steps >= 18:
                settled_at_zone = True
                break
        if at_zone_ep and settled_at_zone and float(w.cargo.clearance(w.model, w.data)) >= 0.35:
            t_st = tracker.prev_target.copy()
            cf0, _ = _com_fwd_rel(w, sole_v)
            cwps = [(t_st, cf0), (wps[1][0], -0.020), (wps[2][0], 0.015)]
            ctps = (0.0, 0.22, 0.45)
            for rstep in range(72):
                u = min(1.0, (rstep + 1) / 48.0)
                sv = (u * u * (3.0 - 2.0 * u)) * (len(cwps) - 1)
                idx_w = min(len(cwps) - 2, int(sv))
                fr = sv - idx_w
                tgt = ((1.0 - fr) * cwps[idx_w][0] + fr * cwps[idx_w + 1][0]).copy()
                dr = (1.0 - fr) * cwps[idx_w][1] + fr * cwps[idx_w + 1][1]
                tpr = (1.0 - fr) * ctps[idx_w] + fr * ctps[idx_w + 1]
                dip_a = min(1.0, (rstep + 1) / 48.0)
                tgt[1] = 0.90 * dip_a
                tgt[2] = 0.06 * dip_a
                tgt[3] = -1.32 * dip_a
                if rstep < 56:
                    tgt[BEAK_AXIS] = bk_hold
                else:
                    b = min(1.0, (rstep - 55) / 14.0)
                    tgt[BEAK_AXIS] = bk_hold * (1.0 - b) + (-0.50) * b
                qw, qx, qy, qz = w.data.qpos[3:7]
                pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
                pv = float(w.data.qvel[4])
                bal = _sole_com_ankle_fb(w, sole_v, d_ref=dr, gain=0.55, max_corr=0.10)
                bal = float(np.clip(bal - 0.45 * (pitch - tpr) - 0.06 * pv, -0.14, 0.14))
                tgt[10] = float(np.clip(tgt[10] + bal, lo_b[10] + 1e-4, hi_b[10] - 1e-4))
                tgt[16] = float(np.clip(-tgt[10], lo_b[16] + 1e-4, hi_b[16] - 1e-4))
                _record_step(tracker, w, zxy, tgt, in_stand=False, weight=1.15)
                if float(w.data.xmat[w.cargo.torso, 8]) < 0.72:
                    break
            for rstep in range(28):
                a = (rstep + 1) / 28.0
                sv = (1.0 - a) * (len(cwps) - 1)
                idx_w = min(len(cwps) - 2, int(sv))
                fr = sv - idx_w
                tgt = ((1.0 - fr) * cwps[idx_w][0] + fr * cwps[idx_w + 1][0]).copy()
                dr = (1.0 - fr) * cwps[idx_w][1] + fr * cwps[idx_w + 1][1]
                tpr = (1.0 - fr) * ctps[idx_w] + fr * ctps[idx_w + 1]
                tgt[1] = 0.90 * (1.0 - a)
                tgt[2] = 0.06 * (1.0 - a)
                tgt[3] = -1.32 * (1.0 - a)
                tgt[BEAK_AXIS] = -0.50 * (1.0 - a)
                qw, qx, qy, qz = w.data.qpos[3:7]
                pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
                pv = float(w.data.qvel[4])
                bal = _sole_com_ankle_fb(w, sole_v, d_ref=dr, gain=0.55, max_corr=0.10)
                bal = float(np.clip(bal - 0.45 * (pitch - tpr) - 0.06 * pv, -0.14, 0.14))
                tgt[10] = float(np.clip(tgt[10] + bal, lo_b[10] + 1e-4, hi_b[10] - 1e-4))
                tgt[16] = float(np.clip(-tgt[10], lo_b[16] + 1e-4, hi_b[16] - 1e-4))
                _record_step(tracker, w, zxy, tgt, in_stand=(rstep >= 16), weight=1.05)
            for _ in range(18):
                _record_step(tracker, w, zxy, w.spec.neutral.copy(), in_stand=True, weight=1.0)
                if float(w.data.xmat[w.cargo.torso, 8]) < 0.72:
                    break

    # 4. Stream 4: Quiet STAND hold with random joint jitter
    for ep in range(n_st):
        w = _make_cf_world(kind="standard", pose=CargoPose(x=1.2, y=0.0), mass="light", hot=False)
        q0 = w.data.qpos.copy()
        jit = rng.uniform(-0.015, 0.015, size=N_JOINTS)
        jit[BEAK_AXIS] = 0.0
        q0[w.spec.qpos_adr] = np.clip(q0[w.spec.qpos_adr] + jit, w.spec.hard_ranges[:, 0] + 0.002, w.spec.hard_ranges[:, 1] - 0.002)
        w.reset(qpos=q0)
        tracker = _StudentObsTracker(w, action_map)
        tracker.reset(w.spec.neutral)
        for _ in range(55):
            _record_step(tracker, w, (1.2, 0.0), w.spec.neutral.copy(), in_stand=True, weight=0.9)

    obs_t = torch.from_numpy(np.stack(obs_list).astype(np.float32))
    raw_t = torch.from_numpy(np.stack(raw_list).astype(np.float32))
    wt_t = torch.tensor(wt_list, dtype=torch.float32)
    return obs_t, raw_t, wt_t


def train_bc_warmstart(
    output_dir: Path | str,
    *,
    num_envs: int = 3072,
    horizon: int = 48,
    epochs: int = 50,
    batch_size: int = 512,
    lr: float = 1e-3,
    init_std: float = 0.055,
    min_std: float = 0.05,
    max_std: float = 0.14,
    ppo_lr: float = 3e-4,
    ppo_updates: int = 500,
    seed: int = 17,
    device: str = "cuda:0",
    walk_dir: Path | str | None = None,
    dataset_scale: float = 1.0,
    critic_warmup_updates: int = 12,
    use_symmetry: bool = False,
    existing_task: PickupTask | None = None,
) -> Path:
    """Generate BC dataset, train V2 PPO actor weights, save bc_init.pt & bc_actor.onnx."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)

    # Reuse existing PickupTask when called from train.py to avoid duplicate MJWarp GPU allocation
    task = existing_task if existing_task is not None else PickupTask(num_envs=num_envs, device=str(dev), seed=seed)
    ag = float(task.action_map.action_gain)
    kb = float(task.action_map.knee_bend)
    walk_onnx, walk_json = resolve_walk_teacher(walk_dir)
    print(f"[BC] Generating CPU physics demonstrations using walk teacher: {walk_onnx}", flush=True)
    obs_cpu, raw_cpu, wt_cpu = generate_bc_dataset(walk_onnx, walk_json, seed=seed, action_gain=ag, knee_bend=kb, scale_factor=dataset_scale)
    print(f"[BC] Collected {obs_cpu.shape[0]} samples (obs={tuple(obs_cpu.shape)}, raw={tuple(raw_cpu.shape)})", flush=True)
    cfg = PPOConfig(
        total_updates=ppo_updates,
        horizon=horizon,
        seed=seed,
        device=str(dev),
        skill="pickup",
        phase_hz=0.0,
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        use_rnn=False,
        init_std=init_std,
        min_std=min_std,
        max_std=max_std,
        entropy_coef_start=0.0004,
        entropy_coef_end=0.0001,
        desired_kl=0.015,
        learning_rate=ppo_lr,
        gamma=0.994,
    )
    symmetry_cfg = (
        {
            "data_augmentation_func": pickup_symmetry_fn,
            "use_data_augmentation": True,
            "use_mirror_loss": False,
        }
        if use_symmetry
        else None
    )
    ppo = build_v2_ppo(task, cfg, task.observe(), symmetry_cfg=symmetry_cfg)

    obs_dev = obs_cpu.to(dev)
    raw_dev = raw_cpu.to(dev)
    wt_dev = wt_cpu.to(dev)

    # Fit obs_normalizer cleanly on the BC state distribution (mirror only if symmetry is enabled)
    with torch.no_grad():
        if use_symmetry:
            td_full = TensorDict({"actor": obs_dev}, batch_size=[obs_dev.shape[0]])
            mir_td, _ = pickup_symmetry_fn(task, td_full, raw_dev)
            assert mir_td is not None
            norm_src = mir_td["actor"]
        else:
            norm_src = obs_dev
        ppo.actor.obs_normalizer.train()
        for start in range(0, norm_src.shape[0], 4096):
            ppo.actor.obs_normalizer.update(norm_src[start : start + 4096])
        ppo.actor.obs_normalizer.eval()
        # Lock actor obs_normalizer against 8.5x rollout distribution drift during early PPO updates
        if hasattr(ppo.actor.obs_normalizer, "count"):
            ppo.actor.obs_normalizer.count.fill_(1_000_000_000)

    j_weights = torch.tensor(
        [0.8, 1.5, 1.0, 1.5, 0.8, 2.2, 0.9, 0.9, 1.3, 1.3, 1.4, 0.9, 0.9, 0.9, 1.3, 1.3, 1.4, 0.9],
        device=dev,
        dtype=torch.float32,
    )

    actor_params = list(ppo.actor.mlp.parameters())
    # Persistent optimizer across BC + DAgger avoids 1st-step AdamW v=0 weight perturbation spike
    opt = torch.optim.AdamW(actor_params, lr=lr, weight_decay=1e-5)

    cpu_rng = torch.Generator(device="cpu").manual_seed(int(seed))

    def _run_bc_epochs(n_ep: int, obs_x: torch.Tensor, raw_y: torch.Tensor, wt_w: torch.Tensor, lr_hi: float, lr_lo: float, tag: str) -> None:
        for grp in opt.param_groups:
            grp["lr"] = lr_hi
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep), eta_min=lr_lo)
        n_samp = obs_x.shape[0]
        ppo.actor.train()
        for ep in range(1, n_ep + 1):
            perm = torch.randperm(n_samp, generator=cpu_rng).to(dev)
            tot_loss = 0.0
            n_batches = 0
            for s_idx in range(0, n_samp, batch_size):
                b = perm[s_idx : s_idx + batch_size]
                ob_b = obs_x[b]
                rw_b = raw_y[b]
                w_b = wt_w[b].unsqueeze(-1)
                if use_symmetry:
                    td_b = TensorDict({"actor": ob_b}, batch_size=[ob_b.shape[0]])
                    mir_obs, mir_act = pickup_symmetry_fn(task, td_b, rw_b)
                    assert mir_obs is not None and mir_act is not None
                    batch_obs = mir_obs["actor"]
                    batch_act = mir_act
                    w_pair = torch.cat((w_b, w_b), dim=0)
                else:
                    batch_obs = ob_b
                    batch_act = rw_b
                    w_pair = w_b

                norm_x = ppo.actor.obs_normalizer(batch_obs)
                pred = ppo.actor.mlp(norm_x)
                err = (pred - batch_act) * j_weights
                loss = (w_pair * (F.smooth_l1_loss(pred, batch_act, reduction="none") * j_weights + 0.5 * err.pow(2))).mean()

                if use_symmetry:
                    half = pred.shape[0] // 2
                    pred_orig = pred[:half]
                    pred_mir = pred[half:]
                    _, mir_of_orig = pickup_symmetry_fn(task, None, pred_orig)
                    assert mir_of_orig is not None
                    loss = loss + 0.20 * F.mse_loss(pred_mir, mir_of_orig[half:])

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_params, 2.0)
                opt.step()
                tot_loss += float(loss.item())
                n_batches += 1
            sched.step()
            if ep in (1, 10, 20, n_ep) or ep % 15 == 0:
                with torch.no_grad():
                    p_eval = ppo.actor.mlp(ppo.actor.obs_normalizer(obs_x))
                    mae = float((p_eval - raw_y).abs().mean().item())
                    beak_mae = float((p_eval[:, BEAK_AXIS] - raw_y[:, BEAK_AXIS]).abs().mean().item())
                print(f"[{tag}] epoch={ep:2d}/{n_ep} loss={tot_loss/max(1,n_batches):.5f} raw_mae={mae:.4f} beak_mae={beak_mae:.4f}", flush=True)

    n = obs_dev.shape[0]
    n_bc_epochs = max(40, min(60, int(round(epochs / max(0.4, dataset_scale)))))
    _run_bc_epochs(n_bc_epochs, obs_dev, raw_dev, wt_dev, max(lr, 1.4e-3), lr * 0.08, "BC")

    # 1-round closed-loop DAgger refinement (grasp+standup, walk_approach balance, stand->squat descent)
    banks = _build_seed_banks()
    sq_q = banks["squat_robot_qpos"].copy()
    tgt_sq = banks["squat_robot_tgt"].copy()
    mid_tgt = banks["mid_squat_tgt"].copy()
    px, py = banks["squat_pad_xy"]
    w_ref = _make_cf_world("standard", "light", hot=False)
    amap_cpu = make_pickup_action_map(w_ref.spec, action_gain=float(task.action_map.action_gain), knee_bend=float(task.action_map.knee_bend))
    lo_b, hi_b = w_ref.spec.command_ranges.T
    l_sole = w_ref.model.geom("left_flat_rounded_sole").id
    ms = int(w_ref.model.geom_dataid[l_sole])
    sa = int(w_ref.model.mesh_vertadr[ms])
    sole_v = w_ref.model.mesh_vert[sa : sa + int(w_ref.model.mesh_vertnum[ms])].copy()
    wps = _build_descent_waypoints(w_ref, tgt_sq, sole_v)
    descent_cargo_r = 0.0483 + float(banks["squat_foot_dist"])
    dg_obs: list[np.ndarray] = []
    dg_raw: list[np.ndarray] = []
    n_dg_eps = max(72, int(round(72 * dataset_scale)))
    rng_dg = np.random.default_rng(seed + 777)
    ppo.actor.eval()
    standoff_r_dg = float(banks["squat_foot_dist"]) + 0.015
    for ep in range(n_dg_eps):
        mode_k = ep % 4  # 0: noisy grasp+standup, 1: walk_approach (+/-y, y=0, close), 2: noisy descent, 3: carry_walk (+/-y, y=0)
        sub_idx = ep // 4
        kind = KINDS[sub_idx % 3]
        ki = KINDS.index(kind)
        mass = "heavy" if ((sub_idx // 3) % 2 == 1) else "light"
        dg_pockets = {
            "standard": [(0.026, 0.0, 0.0), (0.032, 0.0, 0.0), (0.039, 0.0, 0.0)],
            "blue": [(0.0228, 0.0, 0.0), (0.0236, 0.0, 0.0), (0.0244, 0.0, 0.0)],
            "red": [(0.025, 0.0, 0.0), (0.026, 0.0, 0.0), (0.027, 0.0, 0.0)],
        }[kind]
        dx, dy_p, yaw_p = dg_pockets[(sub_idx // 6) % 3]
        zxy_dg = (1.15, 0.0)
        if mode_k == 0:
            pose = CargoPose(x=float(px + dx), y=float(py + dy_p), yaw=yaw_p)
        elif mode_k == 1:
            d_o = (0.30, 0.35, 0.42, 0.56, 0.88)[sub_idx % 5]
            lat_o = (-0.14, -0.05, 0.0, 0.05, 0.14)[(sub_idx // 2) % 5]
            pose = CargoPose(x=d_o, y=lat_o, yaw=0.0)
        elif mode_k == 2:
            dx_dg = (0.045, 0.060)[sub_idx % 2]
            pose = CargoPose(x=float(descent_cargo_r + dx_dg), y=0.0, yaw=0.0)
        else:
            d_z = (0.80, 0.98, 1.16, 1.32)[sub_idx % 4]
            lat_z = (-0.22, -0.08, 0.0, 0.08, 0.22)[(sub_idx // 2) % 5]
            zxy_dg = (d_z, lat_z)
            pose = CargoPose(x=float(d_z), y=float(lat_z), yaw=0.0)
        wd = _make_cf_world(kind=kind, mass=mass, pose=pose, hot=False)
        q0 = wd.data.qpos.copy()
        tr = _StudentObsTracker(wd, amap_cpu)
        if mode_k == 0:
            q0[:27] = sq_q[:27]
            q0[wd.spec.qpos_adr[BEAK_AXIS]] = -0.62
            wd.reset(qpos=q0)
            t0 = tgt_sq.copy()
            t0[BEAK_AXIS] = -0.62
            tr.reset(t0)
        elif mode_k == 1:
            wd.reset(qpos=q0)
            tr.reset(wd.spec.neutral)
        elif mode_k == 2:
            q0[wd.spec.qpos_adr[BEAK_AXIS]] = -0.62
            wd.reset(qpos=q0)
            st_open = wd.spec.neutral.copy()
            st_open[BEAK_AXIS] = -0.62
            tr.reset(st_open)
        else:
            q0 = banks["stand_grasped_qpos"][ki].copy()
            wd.reset(qpos=q0)
            tr.reset(banks["stand_grasped_tgt"][ki].copy())
        walk_actor = _WalkTeacherActor(wd, walk_onnx, walk_json) if mode_k in (1, 3) else None
        if walk_actor is not None:
            walk_actor.reset()
        pq = None
        n_steps = 81 if mode_k == 0 else (96 if mode_k == 1 else (66 if mode_k == 2 else 85))
        bk_hold_dg = -0.055 if kind == "blue" else -0.020
        arr_dg_cnt = 0
        noisy_roll = (sub_idx % 4 != 0) if mode_k == 0 else (sub_idx % 2 == 1)
        ep_dg_obs: list[np.ndarray] = []
        ep_dg_raw: list[np.ndarray] = []
        dg_max_forb = 0.0
        for t in range(n_steps):
            obs_vec = tr.build_obs(zxy_dg, in_stand=False)
            with torch.no_grad():
                ob_t = torch.from_numpy(obs_vec).unsqueeze(0).to(dev)
                raw_pred = ppo.actor.mlp(ppo.actor.obs_normalizer(ob_t)).squeeze(0).detach().cpu().numpy()
            if noisy_roll and mode_k in (0, 1, 2):
                sig = min(0.055, init_std) if mode_k == 0 else (0.035 if mode_k == 1 else min(0.045, init_std))
                raw_pert = np.clip(raw_pred + rng_dg.normal(0.0, sig, size=N_JOINTS), -1.0, 1.0).astype(np.float32)
            else:
                raw_pert = raw_pred
            app_pred = amap_cpu(torch.from_numpy(raw_pert).unsqueeze(0), torch.from_numpy(obs_vec).unsqueeze(0)).squeeze(0).numpy()
            if mode_k == 0:
                tgt, pq = _teacher_2u_target(wd, t, kind, tgt_sq, mid_tgt, sole_v, lo_b, hi_b, pq)
                mix_a = 0.45
            elif mode_k == 1:
                assert walk_actor is not None
                tgt_xy = np.array([pose.x, pose.y], dtype=np.float64)
                wcmd, arrived = _closed_loop_walk_cmd(wd, tgt_xy, standoff_r_dg + 0.01)
                arr_dg_cnt = arr_dg_cnt + 1 if arrived else 0
                if arr_dg_cnt >= 10:
                    break
                tgt = walk_actor(_walk_cmd_vec("stand") if arrived else wcmd).copy()
                tgt[BEAK_AXIS] = 0.0
                mix_a = 0.70
            elif mode_k == 2:
                tgt = _teacher_2d_stand_target(wd, t, kind, wps, sole_v, lo_b, hi_b, n_desc=78, state_sync=True)
                mix_a = 0.30
            else:
                assert walk_actor is not None
                z_arr_dg = np.array(zxy_dg, dtype=np.float64)
                if float(np.linalg.norm(z_arr_dg - _foot_mid_xy(wd))) <= 0.38:
                    break
                wcmd, arrived = _closed_loop_walk_cmd(wd, z_arr_dg, stop_dist=0.34, tol_dist=0.04, tol_lat=0.04)
                tgt = walk_actor(_walk_cmd_vec("stand") if arrived else wcmd).copy()
                tgt[BEAK_AXIS] = bk_hold_dg
                mix_a = 0.55
            raw_corr, app_corr = _invert_raw_action(amap_cpu, tgt, tr.prev_target, in_transport=True)
            ep_dg_obs.append(obs_vec)
            ep_dg_raw.append(raw_corr)
            step_tgt = mix_a * app_pred + (1.0 - mix_a) * app_corr
            wd.step(step_tgt)
            tr.push_step(step_tgt)
            dg_max_forb = max(dg_max_forb, _max_floor_forb_cpu(wd))
            if dg_max_forb > 0.45 or float(wd.data.xmat[wd.cargo.torso, 8]) < (0.62 if mode_k == 2 else 0.64):
                break
            if mode_k == 2 and float(wd.data.qpos[wd.spec.qpos_adr[BEAK_AXIS]]) > -0.30:
                break
            if mode_k == 3 and (float(wd.cargo.clearance(wd.model, wd.data)) < 0.25 or float(wd.data.qpos[wd.spec.qpos_adr[BEAK_AXIS]]) < -0.22):
                break
        if ep_dg_obs and dg_max_forb <= 0.45 and float(wd.data.xmat[wd.cargo.torso, 8]) >= (0.64 if mode_k == 2 else 0.78):
            dg_obs.extend(ep_dg_obs)
            dg_raw.extend(ep_dg_raw)

    if dg_obs:
        dg_wt_val = min(4.0, max(1.5, 0.28 * float(wt_dev.sum().item()) / max(1.0, float(len(dg_obs)))))
        obs_dg = torch.cat((obs_dev, torch.from_numpy(np.stack(dg_obs).astype(np.float32)).to(dev)), dim=0)
        raw_dg = torch.cat((raw_dev, torch.from_numpy(np.stack(dg_raw).astype(np.float32)).to(dev)), dim=0)
        wt_dg = torch.cat((wt_dev, torch.full((len(dg_obs),), dg_wt_val, dtype=torch.float32, device=dev)), dim=0)
        print(f"[DAgger] Added {len(dg_obs)} corrective samples (wt={dg_wt_val:.2f}) -> total {obs_dg.shape[0]}", flush=True)
        n_dg_epochs = max(12, min(22, int(round(20 * 0.6 / max(0.4, dataset_scale)))))
        _run_bc_epochs(n_dg_epochs, obs_dg, raw_dg, wt_dg, lr * 0.22, lr * 0.03, "DAgger")
        n = int(obs_dg.shape[0])

    # Reset Gaussian exploration std cleanly around trained mean
    with torch.no_grad():
        dist = ppo.actor.distribution
        if hasattr(dist, "log_std_param"):
            dist.log_std_param.data.fill_(math.log(init_std))
        elif hasattr(dist, "std_param"):
            dist.std_param.data.fill_(init_std)

    # Critic-only warmup calibrated at actual exploration std so V0 matches u=1 returns without normalizer drift
    if critic_warmup_updates > 0 and dev.type == "cuda":
        import copy

        saved_actor = copy.deepcopy(ppo.actor.state_dict())
        with torch.no_grad():
            dist = ppo.actor.distribution
            if hasattr(dist, "log_std_param"):
                dist.log_std_param.data.fill_(math.log(init_std))
            elif hasattr(dist, "std_param"):
                dist.std_param.data.fill_(init_std)
        for p_a in ppo.actor.parameters():
            p_a.requires_grad_(False)
        ppo.actor.eval()
        ppo.critic.train()
        orig_clip_v = getattr(ppo, "use_clipped_value_loss", True)
        if hasattr(ppo, "use_clipped_value_loss"):
            ppo.use_clipped_value_loss = False
        ppo.learning_rate = max(float(ppo_lr), 8e-4)
        ppo.entropy_coef = 0.0
        obs_w = task.observe()
        for w_ep in range(1, critic_warmup_updates + 1):
            if w_ep == max(2, critic_warmup_updates // 2):
                task.reset(torch.ones((task.num_envs,), device=dev, dtype=torch.bool))
                obs_w = task.observe()
            with torch.no_grad():
                for _ in range(horizon):
                    act_w = ppo.act(obs_w)
                    obs_w, term_w, rew_w, done_w, tout_w, _ = task.step(act_w)
                    boot_w = ppo.critic(term_w).squeeze(-1)
                    ppo.process_env_step(obs_w, rew_w + ppo.gamma * boot_w * tout_w, done_w, {})
                ppo.compute_returns(obs_w)
            w_loss = ppo.update()
            if w_ep in (1, critic_warmup_updates):
                print(f"[CriticWarmup] ep={w_ep:2d}/{critic_warmup_updates} vloss={float(w_loss.get('value', 0.0)):.3f}", flush=True)
        if hasattr(ppo, "use_clipped_value_loss"):
            ppo.use_clipped_value_loss = orig_clip_v
        ppo.actor.load_state_dict(saved_actor)
        with torch.no_grad():
            dist = ppo.actor.distribution
            if hasattr(dist, "log_std_param"):
                dist.log_std_param.data.fill_(math.log(init_std))
            elif hasattr(dist, "std_param"):
                dist.std_param.data.fill_(init_std)
        for p_a in ppo.actor.parameters():
            p_a.requires_grad_(True)
        ppo.learning_rate = float(ppo_lr)
        ppo.entropy_coef = float(cfg.entropy_coef_start)
        task.reset(torch.ones((task.num_envs,), device=dev, dtype=torch.bool))

    bc_ckpt = out / "bc_init.pt"
    payload = {
        "update": 0,
        "transitions": 0,
        "ppo": ppo.save(),
        "task": None,
        "lr": float(ppo_lr),
        "entropy_coef": float(cfg.entropy_coef_start),
        "elapsed_seconds": 0.0,
        "config": asdict(cfg),
    }
    torch.save(payload, bc_ckpt)
    export_v2_onnx(
        ppo.actor,
        task.action_map,
        out / "bc_actor.onnx",
        obs_dev[:64],
        skill="pickup",
        phase_hz=0.0,
        metadata={"stage": "bc_warmstart", "samples": int(n)},
        receipt_path=out / "bc_policy.json",
        checkpoint_path=bc_ckpt,
        checkpoint_update=0,
    )
    print(f"[BC] Saved {bc_ckpt} and {out / 'bc_actor.onnx'}", flush=True)
    _verify_bc_actor_cpu(out / "bc_actor.onnx", action_gain=float(task.action_map.action_gain), knee_bend=float(task.action_map.knee_bend))
    return bc_ckpt


def _verify_bc_actor_cpu(onnx_path: Path, *, action_gain: float, knee_bend: float) -> None:
    """Quick 1-thread CPU closed-loop sanity check printed right after BC warmstart."""
    banks = _build_seed_banks()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    px, py = banks["squat_pad_xy"]
    descent_r = 0.0483 + float(banks["squat_foot_dist"])
    t_sq = banks["squat_robot_tgt"].copy()
    t_sq[BEAK_AXIS] = -0.62
    t_st = _make_cf_world("standard", "light", hot=False).spec.neutral.copy()
    t_st[BEAK_AXIS] = -0.62
    results: dict[str, tuple[float, float, float, float, float]] = {}
    for label, kind, pose, init_bk, n_s in [
        ("BC_WALK_APPROACH", "standard", CargoPose(x=1.05, y=0.14, yaw=0.0), 0.0, 100),
        ("BC_WALK_STRAIGHT", "standard", CargoPose(x=1.05, y=0.0, yaw=0.0), 0.0, 100),
        ("BC_WALK_CLOSE", "standard", CargoPose(x=0.35, y=0.0, yaw=0.0), 0.0, 70),
        ("BC_STAND_FAR", "standard", CargoPose(x=1.05, y=0.0, yaw=0.0), 0.0, 100),
        ("BC_STAND_DESCENT", "standard", CargoPose(x=descent_r + 0.025, y=0.0, yaw=0.0), -0.62, 100),
        ("BC_GRASP_STD_LT", "standard", CargoPose(x=float(px + 0.032), y=float(py), yaw=0.0), None, 95),
        ("BC_GRASP_STD", "standard", CargoPose(x=float(px + 0.032), y=float(py), yaw=0.0), None, 95),
        ("BC_GRASP_BLUE", "blue", CargoPose(x=float(px + 0.0245), y=float(py), yaw=0.0), None, 95),
        ("BC_GRASP_RED_LT", "red", CargoPose(x=float(px + 0.026), y=float(py), yaw=0.0), None, 95),
        ("BC_GRASP_RED", "red", CargoPose(x=float(px + 0.026), y=float(py), yaw=0.0), None, 95),
        ("BC_CARRY_WALK", "blue", None, "carry", 90),
        ("BC_CARRY_STRAIGHT", "standard", None, "carry", 90),
    ]:
        if init_bk == "carry":
            w = _make_cf_world(kind=kind, mass="heavy", hot=False)
            q0 = banks["stand_grasped_qpos"][KINDS.index(kind)].copy()
            init_tgt = banks["stand_grasped_tgt"][KINDS.index(kind)].copy()
        else:
            assert pose is not None
            w = _make_cf_world(kind=kind, mass=("light" if label.endswith("_LT") else "heavy"), pose=pose, hot=False)
            q0 = w.data.qpos.copy()
            if init_bk is None:
                q0[:27] = banks["squat_robot_qpos"][:27]
                q0[w.spec.qpos_adr[BEAK_AXIS]] = -0.62
                init_tgt = t_sq
            else:
                q0[w.spec.qpos_adr[BEAK_AXIS]] = init_bk
                init_tgt = t_st if init_bk < -0.1 else w.spec.neutral
        w.reset(qpos=q0)
        amap = make_pickup_action_map(w.spec, action_gain=action_gain, knee_bend=knee_bend)
        tr = _StudentObsTracker(w, amap)
        tr.reset(init_tgt)
        max_clr = 0.0
        dual_s = 0.0
        min_up = 1.0
        zone_check = (1.25, 0.14) if label == "BC_CARRY_WALK" else ((1.25, 0.0) if label == "BC_CARRY_STRAIGHT" else (1.15, 0.0))
        for _ in range(n_s):
            obs = tr.build_obs(zone_check)[None, :].astype(np.float32)
            tgt = sess.run(["targets"], {"obs": obs})[0][0]
            w.step(tgt)
            tr.push_step(tgt)
            uf, lf = _pad_forces_cpu(w)
            if min(uf, lf) >= 0.03:
                dual_s += 0.02
            max_clr = max(max_clr, float(w.cargo.clearance(w.model, w.data)))
            min_up = min(min_up, float(w.data.xmat[w.cargo.torso, 8]))
        up = float(w.data.xmat[w.cargo.torso, 8])
        bk = float(w.data.qpos[w.spec.qpos_adr[BEAK_AXIS]])
        end_clr = float(w.cargo.clearance(w.model, w.data))
        rx = float(w.data.qpos[0])
        results[label] = (min_up, dual_s, end_clr, up, rx)
        print(
            f"[BC-CHECK] {label:18s}: rx={rx:+.3f} ry={w.data.qpos[1]:+.3f} up={up:.3f} min_up={min_up:.3f} "
            f"bk={bk:+.2f} dual={dual_s:.2f}s max_clr={max_clr:.3f} end_clr={end_clr:.3f}",
            flush=True,
        )
    if (
        results["BC_WALK_APPROACH"][0] < 0.85
        or results["BC_WALK_APPROACH"][4] < 0.05
        or results["BC_WALK_STRAIGHT"][0] < 0.85
        or results["BC_WALK_STRAIGHT"][4] < 0.05
        or results["BC_WALK_CLOSE"][0] < 0.65
        or results["BC_WALK_CLOSE"][4] > -0.05
        or results["BC_STAND_FAR"][0] < 0.85
        or results["BC_STAND_DESCENT"][0] < 0.53
        or results["BC_STAND_DESCENT"][3] < 0.65
        or results["BC_CARRY_WALK"][0] < 0.85
        or results["BC_CARRY_WALK"][2] < 0.35
        or results["BC_CARRY_WALK"][4] < -0.10
        or results["BC_CARRY_STRAIGHT"][0] < 0.85
        or results["BC_CARRY_STRAIGHT"][2] < 0.35
    ):
        raise RuntimeError(f"[BC-CHECK] Upright/descent/walk stability failed: {results}")
    if results["BC_CARRY_WALK"][4] < 0.03 or results["BC_CARRY_STRAIGHT"][4] < 0.03:
        print(
            f"[BC-CHECK-WARN] Carry pre-PPO CPU rx < 0.03m (blue={results['BC_CARRY_WALK'][4]:+.3f}, std={results['BC_CARRY_STRAIGHT'][4]:+.3f}); GPU PPO STAGE_CARRY_PLACE will refine.",
            flush=True,
        )
    if (
        results["BC_GRASP_STD"][1] < 0.80
        or results["BC_GRASP_STD_LT"][1] < 0.80
        or results["BC_GRASP_BLUE"][1] < 0.80
    ):
        raise RuntimeError(f"[BC-CHECK] Core dual grasp warmstart failed: {results}")
    if min(results["BC_GRASP_STD"][0], results["BC_GRASP_STD_LT"][0], results["BC_GRASP_BLUE"][0]) < 0.60:
        raise RuntimeError(f"[BC-CHECK] Grasp+rise torso stability failed: {results}")
    if min(results["BC_GRASP_STD"][2], results["BC_GRASP_STD_LT"][2], results["BC_GRASP_BLUE"][2]) < 0.35:
        raise RuntimeError(f"[BC-CHECK] Grasp+rise carry clearance failed: {results}")
    if min(results["BC_GRASP_RED_LT"][0], results["BC_GRASP_RED"][0]) < 0.45:
        raise RuntimeError(f"[BC-CHECK] Red torso stability collapsed: {results}")
    if min(results["BC_GRASP_RED_LT"][1], results["BC_GRASP_RED"][1]) < 0.80:
        print(
            f"[BC-CHECK-WARN] Red pre-PPO CPU grasp dual < 0.80s (light={results['BC_GRASP_RED_LT'][1]:.2f}s, heavy={results['BC_GRASP_RED'][1]:.2f}s); GPU PPO STAGE_SQUAT_APPROACH will refine.",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=3072)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--init-std", type=float, default=0.055)
    p.add_argument("--ppo-lr", type=float, default=3e-4)
    p.add_argument("--ppo-updates", type=int, default=500)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--walk-dir", type=Path, default=None)
    p.add_argument("--dataset-scale", type=float, default=1.0)
    args = p.parse_args(argv)
    train_bc_warmstart(
        args.output_dir,
        num_envs=args.num_envs,
        horizon=args.horizon,
        epochs=args.epochs,
        init_std=args.init_std,
        ppo_lr=args.ppo_lr,
        ppo_updates=args.ppo_updates,
        seed=args.seed,
        device=args.device,
        walk_dir=args.walk_dir,
        dataset_scale=args.dataset_scale,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
