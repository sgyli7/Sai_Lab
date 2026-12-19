"""Behavior cloning + DAgger warmstart for Goose V3 458-D -> 18-D 100 Hz implicit-PD Pickup."""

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

from ...cargo import CargoPose, KINDS
from ...pickup import close_linkage, supported_torque
from ...policy import COMMAND_DIM, MODES
from ...qualification import CMD
from ..abi import (
    V3_BEAK_AXIS,
    V3_BEAK_CMD_IDX,
    V3_COMMAND_SLICE,
    V3_EXTERO_VALID_SLICE,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_SLICE,
    V3_HISTORY,
    V3_N_JOINTS,
    V3_NON_CYCLIC_CLOCK,
    V3_OBS_DIM,
    V3_POLICY_DT,
    export_v3_onnx,
    make_v3_observation,
    v3_artifacts_root,
    v3_proprio_frame,
)
from ..common.ppo_v3 import V3PPOConfig, build_v3_ppo
from .task import (
    TAB_LOCAL_OFFSETS,
    V3_PICKUP_ACTION_GAIN,
    V3_PICKUP_FLOOR_Z,
    V3_PICKUP_KNEE_BEND,
    V3_PICKUP_PHASE_HZ,
    V3_PICKUP_PRIVILEGED_DIM,
    V3_PICKUP_STANDOFF_OFFSET,
    build_pickup_seed_banks,
    compute_pickup_v3_command,
    make_v3_pickup_action_map,
)
from .world import V3CPUCargoWorld


class _WalkTeacherActor:
    """Lightweight CPU ORT runner for read-only V2 walk teacher inside V3 100 Hz CargoWorld."""

    def __init__(self, world: V3CPUCargoWorld, actor_path: Path, policy_json: Path) -> None:
        self.world = world
        receipt = json.loads(policy_json.read_text(encoding="utf-8"))
        self.phase_hz = float(receipt.get("phase_hz", 1.2))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(actor_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.prev = np.zeros(V3_N_JOINTS, dtype=np.float32)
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
        prev_masked[V3_BEAK_AXIS] = 0.0
        w, x, y, z = d.qpos[3:7].astype(np.float32)
        gravity = np.array(
            [2.0 * (w * y - x * z), -2.0 * (w * x + y * z), 2.0 * (x * x + y * y) - 1.0],
            dtype=np.float32,
        )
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
        self.phase = (self.phase + math.tau * self.phase_hz * V3_POLICY_DT) % math.tau
        obs = np.concatenate((self.history.ravel(), command_24, clock))[None, :].astype(np.float32)
        targets = self.session.run(["targets"], {"obs": obs})[0][0]
        lo, hi = s.command_ranges.astype(np.float32).T
        neutral = s.neutral.astype(np.float32)
        offset = targets - neutral
        span = np.maximum(np.where(offset < 0.0, neutral - lo, hi - neutral), 1e-8)
        self.prev = np.clip(offset / span, -1.0, 1.0)
        self.prev[V3_BEAK_AXIS] = 0.0
        return targets


def resolve_walk_teacher(explicit: Path | str | None = None) -> tuple[Path, Path]:
    """Locate read-only V2 locomotion walk teacher ONNX and policy.json across Win11 & WSL2."""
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
    v2_art = repo_root / "Bevy_Sim2Sim" / "artifacts" / "goose_v03r3_ppo_v2_20261211"
    candidates = (
        repo_root / "teacher_walk",
        v2_art / "walk" / "best_v5_03875",
        v2_art / "walk" / "stage2_terrain_v46",
        v2_art / "walk" / "stage1_stately_v8",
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


def invert_v3_raw_action(
    action_map: Any,
    target_rad: np.ndarray,
    prev_rad: np.ndarray,
    *,
    beak_enabled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert V3UnifiedTargets to find unclamped-domain raw action in [-1, 1] and feasible applied target."""
    gain = float(action_map.action_gain)
    center = action_map.center.detach().cpu().numpy()
    scale = action_map.scale.detach().cpu().numpy()
    lower = action_map.lower.detach().cpu().numpy()
    upper = action_map.upper.detach().cpu().numpy()

    desired = prev_rad + (target_rad - prev_rad) / gain
    raw = np.clip((desired - center) / scale, -1.0, 1.0).astype(np.float32)

    if beak_enabled:
        wished_b = np.clip(
            prev_rad[V3_BEAK_AXIS] + (target_rad[V3_BEAK_AXIS] - prev_rad[V3_BEAK_AXIS]) / gain,
            action_map.beak_min,
            action_map.beak_max,
        )
        raw[V3_BEAK_AXIS] = float(0.05 if wished_b >= -0.01 else np.clip(wished_b / scale[V3_BEAK_AXIS], -1.0, 0.0))
    else:
        raw[V3_BEAK_AXIS] = 0.0

    des_clamped = np.clip(center + scale * np.clip(raw, -1.0, 1.0), lower, upper)
    applied = prev_rad + gain * (des_clamped - prev_rad)
    if beak_enabled:
        wb = np.clip(scale[V3_BEAK_AXIS] * np.clip(raw[V3_BEAK_AXIS], -1.0, 1.0), action_map.beak_min, action_map.beak_max)
        applied[V3_BEAK_AXIS] = float(
            np.clip(prev_rad[V3_BEAK_AXIS] + gain * (wb - prev_rad[V3_BEAK_AXIS]), action_map.beak_min, action_map.beak_max)
        )
    else:
        applied[V3_BEAK_AXIS] = 0.0
    applied = np.clip(applied, lower, upper).astype(np.float32)
    return raw, applied


class _V3StudentObsTracker:
    """Tracks 4x64 proprio + 14-D V3 pickup command + 17x11 height scan on V3CPUCargoWorld."""

    def __init__(
        self,
        world: V3CPUCargoWorld,
        action_map: Any,
        *,
        standoff_r: float,
        phase_hz: float = V3_PICKUP_PHASE_HZ,
    ) -> None:
        self.world = world
        self.action_map = action_map
        self.standoff_r = float(standoff_r)
        self.phase_hz = float(phase_hz)
        self.qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
        self.qdadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
        self.neutral = torch.as_tensor(world.spec.neutral, dtype=torch.float32)
        self.tab_local = np.asarray(TAB_LOCAL_OFFSETS[KINDS.index(world.kind)], dtype=np.float32)
        self.dual_thresh = max(0.03, 0.08 * float(world.cargo.weight))
        self.history = torch.zeros((1, V3_HISTORY, V3_FRAME_DIM), dtype=torch.float32)
        self.prev_target = world.spec.neutral.copy().astype(np.float32)
        self.last_out: dict[str, Any] | None = None
        self.last_command = torch.zeros((1, 14), dtype=torch.float32)
        self.last_in_loco = False
        self.squat_committed = False
        self.release_committed = False
        self._last_pre_pick = False
        self._last_active_carry = False
        self._last_zone_xy = (1.2, 0.0)
        self.phase = 0.0

    def _cur_clock(self, in_loco: bool) -> torch.Tensor:
        if in_loco:
            return torch.tensor([[math.sin(self.phase), math.cos(self.phase)]], dtype=torch.float32)
        return torch.tensor([V3_NON_CYCLIC_CLOCK], dtype=torch.float32)

    def _foot_contact(self) -> torch.Tensor:
        if self.last_out is not None:
            return torch.as_tensor(self.last_out["foot_contact"], dtype=torch.float32).unsqueeze(0)
        return torch.ones((1, 2), dtype=torch.float32)

    def _dual_now(self) -> bool:
        if self.last_out is None:
            return False
        pf = np.asarray(self.last_out["pad_force_sub"], dtype=np.float64)
        pn = np.asarray(self.last_out["pad_normal_sub"], dtype=np.float64)
        n0, n1 = pn[:, 0], pn[:, 1]
        denom = np.maximum(np.linalg.norm(n0, axis=-1) * np.linalg.norm(n1, axis=-1), 1e-9)
        cos_opp = np.sum(n0 * n1, axis=-1) / denom
        return bool(np.any((np.min(pf, axis=-1) >= self.dual_thresh) & (cos_opp < -0.5)))

    def _command_now(
        self,
        zone_xy: tuple[float, float],
        *,
        picked_up: bool,
        place_done: bool,
        is_stand_only: bool,
    ) -> tuple[torch.Tensor, bool]:
        w = self.world
        d = w.data
        rmat = d.xmat[w.torso_id].reshape(3, 3)
        com_z = float(d.subtree_com[w.torso_id, 2])
        foot_mid = 0.5 * (d.xipos[w.feet_ids[0], :2] + d.xipos[w.feet_ids[1], :2])
        _, pad_tips = w._pad_positions()
        pad_tip_mid = pad_tips.mean(axis=0)
        cpos = d.xpos[w.cargo.body]
        ccom = d.xipos[w.cargo.body]
        crot = d.xmat[w.cargo.body].reshape(3, 3)
        tab_w = cpos + crot @ self.tab_local
        cclr = float(self.last_out["cargo_clearance"]) if self.last_out is not None else float(w.cargo.clearance(w.model, d))
        cgf = float(self.last_out["cargo_ground_force_sub"][-1]) if self.last_out is not None else float(w.cargo.weight)
        dual_now = self._dual_now()

        self._last_pre_pick = (not picked_up) and (not place_done) and (not is_stand_only)
        self._last_active_carry = picked_up and (not place_done) and (not is_stand_only)
        self._last_zone_xy = zone_xy
        cmd, in_loco_t = compute_pickup_v3_command(
            root_pos=torch.as_tensor(d.qpos[:3], dtype=torch.float32).unsqueeze(0),
            root_quat=torch.as_tensor(d.qpos[3:7], dtype=torch.float32).unsqueeze(0),
            torso_rot=torch.as_tensor(rmat, dtype=torch.float32).unsqueeze(0),
            torso_com_z=torch.tensor([com_z], dtype=torch.float32),
            foot_mid_xy=torch.as_tensor(foot_mid, dtype=torch.float32).unsqueeze(0),
            pad_tip_mid=torch.as_tensor(pad_tip_mid, dtype=torch.float32).unsqueeze(0),
            cargo_com=torch.as_tensor(ccom, dtype=torch.float32).unsqueeze(0),
            tab_world=torch.as_tensor(tab_w, dtype=torch.float32).unsqueeze(0),
            cargo_clr=torch.tensor([cclr], dtype=torch.float32),
            cargo_gf=torch.tensor([cgf], dtype=torch.float32),
            cargo_weight=torch.tensor([float(w.cargo.weight)], dtype=torch.float32),
            zone_xy=torch.tensor([[zone_xy[0], zone_xy[1]]], dtype=torch.float32),
            dual_now=torch.tensor([dual_now], dtype=torch.bool),
            picked_up=torch.tensor([picked_up], dtype=torch.bool),
            place_done=torch.tensor([place_done], dtype=torch.bool),
            is_stand_only=torch.tensor([is_stand_only], dtype=torch.bool),
            standoff_r=self.standoff_r,
            body_vel_norm=torch.tensor([float(np.linalg.norm(d.qvel[:2]))], dtype=torch.float32),
            squat_committed=torch.tensor([self.squat_committed], dtype=torch.bool),
            release_committed=torch.tensor([self.release_committed], dtype=torch.bool),
        )
        return cmd, bool(in_loco_t[0].item())

    def reset(
        self,
        init_target: np.ndarray | None = None,
        *,
        zone_xy: tuple[float, float] = (1.2, 0.0),
        picked_up: bool = False,
        place_done: bool = False,
        is_stand_only: bool = False,
        phase: float = 0.0,
    ) -> None:
        tgt = self.world.spec.neutral if init_target is None else init_target
        self.prev_target = np.asarray(tgt, dtype=np.float32).copy()
        self.last_out = None
        self.squat_committed = False
        self.release_committed = False
        self.phase = float(phase)
        cmd, in_loco = self._command_now(
            zone_xy, picked_up=picked_up, place_done=place_done, is_stand_only=is_stand_only
        )
        self.last_command = cmd
        self.last_in_loco = in_loco
        enc = self.action_map.encode(torch.from_numpy(self.prev_target).unsqueeze(0))
        frame = v3_proprio_frame(
            torch.as_tensor(self.world.data.qpos[:27], dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(self.world.data.qvel[:26], dtype=torch.float32).unsqueeze(0),
            enc,
            self.qadr,
            self.qdadr,
            self.neutral,
            gait_clock=self._cur_clock(in_loco),
            foot_contact=self._foot_contact(),
        )
        self.history = frame.unsqueeze(1).expand(-1, V3_HISTORY, -1).clone()

    def build_obs(
        self,
        zone_xy: tuple[float, float],
        *,
        picked_up: bool = False,
        place_done: bool = False,
        is_stand_only: bool = False,
        blind: bool = False,
    ) -> tuple[np.ndarray, bool]:
        cmd, in_loco = self._command_now(
            zone_xy, picked_up=picked_up, place_done=place_done, is_stand_only=is_stand_only
        )
        self.last_command = cmd
        self.last_in_loco = in_loco
        beak_enabled = abs(float(cmd[0, V3_BEAK_CMD_IDX].item())) > 1e-6
        if blind:
            extero = torch.zeros((1, 1), dtype=torch.float32)
            scan = torch.zeros((1, V3_HEIGHT_SCAN_DIM), dtype=torch.float32)
        else:
            extero = torch.ones((1, 1), dtype=torch.float32)
            scan = torch.from_numpy(self.world.query_height_scan(extero_valid=1.0)).unsqueeze(0)
        obs = make_v3_observation(self.history, cmd, extero_valid=extero, height_scan=scan)
        return obs.squeeze(0).numpy().astype(np.float32), beak_enabled

    def push_step(self, applied_target: np.ndarray, step_out: dict[str, Any]) -> None:
        self.prev_target = np.asarray(applied_target, dtype=np.float32).copy()
        self.last_out = step_out
        d = self.world.data
        foot_mid_p = 0.5 * (d.xipos[self.world.feet_ids[0], :2] + d.xipos[self.world.feet_ids[1], :2])
        d_foot_p = float(np.linalg.norm(d.xipos[self.world.cargo.body, :2] - foot_mid_p))
        if self._last_pre_pick and (self.standoff_r - 0.10 <= d_foot_p <= self.standoff_r + 0.16):
            if self.squat_committed or abs(float(self.last_command[0, V3_BEAK_CMD_IDX].item())) > 1e-6:
                self.squat_committed = True
        else:
            self.squat_committed = False
        d_zone_p = float(np.linalg.norm(d.xipos[self.world.cargo.body, :2] - np.asarray(self._last_zone_xy)))
        if self._last_active_carry and d_zone_p <= 0.19:
            if self.release_committed or d_zone_p <= 0.11:
                self.release_committed = True
        else:
            self.release_committed = False
        if self.last_in_loco:
            self.phase = (self.phase + math.tau * self.phase_hz * V3_POLICY_DT) % math.tau
        enc = self.action_map.encode(torch.from_numpy(self.prev_target).unsqueeze(0))
        frame = v3_proprio_frame(
            torch.as_tensor(self.world.data.qpos[:27], dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(self.world.data.qvel[:26], dtype=torch.float32).unsqueeze(0),
            enc,
            self.qadr,
            self.qdadr,
            self.neutral,
            gait_clock=self._cur_clock(self.last_in_loco),
            foot_contact=self._foot_contact(),
        )
        self.history = torch.cat((self.history[:, 1:], frame[:, None]), dim=1)


def _foot_mid_xy(world: V3CPUCargoWorld) -> np.ndarray:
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
    world: V3CPUCargoWorld,
    target_xy: np.ndarray,
    stop_dist: float,
    *,
    tol_dist: float = 0.045,
    tol_lat: float = 0.045,
    tol_yaw: float = 0.22,
) -> tuple[np.ndarray, bool]:
    """Steer V2 walk teacher toward target_xy maintaining stop_dist standoff ahead of torso."""
    rm = world.data.xmat[world.torso_id].reshape(3, 3)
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
        vx = float(np.clip(1.25 * dist_err, -0.28, 0.36))
        if dist_err < -tol_dist:
            vx = min(vx, -0.18)
        elif dist_err > tol_dist:
            vx = max(vx, 0.18)
    else:
        vx = float(np.clip(0.18 * dist_err, -0.08, 0.14))
    vy = float(np.clip(0.9 * dy_b, -0.18, 0.18))
    return _walk_cmd_vec("velocity", vx, vy, wz), False


def _pad_forces_cpu(out: dict[str, Any]) -> tuple[float, float]:
    pf = np.asarray(out["pad_force_sub"], dtype=np.float64)[-1]
    return float(pf[0]), float(pf[1])


def _com_fwd_rel(world: V3CPUCargoWorld, sole_verts: np.ndarray) -> tuple[float, float]:
    r_mat = world.data.xmat[world.torso_id].reshape(3, 3)
    fx, fy = float(r_mat[0, 0]), float(r_mat[1, 0])
    fn = math.hypot(fx, fy)
    fwd = np.array([fx / fn, fy / fn], dtype=np.float64) if fn > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
    l_sole = world.model.geom("left_flat_rounded_sole").id
    r_sole = world.model.geom("right_flat_rounded_sole").id
    sw_l = sole_verts @ world.data.geom_xmat[l_sole].reshape(3, 3).T + world.data.geom_xpos[l_sole]
    sw_r = sole_verts @ world.data.geom_xmat[r_sole].reshape(3, 3).T + world.data.geom_xpos[r_sole]
    sole_f = np.concatenate((sw_l[:, :2], sw_r[:, :2]), axis=0) @ fwd
    foot_f = 0.5 * float(sole_f.min() + sole_f.max())
    com_f = float(world.data.subtree_com[world.torso_id, :2] @ fwd)
    vf = float(world.data.qvel[:2] @ fwd)
    return com_f - foot_f, vf


def _sole_com_ankle_fb(
    world: V3CPUCargoWorld,
    sole_verts: np.ndarray,
    *,
    d_ref: float = -0.035,
    gain: float = 0.50,
    max_corr: float = 0.06,
) -> float:
    cf, vf = _com_fwd_rel(world, sole_verts)
    corr = -gain * (1.4 * (cf - d_ref) + 0.16 * vf)
    return float(np.clip(corr, -max_corr, max_corr))


def _kind_grasp_params(kind: str) -> tuple[float, float, float, float, float, float, int]:
    # (np_dip_stream2d, ap_d, delta_b, bk_cap, np_d_2u, hp_d_2u, t_pre)
    if kind == "blue":
        return (-0.002, 0.016, 0.11, -0.048, -0.010, 0.010, 4)
    if kind == "red":
        return (-0.002, 0.016, 0.14, -0.045, -0.010, 0.010, 4)
    return (-0.002, 0.016, 0.11, -0.048, -0.010, 0.010, 4)


def _kind_grasp_dx_range(kind: str) -> tuple[float, float]:
    if kind == "blue":
        return (0.02148, 0.02154)
    if kind == "red":
        return (0.0260, 0.0262)
    return (0.0285, 0.0320)


def _build_descent_waypoints(
    ref_world: V3CPUCargoWorld,
    tgt_sq: np.ndarray,
) -> list[tuple[np.ndarray, float]]:
    m = ref_world.model
    d = mujoco.MjData(m)
    lo_b, hi_b = ref_world.spec.command_ranges.T

    def _solve_wp(np_tgt: float, hp_tgt: float, x_init: list[float]) -> np.ndarray:
        hp, kp, ap = x_init
        tp = hp + kp + ap
        d.qpos[:] = m.qpos0
        d.qvel[:] = 0.0
        d.qpos[3:7] = [math.cos(0.5 * tp), 0.0, math.sin(0.5 * tp), 0.0]
        q18 = ref_world.spec.neutral.copy()
        q18[1], q18[3], q18[V3_BEAK_AXIS] = np_tgt, hp_tgt, -0.62
        q18[8], q18[9], q18[10] = hp, kp, ap
        q18[14], q18[15], q18[16] = -hp, -kp, -ap
        d.qpos[ref_world.spec.qpos_adr] = q18
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        q = d.qpos.copy()
        close_linkage(m, q)
        q[27:30] = [1.5, 0.0, 0.01]
        ref_world.reset(qpos=q)
        t18 = np.clip(q[ref_world.spec.qpos_adr] + supported_torque(ref_world) / ref_world.drive.kp, lo_b, hi_b)
        t18[V3_BEAK_AXIS] = -0.62
        return t18.astype(np.float32)

    tgt_sq_safe = tgt_sq.copy()
    tgt_sq_safe[1] -= 0.002
    t_st = ref_world.spec.neutral.copy()
    t_st[V3_BEAK_AXIS] = 0.0
    return [
        (t_st.astype(np.float32), 0.010),
        (_solve_wp(0.05, -0.15, [-0.37279789836110044, 0.8000000000000023, -0.20720210163890387]), 0.010),
        (_solve_wp(0.25, -0.55, [-0.7674442052730912, 1.450000000000001, -0.2325557947269109]), 0.022),
        (_solve_wp(0.50, -1.05, [-1.2022739955577513, 1.82, 0.022273995557751353]), 0.048),
        (tgt_sq_safe.astype(np.float32), 0.070),
    ]


def _teacher_2u_target(
    world: V3CPUCargoWorld,
    t: int,
    kind: str,
    tgt_sq: np.ndarray,
    mid_tgt: np.ndarray,
    sole_v: np.ndarray,
    lo_b: np.ndarray,
    hi_b: np.ndarray,
    pinched_q: float | None,
    last_out: dict[str, Any] | None,
) -> tuple[np.ndarray, float | None]:
    _, ap_d, delta_b, bk_cap, np_d, hp_d, t_pre = _kind_grasp_params(kind)
    t_pinch_end = 21
    qb = float(world.data.qpos[world.spec.qpos_adr[V3_BEAK_AXIS]])
    uf, lf = _pad_forces_cpu(last_out) if last_out is not None else (0.0, 0.0)
    if t < t_pinch_end:
        if t < t_pre:
            bk_t = (-0.538, -0.475, -0.435, -0.415)[t] if t_pre == 4 else (-0.62 + (-0.45 - (-0.62)) * ((t + 1) / float(t_pre)))
        else:
            a_c = min(1.0, (t - t_pre + 1) / float(19 - t_pre))
            s_c = a_c * a_c * (3.0 - 2.0 * a_c)
            bk_start = -0.415 if t_pre == 4 else -0.45
            bk_t = bk_start * (1.0 - s_c) + (-0.055) * s_c
        tgt = tgt_sq.copy()
        tgt[1] = float(np.clip(tgt_sq[1] + np_d, lo_b[1] + 1e-4, hi_b[1] - 1e-4))
        tgt[2] = float(np.clip(tgt_sq[2] + 0.020, lo_b[2] + 1e-4, hi_b[2] - 1e-4))
        tgt[3] = float(np.clip(tgt_sq[3] + hp_d, lo_b[3] + 1e-4, hi_b[3] - 1e-4))
        w_t = max(0.0, 1.0 - t / 12.0)
        tgt[8] = float(np.clip(tgt[8] - 0.012 * w_t, lo_b[8] + 1e-4, hi_b[8] - 1e-4))
        tgt[14] = float(np.clip(tgt[14] + 0.012 * w_t, lo_b[14] + 1e-4, hi_b[14] - 1e-4))
        tgt[9] = float(np.clip(tgt[9] + 0.008 * w_t, lo_b[9] + 0.045, hi_b[9] - 0.055))
        tgt[15] = float(np.clip(tgt[15] - 0.008 * w_t, lo_b[15] + 0.055, hi_b[15] - 0.045))
        thresh_f = 2.0
        min_pinch_t = 15
        if pinched_q is None and min(uf, lf) >= thresh_f and t >= min_pinch_t:
            pinched_q = max(qb, -0.14) if kind == "blue" else qb
        if pinched_q is not None:
            bk_t = min(bk_t, pinched_q + 0.18)
        tgt[V3_BEAK_AXIS] = bk_t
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
        hp_end = -0.22 if kind == "blue" else -0.08
        tgt[3] = float(np.clip((tgt_sq[3] + hp_d) * (1.0 - s_b**3) + hp_end * (s_b**3), lo_b[3] + 1e-4, hi_b[3] - 1e-4))
        pq_ref = pinched_q if pinched_q is not None else qb
        db = 0.20 if pq_ref < -0.40 else delta_b
        tgt[V3_BEAK_AXIS] = min(bk_cap, max(pq_ref, qb) + db)
        d_ref = (1.0 - s_b) * 0.040 + s_b * 0.004
        ap_term = ap_d * (1.0 - s_b)
        bal = _sole_com_ankle_fb(world, sole_v, d_ref=d_ref, gain=0.62, max_corr=0.10)
        k_margin = 0.045 if t >= 55 else 0.025
        tgt[9] = float(np.clip(tgt[9], lo_b[9] + k_margin, hi_b[9] - 0.055))
        tgt[15] = float(np.clip(tgt[15], lo_b[15] + 0.055, hi_b[15] - k_margin))
        tgt[10] = float(np.clip(tgt[10] + bal + ap_term, lo_b[10] + 1e-4, hi_b[10] - 1e-4))
        tgt[16] = float(np.clip(-tgt[10], lo_b[16] + 1e-4, hi_b[16] - 1e-4))
        return tgt, pinched_q
    bal = _sole_com_ankle_fb(world, sole_v, d_ref=d_ref, gain=0.50)
    tgt[9] = float(np.clip(tgt[9], lo_b[9] + 0.045, hi_b[9] - 0.055))
    tgt[15] = float(np.clip(tgt[15], lo_b[15] + 0.055, hi_b[15] - 0.045))
    tgt[10] = float(np.clip(tgt[10] + bal + ap_term, lo_b[10] + 1e-4, hi_b[10] - 1e-4))
    tgt[16] = float(np.clip(-tgt[10], lo_b[16] + 1e-4, hi_b[16] - 1e-4))
    return tgt, pinched_q


def _teacher_2d_stand_target(
    world: V3CPUCargoWorld,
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
    np_d, ap_d, _, _, _, _, _ = _kind_grasp_params(kind)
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
    tgt[V3_BEAK_AXIS] = -0.62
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


def generate_v3_bc_dataset(
    walk_onnx: Path,
    walk_json: Path,
    *,
    seed: int = 17,
    action_gain: float = V3_PICKUP_ACTION_GAIN,
    knee_bend: float = V3_PICKUP_KNEE_BEND,
    scale_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate physics-verified (obs_458, raw_18, weights) V3 BC demonstrations across all 4 pickup stages."""
    rng = np.random.default_rng(seed)
    banks = build_pickup_seed_banks()
    ref_world = V3CPUCargoWorld(kind="standard", mass="light", hot=False)
    action_map = make_v3_pickup_action_map(ref_world.spec, action_gain=action_gain, knee_bend=knee_bend)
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
    standoff_r = float(banks["squat_foot_dist"]) + V3_PICKUP_STANDOFF_OFFSET
    descent_cargo_r = 0.0483 + float(banks["squat_foot_dist"])
    wps = _build_descent_waypoints(ref_world, tgt_sq)
    tgt_sq_safe = wps[-1][0]

    obs_list: list[np.ndarray] = []
    raw_list: list[np.ndarray] = []
    wt_list: list[float] = []

    def _record_step(
        tracker: _V3StudentObsTracker,
        world: V3CPUCargoWorld,
        zone_xy: tuple[float, float],
        desired_tgt: np.ndarray,
        *,
        picked_up: bool = False,
        place_done: bool = False,
        is_stand_only: bool = False,
        weight: float = 1.0,
    ) -> dict[str, Any]:
        obs_vec, beak_en = tracker.build_obs(
            zone_xy, picked_up=picked_up, place_done=place_done, is_stand_only=is_stand_only
        )
        raw, applied = invert_v3_raw_action(action_map, desired_tgt, tracker.prev_target, beak_enabled=beak_en)
        obs_list.append(obs_vec)
        raw_list.append(raw)
        wt_list.append(weight)
        out = world.step(applied)
        tracker.push_step(applied, out)
        return out

    n_app = max(12, int(round(60 * scale_factor)))
    n_sq = max(12, int(round(84 * scale_factor)))
    n_carry = max(12, int(round(72 * scale_factor)))
    n_st = max(4, int(round(18 * scale_factor)))
    tgt_sq_walk_d = tgt_sq_safe.copy()
    tgt_sq_walk_d[V3_BEAK_AXIS] = -0.62

    # 1. Stream 1: Closed-loop walk approach -> settle -> balanced stand-to-squat descent
    for ep in range(n_app):
        kind = KINDS[ep % 3]
        mass = "heavy" if (ep % 2 == 1) else "light"
        hot = bool((ep // 2) % 2)
        do_descent = ep % 2 == 0
        if ep % 3 == 0:
            d0 = float(rng.uniform(0.28, 0.46))
            lat0 = 0.0 if (ep % 6 == 0) else float(rng.uniform(-0.14, 0.14))
        elif ep % 3 == 1:
            d0 = float(rng.uniform(0.46, 0.68))
            lat0 = float(rng.uniform(-0.16, 0.16))
        else:
            d0 = float(rng.uniform(0.68, 1.15))
            lat0 = 0.0 if (ep % 6 == 5) else float(rng.uniform(-0.24, 0.24))
        ryaw = float(rng.uniform(-math.pi, math.pi))
        cyaw = float(rng.uniform(-math.pi, math.pi))
        ox = d0 * math.cos(ryaw) - lat0 * math.sin(ryaw)
        oy = d0 * math.sin(ryaw) + lat0 * math.cos(ryaw)
        dz = float(rng.uniform(0.65, 1.35)) if (ep % 4 < 2) else float(rng.uniform(0.24, 0.65))
        lz = float(rng.uniform(-0.30, 0.30))
        zxy = (dz * math.cos(ryaw) - lz * math.sin(ryaw), dz * math.sin(ryaw) + lz * math.cos(ryaw))

        w = V3CPUCargoWorld(kind=kind, pose=CargoPose(x=ox, y=oy, yaw=cyaw), mass=mass, hot=hot)
        q0 = w.data.qpos.copy()
        q0[3:7] = [math.cos(ryaw * 0.5), 0.0, 0.0, math.sin(ryaw * 0.5)]
        jit = rng.uniform(-0.020, 0.020, size=V3_N_JOINTS)
        jit[V3_BEAK_AXIS] = 0.0
        q0[w.spec.qpos_adr] = np.clip(
            q0[w.spec.qpos_adr] + jit, w.spec.hard_ranges[:, 0] + 0.002, w.spec.hard_ranges[:, 1] - 0.002
        )
        q0[w.spec.qpos_adr[V3_BEAK_AXIS]] = 0.0
        w.reset(qpos=q0)

        walk_actor = _WalkTeacherActor(w, walk_onnx, walk_json)
        walk_actor.reset()
        tracker = _V3StudentObsTracker(w, action_map, standoff_r=standoff_r)
        tracker.reset(w.spec.neutral, zone_xy=zxy)

        obj_xy = np.array([ox, oy], dtype=np.float64)
        settled_stand = False
        app_wt = 1.85 if (ep % 3 == 0) else 1.40
        app_obs: list[np.ndarray] = []
        app_raw: list[np.ndarray] = []
        app_wts: list[float] = []
        max_forb_app = 0.0
        for _ in range(160):
            cmd_chk, in_loco_chk = tracker._command_now(zxy, picked_up=False, place_done=False, is_stand_only=False)
            if abs(float(cmd_chk[0, V3_BEAK_CMD_IDX].item())) > 1e-6:
                settled_stand = float(w.data.xmat[w.torso_id, 8]) >= 0.94
                break
            if in_loco_chk:
                wcmd = _walk_cmd_vec("velocity", float(cmd_chk[0, 0]), float(cmd_chk[0, 1]), float(cmd_chk[0, 2]))
            else:
                wcmd = _walk_cmd_vec("stand")
            tgt = walk_actor(wcmd).copy()
            tgt[V3_BEAK_AXIS] = 0.0
            ob_a, beak_a = tracker.build_obs(zxy)
            rw_a, ap_a = invert_v3_raw_action(action_map, tgt, tracker.prev_target, beak_enabled=beak_a)
            out_a = w.step(ap_a)
            tracker.push_step(ap_a, out_a)
            forb_a = float(out_a["forbidden_ground_n"])
            max_forb_app = max(max_forb_app, forb_a)
            if forb_a > 0.01 or float(w.data.xmat[w.torso_id, 8]) < 0.78:
                break
            app_obs.append(ob_a)
            app_raw.append(rw_a)
            app_wts.append(app_wt)
        if max_forb_app <= 0.01 and app_obs:
            obs_list.extend(app_obs)
            raw_list.extend(app_raw)
            wt_list.extend(app_wts)

        if (do_descent or settled_stand) and settled_stand and float(w.data.xmat[w.torso_id, 8]) >= 0.94:
            t_st = tracker.prev_target.copy()
            t_st[V3_BEAK_AXIS] = 0.0
            cf0_est, _ = _com_fwd_rel(w, sole_v)
            wps_w = [(t_st, max(0.010, cf0_est)), (wps[1][0], 0.010), (wps[2][0], 0.022), (wps[3][0], 0.048), (tgt_sq_walk_d, 0.070)]
            tp_w = (0.0, 0.22, 0.45, 0.64, 0.75)
            d_obs: list[np.ndarray] = []
            d_raw: list[np.ndarray] = []
            d_wt: list[float] = []
            max_forb_s1 = 0.0
            for td in range(78):
                tgt = _teacher_2d_stand_target(w, td, kind, wps_w, sole_v, lo_b, hi_b, n_desc=92, tp_refs=tp_w)
                bk_f = min(1.0, (td + 1) / 28.0)
                tgt[V3_BEAK_AXIS] = -0.62 * (bk_f * bk_f * (3.0 - 2.0 * bk_f))
                ob_d, beak_en = tracker.build_obs(zxy)
                rw_d, app_d = invert_v3_raw_action(action_map, tgt, tracker.prev_target, beak_enabled=beak_en)
                out_d = w.step(app_d)
                tracker.push_step(app_d, out_d)
                forb_s1 = float(out_d["forbidden_ground_n"])
                max_forb_s1 = max(max_forb_s1, forb_s1)
                if forb_s1 > 0.45 or float(w.data.xmat[w.torso_id, 8]) < 0.65:
                    break
                d_obs.append(ob_d)
                d_raw.append(rw_d)
                d_wt.append(1.80)
            if max_forb_s1 <= 0.45 and len(d_obs) >= 40:
                obs_list.extend(d_obs)
                raw_list.extend(d_raw)
                wt_list.extend(d_wt)

    # 2. Stream 2: Squat pinch -> balanced rise -> upright handoff + 2d descent
    for ep in range(n_sq):
        kind = KINDS[ep % 3]
        mass = "heavy" if ((ep // 6) % 2 == 1) else "light"
        hot = bool((ep // 12) % 2)
        np0, ap_d, _, _, _, _, _ = _kind_grasp_params(kind)
        dx_lo, dx_hi = _kind_grasp_dx_range(kind)
        ryaw = float(rng.uniform(-math.pi, math.pi))
        zxy = (0.0, 0.0)
        dx, dy = 0.5 * (dx_lo + dx_hi), 0.0
        for _try in range(6):
            if kind == "red":
                rel_yaw = float(rng.uniform(-0.025, 0.025)) if _try < 3 else 0.0
                dx = float(rng.uniform(dx_lo, dx_hi)) if _try < 3 else 0.0262
                dy = float(rng.uniform(-0.0008, 0.0008)) if _try < 3 else 0.0
                jit_scale = 0.0005 if _try < 2 else 0.0
            elif kind == "blue":
                rel_yaw = float(rng.uniform(-0.04, 0.04)) if _try < 3 else 0.0
                dx = float(rng.uniform(dx_lo, dx_hi)) if _try < 3 else 0.0215
                dy = float(rng.uniform(-0.0010, 0.0010)) if _try < 3 else 0.0
                jit_scale = 0.0010 if _try < 3 else 0.0
            else:
                rel_yaw = float(rng.uniform(-0.14, 0.14)) if _try < 4 else 0.0
                dx = float(rng.uniform(dx_lo, dx_hi)) if _try < 4 else 0.030
                dy = float(rng.uniform(-0.0025, 0.0025)) if _try < 4 else 0.0
                jit_scale = 0.0020 if (_try < 3 and ep % 4 == 0) else 0.0010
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

            w = V3CPUCargoWorld(kind=kind, pose=CargoPose(x=ox, y=oy, yaw=cyaw), mass=mass, hot=hot)
            q0 = w.data.qpos.copy()
            q0[:27] = sq_q[:27]
            q0[0:2] = 0.0
            c, s = math.cos(ryaw * 0.5), math.sin(ryaw * 0.5)
            qw, qx, qy, qz = q0[3:7]
            q0[3:7] = [c * qw - s * qz, c * qx - s * qy, c * qy + s * qx, c * qz + s * qw]
            jit = rng.uniform(-jit_scale, jit_scale, size=V3_N_JOINTS)
            jit[V3_BEAK_AXIS] = 0.0
            q0[w.spec.qpos_adr] = np.clip(
                q0[w.spec.qpos_adr] + jit, w.spec.hard_ranges[:, 0] + 0.003, w.spec.hard_ranges[:, 1] - 0.003
            )
            q0[w.spec.qpos_adr[V3_BEAK_AXIS]] = -0.62
            w.reset(qpos=q0)

            tracker = _V3StudentObsTracker(w, action_map, standoff_r=standoff_r)
            t_init = tgt_sq.copy()
            t_init[V3_BEAK_AXIS] = -0.62
            tracker.reset(t_init, zone_xy=zxy)

            pinched_q: float | None = None
            ep_obs: list[np.ndarray] = []
            ep_raw: list[np.ndarray] = []
            ep_wt: list[float] = []
            dual_s_ep = 0.0
            forb_max_ep = 0.0
            out_u: dict[str, Any] | None = None
            ep_picked = False
            hold_s_ep = 0.0
            for t in range(81):
                tgt, pinched_q = _teacher_2u_target(w, t, kind, tgt_sq, mid_tgt, sole_v, lo_b, hi_b, pinched_q, out_u)
                obs_vec, beak_en = tracker.build_obs(zxy, picked_up=ep_picked)
                raw_v, app_v = invert_v3_raw_action(action_map, tgt, tracker.prev_target, beak_enabled=beak_en)
                ep_obs.append(obs_vec)
                ep_raw.append(raw_v)
                if t < 6:
                    w_t = 5.0
                elif t < 21:
                    w_t = 2.6
                else:
                    w_t = 2.8
                ep_wt.append(w_t)
                out_u = w.step(app_v)
                tracker.push_step(app_v, out_u)
                uf, lf = _pad_forces_cpu(out_u)
                if min(uf, lf) >= 0.03:
                    dual_s_ep += V3_POLICY_DT
                    if float(out_u["cargo_clearance"]) >= 0.08:
                        hold_s_ep += V3_POLICY_DT
                        if hold_s_ep >= 0.90:
                            ep_picked = True
                    else:
                        hold_s_ep = 0.0
                else:
                    hold_s_ep = 0.0
                forb_max_ep = max(forb_max_ep, float(out_u["forbidden_ground_n"]))
                if forb_max_ep > 0.45 or float(w.data.xmat[w.torso_id, 8]) < 0.58:
                    break
            if (
                dual_s_ep >= 1.00
                and forb_max_ep <= 0.45
                and float(w.cargo.clearance(w.model, w.data)) >= 0.45
                and float(w.data.xmat[w.torso_id, 8]) >= 0.90
            ):
                obs_list.extend(ep_obs)
                raw_list.extend(ep_raw)
                wt_list.extend(ep_wt)
                obs_list.extend(ep_obs[:5])
                raw_list.extend(ep_raw[:5])
                wt_list.extend(ep_wt[:5])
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
                    tgt_h[V3_BEAK_AXIS] = min(bk_hold, float(tgt_h[V3_BEAK_AXIS]))
                    tgt_h[9] = float(np.clip(tgt_h[9], lo_b[9] + 0.045, hi_b[9] - 0.055))
                    tgt_h[15] = float(np.clip(tgt_h[15], lo_b[15] + 0.055, hi_b[15] - 0.045))
                    obs_vec, beak_en = tracker.build_obs(zxy, picked_up=True)
                    raw_v, app_v = invert_v3_raw_action(action_map, tgt_h, tracker.prev_target, beak_enabled=beak_en)
                    obs_list.append(obs_vec)
                    raw_list.append(raw_v)
                    wt_list.append(1.50 if z_dist > 0.55 else 1.20)
                    out_h = w.step(app_v)
                    tracker.push_step(app_v, out_h)
                    if float(w.data.xmat[w.torso_id, 8]) < 0.85:
                        break
                break

        # 2d open-beak descent
        c, s = math.cos(ryaw * 0.5), math.sin(ryaw * 0.5)
        if ep % 2 == 0:
            near_sq = ep % 6 == 0
            dx_d = 0.028 if near_sq else float(rng.uniform(0.045, 0.080))
            d_c = np.array([descent_cargo_r + dx_d, dy])
            mx = float(d_c[0] * math.cos(ryaw) - d_c[1] * math.sin(ryaw))
            my = float(d_c[0] * math.sin(ryaw) + d_c[1] * math.cos(ryaw))
            wd = V3CPUCargoWorld(kind=kind, pose=CargoPose(x=mx, y=my, yaw=cyaw), mass=mass, hot=hot)
            qm = wd.data.qpos.copy()
            qm[3:7] = [math.cos(ryaw * 0.5), 0.0, 0.0, math.sin(ryaw * 0.5)]
            if ep % 4 == 2:
                jit_2d = rng.uniform(-0.008, 0.008, size=V3_N_JOINTS)
                jit_2d[V3_BEAK_AXIS] = 0.0
                qm[wd.spec.qpos_adr] = np.clip(
                    qm[wd.spec.qpos_adr] + jit_2d, wd.spec.hard_ranges[:, 0] + 0.002, wd.spec.hard_ranges[:, 1] - 0.002
                )
            qm[wd.spec.qpos_adr[V3_BEAK_AXIS]] = -0.62
            wd.reset(qpos=qm)
            tr_d = _V3StudentObsTracker(wd, action_map, standoff_r=standoff_r)
            st_open = wd.spec.neutral.copy()
            st_open[V3_BEAK_AXIS] = -0.62
            tr_d.reset(st_open, zone_xy=zxy)
            n_desc_2d = (78, 84, 90)[(ep // 2) % 3]
            n_stop_2d = int(round((0.82 if near_sq else 0.94) * n_desc_2d))
            tp_2d = (0.0, 0.22, 0.45, 0.64, 0.75)
            for t in range(n_stop_2d):
                tgt = _teacher_2d_stand_target(wd, t, kind, wps, sole_v, lo_b, hi_b, n_desc=n_desc_2d, tp_refs=tp_2d)
                out_2d = _record_step(tr_d, wd, zxy, tgt, weight=1.60)
                if float(out_2d["forbidden_ground_n"]) > 0.45 or float(wd.data.xmat[wd.torso_id, 8]) < 0.64:
                    break
        else:
            m_loc = mid_fxy + np.array([standoff_r + float(rng.uniform(0.02, 0.05)), float(rng.uniform(-0.015, 0.015))])
            m_ox = float(m_loc[0] * math.cos(ryaw) - m_loc[1] * math.sin(ryaw))
            m_oy = float(m_loc[0] * math.sin(ryaw) + m_loc[1] * math.cos(ryaw))
            wd = V3CPUCargoWorld(kind=kind, pose=CargoPose(x=m_ox, y=m_oy, yaw=cyaw), mass=mass, hot=hot)
            qm = wd.data.qpos.copy()
            qm[:27] = mid_q[:27]
            qm[0:2] = 0.0
            mqw, mqx, mqy, mqz = qm[3:7]
            qm[3:7] = [c * mqw - s * mqz, c * mqx - s * mqy, c * mqy + s * mqx, c * mqz + s * mqw]
            qm[wd.spec.qpos_adr[V3_BEAK_AXIS]] = -0.62
            wd.reset(qpos=qm)
            tr_d = _V3StudentObsTracker(wd, action_map, standoff_r=standoff_r)
            mt_open = mid_tgt.copy()
            mt_open[V3_BEAK_AXIS] = -0.62
            tr_d.reset(mt_open, zone_xy=zxy)
            for t in range(23):
                a = min(1.0, (t + 1) / 26.0)
                s_b = a * a * (3.0 - 2.0 * a)
                tgt = (1.0 - s_b) * mid_tgt + s_b * tgt_sq_safe
                tgt[1] += np0 * s_b
                tgt[V3_BEAK_AXIS] = -0.62
                d_ref = (1.0 - s_b) * 0.005 + s_b * 0.072
                bal = _sole_com_ankle_fb(wd, sole_v, d_ref=d_ref, gain=0.48)
                tgt[10] = float(np.clip(tgt[10] + bal + ap_d * s_b, lo_b[10] + 1e-4, hi_b[10] - 1e-4))
                tgt[16] = float(np.clip(-tgt[10], lo_b[16] + 1e-4, hi_b[16] - 1e-4))
                _record_step(tr_d, wd, zxy, tgt, weight=1.10)
                if float(wd.data.xmat[wd.torso_id, 8]) < 0.65:
                    break

    # 3. Stream 3: Closed-loop carry walk -> lower -> release -> quiet stand
    rng_s3 = np.random.default_rng(seed + 303)
    for ep in range(n_carry):
        kind = KINDS[ep % 3]
        ki = KINDS.index(kind)
        mass = "heavy" if ((ep // 3) % 2 == 1) else "light"
        hot = bool((ep // 6) % 2)
        at_zone_ep = ep % 3 != 2
        dz = float(rng_s3.uniform(0.32, 0.56)) if at_zone_ep else float(rng_s3.uniform(0.60, 1.35))
        lz = (0.0 if ep % 6 == 0 else float(rng_s3.uniform(-0.14, 0.14))) if at_zone_ep else float(rng_s3.uniform(-0.26, 0.26))
        zxy = (dz, lz)

        w = V3CPUCargoWorld(kind=kind, mass=mass, hot=hot)
        q0 = banks["stand_grasped_qpos"][ki].copy()
        w.reset(qpos=q0)
        init_t = banks["stand_grasped_tgt"][ki].copy()
        bk_hold = -0.055 if kind == "blue" else -0.025
        walk_actor = _WalkTeacherActor(w, walk_onnx, walk_json)
        walk_actor.reset()
        tracker = _V3StudentObsTracker(w, action_map, standoff_r=standoff_r)
        tracker.reset(init_t, zone_xy=zxy, picked_up=True)

        z_arr = np.array([dz, lz], dtype=np.float64)
        arrived_steps = 0
        settled_at_zone = False
        for _ in range(95):
            _, in_loco_chk = tracker._command_now(zxy, picked_up=True, place_done=False, is_stand_only=False)
            if at_zone_ep and (not in_loco_chk):
                settled_at_zone = True
                break
            wcmd, arrived = _closed_loop_walk_cmd(w, z_arr, stop_dist=0.34, tol_dist=0.045, tol_lat=0.045)
            arrived_steps = arrived_steps + 1 if arrived else 0
            tgt = walk_actor(_walk_cmd_vec("stand") if (at_zone_ep and arrived_steps > 0) else wcmd).copy()
            tgt[V3_BEAK_AXIS] = bk_hold
            _record_step(tracker, w, zxy, tgt, picked_up=True, weight=1.65)
            if float(w.data.xmat[w.torso_id, 8]) < 0.72:
                break

        if at_zone_ep and settled_at_zone and float(w.cargo.clearance(w.model, w.data)) >= 0.35:
            for st_i in range(22):
                qw_s, qx_s, qy_s, qz_s = w.data.qpos[3:7]
                pitch_s = abs(math.asin(max(-1.0, min(1.0, 2.0 * (qw_s * qy_s - qz_s * qx_s)))))
                lh_s = float(w.data.qpos[w.spec.qpos_adr[14]])
                rh_s = float(w.data.qpos[w.spec.qpos_adr[8]])
                if (
                    st_i >= 12
                    and math.hypot(float(w.data.qvel[0]), float(w.data.qvel[1])) <= 0.03
                    and abs(lh_s + rh_s) <= 0.08
                    and pitch_s <= 0.045
                ):
                    break
                tgt_st = walk_actor(_walk_cmd_vec("stand")).copy()
                tgt_st[V3_BEAK_AXIS] = bk_hold
                _record_step(tracker, w, zxy, tgt_st, picked_up=True, weight=1.40)
                if float(w.data.xmat[w.torso_id, 8]) < 0.72:
                    break
            t_st = tracker.prev_target.copy()
            cf0, _ = _com_fwd_rel(w, sole_v)
            wp3_mid = (0.50 * wps[2][0] + 0.50 * wps[3][0]).astype(np.float32)
            cwps = [(t_st, cf0), (wps[1][0], -0.025), (wps[2][0], -0.005), (wp3_mid, 0.010)]
            ctps = (0.0, 0.18, 0.36, 0.48)
            u_cap = 1.0
            open_t: int | None = None
            u_cur = 0.0
            for rstep in range(72):
                u_raw = min(1.0, (rstep + 1) / 48.0)
                if open_t is None and float(w.cargo.clearance(w.model, w.data)) <= 0.045:
                    u_cap = u_cur
                    open_t = rstep
                u_cur = min(u_cap, u_raw)
                sv = (u_cur * u_cur * (3.0 - 2.0 * u_cur)) * (len(cwps) - 1)
                idx_w = min(len(cwps) - 2, int(sv))
                fr = sv - idx_w
                tgt = ((1.0 - fr) * cwps[idx_w][0] + fr * cwps[idx_w + 1][0]).copy()
                dr = (1.0 - fr) * cwps[idx_w][1] + fr * cwps[idx_w + 1][1]
                tpr = (1.0 - fr) * ctps[idx_w] + fr * ctps[idx_w + 1]
                tgt[1] = 0.78 * u_cur
                tgt[2] = 0.06 * u_cur
                tgt[3] = -1.28 * u_cur
                t0_open = 54 if open_t is None else open_t
                if rstep < t0_open:
                    tgt[V3_BEAK_AXIS] = bk_hold
                else:
                    b = min(1.0, (rstep - t0_open + 1) / 14.0)
                    tgt[V3_BEAK_AXIS] = bk_hold * (1.0 - b) + (-0.50) * b
                qw, qx, qy, qz = w.data.qpos[3:7]
                pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
                pv = float(w.data.qvel[4])
                bal = _sole_com_ankle_fb(w, sole_v, d_ref=dr, gain=0.55, max_corr=0.14)
                bal = float(np.clip(bal - 0.50 * (pitch - tpr) - 0.06 * pv, -0.20, 0.20))
                hc = float(np.clip(-0.18 * (pitch - tpr) - 0.06 * pv, -0.15, 0.15))
                tgt[8] = float(np.clip(tgt[8] + hc, lo_b[8] + 1e-4, hi_b[8] - 1e-4))
                tgt[14] = float(np.clip(-tgt[8], lo_b[14] + 1e-4, hi_b[14] - 1e-4))
                tgt[10] = float(np.clip(tgt[10] + bal, lo_b[10] + 1e-4, hi_b[10] - 1e-4))
                tgt[16] = float(np.clip(-tgt[10], lo_b[16] + 1e-4, hi_b[16] - 1e-4))
                _record_step(tracker, w, zxy, tgt, picked_up=True, weight=1.25)
                if float(w.data.xmat[w.torso_id, 8]) < 0.72:
                    break
                if open_t is not None and rstep >= open_t + 16:
                    break
            u_end_drop = u_cur * u_cur * (3.0 - 2.0 * u_cur)
            for rstep in range(28):
                a = (rstep + 1) / 28.0
                sv = (1.0 - a) * u_end_drop * (len(cwps) - 1)
                idx_w = min(len(cwps) - 2, int(sv))
                fr = sv - idx_w
                tgt = ((1.0 - fr) * cwps[idx_w][0] + fr * cwps[idx_w + 1][0]).copy()
                dr = (1.0 - fr) * cwps[idx_w][1] + fr * cwps[idx_w + 1][1]
                tpr = (1.0 - fr) * ctps[idx_w] + fr * ctps[idx_w + 1]
                tgt[1] = 0.78 * u_cur * (1.0 - a)
                tgt[2] = 0.06 * u_cur * (1.0 - a)
                tgt[3] = -1.28 * u_cur * (1.0 - a)
                tgt[V3_BEAK_AXIS] = -0.50 * (1.0 - a)
                qw, qx, qy, qz = w.data.qpos[3:7]
                pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
                pv = float(w.data.qvel[4])
                bal = _sole_com_ankle_fb(w, sole_v, d_ref=dr, gain=0.55, max_corr=0.14)
                bal = float(np.clip(bal - 0.50 * (pitch - tpr) - 0.06 * pv, -0.20, 0.20))
                hc = float(np.clip(-0.18 * (pitch - tpr) - 0.06 * pv, -0.15, 0.15))
                tgt[8] = float(np.clip(tgt[8] + hc, lo_b[8] + 1e-4, hi_b[8] - 1e-4))
                tgt[14] = float(np.clip(-tgt[8], lo_b[14] + 1e-4, hi_b[14] - 1e-4))
                tgt[10] = float(np.clip(tgt[10] + bal, lo_b[10] + 1e-4, hi_b[10] - 1e-4))
                tgt[16] = float(np.clip(-tgt[10], lo_b[16] + 1e-4, hi_b[16] - 1e-4))
                _record_step(tracker, w, zxy, tgt, picked_up=True, place_done=(rstep >= 16), weight=1.10)
            for _ in range(18):
                _record_step(tracker, w, zxy, w.spec.neutral.copy(), picked_up=True, place_done=True, weight=1.0)
                if float(w.data.xmat[w.torso_id, 8]) < 0.72:
                    break

    # 4. Stream 4: Quiet STAND hold with joint jitter (cmd[9]==0.0 -> beak=0.0)
    for _ in range(n_st):
        w = V3CPUCargoWorld(kind="standard", pose=CargoPose(x=1.2, y=0.0), mass="light", hot=False)
        q0 = w.data.qpos.copy()
        jit = rng.uniform(-0.015, 0.015, size=V3_N_JOINTS)
        jit[V3_BEAK_AXIS] = 0.0
        q0[w.spec.qpos_adr] = np.clip(
            q0[w.spec.qpos_adr] + jit, w.spec.hard_ranges[:, 0] + 0.002, w.spec.hard_ranges[:, 1] - 0.002
        )
        w.reset(qpos=q0)
        tracker = _V3StudentObsTracker(w, action_map, standoff_r=standoff_r)
        tracker.reset(w.spec.neutral, zone_xy=(1.2, 0.0), is_stand_only=True)
        for _ in range(55):
            _record_step(tracker, w, (1.2, 0.0), w.spec.neutral.copy(), is_stand_only=True, weight=0.90)

    obs_t = torch.from_numpy(np.stack(obs_list).astype(np.float32))
    raw_t = torch.from_numpy(np.stack(raw_list).astype(np.float32))
    wt_t = torch.tensor(wt_list, dtype=torch.float32)
    return obs_t, raw_t, wt_t


def _verify_v3_bc_actor_cpu(onnx_path: Path, *, action_gain: float, knee_bend: float) -> dict[str, Any]:
    """Run fast 100 Hz CPU closed-loop checks on BC actor across approach, descent, grasp, carry."""
    banks = build_pickup_seed_banks()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    px, py = banks["squat_pad_xy"]
    standoff_r = float(banks["squat_foot_dist"]) + V3_PICKUP_STANDOFF_OFFSET
    descent_r = 0.0483 + float(banks["squat_foot_dist"])
    t_sq = banks["squat_robot_tgt"].copy()
    t_sq[V3_BEAK_AXIS] = -0.62
    results: dict[str, dict[str, float]] = {}

    cases = [
        ("BC_WALK_APPROACH", "standard", CargoPose(x=0.82, y=0.06, yaw=0.0), 0.0, 165, False),
        ("BC_BACKWARD_WALK", "standard", CargoPose(x=0.34, y=0.0, yaw=0.0), 0.0, 140, False),
        ("BC_STAND_DESCENT", "standard", CargoPose(x=descent_r + 0.025, y=0.0, yaw=0.0), -0.62, 80, False),
        ("BC_GRASP_STD", "standard", CargoPose(x=float(px + 0.030), y=float(py), yaw=0.0), None, 95, False),
        ("BC_GRASP_BLUE", "blue", CargoPose(x=float(px + 0.0215), y=float(py), yaw=0.0), None, 95, False),
        ("BC_GRASP_RED", "red", CargoPose(x=float(px + 0.0262), y=float(py), yaw=0.0), None, 95, False),
        ("BC_CARRY_WALK", "blue", None, "carry", 90, True),
    ]
    for label, kind, pose, init_bk, n_s, start_picked in cases:
        if init_bk == "carry":
            w = V3CPUCargoWorld(kind=kind, mass="heavy", hot=False)
            q0 = banks["stand_grasped_qpos"][KINDS.index(kind)].copy()
            init_tgt = banks["stand_grasped_tgt"][KINDS.index(kind)].copy()
        else:
            assert pose is not None
            w = V3CPUCargoWorld(kind=kind, mass="light" if label == "BC_GRASP_STD" else "heavy", pose=pose, hot=False)
            q0 = w.data.qpos.copy()
            if init_bk is None:
                q0[:27] = banks["squat_robot_qpos"][:27]
                q0[w.spec.qpos_adr[V3_BEAK_AXIS]] = -0.62
                init_tgt = t_sq
            else:
                q0[w.spec.qpos_adr[V3_BEAK_AXIS]] = float(init_bk)
                st_t = w.spec.neutral.copy()
                st_t[V3_BEAK_AXIS] = float(init_bk)
                init_tgt = st_t
        w.reset(qpos=q0)
        amap = make_v3_pickup_action_map(w.spec, action_gain=action_gain, knee_bend=knee_bend)
        tr = _V3StudentObsTracker(w, amap, standoff_r=standoff_r)
        zone_xy = (1.25, 0.14) if start_picked else (1.25, 0.0)
        tr.reset(init_tgt, zone_xy=zone_xy, picked_up=start_picked)

        max_clr = 0.0
        dual_s = 0.0
        min_up = 1.0
        max_rom = 0.0
        for _ in range(n_s):
            obs_vec, _ = tr.build_obs(zone_xy, picked_up=start_picked)
            tgt = sess.run(["targets"], {"obs": obs_vec[None, :]})[0][0]
            out = w.step(tgt)
            tr.push_step(tgt, out)
            uf, lf = _pad_forces_cpu(out)
            if min(uf, lf) >= 0.03:
                dual_s += V3_POLICY_DT
            max_clr = max(max_clr, float(out["cargo_clearance"]))
            min_up = min(min_up, float(w.data.xmat[w.torso_id, 8]))
            max_rom = max(max_rom, float(out["rom_excess_all18"]))

        results[label] = {
            "rx": float(w.data.qpos[0]),
            "ry": float(w.data.qpos[1]),
            "up": float(w.data.xmat[w.torso_id, 8]),
            "min_up": min_up,
            "dual_s": dual_s,
            "max_clr": max_clr,
            "end_clr": float(w.cargo.clearance(w.model, w.data)),
            "max_rom": max_rom,
        }
        r = results[label]
        print(
            f"[V3-BC-CHECK] {label:16s}: rx={r['rx']:+.3f} ry={r['ry']:+.3f} up={r['up']:.3f} "
            f"min_up={r['min_up']:.3f} dual={r['dual_s']:.2f}s end_clr={r['end_clr']:.3f} rom={r['max_rom']:.5f}",
            flush=True,
        )
    return results


def train_v3_bc_warmstart(
    output_dir: Path | str,
    *,
    num_envs: int = 3072,
    horizon: int = 48,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 1e-3,
    init_std: float = 0.055,
    min_std: float = 0.018,
    max_std: float = 0.14,
    ppo_lr: float = 1.0e-4,
    ppo_updates: int = 600,
    seed: int = 17,
    device: str = "cpu",
    walk_dir: Path | str | None = None,
    dataset_scale: float = 1.0,
    action_gain: float = V3_PICKUP_ACTION_GAIN,
    knee_bend: float = V3_PICKUP_KNEE_BEND,
    blind_dropout: float = 0.20,
    dagger: bool = False,
) -> dict[str, Any]:
    """Generate V3 458-D pickup demonstrations, train BC + DAgger actor, and save bc_init.pt."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)

    ref_world = V3CPUCargoWorld(kind="standard", mass="light", hot=False)
    amap = make_v3_pickup_action_map(ref_world.spec, action_gain=action_gain, knee_bend=knee_bend)
    walk_onnx, walk_json = resolve_walk_teacher(walk_dir)
    print(f"[V3-BC] Generating 100 Hz CPU demonstrations with walk teacher: {walk_onnx}", flush=True)
    obs_cpu, raw_cpu, wt_cpu = generate_v3_bc_dataset(
        walk_onnx, walk_json, seed=seed, action_gain=action_gain, knee_bend=knee_bend, scale_factor=dataset_scale
    )
    print(f"[V3-BC] Collected {obs_cpu.shape[0]} samples (obs={tuple(obs_cpu.shape)})", flush=True)

    sample_obs = TensorDict(
        {
            "actor": torch.zeros((4, V3_OBS_DIM), dtype=torch.float32, device=dev),
            "privileged": torch.zeros((4, V3_PICKUP_PRIVILEGED_DIM), dtype=torch.float32, device=dev),
        },
        batch_size=[4],
    )
    cfg = V3PPOConfig(
        total_updates=ppo_updates,
        horizon=horizon,
        seed=seed,
        device=str(dev),
        skill="pickup",
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        init_std=init_std,
        min_std=min_std,
        max_std=max_std,
        entropy_coef_start=0.0005,
        entropy_coef_end=0.0001,
        schedule="fixed",
        gamma=0.994,
        learning_rate=ppo_lr,
        use_symmetry=False,
    )
    ppo = build_v3_ppo(None, cfg, sample_obs)

    obs_dev = obs_cpu.to(dev)
    raw_dev = raw_cpu.to(dev)
    wt_dev = wt_cpu.to(dev)

    # Fit obs_normalizer cleanly across both perceptive & blind samples and lock count against early PPO drift
    with torch.no_grad():
        ppo.actor.obs_normalizer.train()
        for start in range(0, obs_dev.shape[0], 4096):
            ppo.actor.obs_normalizer.update(obs_dev[start : start + 4096])
        blind_copy = obs_dev[: min(obs_dev.shape[0], 8192)].clone()
        blind_copy[:, V3_EXTERO_VALID_SLICE] = 0.0
        blind_copy[:, V3_HEIGHT_SCAN_SLICE] = 0.0
        ppo.actor.obs_normalizer.update(blind_copy)
        ppo.actor.obs_normalizer.eval()
        if hasattr(ppo.actor.obs_normalizer, "count"):
            ppo.actor.obs_normalizer.count.fill_(1_000_000_000)

    j_weights = torch.tensor(
        [0.8, 1.8, 1.8, 1.8, 0.8, 2.6, 0.9, 0.9, 1.6, 1.6, 1.8, 0.9, 0.9, 0.9, 1.6, 1.6, 1.8, 0.9],
        device=dev,
        dtype=torch.float32,
    )
    actor_params = list(ppo.actor.mlp.parameters())
    opt = torch.optim.AdamW(actor_params, lr=lr, weight_decay=1e-5)
    cpu_rng = torch.Generator(device="cpu").manual_seed(int(seed))

    def _run_bc_epochs(n_ep: int, ox: torch.Tensor, ry: torch.Tensor, wv: torch.Tensor, lr_hi: float, lr_lo: float, tag: str) -> None:
        for grp in opt.param_groups:
            grp["lr"] = lr_hi
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep), eta_min=lr_lo)
        n_samp = ox.shape[0]
        ppo.actor.train()
        for ep in range(1, n_ep + 1):
            perm = torch.randperm(n_samp, generator=cpu_rng).to(dev)
            tot_loss = 0.0
            n_batches = 0
            for s_idx in range(0, n_samp, batch_size):
                b = perm[s_idx : s_idx + batch_size]
                ob_b = ox[b].clone()
                if blind_dropout > 0.0:
                    bmask = torch.rand((ob_b.shape[0],), device=dev) < float(blind_dropout)
                    if bool(bmask.any()):
                        ob_b[bmask, V3_EXTERO_VALID_SLICE] = 0.0
                        ob_b[bmask, V3_HEIGHT_SCAN_SLICE] = 0.0
                rw_b = ry[b]
                w_b = wv[b].unsqueeze(-1)
                pred = ppo.actor.mlp(ppo.actor.obs_normalizer(ob_b))
                err = (pred - rw_b) * j_weights
                loss = (w_b * (F.smooth_l1_loss(pred, rw_b, reduction="none", beta=0.015) * j_weights + err.pow(2))).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_params, 2.0)
                opt.step()
                tot_loss += float(loss.item())
                n_batches += 1
            sched.step()
            if ep in (1, 10, n_ep) or ep % 20 == 0:
                with torch.no_grad():
                    p_eval = ppo.actor.mlp(ppo.actor.obs_normalizer(ox))
                    mae = float((p_eval - ry).abs().mean().item())
                    beak_mae = float((p_eval[:, V3_BEAK_AXIS] - ry[:, V3_BEAK_AXIS]).abs().mean().item())
                print(f"[{tag}] epoch={ep:2d}/{n_ep} loss={tot_loss/max(1,n_batches):.5f} raw_mae={mae:.4f} beak_mae={beak_mae:.4f}", flush=True)

    _run_bc_epochs(max(2, int(epochs)), obs_dev, raw_dev, wt_dev, max(lr, 1.5e-3), lr * 0.01, "V3-BC")

    if dagger:
        banks = build_pickup_seed_banks()
        sq_q = banks["squat_robot_qpos"].copy()
        tgt_sq = banks["squat_robot_tgt"].copy()
        mid_tgt = banks["mid_squat_tgt"].copy()
        px, py = banks["squat_pad_xy"]
        lo_b, hi_b = ref_world.spec.command_ranges.T
        l_sole = ref_world.model.geom("left_flat_rounded_sole").id
        ms = int(ref_world.model.geom_dataid[l_sole])
        sa = int(ref_world.model.mesh_vertadr[ms])
        sole_v = ref_world.model.mesh_vert[sa : sa + int(ref_world.model.mesh_vertnum[ms])].copy()
        wps = _build_descent_waypoints(ref_world, tgt_sq)
        tgt_sq_walk_d = wps[-1][0].copy()
        tgt_sq_walk_d[V3_BEAK_AXIS] = -0.62
        descent_cargo_r = 0.0483 + float(banks["squat_foot_dist"])
        standoff_r_dg = float(banks["squat_foot_dist"]) + V3_PICKUP_STANDOFF_OFFSET

        dg_obs: list[np.ndarray] = []
        dg_raw: list[np.ndarray] = []
        n_dg_eps = max(12, int(round(60 * dataset_scale)))
        rng_dg = np.random.default_rng(seed + 777)
        ppo.actor.eval()
        for ep in range(n_dg_eps):
            mode_k = ep % 4
            if mode_k == 0:
                continue  # Preserve exact sub-mm 2u grasp trajectories without noisy actor drift
            sub_idx = ep // 4
            kind = KINDS[sub_idx % 3]
            ki = KINDS.index(kind)
            mass = "heavy" if ((sub_idx // 3) % 2 == 1) else "light"
            dx = {"standard": 0.030, "blue": 0.0215, "red": 0.0262}[kind]
            zxy_dg = (1.15, 0.0)
            if mode_k == 0:
                pose = CargoPose(x=float(px + dx), y=float(py), yaw=0.0)
            elif mode_k == 1:
                d_o = (0.32, 0.42, 0.56, 0.85)[sub_idx % 4]
                lat_o = (-0.12, 0.0, 0.12)[sub_idx % 3]
                pose = CargoPose(x=d_o, y=lat_o, yaw=0.0)
            elif mode_k == 2:
                pose = CargoPose(x=float(descent_cargo_r + 0.05), y=0.0, yaw=0.0)
            else:
                d_z = (0.80, 1.00, 1.25)[sub_idx % 3]
                lat_z = (-0.18, 0.0, 0.18)[sub_idx % 3]
                zxy_dg = (d_z, lat_z)
                pose = CargoPose(x=d_z, y=lat_z, yaw=0.0)
            wd = V3CPUCargoWorld(kind=kind, mass=mass, pose=pose, hot=False)
            q0 = wd.data.qpos.copy()
            tr = _V3StudentObsTracker(wd, amap, standoff_r=standoff_r_dg)
            if mode_k == 0:
                q0[:27] = sq_q[:27]
                q0[wd.spec.qpos_adr[V3_BEAK_AXIS]] = -0.62
                wd.reset(qpos=q0)
                t0 = tgt_sq.copy()
                t0[V3_BEAK_AXIS] = -0.62
                tr.reset(t0, zone_xy=zxy_dg)
            elif mode_k == 1:
                wd.reset(qpos=q0)
                tr.reset(wd.spec.neutral, zone_xy=zxy_dg)
            elif mode_k == 2:
                q0[wd.spec.qpos_adr[V3_BEAK_AXIS]] = -0.62
                wd.reset(qpos=q0)
                st_open = wd.spec.neutral.copy()
                st_open[V3_BEAK_AXIS] = -0.62
                tr.reset(st_open, zone_xy=zxy_dg)
            else:
                q0 = banks["stand_grasped_qpos"][ki].copy()
                wd.reset(qpos=q0)
                tr.reset(banks["stand_grasped_tgt"][ki].copy(), zone_xy=zxy_dg, picked_up=True)

            walk_actor = _WalkTeacherActor(wd, walk_onnx, walk_json) if mode_k in (1, 3) else None
            if walk_actor is not None:
                walk_actor.reset()
            pq = None
            out_last = None
            n_steps = 81 if mode_k == 0 else (155 if mode_k == 1 else (66 if mode_k == 2 else 85))
            bk_hold_dg = -0.055 if kind == "blue" else -0.025
            ep_dg_obs: list[np.ndarray] = []
            ep_dg_raw: list[np.ndarray] = []
            dg_max_forb = 0.0
            dg_in_desc = False
            dg_td = 0
            wps_dg: list[tuple[np.ndarray, float]] | None = None
            tp_w_dg = (0.0, 0.22, 0.45, 0.64, 0.75)
            for t in range(n_steps):
                obs_vec, beak_en = tr.build_obs(zxy_dg, picked_up=(mode_k == 3))
                with torch.no_grad():
                    ob_t = torch.from_numpy(obs_vec).unsqueeze(0).to(dev)
                    raw_pred = ppo.actor.mlp(ppo.actor.obs_normalizer(ob_t)).squeeze(0).detach().cpu().numpy()
                raw_pert = np.clip(raw_pred + rng_dg.normal(0.0, 0.04, size=V3_N_JOINTS), -1.0, 1.0).astype(np.float32)
                app_pred = amap(torch.from_numpy(raw_pert).unsqueeze(0), torch.from_numpy(obs_vec).unsqueeze(0)).squeeze(0).numpy()
                if mode_k == 0:
                    tgt, pq = _teacher_2u_target(wd, t, kind, tgt_sq, mid_tgt, sole_v, lo_b, hi_b, pq, out_last)
                    mix_a = 0.45
                elif mode_k == 1:
                    assert walk_actor is not None
                    cmd_dg = tr.last_command
                    if not dg_in_desc and abs(float(cmd_dg[0, V3_BEAK_CMD_IDX].item())) > 1e-6:
                        dg_in_desc = True
                        dg_td = 0
                        t_st_dg = tr.prev_target.copy()
                        t_st_dg[V3_BEAK_AXIS] = 0.0
                        cf0_dg, _ = _com_fwd_rel(wd, sole_v)
                        wps_dg = [(t_st_dg, max(0.010, cf0_dg)), (wps[1][0], 0.010), (wps[2][0], 0.022), (wps[3][0], 0.048), (tgt_sq_walk_d, 0.070)]
                    if dg_in_desc:
                        if dg_td >= 78:
                            break
                        assert wps_dg is not None
                        tgt = _teacher_2d_stand_target(wd, dg_td, kind, wps_dg, sole_v, lo_b, hi_b, n_desc=92, state_sync=True, tp_refs=tp_w_dg)
                        bk_f = min(1.0, (dg_td + 1) / 28.0)
                        tgt[V3_BEAK_AXIS] = -0.62 * (bk_f * bk_f * (3.0 - 2.0 * bk_f))
                        dg_td += 1
                        mix_a = 0.35
                    else:
                        wcmd, arrived = _closed_loop_walk_cmd(wd, np.array([pose.x, pose.y]), standoff_r_dg + 0.015)
                        tgt = walk_actor(_walk_cmd_vec("stand") if arrived else wcmd).copy()
                        tgt[V3_BEAK_AXIS] = 0.0
                        mix_a = 0.70
                elif mode_k == 2:
                    tgt = _teacher_2d_stand_target(wd, t, kind, wps, sole_v, lo_b, hi_b, n_desc=78, state_sync=True)
                    mix_a = 0.30
                else:
                    assert walk_actor is not None
                    if not tr.last_in_loco:
                        break
                    wcmd, arrived = _closed_loop_walk_cmd(wd, np.array(zxy_dg), stop_dist=0.34, tol_dist=0.045, tol_lat=0.045)
                    tgt = walk_actor(_walk_cmd_vec("stand") if arrived else wcmd).copy()
                    tgt[V3_BEAK_AXIS] = bk_hold_dg
                    mix_a = 0.55
                raw_corr, app_corr = invert_v3_raw_action(amap, tgt, tr.prev_target, beak_enabled=beak_en)
                ep_dg_obs.append(obs_vec)
                ep_dg_raw.append(raw_corr)
                step_tgt = mix_a * app_pred + (1.0 - mix_a) * app_corr
                out_last = wd.step(step_tgt)
                tr.push_step(step_tgt, out_last)
                dg_max_forb = max(dg_max_forb, float(out_last["forbidden_ground_n"]))
                if dg_max_forb > 0.45 or float(wd.data.xmat[wd.torso_id, 8]) < 0.64:
                    break
            if ep_dg_obs and dg_max_forb <= 0.45 and float(wd.data.xmat[wd.torso_id, 8]) >= 0.70:
                dg_obs.extend(ep_dg_obs)
                dg_raw.extend(ep_dg_raw)
        if dg_obs:
            dg_wt_val = min(0.55, max(0.30, 0.08 * float(wt_dev.sum().item()) / max(1.0, float(len(dg_obs)))))
            obs_dg = torch.cat((obs_dev, torch.from_numpy(np.stack(dg_obs).astype(np.float32)).to(dev)), dim=0)
            raw_dg = torch.cat((raw_dev, torch.from_numpy(np.stack(dg_raw).astype(np.float32)).to(dev)), dim=0)
            wt_dg = torch.cat((wt_dev, torch.full((len(dg_obs),), dg_wt_val, dtype=torch.float32, device=dev)), dim=0)
            print(f"[V3-DAgger] Added {len(dg_obs)} samples -> total {obs_dg.shape[0]}", flush=True)
            _run_bc_epochs(max(2, min(10, epochs // 5)), obs_dg, raw_dg, wt_dg, lr * 0.14, lr * 0.02, "V3-DAgger")

    with torch.no_grad():
        dist = ppo.actor.distribution
        if hasattr(dist, "log_std_param"):
            dist.log_std_param.data.fill_(math.log(init_std))
        elif hasattr(dist, "std_param"):
            dist.std_param.data.fill_(init_std)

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
    bc_onnx = out / "bc_actor.onnx"
    bc_json = out / "bc_policy_v3.json"
    export_v3_onnx(
        ppo.actor,
        amap,
        bc_onnx,
        obs_dev[: min(64, obs_dev.shape[0])],
        metadata={
            "skill": "pickup",
            "phase_hz": float(V3_PICKUP_PHASE_HZ),
            "stage": "bc_warmstart",
            "samples": int(obs_dev.shape[0]),
            "action_gain": float(action_gain),
            "knee_bend_rad": float(knee_bend),
            "checkpoint": str(bc_ckpt),
            "checkpoint_update": 0,
        },
        receipt_path=bc_json,
    )
    print(f"[V3-BC] Saved {bc_ckpt} and {bc_onnx}", flush=True)
    checks = _verify_v3_bc_actor_cpu(bc_onnx, action_gain=action_gain, knee_bend=knee_bend)
    return {"bc_ckpt": str(bc_ckpt), "bc_onnx": str(bc_onnx), "bc_json": str(bc_json), "checks": checks}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=v3_artifacts_root() / "pickup" / "pickup_v3_bc")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--init-std", type=float, default=0.055)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--walk-dir", type=Path, default=None)
    ap.add_argument("--dataset-scale", type=float, default=1.0)
    ap.add_argument("--dagger", action="store_true")
    ap.add_argument("--no-dagger", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    res = train_v3_bc_warmstart(
        args.output,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        init_std=float(args.init_std),
        seed=int(args.seed),
        device=str(args.device),
        walk_dir=args.walk_dir,
        dataset_scale=float(args.dataset_scale),
        dagger=bool(args.dagger) and not bool(args.no_dagger),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
