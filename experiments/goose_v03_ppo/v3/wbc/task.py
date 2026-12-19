"""HOMIE + FALCON Whole-Body Loco-Manipulation GPU PPO Task & Targets (458-D -> 18-D, 100 Hz implicit-PD)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from tensordict import TensorDict
import torch
from torch import Tensor

from ...direct_locomotion import preserve_footprint, resting_center
from ...plant import RobotSpec, load_model, spec_for
from ..abi import (
    V3_BEAK_AXIS,
    V3_BEAK_CMD_IDX,
    V3_BEAK_MAX_RAD,
    V3_BEAK_MIN_RAD,
    V3_COMMAND_DIM,
    V3_COMMAND_SLICE,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HEIGHT_SCAN_STEP_M,
    V3_HEIGHT_SCAN_X_MIN,
    V3_HEIGHT_SCAN_Y_MIN,
    V3_HISTORY,
    V3_MODES,
    V3_NON_CYCLIC_CLOCK,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_POLICY_DT,
    V3_PREV_ACTION_SLICE,
    V3_UNIFIED_SCALE,
    V3UnifiedTargets,
    make_v3_observation,
    mirror_v3_actions,
    mirror_v3_actor_obs,
    v3_proprio_frame,
)
from ..locomotion.task import (
    ANKLE_CONT_TORQUE_NM,
    ANKLE_JOINT_IDX,
    DIRECTIONAL_LANE_CATS,
    DISCRETE_OBSTACLE_CATS,
    DISP_WINDOW_TICKS,
    LEG_CONT_TORQUE_NM,
    NON_BEAK_IDX,
    TILE_SAFE_BOUNDS,
    TILE_SPAWN_SPECS,
    VEL_EMA_ALPHA,
    compute_target_clear,
)
from ..terrain_arena import FLOOR_Z_BASE, V3_TERRAIN_CATEGORIES
from .ik import (
    WBC_BEAK_ACTIVE_INSET_RAD,
    WBC_COM_HEIGHT_RANGE,
    WBC_TORSO_PITCH_CMD_IDX,
    WBC_TORSO_PITCH_RANGE,
    WBC_UPPER_INSET_RAD,
)

WBC_ACTION_GAIN: float = 0.35
WBC_UPPER_GAIN: float = 0.55
WBC_UPPER_MAX_DELTA_RAD: float = 0.14
WBC_KNEE_BEND: float = 0.18
WBC_PHASE_HZ: float = 0.95
WBC_NOMINAL_COM_H: float = 0.326
WBC_PRIVILEGED_DIM: int = 229  # 223 loco priv + 6-D FALCON beak wrench (force_xyz/10, torque_xyz/2)

# Exact V3_UNIFIED_SCALE lower-body parity for zero-shift walk_v3 warm-start + full deep-squat ROM;
# upper 0:6 are 100% deterministic from obs[260:266]
WBC_ACTION_SCALE: tuple[float, ...] = V3_UNIFIED_SCALE

# 9 RUA manipulation + multi-terrain categories (all present in canonical 12-tile V3 arena)
WBC_TERRAIN_CATEGORIES: tuple[str, ...] = (
    "flat_micro",
    "slopes_multi",
    "rough_cobbles",
    "friction_compliance",
    "dynamic_perturb",
    "overhangs",
    "stairs_varied",
    "curbs_dropoffs",
    "sensor_actuator_dr",
)

STAND_MODE_CMD_IDX = 11 + V3_MODES.index("stand")
LOCO_MODE_CMD_IDX = 11 + V3_MODES.index("locomotion")

# Head-CoM -> beak_tip offset in head_roll local frame (verified from Goose MJCF)
_HEAD_COM_TO_BEAK_LOCAL: tuple[float, float, float] = (0.1098, 0.0014, -0.0397)


class V3LocoManipTargets(V3UnifiedTargets):
    """HOMIE/FALCON decoupled 458-D -> 18-D target map baked cleanly into exported ONNX.

    - Upper 6-DOF ``targets[..., 0:6]`` is 100% deterministic from ``obs[..., 260:266]``
      (``raw[..., 0:6]`` is completely ignored -> ZERO RL exploration noise on neck/head/beak),
      slew-limited from ``previous[..., 0:6]`` with ``upper_gain`` and ``upper_max_delta``,
      and enforces quiet-beak ``0.0 rad`` whenever ``cmd[9] == 0.0``.
    - Lower 12-DOF ``targets[..., 6:18]`` comes from 12-DOF lower-body PPO ``raw[..., 6:18]``,
      strictly clamped inside ``[cmd_lo, cmd_hi]`` and ``[hard_lo, hard_hi]``.
    """

    def __init__(
        self,
        spec: RobotSpec,
        *,
        action_gain: float = WBC_ACTION_GAIN,
        upper_gain: float = WBC_UPPER_GAIN,
        upper_max_delta: float = WBC_UPPER_MAX_DELTA_RAD,
        upper_inset: float = WBC_UPPER_INSET_RAD,
        beak_active_inset: float = WBC_BEAK_ACTIVE_INSET_RAD,
        knee_bend: float = WBC_KNEE_BEND,
        scale: Sequence[float] | None = WBC_ACTION_SCALE,
        beak_range: tuple[float, float] = (V3_BEAK_MIN_RAD, V3_BEAK_MAX_RAD),
    ) -> None:
        super().__init__(
            spec,
            action_gain=float(action_gain),
            knee_bend=float(knee_bend),
            scale=scale,
            beak_range=beak_range,
        )
        if not 0.0 < float(upper_gain) <= 1.0:
            raise ValueError(f"upper_gain must be in (0, 1], got {upper_gain}")
        if not 0.0 < float(upper_max_delta) <= 0.5:
            raise ValueError(f"upper_max_delta must be in (0, 0.5], got {upper_max_delta}")
        if not 0.0 <= float(upper_inset) <= 0.10:
            raise ValueError(f"upper_inset must be in [0, 0.10], got {upper_inset}")
        if not 0.0 <= float(beak_active_inset) <= 0.10:
            raise ValueError(f"beak_active_inset must be in [0, 0.10], got {beak_active_inset}")
        self.upper_gain = float(upper_gain)
        self.upper_max_delta = float(upper_max_delta)
        self.upper_inset = float(upper_inset)
        self.beak_active_inset = float(beak_active_inset)
        self.beak_active_min = min(-0.02, float(self.beak_min) + self.beak_active_inset)
        u_lo = self.lower[:5].maximum(self.hard_lo[:5]) + self.upper_inset
        u_hi = self.upper[:5].minimum(self.hard_hi[:5]) - self.upper_inset
        if bool((u_lo > u_hi).any()):
            raise ValueError("upper_inset collapsed upper-5 joint bounds")
        self.register_buffer("upper_inset_lo", u_lo)
        self.register_buffer("upper_inset_hi", u_hi)

    def forward(self, raw: Tensor, obs: Tensor) -> Tensor:
        if not torch.jit.is_tracing() and obs.shape[-1] != V3_OBS_DIM:
            raise ValueError(f"Expected {V3_OBS_DIM}-D V3 obs, got {obs.shape[-1]}")

        previous = self.position(obs[..., V3_PREV_ACTION_SLICE])
        command = obs[..., V3_COMMAND_SLICE]

        # 1. Upper 6-DOF [0:6]: 100% deterministic tracking of obs[260:266] (raw[..., 0:6] ignored)
        # Soft-stop inset (0.030 rad on upper-5, 0.015 rad on active beak) prevents 0.5 kg payload sag past hard stops
        cmd_upper5 = command[..., 4:9].maximum(self.upper_inset_lo).minimum(self.upper_inset_hi)
        cmd_beak = command[..., V3_BEAK_CMD_IDX].clamp(self.beak_active_min, self.beak_max)
        desired_upper = torch.cat((cmd_upper5, cmd_beak[..., None]), dim=-1)
        upper_step = (self.upper_gain * (desired_upper - previous[..., :6])).clamp(
            -self.upper_max_delta, self.upper_max_delta
        )
        upper_raw = previous[..., :6] + upper_step
        upper5_out = upper_raw[..., :5].maximum(self.upper_inset_lo).minimum(self.upper_inset_hi)
        beak_enabled = command[..., V3_BEAK_CMD_IDX] != 0.0
        beak_out = torch.where(
            beak_enabled,
            upper_raw[..., V3_BEAK_AXIS].clamp(self.beak_active_min, self.beak_max),
            torch.zeros_like(upper_raw[..., V3_BEAK_AXIS]),
        )
        upper_targets = torch.cat((upper5_out, beak_out[..., None]), dim=-1)

        # 2. Lower 12-DOF [6:18]: PPO residual action around mid-stance center
        action_leg = raw[..., 6:18].clamp(-1.0, 1.0)
        desired_leg = (self.center[6:18] + self.scale[6:18] * action_leg).maximum(self.lower[6:18]).minimum(
            self.upper[6:18]
        )
        leg_targets = previous[..., 6:18] + self.action_gain * (desired_leg - previous[..., 6:18])

        targets = torch.cat((upper_targets, leg_targets), dim=-1)
        targets = targets.maximum(self.lower).minimum(self.upper)
        return targets.maximum(self.hard_lo).minimum(self.hard_hi)

    def contract_dict(self) -> dict[str, Any]:
        base = super().contract_dict()
        base.update(
            {
                "action_map_type": "V3LocoManipTargets",
                "upper_deterministic_tracking": True,
                "upper_gain": float(self.upper_gain),
                "upper_max_delta_rad": float(self.upper_max_delta),
                "upper_inset_rad": float(self.upper_inset),
                "beak_active_min_rad": float(self.beak_active_min),
                "cmd10_semantic": "target_torso_pitch_rad",
                "target_com_height_range_m": list(WBC_COM_HEIGHT_RANGE),
                "target_torso_pitch_range_rad": list(WBC_TORSO_PITCH_RANGE),
            }
        )
        return base


def make_v3_wbc_action_map(
    spec: RobotSpec,
    *,
    action_gain: float = WBC_ACTION_GAIN,
    upper_gain: float = WBC_UPPER_GAIN,
    upper_max_delta: float = WBC_UPPER_MAX_DELTA_RAD,
    upper_inset: float = WBC_UPPER_INSET_RAD,
    beak_active_inset: float = WBC_BEAK_ACTIVE_INSET_RAD,
    knee_bend: float = WBC_KNEE_BEND,
) -> V3LocoManipTargets:
    return V3LocoManipTargets(
        spec,
        action_gain=float(action_gain),
        upper_gain=float(upper_gain),
        upper_max_delta=float(upper_max_delta),
        upper_inset=float(upper_inset),
        beak_active_inset=float(beak_active_inset),
        knee_bend=float(knee_bend),
        scale=WBC_ACTION_SCALE,
        beak_range=(V3_BEAK_MIN_RAD, V3_BEAK_MAX_RAD),
    )


def _body_frame_xy(vec_world_xy: Tensor, torso_rot: Tensor) -> Tensor:
    fwd = torso_rot[..., :2, 0]
    fwd = fwd / torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
    vx = (vec_world_xy * fwd).sum(dim=-1)
    vy = -vec_world_xy[..., 0] * fwd[..., 1] + vec_world_xy[..., 1] * fwd[..., 0]
    return torch.stack((vx, vy), dim=-1)


def _euler_yaw_quat_wxyz(yaw: Tensor) -> Tensor:
    half = 0.5 * yaw
    z = torch.zeros_like(yaw)
    return torch.stack((torch.cos(half), z, z, torch.sin(half)), dim=-1)


def torso_pitch_roll_from_rot(torso_rot: Tensor) -> tuple[Tensor, Tensor]:
    """Extract (pitch_rad, roll_rad) from torso rotation matrix R (..., 3, 3).

    Convention: +pitch = forward bow toward floor (R[2,0] = -sin(pitch)); +roll = right tilt.
    """
    r20 = torso_rot[..., 2, 0]
    r21 = torso_rot[..., 2, 1]
    r22 = torso_rot[..., 2, 2]
    pitch = torch.atan2(-r20, torch.sqrt((r21 * r21 + r22 * r22).clamp_min(1e-12)))
    roll = torch.atan2(r21, r22)
    return pitch, roll


def _head_lever_world(world: Any, device: torch.device) -> Tensor:
    """Return world-frame lever vector (beak_tip - head_roll_com) in shape [N, 3]."""
    if hasattr(world, "worlds"):
        parts: list[Tensor] = []
        for sub in world.worlds:
            if hasattr(sub, "wdata") and hasattr(sub, "wp") and hasattr(sub, "_xipos_all"):
                tip = sub.wp.to_torch(sub.wdata.site_xpos)[:, sub.beak_site_id, :]
                hcom = sub._xipos_all[:, sub.head_body_id, :]
                parts.append((tip - hcom).to(device=device, dtype=torch.float32))
            else:
                local = torch.tensor(_HEAD_COM_TO_BEAK_LOCAL, device=device, dtype=torch.float32)
                parts.append(torch.einsum("nij,j->ni", sub.torso_rot.to(device), local))
        return torch.cat(parts, dim=0)
    if hasattr(world, "wdata") and hasattr(world, "wp") and hasattr(world, "_xipos_all"):
        tip = world.wp.to_torch(world.wdata.site_xpos)[:, world.beak_site_id, :]
        hcom = world._xipos_all[:, world.head_body_id, :]
        return (tip - hcom).to(device=device, dtype=torch.float32)
    if hasattr(world, "beak_tip_pos") and hasattr(world, "head_com_pos"):
        return (world.beak_tip_pos - world.head_com_pos).to(device=device, dtype=torch.float32)
    local = torch.tensor(_HEAD_COM_TO_BEAK_LOCAL, device=device, dtype=torch.float32)
    return torch.einsum("nij,j->ni", world.torso_rot.to(device), local)


@torch.no_grad()
def set_head_wrench(
    world: Any,
    force_xyz: Tensor,
    torque_xyz: Tensor | None = None,
) -> None:
    """Apply world-frame external wrench onto head_roll body in-place without modifying terrain_arena.py.

    Compatible with V3DualMassTerrainWorld (CUDA graph safe), V3GPUTerrainWorld, and CPU/mock worlds.
    Note: V3GPUTerrainWorld.step() only modifies xfrc_applied[:, torso_id, :3], leaving head_body_id intact.
    """
    if hasattr(world, "set_head_wrench"):
        world.set_head_wrench(force_xyz, torque_xyz)
        return

    def _write_single(sub: Any, f_sub: Tensor, t_sub: Tensor | None) -> None:
        dev = sub.device
        f_t = torch.as_tensor(f_sub, device=dev, dtype=torch.float32)
        t_t = torch.as_tensor(t_sub, device=dev, dtype=torch.float32) if t_sub is not None else None
        if hasattr(sub, "compute_stream") and dev.type == "cuda":
            caller = torch.cuda.current_stream(dev)
            sub.compute_stream.wait_stream(caller)
            with torch.cuda.stream(sub.compute_stream):
                sub.xfrc_applied[:, sub.head_body_id, :3] = f_t
                if t_t is not None:
                    sub.xfrc_applied[:, sub.head_body_id, 3:6] = t_t
                else:
                    sub.xfrc_applied[:, sub.head_body_id, 3:6] = 0.0
            caller.wait_stream(sub.compute_stream)
        elif hasattr(sub, "xfrc_applied") and hasattr(sub, "head_body_id"):
            sub.xfrc_applied[:, sub.head_body_id, :3] = f_t
            if t_t is not None:
                sub.xfrc_applied[:, sub.head_body_id, 3:6] = t_t
            else:
                sub.xfrc_applied[:, sub.head_body_id, 3:6] = 0.0

    if hasattr(world, "worlds"):
        half = int(world.half)
        f_all = torch.as_tensor(force_xyz, dtype=torch.float32)
        t_all = torch.as_tensor(torque_xyz, dtype=torch.float32) if torque_xyz is not None else None
        _write_single(world.light_world, f_all[:half], t_all[:half] if t_all is not None else None)
        _write_single(world.heavy_world, f_all[half:], t_all[half:] if t_all is not None else None)
        return

    _write_single(world, force_xyz, torque_xyz)


def mirror_wbc_actor_obs(obs: Tensor) -> Tensor:
    """Mirror (..., 458) V3 WBC actor obs across XZ plane (cmd[10] pitch sign == +1.0, clock flips only in loco)."""
    mirrored_static = mirror_v3_actor_obs(obs, flip_gait_clock=False)
    is_loco = obs[..., V3_COMMAND_SLICE.start + LOCO_MODE_CMD_IDX] > 0.5
    if not bool(is_loco.any()):
        return mirrored_static
    mirrored_cyclic = mirror_v3_actor_obs(obs, flip_gait_clock=True)
    return torch.where(is_loco.unsqueeze(-1), mirrored_cyclic, mirrored_static)


def mirror_wbc_privileged_obs(priv: Tensor) -> Tensor:
    """Mirror (..., 229) WBC privileged obs across XZ plane (including 6-D FALCON beak wrench)."""
    if priv.shape[-1] != WBC_PRIVILEGED_DIM:
        raise ValueError(f"Expected {WBC_PRIVILEGED_DIM}-D WBC privileged obs, got {priv.shape[-1]}")
    prefix = priv.shape[:-1]
    vel_m = priv[..., 0:3] * priv.new_tensor((1.0, -1.0, 1.0))
    heights = priv[..., 3:5]
    clear_m = torch.stack((priv[..., 6], priv[..., 5]), dim=-1)
    load_m = torch.stack((priv[..., 8], priv[..., 7]), dim=-1)
    slip_m = torch.stack((priv[..., 10], priv[..., 9]), dim=-1)
    mid_block = priv[..., 11:18]
    torso_wrench_m = priv[..., 18:20] * priv.new_tensor((1.0, -1.0))
    flags_tiles = priv[..., 20:34]
    clean_scan_m = (
        priv[..., 34:221]
        .reshape(*prefix, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        .flip(-1)
        .reshape(*prefix, V3_HEIGHT_SCAN_DIM)
    )
    swing_w_m = torch.stack((priv[..., 222], priv[..., 221]), dim=-1)
    # 6-D head/beak wrench in world/ego frame: (fx, fy, fz, tx, ty, tz) -> (+, -, +, -, +, -)
    head_wrench_m = priv[..., 223:229] * priv.new_tensor((1.0, -1.0, 1.0, -1.0, 1.0, -1.0))
    return torch.cat(
        (
            vel_m,
            heights,
            clear_m,
            load_m,
            slip_m,
            mid_block,
            torso_wrench_m,
            flags_tiles,
            clean_scan_m,
            swing_w_m,
            head_wrench_m,
        ),
        dim=-1,
    )


def loco_manip_symmetry_augment(
    env: Any = None,
    obs: TensorDict | None = None,
    actions: Tensor | None = None,
) -> tuple[TensorDict | None, Tensor | None]:
    """RSL-RL XZ plane mirror augmentation for 458-D WBC actor, 229-D privileged, and 18-D actions."""
    del env
    aug_obs: TensorDict | None = None
    if obs is not None:
        out: dict[str, Tensor] = {}
        for k, v in obs.items():
            if k == "actor":
                vm = mirror_wbc_actor_obs(v)
            elif k == "privileged":
                vm = mirror_wbc_privileged_obs(v)
            else:
                vm = v
            out[k] = torch.cat((v, vm), dim=0)
        aug_obs = TensorDict(out, batch_size=[int(obs.batch_size[0]) * 2], device=obs.device)
    aug_act: Tensor | None = None
    if actions is not None:
        aug_act = torch.cat((actions, mirror_v3_actions(actions)), dim=0)
    return aug_obs, aug_act


# Validated mid-obstacle training spawns (50% of resets on hard tiles; NEVER modifies TILE_SPAWN_SPECS[tile][0]!)
WBC_MID_OBSTACLE_SPAWN_SPECS: dict[str, tuple[tuple[float, float, float, float, float, float], ...]] = {
    "slopes_multi": (
        (0.05, 0.00, FLOOR_Z_BASE, 0.0, 0.15, 0.05),
        (0.85, 0.00, FLOOR_Z_BASE + 0.21, 0.0, 0.15, 0.04),
        (1.65, 0.00, FLOOR_Z_BASE + 0.38, 0.0, 0.15, 0.05),
    ),
    "stairs_varied": (
        (-0.02, 0.00, FLOOR_Z_BASE, 0.0, 0.12, 0.04),
        (0.59, 0.00, FLOOR_Z_BASE + 0.155, 0.0, 0.10, 0.03),
        (0.93, 0.00, FLOOR_Z_BASE + 0.275, 0.0, 0.10, 0.03),
        (1.31, 0.00, FLOOR_Z_BASE + 0.355, 0.0, 0.10, 0.03),
    ),
    "curbs_dropoffs": (
        (0.00, 0.00, FLOOR_Z_BASE, 0.0, 0.12, 0.04),
        (0.70, 0.00, FLOOR_Z_BASE + 0.122, 0.0, 0.15, 0.05),
        (1.65, 0.00, FLOOR_Z_BASE + 0.182, 0.0, 0.15, 0.05),
    ),
    "overhangs": (
        (0.10, 0.00, FLOOR_Z_BASE, 0.0, 0.15, 0.05),
        (2.15, 0.00, FLOOR_Z_BASE, math.pi, 0.15, 0.05),
    ),
    "rough_cobbles": (
        (0.48, 0.00, FLOOR_Z_BASE + 0.065, 0.0, math.pi, 0.04),
        (0.96, 0.00, FLOOR_Z_BASE + 0.065, 0.0, math.pi, 0.04),
        (0.48, 0.46, FLOOR_Z_BASE + 0.065, 0.0, math.pi, 0.04),
        (0.48, -0.46, FLOOR_Z_BASE + 0.065, 0.0, math.pi, 0.04),
    ),
    "friction_compliance": (
        (0.85, 0.55, FLOOR_Z_BASE, 0.0, math.pi, 0.08),
        (0.85, -0.55, FLOOR_Z_BASE, 0.0, math.pi, 0.08),
        (2.05, 0.00, FLOOR_Z_BASE, 0.0, math.pi, 0.08),
    ),
}

# Hip yaw/roll indices (right_hip_yaw=6, right_hip_roll=7, left_hip_yaw=12, left_hip_roll=13)
HIP_YAW_ROLL_IDX: tuple[int, ...] = (6, 7, 12, 13)


def _wbc_terrain_weights(level: float, categories: Sequence[str]) -> list[float]:
    lv = min(1.0, max(0.0, float(level)))
    # Stage 0: flat_micro + friction + sensor_dr + early slopes/cobbles exposure
    w0 = {
        "flat_micro": 0.46,
        "friction_compliance": 0.22,
        "sensor_actuator_dr": 0.20,
        "slopes_multi": 0.06,
        "rough_cobbles": 0.06,
    }
    # Stage 1: add slopes, cobbles, dynamic_perturb, overhangs, early stairs/curbs
    w1 = {
        "flat_micro": 0.20,
        "slopes_multi": 0.14,
        "rough_cobbles": 0.13,
        "friction_compliance": 0.12,
        "sensor_actuator_dr": 0.11,
        "dynamic_perturb": 0.10,
        "overhangs": 0.10,
        "stairs_varied": 0.05,
        "curbs_dropoffs": 0.05,
    }
    # Stage 2: full 9-terrain RUA mix upweighting hard multi-terrain categories
    w2 = {
        "flat_micro": 0.14,
        "slopes_multi": 0.14,
        "rough_cobbles": 0.13,
        "stairs_varied": 0.12,
        "curbs_dropoffs": 0.11,
        "friction_compliance": 0.10,
        "overhangs": 0.10,
        "dynamic_perturb": 0.08,
        "sensor_actuator_dr": 0.08,
    }
    raw: list[float] = []
    for c in categories:
        if lv < 0.30:
            t = lv / 0.30
            val = (1.0 - t) * w0.get(c, 0.0) + t * w1.get(c, 0.0)
        else:
            t = min(1.0, (lv - 0.30) / 0.55)
            val = (1.0 - t) * w1.get(c, 0.0) + t * w2.get(c, 0.0)
        raw.append(max(0.0, float(val)))
    s = sum(raw)
    if s <= 1e-9:
        return [1.0 / len(categories)] * len(categories)
    return [v / s for v in raw]


class V3LocoManipTask:
    """HOMIE + FALCON 12-DOF lower-body whole-body balance & locomotion PPO task (458-D -> 18-D).

    Trains the lower-body cerebellum to balance across deep squat heights [0.145, 0.340] m,
    active forward torso pitch [-0.10, +0.65] rad (cmd[10]), omnidirectional walking across
    multi-terrain tiles, arbitrary HOMIE 6-DOF upper-body trajectories, and FALCON 3D beak
    payload/wrench disturbances (0..6 N vertical payload + ±4 N lateral/fore-aft wrench).
    """

    def __init__(
        self,
        world: Any,
        *,
        episode_s: float = 12.0,
        action_gain: float = WBC_ACTION_GAIN,
        upper_gain: float = WBC_UPPER_GAIN,
        upper_max_delta: float = WBC_UPPER_MAX_DELTA_RAD,
        knee_bend: float = WBC_KNEE_BEND,
        phase_hz: float = WBC_PHASE_HZ,
        init_curr_level: float = 0.0,
        enable_falcon_wrench: bool = True,
        seed: int = 17,
    ) -> None:
        self.world = world
        self.dev = world.device
        self.num_envs = int(world.num_envs)
        self.episode_steps = max(1, int(round(float(episode_s) / V3_POLICY_DT)))
        self.phase_hz = float(phase_hz)
        self.enable_falcon_wrench = bool(enable_falcon_wrench)
        self.rng = torch.Generator(device=self.dev).manual_seed(int(seed))

        self.spec = world.spec
        self.actions = make_v3_wbc_action_map(
            self.spec,
            action_gain=float(action_gain),
            upper_gain=float(upper_gain),
            upper_max_delta=float(upper_max_delta),
            knee_bend=float(knee_bend),
        ).to(self.dev)

        self.qadr = torch.as_tensor(self.spec.qpos_adr, dtype=torch.long, device=self.dev)
        self.vadr = torch.as_tensor(self.spec.qvel_adr, dtype=torch.long, device=self.dev)
        self.neutral = torch.as_tensor(self.spec.neutral, dtype=torch.float32, device=self.dev)
        self.center = self.actions.center.to(self.dev)
        self.encoded_center = self.actions.encode(self.center)
        self.hard_lo = self.actions.hard_lo.to(self.dev)
        self.hard_hi = self.actions.hard_hi.to(self.dev)
        self.cmd_lo = self.actions.lower.to(self.dev)
        self.cmd_hi = self.actions.upper.to(self.dev)
        self.spec_kp = torch.as_tensor(self.spec.kp, dtype=torch.float32, device=self.dev)
        self.spec_kd = torch.as_tensor(self.spec.kd, dtype=torch.float32, device=self.dev)
        self.ankle_idx = torch.tensor(ANKLE_JOINT_IDX, dtype=torch.long, device=self.dev)
        self.hip_yr_idx = torch.tensor(HIP_YAW_ROLL_IDX, dtype=torch.long, device=self.dev)
        self.non_beak_idx = torch.tensor(NON_BEAK_IDX, dtype=torch.long, device=self.dev)
        self.leg_cont = torch.tensor(LEG_CONT_TORQUE_NM, dtype=torch.float32, device=self.dev)
        self.ankle_cont = torch.tensor(ANKLE_CONT_TORQUE_NM, dtype=torch.float32, device=self.dev)

        # Dual-mass resting crouch spawn qpos
        base_qpos_list: list[np.ndarray] = []
        for mass_name in ("light", "heavy"):
            m_ref = load_model(mass_name)
            s_ref = spec_for(mass_name, m_ref)
            q_ref = preserve_footprint(s_ref, mass_name, resting_center(s_ref, knee_bend)).astype(np.float32)
            q_ref[2] -= float(FLOOR_Z_BASE)
            base_qpos_list.append(q_ref)
        self.base_qpos_by_mass = torch.as_tensor(np.stack(base_qpos_list, axis=0), dtype=torch.float32, device=self.dev)

        # Map world layout tiles to canonical V3_TERRAIN_CATEGORIES
        self.cat_to_world_tile = torch.zeros(len(V3_TERRAIN_CATEGORIES), dtype=torch.long, device=self.dev)
        self.cat_center_xy = torch.zeros((len(V3_TERRAIN_CATEGORIES), 2), dtype=torch.float32, device=self.dev)
        self.cat_bounds = torch.zeros((len(V3_TERRAIN_CATEGORIES), 4), dtype=torch.float32, device=self.dev)
        self.is_discrete_cat = torch.zeros(len(V3_TERRAIN_CATEGORIES), dtype=torch.bool, device=self.dev)
        self.is_lane_cat = torch.zeros(len(V3_TERRAIN_CATEGORIES), dtype=torch.bool, device=self.dev)
        self.cat_spawns: list[Tensor] = []
        self.cat_mid_spawns: list[Tensor | None] = []

        layout = getattr(world, "layout", None)
        avail_tiles = {t.tile_id: (ti, t) for ti, t in enumerate(layout.tiles)} if layout is not None else {}
        self.active_categories: tuple[str, ...] = tuple(
            c for c in WBC_TERRAIN_CATEGORIES if (not avail_tiles or c in avail_tiles)
        )
        if not self.active_categories:
            self.active_categories = tuple(avail_tiles.keys()) if avail_tiles else ("flat_micro",)

        for ci, cat in enumerate(V3_TERRAIN_CATEGORIES):
            if cat in avail_tiles:
                ti, t = avail_tiles[cat]
                self.cat_to_world_tile[ci] = int(ti)
                self.cat_center_xy[ci, 0] = float(t.center_xy[0])
                self.cat_center_xy[ci, 1] = float(t.center_xy[1])
            elif avail_tiles:
                first_t = layout.tiles[0]
                self.cat_to_world_tile[ci] = 0
                self.cat_center_xy[ci, 0] = float(first_t.center_xy[0])
                self.cat_center_xy[ci, 1] = float(first_t.center_xy[1])
            b = TILE_SAFE_BOUNDS.get(cat, (-0.85, 2.15, -0.85, 0.85))
            self.cat_bounds[ci] = torch.tensor(b, dtype=torch.float32, device=self.dev)
            self.is_discrete_cat[ci] = cat in DISCRETE_OBSTACLE_CATS
            self.is_lane_cat[ci] = cat in DIRECTIONAL_LANE_CATS
            sp_rows = TILE_SPAWN_SPECS.get(cat, ((0.0, 0.0, FLOOR_Z_BASE, 0.0, math.pi, 0.20),))
            self.cat_spawns.append(torch.tensor(sp_rows, dtype=torch.float32, device=self.dev))
            mid_rows = WBC_MID_OBSTACLE_SPAWN_SPECS.get(cat)
            self.cat_mid_spawns.append(
                torch.tensor(mid_rows, dtype=torch.float32, device=self.dev) if mid_rows is not None else None
            )

        self.active_cat_indices = torch.tensor(
            [V3_TERRAIN_CATEGORIES.index(c) for c in self.active_categories],
            dtype=torch.long,
            device=self.dev,
        )
        self.flat_cat_idx = V3_TERRAIN_CATEGORIES.index("flat_micro")
        self.overhangs_cat_idx = V3_TERRAIN_CATEGORIES.index("overhangs")
        self.rough_cobbles_cat_idx = V3_TERRAIN_CATEGORIES.index("rough_cobbles")
        self.dynamic_perturb_cat_idx = V3_TERRAIN_CATEGORIES.index("dynamic_perturb")
        self.slopes_cat_idx = V3_TERRAIN_CATEGORIES.index("slopes_multi")

        # Height-scan cell indices matching locomotion/task.py for local floor estimation
        self.local_scan_idx = torch.tensor(
            [ix * V3_HEIGHT_SCAN_NY + iy for ix in (3, 4, 5) for iy in (4, 5, 6)],
            dtype=torch.long,
            device=self.dev,
        )
        self.ahead_scan_idx = torch.tensor(
            [ix * V3_HEIGHT_SCAN_NY + iy for ix in (6, 7, 8, 9) for iy in (4, 5, 6)],
            dtype=torch.long,
            device=self.dev,
        )

        # Dual-mass corner bookkeeping
        if hasattr(world, "env_mass_id"):
            self.env_mass_id = world.env_mass_id.to(self.dev).long()
            self.env_corner_id = world.env_corner_id.to(self.dev).long()
        else:
            self.env_mass_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.dev)
            self.env_corner_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.dev)

        # Curriculum & progress
        self.progress = 0.0
        self.curr_level = min(1.0, max(0.0, float(init_curr_level)))
        self.cat_ema = torch.full((len(V3_TERRAIN_CATEGORIES),), 0.5, dtype=torch.float32, device=self.dev)

        # Per-env rollout tensors
        self.age = torch.zeros(self.num_envs, dtype=torch.long, device=self.dev)
        self.seg_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.dev)
        self.seg_len = torch.full((self.num_envs,), 120, dtype=torch.long, device=self.dev)
        self.env_cat_id = torch.full((self.num_envs,), self.flat_cat_idx, dtype=torch.long, device=self.dev)
        self.lane_target_yaw = torch.zeros(self.num_envs, dtype=torch.float32, device=self.dev)
        self.lane_side_offset = torch.zeros(self.num_envs, dtype=torch.float32, device=self.dev)
        self.target_yaw = torch.zeros(self.num_envs, dtype=torch.float32, device=self.dev)

        self.in_stand = torch.ones(self.num_envs, dtype=torch.bool, device=self.dev)
        self.is_floor_reach = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        self.cmd_vel = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.cmd_height = torch.full((self.num_envs,), WBC_NOMINAL_COM_H, dtype=torch.float32, device=self.dev)
        self.cmd_height_base = torch.full((self.num_envs,), WBC_NOMINAL_COM_H, dtype=torch.float32, device=self.dev)
        self.cmd_pitch = torch.zeros(self.num_envs, dtype=torch.float32, device=self.dev)
        self.cmd_pitch_target = torch.zeros(self.num_envs, dtype=torch.float32, device=self.dev)
        self.cmd_height_target = torch.full((self.num_envs,), WBC_NOMINAL_COM_H, dtype=torch.float32, device=self.dev)
        self.stop_anchor_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.dev)

        # HOMIE smooth upper-body 6-DOF trajectory state
        self.upper_base = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.dev)
        self.upper_amp = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.dev)
        self.upper_freq = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.dev)
        self.upper_phase = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.dev)
        self.beak_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        self.cmd_upper = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.dev)

        # FALCON 3D beak payload & external wrench state (applied at beak_tip via head_body_id)
        self.falcon_payload_n = torch.zeros(self.num_envs, dtype=torch.float32, device=self.dev)
        self.falcon_ext_force_b = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.falcon_ext_torque_b = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.head_wrench_world = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.dev)

        # Observation / history / gait buffers
        self.command = torch.zeros((self.num_envs, V3_COMMAND_DIM), dtype=torch.float32, device=self.dev)
        self.phase = torch.zeros(self.num_envs, dtype=torch.float32, device=self.dev)
        self.clock = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.dev)
        self.previous = self.encoded_center.unsqueeze(0).expand(self.num_envs, -1).clone()
        self.last_target = self.center.unsqueeze(0).expand(self.num_envs, -1).clone()
        self.prev_target_delta = torch.zeros((self.num_envs, V3_N_JOINTS), dtype=torch.float32, device=self.dev)
        self.history = torch.zeros((self.num_envs, V3_HISTORY, V3_FRAME_DIM), dtype=torch.float32, device=self.dev)
        self.extero_valid = torch.ones((self.num_envs, 1), dtype=torch.float32, device=self.dev)
        self.actor_scan = torch.zeros((self.num_envs, V3_HEIGHT_SCAN_DIM), dtype=torch.float32, device=self.dev)

        self.prev_com = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.com_vel_world = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.filtered_vel = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.com_xy_hist = torch.zeros((self.num_envs, DISP_WINDOW_TICKS, 2), dtype=torch.float32, device=self.dev)
        self.prev_foot_xy = torch.zeros((self.num_envs, 2, 2), dtype=torch.float32, device=self.dev)
        self.prev_foot_contact = torch.ones((self.num_envs, 2), dtype=torch.bool, device=self.dev)
        self.stance_ticks = torch.full((self.num_envs, 2), 2, dtype=torch.long, device=self.dev)
        self.last_stance_ticks = torch.full((self.num_envs, 2), 16, dtype=torch.long, device=self.dev)
        self.air_ticks = torch.zeros((self.num_envs, 2), dtype=torch.long, device=self.dev)
        self.cur_clean_air_ticks = torch.zeros((self.num_envs, 2), dtype=torch.long, device=self.dev)
        self.peak_clean_air_ticks = torch.zeros((self.num_envs, 2), dtype=torch.long, device=self.dev)
        self.peak_swing_clear = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.dev)
        self.last_td_side = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.dev)
        self.stately_step_ema = torch.full((self.num_envs,), 0.55, dtype=torch.float32, device=self.dev)
        self.phase_lock_ema = torch.full((self.num_envs,), 0.55, dtype=torch.float32, device=self.dev)

        self.hb_streak = torch.zeros(self.num_envs, dtype=torch.long, device=self.dev)
        self.ep_rom_clean = torch.ones(self.num_envs, dtype=torch.bool, device=self.dev)
        self.ep_sp_clean = torch.ones(self.num_envs, dtype=torch.bool, device=self.dev)
        self.ep_hb_clean = torch.ones(self.num_envs, dtype=torch.bool, device=self.dev)

        self.reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.dev), stagger_phase=True)

    def set_progress(self, progress: float) -> None:
        self.progress = min(1.0, max(0.0, float(progress)))
        # Smooth monotonic curriculum unlock reaching 1.0 by 75% progress
        self.curr_level = max(self.curr_level, min(1.0, self.progress / 0.75))

    def _current_blind_mask(self) -> Tensor:
        if hasattr(self.world, "worlds"):
            return torch.cat([w.sensor_dr.env_blind for w in self.world.worlds], dim=0)
        if hasattr(self.world, "sensor_dr"):
            return self.world.sensor_dr.env_blind
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)

    def _local_ground_and_foot_state(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        w = self.world
        root_z = w.qpos[:, 2]
        local_scan = w.raw_height_scan[:, self.local_scan_idx]
        valid_scan = local_scan > -0.95
        valid_cnt = valid_scan.sum(dim=1)
        safe_scan = torch.where(valid_scan, local_scan, torch.zeros_like(local_scan))
        scan_floor = root_z + safe_scan.sum(dim=1) / valid_cnt.clamp_min(1).float()
        floor_z = torch.where(valid_cnt >= 3, scan_floor, torch.full_like(root_z, FLOOR_Z_BASE))

        ahead_scan = w.raw_height_scan[:, self.ahead_scan_idx]
        ahead_valid = ahead_scan > -0.95
        ahead_z = torch.where(ahead_valid, root_z[:, None] + ahead_scan, floor_z[:, None])
        ahead_step = (ahead_z.amax(dim=1) - floor_z).clamp(0.0, 0.30)
        ahead_gap = (~ahead_valid).float().mean(dim=1)

        # Sample scan cell underneath each foot
        fwd = w.torso_rot[:, :2, 0]
        fwd = fwd / torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
        foot_rel_w = w.foot_pos[:, :, :2] - w.qpos[:, None, :2]
        fx_b = foot_rel_w[:, :, 0] * fwd[:, None, 0] + foot_rel_w[:, :, 1] * fwd[:, None, 1]
        fy_b = -foot_rel_w[:, :, 0] * fwd[:, None, 1] + foot_rel_w[:, :, 1] * fwd[:, None, 0]
        ix = torch.round((fx_b - V3_HEIGHT_SCAN_X_MIN) / V3_HEIGHT_SCAN_STEP_M).long().clamp(0, V3_HEIGHT_SCAN_NX - 1)
        iy = torch.round((fy_b - V3_HEIGHT_SCAN_Y_MIN) / V3_HEIGHT_SCAN_STEP_M).long().clamp(0, V3_HEIGHT_SCAN_NY - 1)
        cell_idx = ix * V3_HEIGHT_SCAN_NY + iy
        foot_scan = torch.gather(w.raw_height_scan, 1, cell_idx)
        foot_void = foot_scan <= -0.95
        foot_ground_z = torch.where(foot_void, floor_z[:, None], root_z[:, None] + foot_scan)
        foot_clear = (w.foot_pos[:, :, 2] - 0.020 - foot_ground_z).clamp(0.0, 0.35)
        return floor_z, foot_clear, ahead_step, ahead_gap, foot_void

    def _compute_overhang_crouch(self) -> Tensor:
        is_ovr = self.env_cat_id == self.overhangs_cat_idx
        if not bool(is_ovr.any()):
            return self.cmd_height_target
        local_x = self.world.torso_com[:, 0] - self.cat_center_xy[self.env_cat_id, 0]
        under_beam = is_ovr & (local_x >= -0.05) & (local_x <= 1.85)
        return torch.where(under_beam, torch.minimum(self.cmd_height_target, torch.full_like(self.cmd_height_target, 0.24)), self.cmd_height_target)

    def _sample_falcon_wrench(self, idx: Tensor) -> None:
        m = int(idx.numel())
        if not self.enable_falcon_wrench or m == 0:
            self.falcon_payload_n[idx] = 0.0
            self.falcon_ext_force_b[idx] = 0.0
            self.falcon_ext_torque_b[idx] = 0.0
            return
        # Curriculum ramp: 35% -> 100% wrench magnitude by curr_level=0.50; keep 15% unloaded.
        # Bimodal loaded DR: 45% focused on 10..150 g mouth-carried cargo band (0.10..1.50 N matching blue/red/standard),
        # 55% heavy FALCON payload (1.50..6.00 N * scale) covering 0.40..0.50 kg Suite A balance bench.
        scale = 0.35 + 0.65 * min(1.0, self.curr_level / 0.50)
        loaded = torch.rand(m, device=self.dev, generator=self.rng) < 0.85
        is_cargo_band = torch.rand(m, device=self.dev, generator=self.rng) < 0.45
        cargo_pay_n = 0.10 + 1.40 * torch.rand(m, device=self.dev, generator=self.rng)  # 10..153 g
        heavy_hi = max(1.55, 6.0 * scale)
        heavy_pay_n = 1.50 + (heavy_hi - 1.50) * torch.rand(m, device=self.dev, generator=self.rng)
        pay_n = torch.where(
            loaded,
            torch.where(is_cargo_band, cargo_pay_n, heavy_pay_n),
            torch.zeros(m, device=self.dev),
        )
        ext_active = torch.rand(m, device=self.dev, generator=self.rng) < 0.65
        u_f = 2.0 * torch.rand((m, 3), device=self.dev, generator=self.rng) - 1.0
        f_lim_heavy = torch.tensor((4.0 * scale, 4.0 * scale, 1.5 * scale), device=self.dev)
        f_lim_cargo = torch.tensor((1.5 * scale, 1.5 * scale, 0.6 * scale), device=self.dev)
        f_lim = torch.where((loaded & is_cargo_band)[:, None], f_lim_cargo[None, :], f_lim_heavy[None, :])
        f_ext = torch.where(ext_active[:, None], u_f * f_lim, torch.zeros((m, 3), device=self.dev))
        u_t = 2.0 * torch.rand((m, 3), device=self.dev, generator=self.rng) - 1.0
        t_ext = torch.where(ext_active[:, None], u_t * (0.15 * scale), torch.zeros((m, 3), device=self.dev))
        self.falcon_payload_n[idx] = pay_n
        self.falcon_ext_force_b[idx] = f_ext
        self.falcon_ext_torque_b[idx] = t_ext

    def _apply_falcon_wrench(self) -> None:
        if not self.enable_falcon_wrench:
            self.head_wrench_world.zero_()
            set_head_wrench(self.world, self.head_wrench_world[:, :3], self.head_wrench_world[:, 3:6])
            return
        rot = self.world.torso_rot  # (N, 3, 3)
        # Rotate body-frame external force/torque into world frame + add world-downward payload (-Z)
        f_world = torch.einsum("nij,nj->ni", rot, self.falcon_ext_force_b)
        f_world[:, 2] = f_world[:, 2] - self.falcon_payload_n
        t_extra_world = torch.einsum("nij,nj->ni", rot, self.falcon_ext_torque_b)
        # Exact moment arm at head_roll CoM from beak_tip force: r_lever x f_world
        r_lever = _head_lever_world(self.world, self.dev)
        t_world = torch.linalg.cross(r_lever, f_world, dim=-1) + t_extra_world
        self.head_wrench_world[:, :3] = f_world
        self.head_wrench_world[:, 3:6] = t_world
        set_head_wrench(self.world, f_world, t_world)

    def _sample_command_segments(self, mask: Tensor) -> None:
        idx = mask.nonzero().flatten()
        m = int(idx.numel())
        if m == 0:
            return
        lv = float(self.curr_level)
        self.seg_steps[idx] = 0
        self.seg_len[idx] = torch.randint(100, 210, (m,), device=self.dev, generator=self.rng)

        cat_sel = self.env_cat_id[idx]
        is_lane = self.is_lane_cat[cat_sel]
        is_discrete = self.is_discrete_cat[cat_sel]
        is_ovr = cat_sel == self.overhangs_cat_idx
        is_perturb = cat_sel == self.dynamic_perturb_cat_idx
        is_flat_like = (cat_sel == self.flat_cat_idx) | (cat_sel == V3_TERRAIN_CATEGORIES.index("friction_compliance")) | (cat_sel == V3_TERRAIN_CATEGORIES.index("sensor_actuator_dr"))

        # Mode mix on non-lane tiles:
        # 35% deep floor-reach squat+bow stand (0.145..0.205 m, pitch +0.35..+0.65 rad) on flat-like/perturb (20% cobbles)
        # 15% mid/upright stand + random pitch + upper sweep
        # 50% omnidirectional walk (65% cobbles) with crouch/pitch/upper sweeps
        roll = torch.rand(m, device=self.dev, generator=self.rng)
        u1 = torch.rand(m, device=self.dev, generator=self.rng)
        u2 = torch.rand(m, device=self.dev, generator=self.rng)
        u3 = torch.rand(m, device=self.dev, generator=self.rng)
        u4 = torch.rand(m, device=self.dev, generator=self.rng)

        # Open full floor-reach CoM height [0.145, 0.340] & torso pitch [-0.10, +0.65] from curr_level=0.0
        h_min_now = float(WBC_COM_HEIGHT_RANGE[0])
        p_max_now = float(WBC_TORSO_PITCH_RANGE[1])
        p_min_now = float(WBC_TORSO_PITCH_RANGE[0])

        deep_prob = torch.where(is_flat_like | is_perturb, torch.full_like(roll, 0.35), torch.full_like(roll, 0.20))
        deep_stand = (~is_lane) & (roll < deep_prob)
        upright_stand = (~is_lane) & (roll >= deep_prob) & (roll < deep_prob + 0.15)
        is_stand = deep_stand | upright_stand

        # Dedicated omnidirectional walk commands on non-lane tiles (lanes already cover forward walk):
        # 22% backward [-0.35, -0.10], 18% lateral strafe [+-0.08..+-0.25],
        # 10% pure in-place yaw, 15% combined WbcCargoPlanner micro-positioning,
        # 35% forward densely covering [0.14, 0.52] with heavy density (70% direct) in [0.16, 0.38]
        walk_roll = ((roll - (deep_prob + 0.15)) / (1.0 - (deep_prob + 0.15)).clamp_min(1e-6)).clamp(0.0, 1.0)
        vx = torch.zeros(m, device=self.dev)
        vy = torch.zeros(m, device=self.dev)
        vyaw = torch.zeros(m, device=self.dev)

        is_bwd = (~is_stand) & (walk_roll < 0.22)
        is_strafe = (~is_stand) & (walk_roll >= 0.22) & (walk_roll < 0.40)
        is_turn = (~is_stand) & (walk_roll >= 0.40) & (walk_roll < 0.50)
        is_combo = (~is_stand) & (walk_roll >= 0.50) & (walk_roll < 0.65)
        is_fwd = (~is_stand) & (walk_roll >= 0.65)

        sgn_y = torch.where(torch.rand(m, device=self.dev, generator=self.rng) < 0.5, -1.0, 1.0)
        sgn_w = torch.where(torch.rand(m, device=self.dev, generator=self.rng) < 0.5, -1.0, 1.0)
        fwd_crawl = torch.rand(m, device=self.dev, generator=self.rng) < 0.70
        vx_fwd = torch.where(fwd_crawl, 0.16 + 0.22 * u1, 0.14 + 0.38 * u1)
        vx = torch.where(is_bwd, -(0.10 + 0.25 * u1), vx)  # [-0.35, -0.10]
        vy = torch.where(is_strafe, sgn_y * (0.08 + 0.17 * u2), vy)  # +- [0.08, 0.25]
        vyaw = torch.where(is_turn, sgn_w * (0.25 + 0.50 * u3), vyaw)  # +- [0.25, 0.75] pure in-place turn
        # Combined WbcCargoPlanner micro-positioning: vx in [-0.25, +0.35], vy in [-0.18, +0.18], vyaw in [-0.75, +0.75]
        vx = torch.where(is_combo, -0.25 + 0.60 * u1, vx)
        vy = torch.where(is_combo, (2.0 * u2 - 1.0) * 0.18, vy)
        vyaw = torch.where(is_combo, (2.0 * u3 - 1.0) * 0.75, vyaw)
        vx = torch.where(is_fwd, vx_fwd, vx)  # [0.14, 0.52] dense in [0.16, 0.38]

        # Target CoM height & torso pitch
        h_tgt = torch.full((m,), WBC_NOMINAL_COM_H, device=self.dev)
        p_tgt = torch.zeros(m, device=self.dev)

        # Deep floor-reach squat + forward pitch curriculum [0.60, 1.10] (weighted toward tp=0.92..1.08, h=0.174..0.192
        # floor-straddle sweet spot with knee <= 1.92 and cos(tp) >= 0.454 > 0.42, plus Suite A mid-deep [0.60, 0.94]):
        # 55% floor-straddle sweet spot, 30% mid-deep Suite A band, 15% transition band
        u_deep_band = torch.rand(m, device=self.dev, generator=self.rng)
        deep_sweet = u_deep_band < 0.55
        deep_mid = (u_deep_band >= 0.55) & (u_deep_band < 0.85)
        h_deep_sweet = 0.174 + 0.018 * u1  # [0.174, 0.192]
        p_deep_sweet = 0.92 + (min(p_max_now, 1.09) - 0.92) * u2  # [0.92, 1.09]
        h_deep_mid = h_min_now + (0.186 - h_min_now) * u1  # [0.160, 0.186]
        p_deep_mid = 0.60 + (0.95 - 0.60) * u2  # [0.60, 0.95]
        h_deep_wide = 0.186 + (0.220 - 0.186) * u1
        p_deep_wide = 0.35 + (0.65 - 0.35) * u2
        h_deep = torch.where(deep_sweet, h_deep_sweet, torch.where(deep_mid, h_deep_mid, h_deep_wide)).clamp(*WBC_COM_HEIGHT_RANGE)
        p_deep = torch.where(deep_sweet, p_deep_sweet, torch.where(deep_mid, p_deep_mid, p_deep_wide)).clamp(0.35, p_max_now)
        h_tgt = torch.where(deep_stand, h_deep, h_tgt)
        p_tgt = torch.where(deep_stand, p_deep, p_tgt)

        # Mid/upright stand with variable height & bow/lean pitch
        h_up = (0.205 + (WBC_COM_HEIGHT_RANGE[1] - 0.205) * u1).clamp(*WBC_COM_HEIGHT_RANGE)
        p_up = p_min_now + (0.45 - p_min_now) * u2
        h_tgt = torch.where(upright_stand, h_up, h_tgt)
        p_tgt = torch.where(upright_stand, p_up, p_tgt)

        # Walking crouch & gentle pitch probes (35% of walk segments crouch/pitch while walking!)
        walk_crouch = (~is_stand) & (~is_discrete) & (u4 < 0.35)
        h_wc = (0.18 + (0.31 - 0.18) * u1).clamp(*WBC_COM_HEIGHT_RANGE)
        p_wc = (0.0 + 0.35 * u2).clamp(p_min_now, p_max_now)
        h_tgt = torch.where(walk_crouch, h_wc, h_tgt)
        p_tgt = torch.where(walk_crouch, p_wc, p_tgt)

        # Slow down precision walk during low crouch or steep bow so commands stay physically feasible
        low_or_bow = (h_tgt < 0.22) | (p_tgt > 0.30)
        vx = torch.where(low_or_bow & (~is_stand), vx.clamp(-0.20, 0.28), vx)
        vy = torch.where(low_or_bow & (~is_stand), vy.clamp(-0.14, 0.14), vy)

        # Directional lane tiles (slopes/stairs/curbs/overhangs) emphasize steady traversal + 20% stand/squat
        lane_roll = torch.rand(m, device=self.dev, generator=self.rng)
        lane_stand = lane_roll < 0.20
        lane_vx = torch.where(is_discrete, 0.25 + 0.22 * u1, 0.28 + 0.24 * u1)
        vx = torch.where(is_lane, torch.where(lane_stand, torch.zeros_like(vx), lane_vx), vx)
        vy = torch.where(is_lane, torch.zeros_like(vy), vy)
        vyaw = torch.where(is_lane, torch.zeros_like(vyaw), vyaw)
        is_stand = torch.where(is_lane, lane_stand, is_stand)
        h_tgt = torch.where(is_lane & (~lane_stand), torch.full_like(h_tgt, WBC_NOMINAL_COM_H), h_tgt)
        p_tgt = torch.where(is_lane & (~lane_stand), torch.zeros_like(p_tgt), p_tgt)

        # HOMIE Upper-Body 6-DOF pose & smooth trajectory curriculum (strictly inside 0.030 rad soft-stop inset)
        u_lo5 = torch.maximum(
            self.actions.upper_inset_lo,
            torch.tensor((-0.45, -0.40, -0.40, -1.52, -0.48), device=self.dev),
        )
        u_hi5 = torch.minimum(
            self.actions.upper_inset_hi,
            torch.tensor((0.45, 0.95, 0.16, 0.44, 0.34), device=self.dev),
        )
        rand_pose5 = u_lo5[None, :] + (u_hi5 - u_lo5)[None, :] * torch.rand((m, 5), device=self.dev, generator=self.rng)
        # Dedicated floor-reach upper pose during deep squat+bow (floor-safe horizontal bill when p_tgt > 0.85)
        steep_bow = deep_stand & (p_tgt > 0.85)
        reach_pose5_mid = torch.stack(
            (
                (2.0 * torch.rand(m, device=self.dev, generator=self.rng) - 1.0) * 0.35,
                0.72 + 0.23 * torch.rand(m, device=self.dev, generator=self.rng),
                -0.05 + 0.21 * torch.rand(m, device=self.dev, generator=self.rng),
                -1.50 + 0.55 * torch.rand(m, device=self.dev, generator=self.rng),
                (2.0 * torch.rand(m, device=self.dev, generator=self.rng) - 1.0) * 0.28,
            ),
            dim=-1,
        )
        reach_pose5_steep = torch.stack(
            (
                (2.0 * torch.rand(m, device=self.dev, generator=self.rng) - 1.0) * 0.28,
                0.55 + 0.37 * torch.rand(m, device=self.dev, generator=self.rng),
                -0.18 + 0.22 * torch.rand(m, device=self.dev, generator=self.rng),
                -1.56 + 0.20 * torch.rand(m, device=self.dev, generator=self.rng),
                (2.0 * torch.rand(m, device=self.dev, generator=self.rng) - 1.0) * 0.22,
            ),
            dim=-1,
        )
        reach_pose5 = (
            torch.where(steep_bow[:, None], reach_pose5_steep, reach_pose5_mid)
            .maximum(self.actions.upper_inset_lo[None, :])
            .minimum(self.actions.upper_inset_hi[None, :])
        )
        # 20% neutral upright upper pose, 80% active HOMIE poses
        neutral_up = (~deep_stand) & (torch.rand(m, device=self.dev, generator=self.rng) < 0.20)
        base5 = torch.where(deep_stand[:, None], reach_pose5, torch.where(neutral_up[:, None], torch.zeros_like(rand_pose5), rand_pose5))
        amp_scale = 0.20 + 0.80 * min(1.0, lv / 0.50)
        amp_mult = torch.where(steep_bow, torch.full((m,), 0.45, device=self.dev), torch.ones(m, device=self.dev))
        amp5 = torch.where(
            neutral_up[:, None],
            torch.zeros((m, 5), device=self.dev),
            torch.tensor((0.18, 0.22, 0.14, 0.30, 0.14), device=self.dev)[None, :]
            * amp_scale
            * amp_mult[:, None]
            * torch.rand((m, 5), device=self.dev, generator=self.rng),
        )
        # Beak active in 60% of segments (100% during deep_stand), strictly 0.0 quiet in 40%
        beak_on = deep_stand | ((~neutral_up) & (~is_ovr) & (torch.rand(m, device=self.dev, generator=self.rng) < 0.55))
        beak_span = max(0.05, abs(self.actions.beak_active_min) - 0.10)
        beak_base_full = -0.08 - beak_span * torch.rand(m, device=self.dev, generator=self.rng)
        beak_base_steep = -0.02 - 0.40 * torch.rand(m, device=self.dev, generator=self.rng)
        beak_base = torch.where(
            beak_on,
            torch.where(steep_bow, beak_base_steep, beak_base_full),
            torch.zeros(m, device=self.dev),
        )
        beak_amp = torch.where(
            beak_on,
            torch.where(steep_bow, 0.08, 0.15) * torch.rand(m, device=self.dev, generator=self.rng),
            torch.zeros(m, device=self.dev),
        )

        self.upper_base[idx, :5] = base5
        self.upper_base[idx, 5] = beak_base
        self.upper_amp[idx, :5] = amp5
        self.upper_amp[idx, 5] = beak_amp
        self.upper_freq[idx] = 0.18 + 0.32 * torch.rand((m, 6), device=self.dev, generator=self.rng)
        self.upper_phase[idx] = 2.0 * math.pi * torch.rand((m, 6), device=self.dev, generator=self.rng)
        self.beak_active[idx] = beak_on

        self.in_stand[idx] = is_stand
        self.is_floor_reach[idx] = deep_stand
        self.stop_anchor_xy[idx] = torch.where(
            is_stand[:, None],
            self.world.torso_com[idx, :2],
            self.stop_anchor_xy[idx],
        )
        fwd_seg = self.world.torso_rot[idx, :2, 0]
        self.target_yaw[idx] = torch.atan2(fwd_seg[:, 1], fwd_seg[:, 0])
        self.cmd_vel[idx, 0] = vx
        self.cmd_vel[idx, 1] = vy
        self.cmd_vel[idx, 2] = vyaw
        self.cmd_height_target[idx] = h_tgt.clamp(*WBC_COM_HEIGHT_RANGE)
        self.cmd_pitch_target[idx] = p_tgt.clamp(*WBC_TORSO_PITCH_RANGE)

        self._sample_falcon_wrench(idx)
        self._refresh_command(mask)

    def _refresh_command(self, mask: Tensor | None = None) -> None:
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.dev)
        if not bool(mask.any()):
            return
        idx = mask.nonzero().flatten()

        w = self.world
        local_xy = w.torso_com[:, :2] - self.cat_center_xy[self.env_cat_id]
        fwd = w.torso_rot[:, :2, 0]
        cur_yaw = torch.atan2(fwd[:, 1], fwd[:, 0])
        is_lane = self.is_lane_cat[self.env_cat_id]
        y_err = local_xy[:, 1] - self.lane_side_offset
        desired_yaw = self.lane_target_yaw - (1.2 * y_err).clamp(-0.35, 0.35) * torch.cos(self.lane_target_yaw)
        yaw_diff = torch.atan2(torch.sin(desired_yaw - cur_yaw), torch.cos(desired_yaw - cur_yaw))
        lane_vyaw = (1.6 * yaw_diff).clamp(-0.65, 0.65)
        eff_vyaw = torch.where(is_lane & (~self.in_stand), lane_vyaw, self.cmd_vel[:, 2])

        # Smooth height & pitch ramping so transitions into deep squat / bow stay physically smooth
        eff_h_tgt = self._compute_overhang_crouch()
        self.cmd_height[idx] = (
            self.cmd_height[idx] + (eff_h_tgt[idx] - self.cmd_height[idx]).clamp(-0.008, 0.008)
        ).clamp(*WBC_COM_HEIGHT_RANGE)
        self.cmd_pitch[idx] = (
            self.cmd_pitch[idx] + (self.cmd_pitch_target[idx] - self.cmd_pitch[idx]).clamp(-0.025, 0.025)
        ).clamp(*WBC_TORSO_PITCH_RANGE)

        # Smooth HOMIE upper 6-DOF waveform clamped inside 0.030 rad soft-stop inset
        t_s = (self.seg_steps.float() * V3_POLICY_DT).unsqueeze(-1)
        wave = torch.sin(2.0 * math.pi * self.upper_freq * t_s + self.upper_phase)
        raw_upper = self.upper_base + wave * self.upper_amp
        raw_upper[:, :5] = raw_upper[:, :5].maximum(self.actions.upper_inset_lo).minimum(self.actions.upper_inset_hi)
        ovr_crouch = (self.env_cat_id == self.overhangs_cat_idx) & (self.cmd_height < 0.27)
        tuck_pose = raw_upper.new_tensor((0.0, 0.55, -0.25, -0.35, 0.0, 0.0)).unsqueeze(0).expand(self.num_envs, -1)
        raw_upper = torch.where(ovr_crouch[:, None], tuck_pose, raw_upper)
        beak_val = torch.where(
            self.beak_active & (~ovr_crouch),
            raw_upper[:, 5].clamp(self.actions.beak_active_min, -0.02),
            torch.zeros(self.num_envs, device=self.dev),
        )
        raw_upper[:, 5] = beak_val
        self.cmd_upper[idx] = raw_upper[idx]

        cmd = torch.zeros((len(idx), V3_COMMAND_DIM), dtype=torch.float32, device=self.dev)
        eff_vx = torch.where(ovr_crouch, self.cmd_vel[:, 0].clamp_max(0.45), self.cmd_vel[:, 0])
        cmd[:, 0] = eff_vx[idx]
        cmd[:, 1] = self.cmd_vel[idx, 1]
        cmd[:, 2] = eff_vyaw[idx]
        cmd[:, 3] = self.cmd_height[idx]
        cmd[:, 4:10] = raw_upper[idx]
        cmd[:, WBC_TORSO_PITCH_CMD_IDX] = self.cmd_pitch[idx]
        stand_f = self.in_stand[idx].float()
        cmd[:, STAND_MODE_CMD_IDX] = stand_f
        cmd[:, LOCO_MODE_CMD_IDX] = 1.0 - stand_f
        self.command[idx] = cmd

        loco_clk = torch.stack((torch.sin(self.phase[idx]), torch.cos(self.phase[idx])), dim=-1)
        stat_clk = self.clock.new_tensor(V3_NON_CYCLIC_CLOCK).expand(len(idx), 2)
        self.clock[idx] = torch.where(self.in_stand[idx, None], stat_clk, loco_clk)

    def _frame(self) -> Tensor:
        w = self.world
        fc = (
            torch.maximum(w.foot_load_sub[:, -1, :], w.foot_normal_sub[:, -1, :])
            > V3_FOOT_CONTACT_FORCE_THRESHOLD_N
        ).float()
        return v3_proprio_frame(
            w.qpos,
            w.qvel,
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

    def observe(self) -> TensorDict:
        w = self.world
        floor_z, foot_clear, _, _, _ = self._local_ground_and_foot_state()
        vel_b = _body_frame_xy(self.com_vel_world[:, :2], w.torso_rot)
        vel_xyz_b = torch.cat((vel_b, self.com_vel_world[:, 2:3]), dim=-1)
        rel_com_z = (w.torso_com[:, 2] - floor_z)[:, None]

        foot_supp = torch.maximum(w.foot_load_sub.mean(dim=1), w.foot_normal_sub.mean(dim=1))
        foot_load_norm = (foot_supp / 180.0).clamp(0.0, 2.0)
        foot_xy = w.foot_pos[:, :, :2]
        foot_vel_xy = torch.linalg.norm(foot_xy - self.prev_foot_xy, dim=-1) / V3_POLICY_DT
        foot_slip = torch.where(foot_supp > 5.0, foot_vel_xy, torch.zeros_like(foot_vel_xy)).clamp(0.0, 2.0)

        corner_oh = torch.nn.functional.one_hot(self.env_corner_id.clamp(0, 3), num_classes=4).float()
        kp_mean = w.env_kp_scale.mean(dim=-1, keepdim=True) if hasattr(w, "env_kp_scale") else torch.ones((self.num_envs, 1), device=self.dev)
        dr_scales = torch.cat((kp_mean, w.env_friction_scale[:, None], w.env_damping_scale[:, None]), dim=-1)

        if hasattr(w, "worlds"):
            torso_wrench_xy = torch.cat([sub.xfrc_applied[:, sub.torso_id, :2] for sub in w.worlds], dim=0) / 50.0
        elif hasattr(w, "xfrc_applied") and hasattr(w, "torso_id"):
            torso_wrench_xy = w.xfrc_applied[:, w.torso_id, :2] / 50.0
        else:
            torso_wrench_xy = torch.zeros((self.num_envs, 2), device=self.dev, dtype=torch.float32)

        ovr_flag = ((self.env_cat_id == self.overhangs_cat_idx) & (self.cmd_height < 0.27)).float()[:, None]
        lvl_col = torch.full((self.num_envs, 1), self.curr_level, device=self.dev)
        tile_oh = torch.nn.functional.one_hot(
            self.env_cat_id.clamp(0, len(V3_TERRAIN_CATEGORIES) - 1),
            num_classes=len(V3_TERRAIN_CATEGORIES),
        ).float()

        clock_sin = torch.sin(self.phase)
        w_l_swing = ((clock_sin - 0.25) / 0.25).clamp(0.0, 1.0)
        w_r_swing = ((-clock_sin - 0.25) / 0.25).clamp(0.0, 1.0)
        desired_swing = torch.where(
            self.in_stand[:, None],
            torch.zeros((self.num_envs, 2), device=self.dev),
            torch.stack((w_l_swing, w_r_swing), dim=-1),
        )

        # Express FALCON head wrench in ego horizontal yaw frame for symmetry-consistent critic input
        fwd = w.torso_rot[:, :2, 0]
        fwd = fwd / torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
        hf_xy_b = _body_frame_xy(self.head_wrench_world[:, :2], w.torso_rot)
        ht_xy_b = _body_frame_xy(self.head_wrench_world[:, 3:5], w.torso_rot)
        head_wrench_priv = torch.cat(
            (
                hf_xy_b / 10.0,
                (self.head_wrench_world[:, 2:3] / 10.0),
                ht_xy_b / 2.0,
                (self.head_wrench_world[:, 5:6] / 2.0),
            ),
            dim=-1,
        )

        priv = torch.cat(
            (
                vel_xyz_b,
                floor_z[:, None],
                rel_com_z,
                foot_clear,
                foot_load_norm,
                foot_slip,
                corner_oh,
                dr_scales,
                torso_wrench_xy,
                lvl_col,
                ovr_flag,
                tile_oh,
                w.raw_height_scan,
                desired_swing,
                head_wrench_priv,
            ),
            dim=-1,
        ).nan_to_num()
        return TensorDict({"actor": self.actor_obs(), "privileged": priv}, batch_size=[self.num_envs])

    @torch.no_grad()
    def reset(self, mask: Tensor, *, stagger_phase: bool = False) -> None:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.dev)
        if not bool(mask.any()):
            return
        idx = mask.nonzero().flatten()
        m = int(idx.numel())

        active_w = torch.tensor(
            _wbc_terrain_weights(self.curr_level, self.active_categories),
            dtype=torch.float32,
            device=self.dev,
        )
        pick_active = torch.multinomial(active_w, m, replacement=True, generator=self.rng)
        cat_sel = self.active_cat_indices[pick_active]

        poses = self.world.qpos.clone()
        vels = self.world.qvel.clone()
        masses_sel = self.env_mass_id[idx]

        q_new = self.base_qpos_by_mass[masses_sel].clone()
        v_new = torch.zeros((m, self.world.qvel.shape[1]), dtype=torch.float32, device=self.dev)
        yaws = torch.zeros(m, dtype=torch.float32, device=self.dev)
        side_off = torch.zeros(m, dtype=torch.float32, device=self.dev)

        for ci in range(len(V3_TERRAIN_CATEGORIES)):
            cm = cat_sel == ci
            k = int(cm.sum().item())
            if k == 0:
                continue
            sp = self.cat_spawns[ci]
            mid_sp = self.cat_mid_spawns[ci]
            pick = torch.randint(0, sp.shape[0], (k,), device=self.dev, generator=self.rng)
            rows = sp[pick]
            if mid_sp is not None:
                use_mid = torch.rand(k, device=self.dev, generator=self.rng) < 0.50
                pick_m = torch.randint(0, mid_sp.shape[0], (k,), device=self.dev, generator=self.rng)
                rows = torch.where(use_mid[:, None], mid_sp[pick_m], rows)
            jx = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * rows[:, 5]
            jy = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * rows[:, 5]
            jyaw = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * rows[:, 4]
            cx, cy = self.cat_center_xy[ci, 0], self.cat_center_xy[ci, 1]
            q_new[cm, 0] = cx + rows[:, 0] + jx
            q_new[cm, 1] = cy + rows[:, 1] + jy
            q_new[cm, 2] = rows[:, 2] + self.base_qpos_by_mass[masses_sel[cm], 2]
            yaw_k = rows[:, 3] + jyaw
            q_new[cm, 3:7] = _euler_yaw_quat_wxyz(yaw_k)
            yaws[cm] = rows[:, 3]
            side_off[cm] = rows[:, 1]

        poses[idx] = q_new
        vels[idx] = v_new
        tile_ids_all = torch.zeros(self.num_envs, dtype=torch.int32, device=self.dev)
        tile_ids_all[idx] = self.cat_to_world_tile[cat_sel].to(torch.int32)
        self.world.reset(mask, poses, vels, tile_ids=tile_ids_all)

        self.age[idx] = 0
        self.env_cat_id[idx] = cat_sel
        self.lane_target_yaw[idx] = yaws
        self.lane_side_offset[idx] = side_off
        fwd_rst = self.world.torso_rot[idx, :2, 0]
        self.target_yaw[idx] = torch.atan2(fwd_rst[:, 1], fwd_rst[:, 0])
        if stagger_phase:
            self.phase[idx] = 2.0 * math.pi * torch.rand(m, device=self.dev, generator=self.rng)
        else:
            self.phase[idx] = torch.where(
                torch.rand(m, device=self.dev, generator=self.rng) < 0.5,
                torch.zeros(m, device=self.dev),
                torch.full((m,), math.pi, device=self.dev),
            )

        self.previous[idx] = self.encoded_center.expand(m, -1)
        self.last_target[idx] = self.center.expand(m, -1)
        self.prev_target_delta[idx] = 0.0
        self.prev_com[idx] = self.world.torso_com[idx]
        self.com_vel_world[idx] = 0.0
        self.filtered_vel[idx] = 0.0
        self.com_xy_hist[idx] = self.world.torso_com[idx, None, :2].expand(m, DISP_WINDOW_TICKS, 2)
        self.prev_foot_xy[idx] = self.world.foot_pos[idx, :, :2]
        self.prev_foot_contact[idx] = True
        self.stance_ticks[idx] = 2
        self.last_stance_ticks[idx] = 16
        self.air_ticks[idx] = 0
        self.cur_clean_air_ticks[idx] = 0
        self.peak_clean_air_ticks[idx] = 0
        self.peak_swing_clear[idx] = 0.0
        self.last_td_side[idx] = -1
        self.stately_step_ema[idx] = 0.55
        self.phase_lock_ema[idx] = 0.55
        self.hb_streak[idx] = 0
        self.ep_rom_clean[idx] = True
        self.ep_sp_clean[idx] = True
        self.ep_hb_clean[idx] = True
        self.cmd_height[idx] = WBC_NOMINAL_COM_H
        self.cmd_pitch[idx] = 0.0
        self.head_wrench_world[idx] = 0.0

        blind = self._current_blind_mask()
        valid_now = (~blind).float().unsqueeze(-1)
        scan_now = torch.where(valid_now > 0.5, self.world.raw_height_scan, torch.zeros_like(self.world.raw_height_scan))
        self.extero_valid[idx] = valid_now[idx]
        self.actor_scan[idx] = scan_now[idx]

        self._sample_command_segments(mask)
        self._apply_falcon_wrench()
        frames = self._frame()
        self.history[idx] = frames[idx, None]

    @torch.no_grad()
    def step(self, raw: Tensor):
        w = self.world
        target = self.actions(raw, self.actor_obs()).detach()
        delta = target - self.last_target
        delta2 = delta - self.prev_target_delta
        self.prev_target_delta.copy_(delta)
        self.last_target.copy_(target)

        # Apply FALCON beak-tip payload + 3D wrench onto head_roll body before stepping
        self._apply_falcon_wrench()
        extero_valid, actor_scan = w.step(target, apply_sensor_dr=True, apply_dynamic_perturb=True, clear_wrench=False)
        self.extero_valid.copy_(extero_valid)
        self.actor_scan.copy_(actor_scan)
        self.previous.copy_(self.actions.encode(target))

        self.com_vel_world.copy_(((w.torso_com - self.prev_com) / V3_POLICY_DT).nan_to_num())
        self.prev_com.copy_(w.torso_com)

        floor_z, foot_clear, ahead_step, ahead_gap, foot_void = self._local_ground_and_foot_state()
        com_h = w.torso_com[:, 2] - floor_z
        up = w.torso_rot[:, 2, 2]
        actual_pitch, actual_roll = torso_pitch_roll_from_rot(w.torso_rot)

        # Direct qvel body-frame XY velocity matching v3/locomotion/task.py & eval.py (zero 0.5 dilution)
        vel_b_inst = _body_frame_xy(w.qvel[:, :2], w.torso_rot)
        wz_inst = w.qvel[:, 5]
        inst_vel = torch.cat((vel_b_inst, wz_inst.unsqueeze(-1)), dim=-1).nan_to_num()
        self.filtered_vel.lerp_(inst_vel, VEL_EMA_ALPHA)
        vel_b = self.filtered_vel[:, :2]
        wz_b = self.filtered_vel[:, 2]

        old_com_xy = self.com_xy_hist[:, 0].clone()
        self.com_xy_hist = torch.cat((self.com_xy_hist[:, 1:], w.torso_com[:, None, :2]), dim=1)
        disp_dt = torch.clamp((self.age + 1).float(), 1.0, float(DISP_WINDOW_TICKS)) * V3_POLICY_DT
        disp_vel_b = _body_frame_xy((w.torso_com[:, :2] - old_com_xy) / disp_dt[:, None], w.torso_rot).nan_to_num()
        vel_track = 0.5 * vel_b + 0.5 * disp_vel_b

        foot_supp = torch.maximum(w.foot_load_sub.mean(dim=1), w.foot_normal_sub.mean(dim=1))
        foot_contact = foot_supp > V3_FOOT_CONTACT_FORCE_THRESHOLD_N
        firm_loaded = foot_supp > 28.0
        foot_up_min = w.foot_up.amin(dim=1)
        bilateral = foot_contact.all(dim=1)

        foot_vel_xy = torch.linalg.norm(w.foot_pos[:, :, :2] - self.prev_foot_xy, dim=-1) / V3_POLICY_DT
        self.prev_foot_xy.copy_(w.foot_pos[:, :, :2])
        slip = torch.where(foot_contact, foot_vel_xy, torch.zeros_like(foot_vel_xy)).mean(dim=-1)

        cmd_xy = self.command[:, 0:2]
        cmd_wz = self.command[:, 2]
        cmd_h = self.command[:, 3]
        cmd_pitch = self.command[:, WBC_TORSO_PITCH_CMD_IDX]
        cmd_xy_norm = torch.linalg.norm(cmd_xy, dim=-1)
        dir_xy = cmd_xy / cmd_xy_norm.clamp_min(1e-3).unsqueeze(-1)
        xy_on = (cmd_xy_norm > 0.02) & (~self.in_stand)
        yaw_on = (cmd_wz.abs() > 0.05) & (~self.in_stand)
        move_cmd_on = xy_on | yaw_on

        fwd_raw = w.torso_rot[:, :2, 0]
        fwd_xy = fwd_raw / torch.linalg.norm(fwd_raw, dim=-1, keepdim=True).clamp_min(1e-6)
        left_xy = torch.stack((-fwd_xy[:, 1], fwd_xy[:, 0]), dim=-1)
        dir_world_xy = dir_xy[:, 0:1] * fwd_xy + dir_xy[:, 1:2] * left_xy

        # Alternating gait tracking
        clock_sin = torch.sin(self.phase)
        clock_cos = torch.cos(self.phase)
        touchdown = foot_contact & (~self.prev_foot_contact)
        liftoff = (~foot_contact) & self.prev_foot_contact
        self.last_stance_ticks = torch.where(liftoff, self.stance_ticks, self.last_stance_ticks)

        td_l = touchdown[:, 0] & (~touchdown[:, 1])
        td_r = touchdown[:, 1] & (~touchdown[:, 0])
        cos_ok_l = clock_cos < 0.35
        cos_ok_r = clock_cos > -0.35
        alt_td_l = td_l & (self.last_td_side != 0) & move_cmd_on & cos_ok_l
        alt_td_r = td_r & (self.last_td_side != 1) & move_cmd_on & cos_ok_r

        air_ok = (self.air_ticks >= 9) & (self.peak_clean_air_ticks >= 5)
        clear_ok = self.peak_swing_clear >= 0.030
        air_q = ((self.air_ticks.float() - 6.0) / 9.0).clamp(0.0, 1.0)
        clr_q = (self.peak_swing_clear / 0.050).clamp(0.0, 1.0)
        step_q_pair = air_q * clr_q * (air_ok & clear_ok).float()
        step_q = torch.maximum(
            torch.where(alt_td_l, step_q_pair[:, 0], torch.zeros_like(clock_sin)),
            torch.where(alt_td_r, step_q_pair[:, 1], torch.zeros_like(clock_sin)),
        )
        valid_alt_td = (alt_td_l & air_ok[:, 0] & clear_ok[:, 0]) | (alt_td_r & air_ok[:, 1] & clear_ok[:, 1])
        same_td = (
            ((touchdown[:, 0] & (self.last_td_side == 0)) | (touchdown[:, 1] & (self.last_td_side == 1)))
            & move_cmd_on
            & (self.seg_steps >= 10)
        )
        self.last_td_side = torch.where(
            td_l & move_cmd_on,
            torch.zeros_like(self.last_td_side),
            torch.where(td_r & move_cmd_on, torch.ones_like(self.last_td_side), self.last_td_side),
        )
        stance_timeout = move_cmd_on & (self.seg_steps >= 36) & (self.stance_ticks.amin(dim=1) > 34)
        self.stately_step_ema = torch.where(
            valid_alt_td,
            0.75 * self.stately_step_ema + 0.25 * step_q,
            torch.where(
                same_td,
                0.78 * self.stately_step_ema,
                torch.where(stance_timeout, 0.94 * self.stately_step_ema, self.stately_step_ema),
            ),
        )

        clean_air_now = (foot_supp < 6.0) & (foot_clear > 0.012)
        self.stance_ticks = torch.where(foot_contact, self.stance_ticks + 1, 0)
        self.air_ticks = torch.where(~foot_contact, self.air_ticks + 1, 0)
        self.cur_clean_air_ticks = torch.where((~foot_contact) & clean_air_now, self.cur_clean_air_ticks + 1, 0)
        self.peak_clean_air_ticks = torch.where(
            ~foot_contact,
            torch.maximum(self.peak_clean_air_ticks, self.cur_clean_air_ticks),
            0,
        )
        self.peak_swing_clear = torch.where(~foot_contact, torch.maximum(self.peak_swing_clear, foot_clear), 0.0)
        self.prev_foot_contact = foot_contact

        # Safety invariants
        hb_max = w.head_bill_force_sub.amax(dim=1)
        hb_fault = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        for s in range(w.head_bill_force_sub.shape[1]):
            hb_bad = w.head_bill_force_sub[:, s] >= 5.0
            self.hb_streak = torch.where(hb_bad, self.hb_streak + 1, 0)
            hb_fault |= self.hb_streak >= 5

        q_j = w.qpos[:, self.qadr]
        qd = w.qvel[:, self.vadr]
        if hasattr(w, "worlds") and hasattr(w.worlds[0], "wdata") and hasattr(w.worlds[0], "wp"):
            tau = torch.cat([sub.wp.to_torch(sub.wdata.actuator_force) for sub in w.worlds], dim=0).float()
        elif hasattr(w, "wdata") and hasattr(w, "wp"):
            tau = w.wp.to_torch(w.wdata.actuator_force).float()
        else:
            tau = self.spec_kp[None, :] * (target - q_j) - self.spec_kd[None, :] * qd

        ex_j = torch.maximum(self.hard_lo[None, :] - q_j, q_j - self.hard_hi[None, :])
        rom_excess = torch.maximum(ex_j.amax(dim=1), w.rom_excess_sub.amax(dim=1)).clamp_min(0.0)
        non_beak_rom_excess = ex_j[:, self.non_beak_idx].amax(dim=1).clamp_min(0.0)
        sp_min = w.self_pen_sub.amin(dim=1)
        power_max = w.pos_power_sub.amax(dim=1)
        thermal_max = w.thermal.float().amax(dim=1)
        max_delta = delta.abs().amax(dim=1)
        leg_max_delta = delta[:, 6:18].abs().amax(dim=1)

        self.ep_rom_clean &= rom_excess <= 0.001
        self.ep_sp_clean &= sp_min >= -1e-6
        self.ep_hb_clean &= ~hb_fault

        # Pitch-aware upright & fall termination (NEVER false-faults on +0.60 rad floor-reach squat!)
        pitch_err = (actual_pitch - cmd_pitch).abs()
        roll_abs = actual_roll.abs()
        local_xy = w.torso_com[:, :2] - self.cat_center_xy[self.env_cat_id]
        bnds = self.cat_bounds[self.env_cat_id]
        out_of_tile = (
            (local_xy[:, 0] < bnds[:, 0])
            | (local_xy[:, 0] > bnds[:, 1])
            | (local_xy[:, 1] < bnds[:, 2])
            | (local_xy[:, 1] > bnds[:, 3])
        )
        nonfinite = (
            w.invalid
            | (w.overflow != 0)
            | ~torch.isfinite(w.qpos).all(dim=1)
            | ~torch.isfinite(w.qvel).all(dim=1)
        )
        void_fall = (w.qpos[:, 2] < -0.45) | (com_h < 0.09)
        posture_fall = (
            (roll_abs > 0.55)
            | (pitch_err > 0.52)
            | (up < 0.42)
            | ((self.age >= 15) & (w.other_force_sub.amax(dim=1) > 30.0) & (com_h < 0.12))
        )
        hb_term = hb_fault & (self.age >= 15) & (self.progress >= 0.25)

        course_completed = out_of_tile & (~void_fall) & (~posture_fall) & (~nonfinite)
        failed = nonfinite | void_fall | posture_fall | hb_term | (out_of_tile & (~course_completed))

        # --- Rewards: Motion-Gated Height/Orient/Alive + Velocity/Stand + Gait + Anti-Stall + Safety ---
        lin_err_sq = (vel_track - cmd_xy).square().sum(dim=-1)
        yaw_err_sq = (wz_b - cmd_wz).square()
        along_filt = (vel_b * dir_xy).sum(dim=-1)
        along_disp = (disp_vel_b * dir_xy).sum(dim=-1)
        along_eff = torch.where(self.seg_steps >= DISP_WINDOW_TICKS, torch.minimum(along_filt, along_disp), along_filt)

        # Explicit stall detection & omnidirectional (xy + pure yaw + combined) motion-progress gating
        is_obs_focus = self.is_discrete_cat[self.env_cat_id] | (self.env_cat_id == self.overhangs_cat_idx)
        disp_stall_thresh = torch.minimum(torch.full_like(cmd_xy_norm, 0.08), 0.35 * cmd_xy_norm)
        yaw_signed_rate = wz_b * cmd_wz.sign()
        yaw_stalled = yaw_on & (~xy_on) & (self.seg_steps >= 35) & (yaw_signed_rate < 0.25 * cmd_wz.abs())
        disp_stalled = (xy_on & (self.seg_steps >= 35) & (along_disp < disp_stall_thresh)) | yaw_stalled
        obs_stalled = is_obs_focus & xy_on & (self.seg_steps >= 25) & (along_disp < disp_stall_thresh)
        both_stalled = (self.seg_steps >= 22) & (self.stance_ticks > 22).all(dim=1) & move_cmd_on & (~self.in_stand)
        any_stalled = disp_stalled | obs_stalled | both_stalled

        xy_prog = (along_eff / cmd_xy_norm.clamp_min(1e-3)).clamp(0.0, 1.0)
        yaw_prog_pos = (yaw_signed_rate / cmd_wz.abs().clamp_min(1e-3)).clamp(0.0, 1.0)
        motion_progress = torch.where(
            xy_on & yaw_on,
            0.5 * (xy_prog + yaw_prog_pos),
            torch.where(xy_on, xy_prog, torch.where(yaw_on, yaw_prog_pos, torch.ones_like(along_eff))),
        )
        motion_progress_gate = (motion_progress / 0.25).clamp(0.0, 1.0)
        loco_alive_scale = torch.where(
            move_cmd_on,
            motion_progress_gate,
            torch.ones_like(motion_progress),
        )
        loco_alive_scale = torch.where(
            move_cmd_on & (self.seg_steps < DISP_WINDOW_TICKS),
            torch.maximum(loco_alive_scale, torch.full_like(loco_alive_scale, 0.50)),
            loco_alive_scale,
        )

        # Sharpened CoM height (sigma=0.020) & torso pitch (sigma=0.065) tracking (full 1.0 in stand; motion-gated in walk),
        # with 2x precision kernel + forward CoM lean shaping during deep-bow floor stand (cmd_pitch > 0.85) so
        # cmd=(0.184, 1.04) achieves act_h <= 186 mm, act_p >= 1.03 rad, torso_dx >= +12 mm (25-30 mm flat-beak corridor).
        deep_bow_stand = self.in_stand & (cmd_pitch > 0.85)
        deep_bow_f = deep_bow_stand.float()
        foot_mid_xy = 0.5 * (w.foot_pos[:, 0, :2] + w.foot_pos[:, 1, :2])
        torso_dx = ((w.torso_com[:, :2] - foot_mid_xy) * fwd_xy).sum(dim=-1)

        h_err = (com_h - cmd_h).abs()
        r_height = (
            2.20 * torch.exp(-(h_err / 0.020) ** 2)
            + 0.85 * torch.exp(-(h_err / 0.075) ** 2)
        ) * loco_alive_scale + deep_bow_f * (
            2.20 * torch.exp(-(h_err / 0.015) ** 2)
            + 0.85 * torch.exp(-(h_err / 0.050) ** 2)
        )
        r_orient = (
            2.00 * torch.exp(-(pitch_err / 0.065) ** 2)
            + 0.65 * torch.exp(-(pitch_err / 0.20) ** 2)
            + 0.90 * torch.exp(-(roll_abs / 0.08) ** 2)
        ) * loco_alive_scale + deep_bow_f * (
            2.00 * torch.exp(-(pitch_err / 0.045) ** 2)
            + 0.65 * torch.exp(-(pitch_err / 0.14) ** 2)
            + 1.20 * bilateral.float() * torch.exp(-((torso_dx - 0.015) / 0.015) ** 2)
        )

        r_lin_wide = (
            torch.exp(-lin_err_sq / (0.28 ** 2)) - torch.exp(-cmd_xy_norm.square() / (0.28 ** 2))
        ).clamp_min(0.0) * xy_on.float()
        r_lin_sharp = (
            torch.exp(-lin_err_sq / (0.11 ** 2)) - torch.exp(-cmd_xy_norm.square() / (0.11 ** 2))
        ).clamp_min(0.0) * xy_on.float()
        r_yaw_wide = (
            torch.exp(-yaw_err_sq / (0.50 ** 2)) - torch.exp(-cmd_wz.square() / (0.50 ** 2))
        ).clamp_min(0.0) * yaw_on.float()
        r_yaw_sharp = (
            torch.exp(-yaw_err_sq / (0.18 ** 2)) - torch.exp(-cmd_wz.square() / (0.18 ** 2))
        ).clamp_min(0.0) * yaw_on.float()
        r_prog = torch.where(
            xy_on,
            0.75 * (along_filt / cmd_xy_norm.clamp_min(0.15)).clamp(-0.65, 1.15)
            + 0.95 * (along_disp / cmd_xy_norm.clamp_min(0.15)).clamp(-0.65, 1.15),
            torch.zeros_like(along_filt),
        )
        yaw_prog_signed = (yaw_signed_rate / cmd_wz.abs().clamp_min(0.15)).clamp(-0.65, 1.15)
        r_yaw_prog = torch.where(
            yaw_on,
            torch.where(xy_on, 0.70 * yaw_prog_signed, 1.45 * yaw_prog_signed),
            torch.zeros_like(wz_b),
        )

        # Phase-locked swing clearance & foot lead during walking
        target_clear = compute_target_clear(ahead_step, ahead_gap)
        w_l_swing = ((clock_sin - 0.25) / 0.25).clamp(0.0, 1.0)
        w_r_swing = ((-clock_sin - 0.25) / 0.25).clamp(0.0, 1.0)
        w_ds = (1.0 - w_l_swing - w_r_swing).clamp(0.0, 1.0)
        l_stance_q = (foot_supp[:, 0] / 38.0).clamp(0.0, 1.0)
        r_stance_q = (foot_supp[:, 1] / 38.0).clamp(0.0, 1.0)
        l_unload_q = (1.0 - foot_supp[:, 0] / 12.0).clamp(0.0, 1.0)
        r_unload_q = (1.0 - foot_supp[:, 1] / 12.0).clamp(0.0, 1.0)
        l_clr_q = (foot_clear[:, 0] / target_clear).clamp(0.0, 1.0)
        r_clr_q = (foot_clear[:, 1] / target_clear).clamp(0.0, 1.0)

        min_both_supp = foot_supp.amin(dim=1)
        motion_active = torch.maximum(torch.linalg.norm(vel_b, dim=-1) / 0.08, wz_b.abs() / 0.18).clamp(0.0, 1.0)
        phase_lock_q = (
            w_l_swing * r_stance_q * l_unload_q * (0.30 + 0.70 * (foot_clear[:, 0] / 0.020).clamp(0.0, 1.0))
            + w_r_swing * l_stance_q * r_unload_q * (0.30 + 0.70 * (foot_clear[:, 1] / 0.020).clamp(0.0, 1.0))
            + w_ds * (min_both_supp / 30.0).clamp(0.0, 1.0) * motion_active
        )
        self.phase_lock_ema = torch.where(
            move_cmd_on,
            0.96 * self.phase_lock_ema + 0.04 * phase_lock_q,
            self.phase_lock_ema,
        )
        cadence_gate = (0.45 * self.stately_step_ema + 0.55 * self.phase_lock_ema).clamp(0.0, 1.0)
        swing_unload_q = (
            w_l_swing * r_stance_q * l_unload_q * (0.40 + 0.60 * l_clr_q)
            + w_r_swing * l_stance_q * r_unload_q * (0.40 + 0.60 * r_clr_q)
        )
        target_lead = (cmd_xy_norm / (2.0 * max(self.phase_hz, 0.2))).clamp(0.08, 0.28)
        phase_swing_left = clock_sin > 0.0
        neutral_offset_world = torch.where(phase_swing_left.unsqueeze(-1), 0.28 * left_xy, -0.28 * left_xy)
        foot_delta_world = (
            torch.where(
                phase_swing_left.unsqueeze(-1),
                w.foot_pos[:, 0, :2] - w.foot_pos[:, 1, :2],
                w.foot_pos[:, 1, :2] - w.foot_pos[:, 0, :2],
            )
            - neutral_offset_world
        )
        lead = (foot_delta_world * dir_world_xy).sum(dim=-1)
        lead_window = (clock_sin * clock_cos < 0.0) & (clock_sin.abs() > 0.20) & (clock_sin.abs() < 0.85) & xy_on & (~self.in_stand)
        lead_bonus = torch.where(lead_window, torch.exp(-((lead - target_lead) / 0.075) ** 2), torch.zeros_like(lead))

        yaw_w_mult = torch.where(xy_on, torch.full_like(r_yaw_wide, 0.55), torch.ones_like(r_yaw_wide))
        yaw_s_mult = torch.where(xy_on, torch.full_like(r_yaw_sharp, 0.45), torch.full_like(r_yaw_sharp, 0.85))
        r_move = (0.40 + 0.60 * cadence_gate) * (
            1.40 * (r_lin_wide + yaw_w_mult * r_yaw_wide)
            + 1.35 * (0.85 * r_lin_sharp + yaw_s_mult * r_yaw_sharp)
            + 1.00 * r_prog
            + 1.00 * r_yaw_prog
        ) + torch.where(
            move_cmd_on,
            (0.90 * swing_unload_q + 0.95 * lead_bonus + 2.20 * step_q) * (~(disp_stalled | obs_stalled)).float(),
            torch.zeros_like(swing_unload_q),
        )

        v_norm = torch.maximum(torch.linalg.norm(vel_b, dim=-1), torch.linalg.norm(vel_b_inst, dim=-1))
        anchor_err = torch.linalg.norm(w.torso_com[:, :2] - self.stop_anchor_xy, dim=-1)
        r_stand = (
            1.40 * bilateral.float() * torch.exp(-(v_norm / 0.05) ** 2)
            + 0.65 * torch.exp(-(wz_b / 0.12) ** 2)
            + 0.85 * bilateral.float() * torch.exp(-(anchor_err / 0.045) ** 2)
        )
        r_track = torch.where(self.in_stand, r_stand, r_move)

        # Flat-feet balance + healthy alive (pitch-aware & motion-gated during walk)
        flat_feet = ((foot_up_min - 0.72) / 0.27).clamp(0.0, 1.0)
        orient_ok = torch.exp(-(pitch_err / 0.25) ** 2) * torch.exp(-(roll_abs / 0.20) ** 2)
        r_alive = (0.40 + 0.35 * flat_feet) * orient_ok * loco_alive_scale

        # Wave 4/5/6 instantaneous lateral-waddle + yaw-rate + anti-stall + motion smoothness + strict V3 safety penalties
        inst_vy_err_sq = (vel_b_inst[:, 1] - cmd_xy[:, 1]).square()
        inst_vx_err_sq = (vel_b_inst[:, 0] - cmd_xy[:, 0]).square()
        inst_wz_err_sq = (wz_inst - cmd_wz).square()
        inst_vel_rmse = torch.sqrt((inst_vx_err_sq + inst_vy_err_sq).clamp_min(0.0))
        roll_pitch_w_sq = w.qvel[:, 3:5].square().sum(dim=1).clamp_max(16.0)
        under_speed_pen = (
            0.55
            * ((cmd_xy_norm - along_eff).clamp_min(0.0) / 0.15).clamp(0.0, 1.0)
            * (xy_on & (self.seg_steps >= 20)).float()
        )
        double_flight = (~foot_contact.any(dim=1)) & (~self.in_stand) & (ahead_gap <= 0.15)
        ankle_qd_sq = qd[:, self.ankle_idx].square().mean(dim=1).clamp_max(25.0)
        leg_qd_sq = qd[:, 6:18].square().mean(dim=1).clamp_max(30.0)
        tau_leg_norm_sq = (tau[:, 6:18] / self.leg_cont[None, :]).square().mean(dim=1).clamp_max(9.0)
        tau_ankle_norm_sq = (tau[:, self.ankle_idx] / self.ankle_cont[None, :]).square().mean(dim=1).clamp_max(9.0)

        pitch_shortfall = (cmd_pitch - 0.04 - actual_pitch).clamp_min(0.0)
        torso_dx_shortfall = (0.005 - torso_dx).clamp_min(0.0)
        h_excess_bow = (com_h - (cmd_h + 0.008)).clamp_min(0.0)
        pen_deep_bow = deep_bow_f * (
            1.50 * (pitch_shortfall > 0.0).float()
            + 18.0 * pitch_shortfall.clamp_max(0.25)
            + 1.00 * (torso_dx_shortfall > 0.0).float()
            + 35.0 * torso_dx_shortfall.clamp_max(0.06)
            + 20.0 * h_excess_bow.clamp_max(0.05)
        )

        pen_motion = (
            2.20 * inst_vy_err_sq.clamp_max(1.5) * (~self.in_stand).float()
            + 0.85 * inst_vx_err_sq.clamp_max(1.5) * (~self.in_stand).float()
            + 1.80 * (vel_b_inst[:, 0].square() + vel_b_inst[:, 1].square()).clamp_max(1.0) * (yaw_on & (~xy_on)).float()
            + 0.65 * inst_wz_err_sq.clamp_max(2.0) * (~self.in_stand).float()
            + 1.80 * wz_inst.square().clamp_max(2.0) * (xy_on & (~yaw_on)).float()
            + 0.40 * roll_pitch_w_sq
            + pen_deep_bow
            + 1.40 * both_stalled.float()
            + 1.20 * disp_stalled.float()
            + 1.00 * obs_stalled.float()
            + 1.20 * (any_stalled & xy_on).float()
            + under_speed_pen
            + 0.30 * slip.clamp_max(1.5)
            + 0.55 * double_flight.float()
            + 1.10 * same_td.float()
            + 0.25 * delta[:, 6:18].square().mean(dim=1)
            + 0.12 * delta2[:, 6:18].square().mean(dim=1)
            + 0.004 * leg_qd_sq
            + 0.015 * ankle_qd_sq
            + 0.05 * tau_leg_norm_sq
            + 0.08 * tau_ankle_norm_sq
        )

        # Strong 0.060 rad soft knee-FLEXION barrier before +-1.99 rad (eliminates s3's 15,599 rom_faults/upd),
        # plus knee 0.0 hyperextension (0.050 rad), hip yaw/roll (0.040 rad), general leg 0.025 rad, & tighter self-pen barrier
        stop_dist = torch.minimum(q_j[:, 6:18] - self.hard_lo[None, 6:18], self.hard_hi[None, 6:18] - q_j[:, 6:18])
        near_stop = ((0.025 - stop_dist).clamp_min(0.0) / 0.025).sum(dim=1).clamp_max(4.0)
        r_knee_ext = ((0.050 - (q_j[:, 9] - self.hard_lo[9])).clamp_min(0.0) / 0.050)
        l_knee_ext = ((0.050 - (self.hard_hi[15] - q_j[:, 15])).clamp_min(0.0) / 0.050)
        knee_ext_pen = 0.85 * (r_knee_ext + l_knee_ext)
        r_knee_flex = ((0.060 - (self.hard_hi[9] - q_j[:, 9])).clamp_min(0.0) / 0.060)
        l_knee_flex = ((0.060 - (q_j[:, 15] - self.hard_lo[15])).clamp_min(0.0) / 0.060)
        knee_flex_pen = 2.40 * (r_knee_flex.square() + l_knee_flex.square()) + 1.20 * (r_knee_flex + l_knee_flex)
        hip_yr_dist = torch.minimum(
            q_j[:, self.hip_yr_idx] - self.hard_lo[None, self.hip_yr_idx],
            self.hard_hi[None, self.hip_yr_idx] - q_j[:, self.hip_yr_idx],
        )
        hip_yr_pen = 0.50 * ((0.040 - hip_yr_dist).clamp_min(0.0) / 0.040).sum(dim=1)
        pen_safety = (
            80.0 * rom_excess.clamp_max(0.25)
            + 3.50 * (non_beak_rom_excess > 0.0005).float()
            + 0.65 * near_stop
            + knee_ext_pen
            + knee_flex_pen
            + hip_yr_pen
            + 65.0 * (-sp_min).clamp_min(0.0).clamp_max(0.05)
            + 3.00 * (sp_min < -1e-6).float()
            + 10.0 * (hb_max >= 5.0).float()
            + 14.0 * (leg_max_delta - 0.105).clamp_min(0.0).clamp_max(0.50)
            + 0.50 * ((power_max - 600.0).clamp_min(0.0) / 150.0)
            + 2.50 * (thermal_max - 0.65).clamp_min(0.0)
        )

        dense_rew = (r_height + r_orient + r_track + r_alive - pen_motion - pen_safety).clamp_min(-6.0)
        reward = torch.where(failed, torch.full_like(dense_rew, -20.0), dense_rew)

        # Primary whole-body tracking metric (height + pitch + roll + non-stalled omni velocity/yaw/stand + hardware clean),
        # smoothly scaled when curr_level < 0.90 so best_actor.onnx is never frozen early before full curriculum unlock.
        h_ok = h_err < 0.045
        pitch_ok = (pitch_err < 0.14) & (roll_abs < 0.16)
        yaw_rate_ok = (~yaw_on) | ((wz_b - cmd_wz).abs() < 0.30)
        vel_ok = torch.where(self.in_stand, v_norm < 0.10, (inst_vel_rmse < 0.34) & yaw_rate_ok & (~any_stalled))
        clean_now = (~failed) & (rom_excess <= 0.001) & (sp_min >= -1e-6) & (~hb_fault)
        lvl_weight = 0.25 + 0.75 * min(1.0, max(0.0, float(self.curr_level) / 0.90))
        primary_metric = (clean_now & h_ok & pitch_ok & vel_ok).float() * float(lvl_weight)

        # Advance clocks, counters, history
        self.age += 1
        self.seg_steps += 1
        self.phase = torch.where(
            self.in_stand,
            self.phase,
            (self.phase + math.tau * self.phase_hz * V3_POLICY_DT) % math.tau,
        )
        timeout = ((self.age >= self.episode_steps) | course_completed) & (~failed)
        done = failed | timeout

        resample_mask = (~done) & (self.seg_steps >= self.seg_len)
        if bool(resample_mask.any()):
            self._sample_command_segments(resample_mask)
        self._refresh_command(~done)

        frames = self._frame()
        self.history = torch.cat((self.history[:, 1:], frames[:, None]), dim=1)
        terminal_obs = self.observe()

        stats = {
            "primary_metric_mean": primary_metric,
            "height_err_m_mean": h_err,
            "pitch_err_rad_mean": pitch_err,
            "roll_abs_rad_mean": roll_abs,
            "inst_vel_rmse_mean": inst_vel_rmse,
            "inst_vy_abs_mean": vel_b_inst[:, 1].abs(),
            "stall_rate_mean": any_stalled.float(),
            "thermal_max_mean": thermal_max,
            "payload_n_mean": self.falcon_payload_n,
            "up85_rate_mean": (up >= 0.85).float(),
            "stand_rate_mean": (h_ok & pitch_ok & (~failed)).float(),
            "curriculum_level_mean": torch.full_like(primary_metric, self.curr_level),
            "hb_faults": hb_fault.float(),
            "rom_faults": (rom_excess > 0.001).float(),
            "sp_faults": (sp_min < -1e-6).float(),
            "overflow_faults": (w.overflow != 0).float(),
            "fall_faults": posture_fall.float(),
        }

        if bool(done.any()):
            self.reset(done)
        next_obs = self.observe()
        return next_obs, terminal_obs, reward, done, timeout, stats

    def snapshot(self) -> dict[str, Any]:
        return {
            "world": self.world.snapshot() if hasattr(self.world, "snapshot") else None,
            "progress": float(self.progress),
            "curr_level": float(self.curr_level),
            "cat_ema": self.cat_ema.detach().cpu().clone(),
            "age": self.age.detach().cpu().clone(),
            "seg_steps": self.seg_steps.detach().cpu().clone(),
            "seg_len": self.seg_len.detach().cpu().clone(),
            "env_cat_id": self.env_cat_id.detach().cpu().clone(),
            "in_stand": self.in_stand.detach().cpu().clone(),
            "cmd_vel": self.cmd_vel.detach().cpu().clone(),
            "cmd_height": self.cmd_height.detach().cpu().clone(),
            "cmd_height_target": self.cmd_height_target.detach().cpu().clone(),
            "cmd_pitch": self.cmd_pitch.detach().cpu().clone(),
            "cmd_pitch_target": self.cmd_pitch_target.detach().cpu().clone(),
            "cmd_upper": self.cmd_upper.detach().cpu().clone(),
            "command": self.command.detach().cpu().clone(),
            "clock": self.clock.detach().cpu().clone(),
            "phase": self.phase.detach().cpu().clone(),
            "previous": self.previous.detach().cpu().clone(),
            "last_target": self.last_target.detach().cpu().clone(),
            "prev_target_delta": self.prev_target_delta.detach().cpu().clone(),
            "history": self.history.detach().cpu().clone(),
            "prev_com": self.prev_com.detach().cpu().clone(),
            "prev_foot_xy": self.prev_foot_xy.detach().cpu().clone(),
            "filtered_vel": self.filtered_vel.detach().cpu().clone(),
            "com_xy_hist": self.com_xy_hist.detach().cpu().clone(),
            "stance_ticks": self.stance_ticks.detach().cpu().clone(),
            "stately_step_ema": self.stately_step_ema.detach().cpu().clone(),
            "phase_lock_ema": self.phase_lock_ema.detach().cpu().clone(),
            "falcon_payload_n": self.falcon_payload_n.detach().cpu().clone(),
            "falcon_ext_force_b": self.falcon_ext_force_b.detach().cpu().clone(),
            "falcon_ext_torque_b": self.falcon_ext_torque_b.detach().cpu().clone(),
            "head_wrench_world": self.head_wrench_world.detach().cpu().clone(),
            "rng": self.rng.get_state().cpu().clone(),
        }

    def restore(self, state: dict[str, Any]) -> None:
        if state.get("world") is not None and hasattr(self.world, "restore"):
            self.world.restore(state["world"])
        self.progress = float(state.get("progress", 0.0))
        self.curr_level = float(state.get("curr_level", 0.0))
        for name in (
            "cat_ema",
            "age",
            "seg_steps",
            "seg_len",
            "env_cat_id",
            "in_stand",
            "cmd_vel",
            "cmd_height",
            "cmd_height_target",
            "cmd_pitch",
            "cmd_pitch_target",
            "cmd_upper",
            "command",
            "clock",
            "phase",
            "previous",
            "last_target",
            "prev_target_delta",
            "history",
            "prev_com",
            "prev_foot_xy",
            "filtered_vel",
            "com_xy_hist",
            "stance_ticks",
            "stately_step_ema",
            "phase_lock_ema",
            "falcon_payload_n",
            "falcon_ext_force_b",
            "falcon_ext_torque_b",
            "head_wrench_world",
        ):
            if name in state:
                getattr(self, name).copy_(state[name].to(self.dev))
        if "rng" in state:
            self.rng.set_state(state["rng"].cpu())
