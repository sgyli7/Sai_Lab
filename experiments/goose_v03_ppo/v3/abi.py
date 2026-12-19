"""Goose V0.3R3 280 V3 100 Hz implicit-PD ABI, height-scan contract, safety, and CerebellumController."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np
import torch
from torch import Tensor, nn

from ..direct_locomotion import resting_center
from ..plant import (
    ARTIFACTS,
    RobotSpec,
    contract as load_contract,
    drive_library,
    load_model,
    source_directory,
    source_identity,
    spec_for,
    write_json,
)
from ..policy import ActionMap, BEAK_AXIS, N_JOINTS, body_vector

V3_ABI_VERSION = 3
V3_PHYSICS_DT = 0.010
V3_POLICY_DT = 0.020
V3_SUBSTEPS = 2
V3_IMPLICIT_KD = True

V3_N_JOINTS = 18
V3_BEAK_AXIS = BEAK_AXIS  # 5: beak_input_rotor
V3_BEAK_MIN_RAD = -0.65
V3_BEAK_MAX_RAD = 0.0

V3_JOINT_ORDER: tuple[str, ...] = (
    "neck_yaw",
    "neck_pitch",
    "neck_mid_pitch",
    "head_pitch",
    "head_roll",
    "beak_input_rotor",
) + tuple(
    f"{side}_{joint}"
    for side in ("right", "left")
    for joint in (
        "hip_yaw",
        "hip_roll",
        "hip_pitch",
        "knee_pitch",
        "ankle_pitch",
        "ankle_roll",
    )
)

V3_HISTORY = 4
V3_FRAME_DIM = 64  # proj_grav(3) + ang_vel(3) + qpos_rel(18) + qvel(18) + prev_act(18) + gait_clock(2) + foot_contact(2)
V3_PROPRIO_DIM = V3_HISTORY * V3_FRAME_DIM  # 256

V3_MODES: tuple[str, ...] = ("stand", "locomotion", "standup")
V3_COMMAND_NAMES: tuple[str, ...] = (
    "vx",
    "vy",
    "vyaw",
    "target_com_height",
    "neck_yaw",
    "neck_pitch",
    "neck_mid_pitch",
    "head_pitch",
    "head_roll",
    "beak",
    "reserved_jump",
    "mode_stand",
    "mode_locomotion",
    "mode_standup",
)
V3_COMMAND_DIM = len(V3_COMMAND_NAMES)  # 14
V3_BEAK_CMD_IDX = V3_COMMAND_NAMES.index("beak")  # 9
V3_MODE_SLICE_IN_CMD = slice(11, 14)

V3_HEIGHT_SCAN_NX = 17
V3_HEIGHT_SCAN_NY = 11
V3_HEIGHT_SCAN_X_MIN = -0.40
V3_HEIGHT_SCAN_X_MAX = 1.20
V3_HEIGHT_SCAN_Y_MIN = -0.50
V3_HEIGHT_SCAN_Y_MAX = 0.50
V3_HEIGHT_SCAN_STEP_M = 0.10
V3_HEIGHT_SCAN_DIM = V3_HEIGHT_SCAN_NX * V3_HEIGHT_SCAN_NY  # 187
V3_HEIGHT_SCAN_MIN_M = -1.0
V3_HEIGHT_SCAN_MAX_M = 0.6
V3_HEIGHT_SCAN_CLAMP: tuple[float, float] = (V3_HEIGHT_SCAN_MIN_M, V3_HEIGHT_SCAN_MAX_M)
V3_HEIGHT_SCAN_LOCAL_X: tuple[float, ...] = tuple(
    round(V3_HEIGHT_SCAN_X_MIN + i * V3_HEIGHT_SCAN_STEP_M, 4) for i in range(V3_HEIGHT_SCAN_NX)
)
V3_HEIGHT_SCAN_LOCAL_Y: tuple[float, ...] = tuple(
    round(V3_HEIGHT_SCAN_Y_MIN + j * V3_HEIGHT_SCAN_STEP_M, 4) for j in range(V3_HEIGHT_SCAN_NY)
)

V3_EXTERO_VALID_DIM = 1
V3_OBS_DIM = V3_PROPRIO_DIM + V3_COMMAND_DIM + V3_EXTERO_VALID_DIM + V3_HEIGHT_SCAN_DIM  # 458

V3_PROPRIO_SLICE = slice(0, V3_PROPRIO_DIM)
V3_PREV_ACTION_SLICE = slice((V3_HISTORY - 1) * V3_FRAME_DIM + 42, (V3_HISTORY - 1) * V3_FRAME_DIM + 60)  # 234:252
V3_COMMAND_SLICE = slice(V3_PROPRIO_DIM, V3_PROPRIO_DIM + V3_COMMAND_DIM)  # 256:270
V3_EXTERO_VALID_SLICE = slice(V3_PROPRIO_DIM + V3_COMMAND_DIM, V3_PROPRIO_DIM + V3_COMMAND_DIM + 1)  # 270:271
V3_HEIGHT_SCAN_SLICE = slice(V3_PROPRIO_DIM + V3_COMMAND_DIM + 1, V3_OBS_DIM)  # 271:458
V3_EXTERO_AND_SCAN_SLICE = slice(V3_EXTERO_VALID_SLICE.start, V3_OBS_DIM)  # 270:458

V3_NON_CYCLIC_CLOCK: tuple[float, float] = (0.0, 1.0)
V3_FOOT_CONTACT_FORCE_THRESHOLD_N = 5.0
V3_STAND_ROOT_ABOVE_FLOOR_M = 0.016
V3_TERRAIN_FLOOR_GROUP = 1
V3_TERRAIN_OVERHANG_GROUP = 4

# Unified V3 target scale around resting_center(spec, knee_bend=0.30).
# Covers full terrain climbing, deep crouch, standup kip-up, and upper 6-DOF motion,
# while final clamping strictly stays within [cmd_lo, cmd_hi] subset of [hard_lo, hard_hi].
V3_DEFAULT_KNEE_BEND = 0.30
V3_DEFAULT_ACTION_GAIN = 0.45
V3_UNIFIED_SCALE: tuple[float, ...] = (
    0.45, 0.95, 0.42, 1.50, 0.35, 0.65,
    0.42, 0.42, 2.20, 1.85, 0.85, 0.40,
    0.42, 0.42, 2.20, 1.85, 0.85, 0.40,
)

_MAIN_V3_ARTIFACTS = Path.home() / "Projects/Sai_Lab/Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3"


def v3_artifacts_root() -> Path:
    """Resolve the shared Goose V0.3R3 V3 artifact directory across worktrees and Colab."""
    override = os.environ.get("GOOSE_V3_ARTIFACTS_DIR")
    if override:
        return Path(override)
    local_v3 = ARTIFACTS / "goose_v03r3_ppo_v3"
    if local_v3.is_dir() or ARTIFACTS.is_dir():
        return local_v3
    if _MAIN_V3_ARTIFACTS.parent.is_dir():
        return _MAIN_V3_ARTIFACTS
    return local_v3


def v3_height_scan_points_local() -> np.ndarray:
    """Return local ego-yaw-frame height-scan (X, Y) offsets in shape (187, 2) row-major (nx=17, ny=11)."""
    xs = np.asarray(V3_HEIGHT_SCAN_LOCAL_X, dtype=np.float32)
    ys = np.asarray(V3_HEIGHT_SCAN_LOCAL_Y, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1).astype(np.float32)


def v3_height_scan_points_world(root_xy: np.ndarray | Tensor, root_quat_wxyz: np.ndarray | Tensor) -> np.ndarray | Tensor:
    """Transform the 17x11 local height-scan offsets into world XY points using ego yaw."""
    if isinstance(root_xy, Tensor) or isinstance(root_quat_wxyz, Tensor):
        xy = torch.as_tensor(root_xy, dtype=torch.float32)
        q = torch.as_tensor(root_quat_wxyz, dtype=torch.float32, device=xy.device)
        w, x, y, z = q.unbind(-1)
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        local = torch.as_tensor(v3_height_scan_points_local(), dtype=torch.float32, device=xy.device)
        lx, ly = local[:, 0], local[:, 1]
        wx = xy[..., 0:1] + cy[..., None] * lx[None, :] - sy[..., None] * ly[None, :]
        wy = xy[..., 1:2] + sy[..., None] * lx[None, :] + cy[..., None] * ly[None, :]
        return torch.stack((wx, wy), dim=-1)

    xy_np = np.asarray(root_xy, dtype=np.float64)
    q_np = np.asarray(root_quat_wxyz, dtype=np.float64)
    w, x, y, z = np.moveaxis(q_np, -1, 0)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy, sy = np.cos(yaw), np.sin(yaw)
    local = v3_height_scan_points_local().astype(np.float64)
    lx, ly = local[:, 0], local[:, 1]
    wx = xy_np[..., 0:1] + np.expand_dims(cy, -1) * lx - np.expand_dims(sy, -1) * ly
    wy = xy_np[..., 1:2] + np.expand_dims(sy, -1) * lx + np.expand_dims(cy, -1) * ly
    return np.stack((wx, wy), axis=-1).astype(np.float32)


def v3_proprio_frame(
    qpos: Tensor,
    qvel: Tensor,
    previous_action: Tensor,
    qpos_adr: Tensor,
    qvel_adr: Tensor,
    neutral: Tensor,
    gait_clock: Tensor | None = None,
    foot_contact: Tensor | None = None,
) -> Tensor:
    """Build one 64-D V3 proprioception frame: grav(3)+angvel(3)+qrel(18)+qvel(18)+prev(18)+clock(2)+contact(2)."""
    batch_shape = qpos.shape[:-1]
    gravity = body_vector(qpos[..., 3:7], qpos.new_tensor([0.0, 0.0, -1.0]))
    if gait_clock is None:
        clock_t = qpos.new_tensor(V3_NON_CYCLIC_CLOCK).expand(*batch_shape, 2)
    else:
        clock_t = torch.as_tensor(gait_clock, dtype=qpos.dtype, device=qpos.device)
        if clock_t.shape != (*batch_shape, 2):
            raise ValueError(f"Expected gait_clock shape {(*batch_shape, 2)}, got {tuple(clock_t.shape)}")
    if foot_contact is None:
        contact_t = qpos.new_zeros((*batch_shape, 2))
    else:
        contact_t = torch.as_tensor(foot_contact, dtype=qpos.dtype, device=qpos.device)
        if contact_t.shape != (*batch_shape, 2):
            raise ValueError(f"Expected foot_contact shape {(*batch_shape, 2)}, got {tuple(contact_t.shape)}")
    return torch.cat(
        (
            gravity,
            qvel[..., 3:6],
            qpos.index_select(-1, qpos_adr) - neutral,
            qvel.index_select(-1, qvel_adr),
            previous_action,
            clock_t,
            contact_t,
        ),
        dim=-1,
    )


def make_v3_command(
    *,
    vx: float = 0.0,
    vy: float = 0.0,
    vyaw: float = 0.0,
    target_com_height: float = 0.326,
    upper_6dof: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    reserved_jump: float = 0.0,
    mode: str = "stand",
) -> np.ndarray:
    """Build a 14-D V3 command vector."""
    if mode not in V3_MODES:
        raise ValueError(f"Unknown V3 mode {mode!r}; expected one of {V3_MODES}")
    if len(upper_6dof) != 6:
        raise ValueError(f"Expected 6-element upper_6dof, got {len(upper_6dof)}")
    cmd = np.zeros(V3_COMMAND_DIM, dtype=np.float32)
    cmd[0] = float(vx)
    cmd[1] = float(vy)
    cmd[2] = float(vyaw)
    cmd[3] = float(target_com_height)
    cmd[4:10] = np.asarray(upper_6dof, dtype=np.float32)
    cmd[10] = float(reserved_jump)
    cmd[11 + V3_MODES.index(mode)] = 1.0
    return cmd


def make_v3_observation(
    history: Tensor,
    command: Tensor,
    extero_valid: Tensor | float = 1.0,
    height_scan: Tensor | None = None,
) -> Tensor:
    """Assemble [..., 458] float32 observation from (4, 64) history, 14 cmd, 1 extero_valid, and 187 scan.

    When ``extero_valid == 0.0`` (blind dropout / sensor fault), height_scan is strictly zeroed to ``0.0``.
    Otherwise, height_scan is clamped to ``[-1.0, +0.6]`` m relative to ``root_z``.
    """
    hist = torch.as_tensor(history, dtype=torch.float32)
    if hist.shape[-2:] != (V3_HISTORY, V3_FRAME_DIM):
        raise ValueError(f"Expected history trailing shape {(V3_HISTORY, V3_FRAME_DIM)}, got {tuple(hist.shape)}")
    batch_shape = hist.shape[:-2]
    cmd = torch.as_tensor(command, dtype=hist.dtype, device=hist.device)
    if cmd.shape != (*batch_shape, V3_COMMAND_DIM):
        raise ValueError(f"Expected command shape {(*batch_shape, V3_COMMAND_DIM)}, got {tuple(cmd.shape)}")

    if isinstance(extero_valid, (int, float, bool)):
        valid_val = 1.0 if float(extero_valid) > 0.5 else 0.0
        valid_t = hist.new_full((*batch_shape, 1), valid_val)
    else:
        valid_t = torch.as_tensor(extero_valid, dtype=hist.dtype, device=hist.device)
        if valid_t.shape == batch_shape:
            valid_t = valid_t.unsqueeze(-1)
        if valid_t.shape != (*batch_shape, 1):
            raise ValueError(f"Expected extero_valid shape {(*batch_shape, 1)}, got {tuple(valid_t.shape)}")
        valid_t = torch.where(valid_t > 0.5, torch.ones_like(valid_t), torch.zeros_like(valid_t))

    if height_scan is None:
        scan_t = hist.new_zeros((*batch_shape, V3_HEIGHT_SCAN_DIM))
    else:
        scan_t = torch.as_tensor(height_scan, dtype=hist.dtype, device=hist.device)
        if scan_t.shape == (*batch_shape, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY):
            scan_t = scan_t.reshape(*batch_shape, V3_HEIGHT_SCAN_DIM)
        if scan_t.shape != (*batch_shape, V3_HEIGHT_SCAN_DIM):
            raise ValueError(
                f"Expected height_scan shape {(*batch_shape, V3_HEIGHT_SCAN_DIM)}, got {tuple(scan_t.shape)}"
            )
        scan_t = scan_t.clamp(V3_HEIGHT_SCAN_MIN_M, V3_HEIGHT_SCAN_MAX_M)
    scan_masked = torch.where(valid_t > 0.5, scan_t, torch.zeros_like(scan_t))

    return torch.cat((hist.flatten(-2), cmd, valid_t, scan_masked), dim=-1)


V3_MIRROR_JOINT_PERM: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5,
    12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11,
)
V3_MIRROR_JOINT_SIGNS: tuple[float, ...] = (
    -1.0, 1.0, 1.0, 1.0, -1.0, 1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
)
V3_MIRROR_COMMAND_SIGNS: tuple[float, ...] = (
    1.0, -1.0, -1.0, 1.0,
    -1.0, 1.0, 1.0, 1.0, -1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
)


def mirror_v3_actions(actions: Tensor) -> Tensor:
    """Mirror an (..., 18) Goose V3 joint target/action vector across the XZ symmetry plane."""
    perm = torch.as_tensor(V3_MIRROR_JOINT_PERM, dtype=torch.long, device=actions.device)
    signs = torch.as_tensor(V3_MIRROR_JOINT_SIGNS, dtype=actions.dtype, device=actions.device)
    return actions.index_select(-1, perm) * signs


def mirror_v3_actor_obs(obs: Tensor, *, flip_gait_clock: bool = False) -> Tensor:
    """Mirror a (..., 458) V3 actor observation across the XZ symmetry plane."""
    if obs.shape[-1] != V3_OBS_DIM:
        raise ValueError(f"Expected {V3_OBS_DIM}-D V3 actor obs, got {obs.shape[-1]}")
    prefix = obs.shape[:-1]
    hist = obs[..., V3_PROPRIO_SLICE].reshape(*prefix, V3_HISTORY, V3_FRAME_DIM)
    grav = hist[..., 0:3] * hist.new_tensor((1.0, -1.0, 1.0))
    angvel = hist[..., 3:6] * hist.new_tensor((-1.0, 1.0, -1.0))
    qrel = mirror_v3_actions(hist[..., 6:24])
    qvel = mirror_v3_actions(hist[..., 24:42])
    prev = mirror_v3_actions(hist[..., 42:60])
    clock = -hist[..., 60:62] if flip_gait_clock else hist[..., 60:62]
    contact = torch.stack((hist[..., 63], hist[..., 62]), dim=-1)
    hist_m = torch.cat((grav, angvel, qrel, qvel, prev, clock, contact), dim=-1).reshape(*prefix, V3_PROPRIO_DIM)

    cmd_signs = torch.as_tensor(V3_MIRROR_COMMAND_SIGNS, dtype=obs.dtype, device=obs.device)
    cmd_m = obs[..., V3_COMMAND_SLICE] * cmd_signs
    extero_m = obs[..., V3_EXTERO_VALID_SLICE]
    scan_m = (
        obs[..., V3_HEIGHT_SCAN_SLICE]
        .reshape(*prefix, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        .flip(-1)
        .reshape(*prefix, V3_HEIGHT_SCAN_DIM)
    )
    return torch.cat((hist_m, cmd_m, extero_m, scan_m), dim=-1)


class V3UnifiedTargets(nn.Module):
    """Unified V3 action map from raw [-1, 1] 18-D actor output + 458-D obs to hardware-safe absolute radians.

    Strictly clamps target outputs inside both ``[cmd_lo, cmd_hi]`` and ``[hard_lo, hard_hi]``
    so target commands NEVER exceed hardware limits, and enforces quiet-beak ``0.0 rad`` whenever
    ``v3_command[beak] == 0.0``.
    """

    def __init__(
        self,
        spec: RobotSpec,
        *,
        action_gain: float = V3_DEFAULT_ACTION_GAIN,
        knee_bend: float = V3_DEFAULT_KNEE_BEND,
        scale: Sequence[float] | None = None,
        beak_range: tuple[float, float] = (V3_BEAK_MIN_RAD, V3_BEAK_MAX_RAD),
    ) -> None:
        super().__init__()
        if tuple(spec.names) != V3_JOINT_ORDER or float(spec.neutral[V3_BEAK_AXIS]) != 0.0:
            raise ValueError("V3UnifiedTargets requires the official 18-joint quiet-beak order")
        if not 0.0 < float(action_gain) <= 1.0:
            raise ValueError("action_gain must be in (0, 1]")

        scale_values = V3_UNIFIED_SCALE if scale is None else tuple(float(v) for v in scale)
        if len(scale_values) != V3_N_JOINTS or any(not np.isfinite(v) or v <= 0.0 for v in scale_values):
            raise ValueError("Expected 18 positive finite joint target scales")

        hard_lo, hard_hi = torch.tensor(spec.hard_ranges, dtype=torch.float32).T
        cmd_lo, cmd_hi = torch.tensor(spec.command_ranges, dtype=torch.float32).T
        cmd_lo = cmd_lo.maximum(hard_lo)
        cmd_hi = cmd_hi.minimum(hard_hi)
        if bool((cmd_lo > cmd_hi).any()):
            raise ValueError("Inconsistent command and hard joint ranges")

        neutral = torch.tensor(spec.neutral, dtype=torch.float32).clamp(cmd_lo, cmd_hi)
        beak_lo = max(float(cmd_lo[V3_BEAK_AXIS]), float(beak_range[0]))
        beak_hi = min(float(cmd_hi[V3_BEAK_AXIS]), float(beak_range[1]))
        if not (beak_lo < 0.0 and beak_lo <= beak_hi <= 0.0):
            raise ValueError(f"Invalid active beak range [{beak_lo}, {beak_hi}]")

        self.action_gain = float(action_gain)
        self.knee_bend = float(knee_bend)
        self.beak_min = beak_lo
        self.beak_max = beak_hi
        self.position = ActionMap(cmd_lo, neutral, cmd_hi, stable_stance=True)

        self.register_buffer("neutral", neutral)
        center = torch.tensor(resting_center(spec, self.knee_bend), dtype=torch.float32)
        self.register_buffer("center", center.maximum(cmd_lo).minimum(cmd_hi))
        self.register_buffer("lower", cmd_lo)
        self.register_buffer("upper", cmd_hi)
        self.register_buffer("hard_lo", hard_lo)
        self.register_buffer("hard_hi", hard_hi)
        self.register_buffer("scale", torch.tensor(scale_values, dtype=torch.float32))

    def encode(self, targets: Tensor) -> Tensor:
        """Encode absolute radian targets into [-1, 1] previous-action coordinates."""
        return self.position.encode(targets.clamp(self.hard_lo, self.hard_hi))

    def forward(self, raw: Tensor, obs: Tensor) -> Tensor:
        if not torch.jit.is_tracing() and obs.shape[-1] != V3_OBS_DIM:
            raise ValueError(f"Expected {V3_OBS_DIM}-D V3 obs, got {obs.shape[-1]}")
        action = raw.clamp(-1.0, 1.0)
        desired = (self.center + self.scale * action).maximum(self.lower).minimum(self.upper)
        previous = self.position(obs[..., V3_PREV_ACTION_SLICE])
        targets = previous + self.action_gain * (desired - previous)

        command = obs[..., V3_COMMAND_SLICE]
        enabled = command[..., V3_BEAK_CMD_IDX] != 0.0
        wished_beak = (self.scale[V3_BEAK_AXIS] * action[..., V3_BEAK_AXIS]).clamp(self.beak_min, self.beak_max)
        beak_step = (previous[..., V3_BEAK_AXIS] + self.action_gain * (wished_beak - previous[..., V3_BEAK_AXIS])).clamp(
            self.beak_min, self.beak_max
        )
        beak = torch.where(enabled, beak_step, torch.zeros_like(beak_step))
        targets = torch.cat((targets[..., :V3_BEAK_AXIS], beak[..., None], targets[..., V3_BEAK_AXIS + 1 :]), dim=-1)
        targets = targets.maximum(self.lower).minimum(self.upper)
        return targets.maximum(self.hard_lo).minimum(self.hard_hi)

    def from_observation(self, raw: Tensor, obs: Tensor) -> Tensor:
        return self.forward(raw, obs)

    def contract_dict(self) -> dict[str, Any]:
        return {
            "abi_version": V3_ABI_VERSION,
            "physics_dt_s": V3_PHYSICS_DT,
            "policy_dt_s": V3_POLICY_DT,
            "substeps": V3_SUBSTEPS,
            "implicit_kd": V3_IMPLICIT_KD,
            "observation_count": V3_OBS_DIM,
            "history_frames": V3_HISTORY,
            "frame_dim": V3_FRAME_DIM,
            "proprio_dim": V3_PROPRIO_DIM,
            "command_dim": V3_COMMAND_DIM,
            "extero_valid_dim": V3_EXTERO_VALID_DIM,
            "height_scan_nx": V3_HEIGHT_SCAN_NX,
            "height_scan_ny": V3_HEIGHT_SCAN_NY,
            "height_scan_dim": V3_HEIGHT_SCAN_DIM,
            "height_scan_x_range_m": [V3_HEIGHT_SCAN_X_MIN, V3_HEIGHT_SCAN_X_MAX],
            "height_scan_y_range_m": [V3_HEIGHT_SCAN_Y_MIN, V3_HEIGHT_SCAN_Y_MAX],
            "height_scan_step_m": V3_HEIGHT_SCAN_STEP_M,
            "height_scan_clamp_m": [V3_HEIGHT_SCAN_MIN_M, V3_HEIGHT_SCAN_MAX_M],
            "action_count": V3_N_JOINTS,
            "joint_order": list(V3_JOINT_ORDER),
            "command_order": list(V3_COMMAND_NAMES),
            "mode_order": list(V3_MODES),
            "absolute_radians": True,
            "beak_gate": "v3_command[beak]!=0 else 0.0",
            "beak_active_range_rad": [self.beak_min, self.beak_max],
            "knee_bend_rad": self.knee_bend,
            "action_gain": self.action_gain,
            "neutral_rad": self.neutral.detach().cpu().tolist(),
            "center_rad": self.center.detach().cpu().tolist(),
            "scale_rad": self.scale.detach().cpu().tolist(),
            "command_lower_rad": self.lower.detach().cpu().tolist(),
            "command_upper_rad": self.upper.detach().cpu().tolist(),
            "hard_lower_rad": self.hard_lo.detach().cpu().tolist(),
            "hard_upper_rad": self.hard_hi.detach().cpu().tolist(),
        }


class AbsoluteV3TargetActor(nn.Module):
    """Exportable 458-D -> 18-D absolute radian actor combining policy and V3UnifiedTargets."""

    def __init__(self, actor: nn.Module, actions: V3UnifiedTargets) -> None:
        super().__init__()
        if hasattr(actor, "as_jit"):
            self.actor = actor.as_jit()
        else:
            self.actor = copy.deepcopy(actor)
        self.actions = copy.deepcopy(actions)

    def forward(self, obs: Tensor) -> Tensor:
        raw = self.actor(obs)
        return self.actions(raw, obs)


def _file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _tile_batch(sample: Tensor, target_batch: int) -> Tensor:
    repeats = (target_batch + sample.shape[0] - 1) // sample.shape[0]
    return sample.repeat(repeats, 1)[:target_batch]


def export_v3_onnx(
    actor: nn.Module,
    action_map: V3UnifiedTargets,
    destination: Path | str,
    observations: Tensor,
    *,
    metadata: Mapping[str, Any] | None = None,
    receipt_path: Path | str | None = None,
    atol: float = 2e-5,
) -> dict[str, Any]:
    """Export V3 actor to ONNX, verify ORT parity across batch 1/8/96, blind-zeroing, and hard limits."""
    import onnx
    import onnxruntime as ort

    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    receipt = Path(receipt_path) if receipt_path is not None else dest.with_name("policy_v3.json")

    sample = observations.detach().cpu().to(torch.float32)
    if sample.ndim != 2 or sample.shape[-1] != V3_OBS_DIM or sample.shape[0] < 1:
        raise ValueError(f"Expected 2-D observations with width {V3_OBS_DIM}, got {tuple(sample.shape)}")

    module = AbsoluteV3TargetActor(actor, action_map).cpu().eval()
    export_sample = _tile_batch(sample, 8)
    hard_lo = action_map.hard_lo.detach().cpu().numpy()
    hard_hi = action_map.hard_hi.detach().cpu().numpy()

    with NamedTemporaryFile(dir=dest.parent, suffix=".onnx", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    parity_by_batch: dict[str, float] = {}
    overall_error = 0.0
    try:
        with torch.no_grad():
            torch.onnx.export(
                module,
                export_sample,
                str(tmp_path),
                input_names=["obs"],
                output_names=["targets"],
                dynamic_axes={"obs": {0: "batch"}, "targets": {0: "batch"}},
                opset_version=17,
                dynamo=False,
            )
            onnx.checker.check_model(str(tmp_path))

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(str(tmp_path), sess_options=opts, providers=["CPUExecutionProvider"])
            in_meta = session.get_inputs()
            out_meta = session.get_outputs()
            if (
                len(in_meta) != 1
                or len(out_meta) != 1
                or in_meta[0].name != "obs"
                or out_meta[0].name != "targets"
                or in_meta[0].shape[-1] != V3_OBS_DIM
                or out_meta[0].shape[-1] != V3_N_JOINTS
            ):
                raise RuntimeError("Exported V3 ONNX tensor interface mismatch")

            for batch_size in (1, 8, 96):
                batch_obs = _tile_batch(sample, batch_size)
                expected = module(batch_obs).numpy()
                actual = session.run(["targets"], {"obs": batch_obs.numpy()})[0]
                if actual.shape != (batch_size, V3_N_JOINTS) or not np.isfinite(actual).all():
                    raise RuntimeError(f"Nonfinite or malformed ORT output for batch={batch_size}")
                if np.any(actual < hard_lo - 1e-6) or np.any(actual > hard_hi + 1e-6):
                    raise RuntimeError(f"ORT output violated hard limits for batch={batch_size}")
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=atol)
                diff = float(np.max(np.abs(actual - expected)))
                parity_by_batch[f"batch_{batch_size}"] = diff
                overall_error = max(overall_error, diff)

            probe = _tile_batch(sample, 2).clone()
            probe[:, V3_PREV_ACTION_SLICE] = -0.5
            probe[:, V3_COMMAND_SLICE] = 0.0
            probe[0, V3_PROPRIO_DIM + 11] = 1.0  # stand quiet
            probe[1, V3_PROPRIO_DIM + 11] = 1.0
            probe[1, V3_PROPRIO_DIM + V3_BEAK_CMD_IDX] = -0.35
            actual_probe = session.run(["targets"], {"obs": probe.numpy()})[0]
            if float(actual_probe[0, V3_BEAK_AXIS]) != 0.0:
                raise RuntimeError(f"Quiet-beak violation in exported V3 ONNX: {actual_probe[0, V3_BEAK_AXIS]}")

        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)

    payload = {
        "schema": "goose-v03r3-v3-policy-v1",
        "abi_version": V3_ABI_VERSION,
        "actor": dest.name,
        "actor_sha256": _file_sha256(dest),
        "actor_period_s": V3_POLICY_DT,
        "physical_period_s": V3_PHYSICS_DT,
        "substeps": V3_SUBSTEPS,
        "implicit_kd": V3_IMPLICIT_KD,
        "input": {
            "name": "obs",
            "shape": ["batch", V3_OBS_DIM],
            "dtype": "float32",
            "layout": [
                f"{V3_HISTORY}x{V3_FRAME_DIM}_proprio_oldest_first",
                f"{V3_COMMAND_DIM}_v3_command",
                "1_extero_valid",
                f"{V3_HEIGHT_SCAN_NX}x{V3_HEIGHT_SCAN_NY}_height_scan",
            ],
        },
        "output": {
            "name": "targets",
            "shape": ["batch", V3_N_JOINTS],
            "dtype": "float32",
            "unit": "absolute radians",
        },
        "actor_contract": action_map.contract_dict(),
        "ort_parity_max_abs_rad": {**parity_by_batch, "overall": overall_error},
        "quiet_beak_verified": True,
    }
    if metadata:
        payload["metadata"] = json.loads(json.dumps(dict(metadata), allow_nan=False))
    write_json(receipt, payload)
    return payload


def configure_v3_implicit_model_spec(
    spec: mujoco.MjSpec,
    mass: str = "light",
    *,
    physics_dt: float = V3_PHYSICS_DT,
    implicit_kd: bool = V3_IMPLICIT_KD,
    enable_multiccd: bool = True,
) -> dict[str, np.ndarray]:
    """Configure an in-memory MjSpec for Goose V3 100 Hz implicit-PD physics without touching frozen files."""
    c = load_contract(mass)
    by_name = {row["name"]: row for row in c["joints"]}
    spec.option.timestep = float(physics_dt)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if enable_multiccd:
        spec.option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)

    nominal_kp = np.zeros(V3_N_JOINTS, dtype=np.float64)
    nominal_kd = np.zeros(V3_N_JOINTS, dtype=np.float64)
    base_damping = np.zeros(V3_N_JOINTS, dtype=np.float64)
    joint_map = {j.name: j for j in spec.joints}
    for ax, name in enumerate(V3_JOINT_ORDER):
        row = by_name[name]
        nominal_kp[ax] = float(row["kp_nm_rad"])
        nominal_kd[ax] = float(row["kd_nm_s_rad"])
        jnt = joint_map[name]
        base_damping[ax] = float(jnt.damping[0])
        if implicit_kd:
            jnt.damping[0] = float(jnt.damping[0]) + nominal_kd[ax]

    return {
        "kp": nominal_kp,
        "kd": nominal_kd,
        "base_damping": base_damping,
        "effective_damping": base_damping + (nominal_kd if implicit_kd else 0.0),
    }


def _coupled_linear_eigs(m_ii: float, kp: float, kd_explicit: float, damp_implicit: float, dt: float) -> float:
    denom = m_ii + dt * damp_implicit
    a10 = -dt * kp / denom
    a11 = (m_ii - dt * kd_explicit) / denom
    a00 = 1.0 + dt * a10
    a01 = dt * a11
    vals = np.linalg.eigvals(np.array([[a00, a01], [a10, a11]], dtype=np.float64))
    return float(np.max(np.abs(vals)))


def compute_v3_joint_stability(
    mass: str = "light",
    *,
    dt: float = V3_PHYSICS_DT,
    implicit_kd: bool = V3_IMPLICIT_KD,
) -> list[dict[str, Any]]:
    """Compute mj_fullM diagonal inertia and 100 Hz discrete eigenvalues across all 18 joints."""
    spec = mujoco.MjSpec.from_file(str(source_directory(mass) / "robot.xml"))
    gains = configure_v3_implicit_model_spec(spec, mass, physics_dt=dt, implicit_kd=implicit_kd)
    model = spec.compile()
    data = mujoco.MjData(model)
    c = load_contract(mass)
    data.qpos[:27] = np.asarray(c["keyframes"]["stand_neutral"]["qpos"], dtype=np.float64)
    mujoco.mj_forward(model, data)
    full_m = np.zeros((model.nv, model.nv), dtype=np.float64)
    mujoco.mj_fullM(model, data, full_m)

    rows: list[dict[str, Any]] = []
    for ax, name in enumerate(V3_JOINT_ORDER):
        jnt_id = model.joint(name).id
        dof = int(model.jnt_dofadr[jnt_id])
        m_ii = float(full_m[dof, dof])
        kp = float(gains["kp"][ax])
        kd = float(gains["kd"][ax])
        base_d = float(gains["base_damping"][ax])
        eff_d = float(model.dof_damping[dof])
        kd_exp = 0.0 if implicit_kd else kd
        max_eig = _coupled_linear_eigs(m_ii, kp, kd_exp, eff_d, dt)
        exp_eig = _coupled_linear_eigs(m_ii, kp, kd, base_d, dt)
        imp_eig = _coupled_linear_eigs(m_ii, kp, 0.0, base_d + kd, dt)
        rows.append(
            {
                "axis": ax,
                "joint": name,
                "M_ii": m_ii,
                "kp": kp,
                "kd": kd,
                "base_damping": base_d,
                "effective_dof_damping": eff_d,
                "implicit_kd": bool(implicit_kd),
                "dt_s": float(dt),
                "max_abs_eig": max_eig,
                "explicit_kd_max_abs_eig": exp_eig,
                "implicit_kd_max_abs_eig": imp_eig,
                "stable": bool(max_eig < 1.0),
            }
        )
    return rows


class V3ImplicitDrive:
    """100 Hz CPU motor-side limiter for Goose V3 using implicit MuJoCo dof_damping for kd.

    Preserves the exact frozen 36 V bus, motor torque-speed curves, ankle 22 V path guards,
    HR 11.2 A current cap, 750 W positive mechanical power cap, float32 toward-zero rounding,
    and 20 ms thermal EWMA cadence across V3_SUBSTEPS=2 steps at dt=0.010 s.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        mass: str = "light",
        *,
        hot: bool = False,
        implicit_kd: bool = V3_IMPLICIT_KD,
        dt_override: float | None = None,
    ) -> None:
        source_identity(mass)
        c = load_contract(mass)
        self.official = drive_library(mass)
        self.model = model
        self.mass = mass
        self.dt = float(model.opt.timestep) if dt_override is None else float(dt_override)
        self.implicit_kd = bool(implicit_kd)
        self.conservative = True
        self.aux_a = float(self.official.DEFAULT_AUX)
        self.available_pack_a = float(self.official.DEFAULT_PACK_A)
        self.voltage = float(c["power_and_thermal"]["motion_bus_voltage_v"])

        self.joints = tuple(int(j) for j in model.actuator_trnid[:, 0])
        self.names = tuple(model.joint(j).name for j in self.joints)
        if self.names != V3_JOINT_ORDER:
            raise ValueError(f"Unexpected V3 actuator order: {self.names}")
        self.idx = {name: i for i, name in enumerate(self.names)}
        self.qadr = model.jnt_qposadr[list(self.joints)].copy()
        self.dadr = model.jnt_dofadr[list(self.joints)].copy()
        self.hard_ranges = model.jnt_range[list(self.joints)].copy()

        params = {row["name"]: row for row in c["joints"]}
        self.ranges = self.hard_ranges.copy()
        self.ar = np.array([self.idx[f"{side}_ankle_roll"] for side in ("right", "left")])
        for i in self.ar:
            cmd_rng = params[self.names[i]].get("command_range_rad")
            if cmd_rng is not None:
                self.ranges[i] = np.asarray(cmd_rng, dtype=np.float64)

        self.kp = np.array([params[n]["kp_nm_rad"] for n in self.names], dtype=np.float64)
        self.nominal_kd = np.array([params[n]["kd_nm_s_rad"] for n in self.names], dtype=np.float64)
        self.kd = np.zeros(V3_N_JOINTS, dtype=np.float64) if self.implicit_kd else self.nominal_kd.copy()

        self.direct = [i for i, n in enumerate(self.names) if "ankle_" in n]
        self.hr = np.array([self.idx[f"{side}_hip_roll"] for side in ("right", "left")])
        self.ankle_indices = np.array(
            [[self.idx[f"{side}_ankle_{ax}"] for ax in ("pitch", "roll")] for side in ("right", "left")]
        )
        self.upper = np.array([self.idx[name] for name in self.official.OEM])

        self.motor_keys: list[str] = []
        for jname in self.names:
            if jname.endswith("hip_roll"):
                self.motor_keys.append(self.official.HR)
            elif jname.endswith("ankle_pitch"):
                self.motor_keys.append("ak45_36_v3")
            elif jname.endswith("ankle_roll"):
                self.motor_keys.append("ak45_10_v3")
            else:
                self.motor_keys.append(str(params[jname]["actuator"]))

        motors_tbl = self.official.MOTORS
        self.cont = np.array(
            [
                3.5 if key == "rs00" else 1.2 if key == "rs05" else motors_tbl[key].rated
                for key in self.motor_keys
            ],
            dtype=np.float64,
        )
        self.cont[self.direct] = [8.0, 2.5, 8.0, 2.5]
        for i, spec_row in zip(self.upper, self.official.OEM.values(), strict=True):
            self.cont[i] = spec_row[0]
        self.cont[self.hr] = 9.0

        self.individual_motor = {
            key: np.array([i for i, v in enumerate(self.motor_keys) if v == key and i not in self.direct and i not in set(self.upper)], dtype=int)
            for key in set(self.motor_keys)
        }
        self.thermal_tau = 30.0
        self.thermal = np.full(V3_N_JOINTS, 0.5 if hot else 0.0, dtype=np.float64)
        self._thermal_accumulator = np.zeros(V3_N_JOINTS, dtype=np.float64)
        self._thermal_count = 0
        self._thermal_period_steps = max(1, round(V3_POLICY_DT / max(self.dt, 1e-4)))

        self.budget = self.official.Derater()
        self.motor_v = np.full(2, float(self.official.SOURCE_LOW_V), dtype=np.float64)
        self.budget.update(
            39.0,
            [float(self.official.SOURCE_LOW_V)] * 2,
            self.motor_v,
            self.aux_a,
            self.available_pack_a,
        )
        self.hr_heat_history = np.array([np.full(2, self.thermal[self.hr][0])] * 3, dtype=np.float64)
        self._pending: dict[str, Any] | None = None
        self.sent_torque = np.zeros(V3_N_JOINTS, dtype=np.float64)
        self.history: list[dict[str, Any]] = []

    def available(self, speed: np.ndarray) -> np.ndarray:
        cap = np.empty(V3_N_JOINTS, dtype=np.float64)
        motors_tbl = self.official.MOTORS
        for key, indices in self.individual_motor.items():
            if len(indices) == 0:
                continue
            m_obj = motors_tbl[key]
            voltage = self.voltage if m_obj.rated_v == 48.0 else m_obj.rated_v
            cap[indices] = m_obj.torque_limit(speed[indices], voltage)
        for i in self.direct:
            curve = self.official.direct_curve(self.names[i])
            cap[i] = np.interp(abs(speed[i]), curve[:, 0] * (22.0 / 24.0), curve[:, 1])
        for i, (rated, rpm, unloaded) in zip(self.upper, self.official.OEM.values(), strict=True):
            cap[i] = np.interp(abs(speed[i]), np.array([0.0, rpm, unloaded]) * math.pi / 30.0, [rated, rated, 0.0])
        hr_env = self.official.Motor(27.0, 9.0, 36.0, 112.0, 48.0)
        cap[self.hr] = hr_env.torque_limit(speed[self.hr], self.official.PACK_V)
        return cap

    def limit(self, request: np.ndarray, speed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        speed_capacity = self.available(speed)
        capacity = np.minimum(speed_capacity, np.where(self.thermal >= 0.85, self.cont, np.inf))
        output = np.clip(request, -capacity, capacity)
        positive_power = float(np.maximum(output * speed, 0.0).sum())
        power_scale = min(1.0, 750.0 / max(positive_power, 1e-9))
        output = output * power_scale

        leg_tau = output[self.ankle_indices].copy()
        leg_omega = speed[self.ankle_indices].copy()
        hr_tau = output[self.hr].copy()
        hr_omega = speed[self.hr].copy()
        local, shared = self.budget.update(
            self.official.PACK_V,
            [float(self.official.SOURCE_LOW_V)] * 2,
            self.motor_v,
            self.aux_a,
            self.available_pack_a,
        )
        leg_gains = np.array(
            [
                self.official.scale_to(lambda g: self.official.power(tau * g, omega), max(0.0, cap - 5e-4))
                for tau, omega, cap in zip(leg_tau, leg_omega, local, strict=True)
            ]
        )
        hr_gains = np.array(
            [
                self.official.scale_to(
                    lambda g: self.official.hr_dc_current(tau * g, omega),
                    self.official.SUPPLY_A_CAP - 5e-6,
                )
                for tau, omega in zip(hr_tau, hr_omega, strict=True)
            ]
        )

        def pack_draw(g: float) -> float:
            motor_w = self.official.power(leg_tau * (g * leg_gains)[:, None], leg_omega)
            volts = np.array(
                [self.official.motor_voltage(self.official.SOURCE_LOW_V, w, self.official.HOT_PATH_OHM) for w in motor_w]
            )
            leg_source_w = motor_w * self.official.SOURCE_LOW_V / volts
            hr_w = self.official.PACK_V * self.official.hr_dc_current(hr_tau * g * hr_gains, hr_omega).sum()
            return float(leg_source_w.sum() / self.official.ETA + hr_w)

        pack_cap = shared / self.official.ETA
        pack_gain = self.official.scale_to(pack_draw, max(0.0, pack_cap - 5e-4)) if self.budget.armed else 0.0
        output[self.ankle_indices] *= (leg_gains * pack_gain)[:, None]
        output[self.hr] *= hr_gains * pack_gain
        if not self.budget.armed:
            output.fill(0.0)
        output = self.official.toward_zero_float32(output)
        return output, capacity, speed_capacity, float(power_scale)

    def apply(self, data: mujoco.MjData, target: np.ndarray) -> np.ndarray:
        if self._pending is not None:
            raise RuntimeError("observe must follow each apply")
        target = np.clip(np.asarray(target, dtype=np.float64), self.ranges[:, 0], self.ranges[:, 1])
        q = data.qpos[self.qadr]
        qd = data.qvel[self.dadr]
        request = self.kp * (target - q) - self.kd * qd
        output, cap, speed_cap, power_scale = self.limit(request, qd)
        data.ctrl[:] = output
        self.sent_torque = output.copy()
        self._pending = {
            "time": float(data.time),
            "target": target.copy(),
            "qvel_input": qd.copy(),
            "requested_joint_torque": request.copy(),
            "available_peak": cap.copy(),
            "speed_capacity": speed_cap.copy(),
            "power_scale": power_scale,
        }
        return output

    def observe(self, data: mujoco.MjData) -> dict[str, Any]:
        if self._pending is None:
            raise RuntimeError("No sent command to observe")
        rec = self._pending
        self._pending = None
        actual = np.asarray(data.actuator_force, dtype=np.float64).copy()
        if not np.array_equal(actual, self.sent_torque):
            raise ValueError("Unit torque readback differs from sent command")

        qd = rec["qvel_input"]
        leg_w = self.official.power(actual[self.ankle_indices], qd[self.ankle_indices])
        self.motor_v = np.array(
            [self.official.motor_voltage(self.official.SOURCE_LOW_V, w, self.official.HOT_PATH_OHM) for w in leg_w]
        )
        phase_ratio = self.official.phase_current(actual[self.hr]) / self.official.phase_current(self.cont[self.hr])
        standstill_hr = np.where(np.abs(qd[self.hr]) < 0.2, math.sqrt(2.0), 1.0)
        adjusted = actual.copy()
        adjusted[self.hr] = self.cont[self.hr] * phase_ratio * np.sqrt(standstill_hr)

        loss = (adjusted / self.cont) ** 2
        for key in ("rs00", "rs05", "rs06", "dm_j4340p_2ec_v1_1"):
            ids = self.individual_motor.get(key)
            if ids is not None and len(ids):
                loss[ids] *= np.where(np.abs(qd[ids]) < 0.2, math.sqrt(2.0), 1.0)
        self._thermal_accumulator += loss
        self._thermal_count += 1
        if self._thermal_count >= self._thermal_period_steps:
            decay = math.exp(-self._thermal_count * self.dt / self.thermal_tau)
            self.thermal = decay * self.thermal + (1.0 - decay) * (self._thermal_accumulator / self._thermal_count)
            self._thermal_accumulator.fill(0.0)
            self._thermal_count = 0

        joint_power = actual * qd
        rec.update(
            actual_joint_torque=actual,
            thermal=self.thermal.copy(),
            motor_v=self.motor_v.copy(),
            positive_joint_power=float(np.maximum(joint_power, 0.0).sum()),
            negative_joint_power=float(np.maximum(-joint_power, 0.0).sum()),
        )
        self.history.append(rec)
        return rec


@dataclass(frozen=True)
class V3SafetyConfig:
    """Safety and dual-mode control tolerances for Goose V3 100 Hz runtime."""

    post_stand_all18_rom_tol: float = 0.001
    kipup_passive_rom_tol: float = 0.025
    head_beak_sustained_force_n: float = 5.0
    head_beak_sustained_substeps: int = 5  # 5 * 10 ms = 50 ms at 100 Hz
    max_positive_mech_power_w: float = 750.0
    thermal_warn_threshold: float = 0.75
    thermal_limit_threshold: float = 0.85
    max_target_delta_rad: float = 0.15
    self_penetration_tol_m: float = -1e-6
    auto_standup_up_z_threshold: float = 0.55
    auto_standup_trigger_ticks: int = 10
    standup_recovery_up_z: float = 0.94
    standup_settle_ticks: int = 25
    nominal_com_height_m: float = 0.326
    min_com_height_m: float = 0.12
    max_com_height_m: float = 0.36
    vla_waypoint_gains: tuple[float, float, float] = (1.0, 1.0, 1.2)
    vla_max_vel: tuple[float, float, float] = (0.60, 0.35, 1.0)
    vla_arrival_tol_m: float = 0.04
    vla_yaw_tol_rad: float = 0.05


@dataclass
class V3Telemetry:
    """Per-50Hz-tick telemetry emitted by CerebellumController."""

    tick: int
    sim_time_s: float
    control_api_mode: str  # "velocity_3c" | "vla_waypoint" | "auto_standup"
    policy_mode: str  # "stand" | "locomotion" | "standup"
    auto_standup_active: bool
    fallen: bool
    up_z: float
    torso_z_m: float
    com_height_m: float
    cmd_vx: float
    cmd_vy: float
    cmd_vyaw: float
    target_com_height: float
    extero_valid: float
    targets_rad: np.ndarray
    max_target_delta_rad: float
    beak_target_rad: float
    max_rom_excess_rad: float
    rom_ok: bool
    peak_torque_nm: float
    positive_power_w: float
    power_ok: bool
    max_thermal: float
    thermal_ok: bool
    head_beak_force_n: float
    head_beak_sustained_violation: bool
    head_beak_ok: bool
    self_penetration_min_m: float
    self_penetration_ok: bool
    smoothness_ok: bool
    all_safe: bool
    step_ms: float
    extra: dict[str, Any] = field(default_factory=dict)


class CerebellumController:
    """Dual-mode 50 Hz cerebellar policy wrapper with auto-StandUp and V3 safety invariants.

    Supports:
    - 3C velocity API: ``step_velocity(sensors, vx, vy, vyaw, ...)``
    - VLA local waypoint/yaw closed-loop API: ``step_waypoint(sensors, dx_local, dy_local, dyaw_local, ...)``
    - Automatic fall detection and StandUp recovery mode switching.
    """

    def __init__(
        self,
        spec: RobotSpec,
        policy_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        *,
        action_map: V3UnifiedTargets | None = None,
        safety: V3SafetyConfig | None = None,
        phase_hz: float = 1.0,
        auto_standup_enabled: bool = True,
        policy_outputs_absolute_rad: bool = False,
    ) -> None:
        self.spec = spec
        self.safety = safety or V3SafetyConfig()
        self.action_map = action_map or V3UnifiedTargets(spec)
        self.policy_fn = policy_fn
        self.phase_hz = float(phase_hz)
        self.auto_standup_enabled = bool(auto_standup_enabled)
        self.policy_outputs_absolute_rad = bool(policy_outputs_absolute_rad)

        self._hard_lo = np.asarray(spec.hard_ranges[:, 0], dtype=np.float32)
        self._hard_hi = np.asarray(spec.hard_ranges[:, 1], dtype=np.float32)
        self._cmd_lo = np.asarray(spec.command_ranges[:, 0], dtype=np.float32)
        self._cmd_hi = np.asarray(spec.command_ranges[:, 1], dtype=np.float32)
        self._neutral = np.asarray(spec.neutral, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.tick_count = 0
        self.history: np.ndarray | None = None
        self.last_targets = self._neutral.copy()
        self.prev_encoded = self.action_map.encode(torch.from_numpy(self.last_targets)).numpy()
        self.phase = 0.0
        self.fall_ticks = 0
        self.standup_active = False
        self.standup_settled_ticks = 0
        self.standup_risen = False
        self.standup_init_z: float | None = None
        self.hb_high_streak = 0
        self.hb_unloaded_after_rise = False
        self.hb_low_streak = 0

    def _update_history(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        gait_clock: np.ndarray,
        foot_contact: np.ndarray,
    ) -> np.ndarray:
        qpos_t = torch.as_tensor(qpos, dtype=torch.float32)
        qvel_t = torch.as_tensor(qvel, dtype=torch.float32)
        prev_t = torch.as_tensor(self.prev_encoded, dtype=torch.float32)
        qadr_t = torch.as_tensor(self.spec.qpos_adr, dtype=torch.long)
        vadr_t = torch.as_tensor(self.spec.qvel_adr, dtype=torch.long)
        neut_t = torch.as_tensor(self._neutral, dtype=torch.float32)
        clk_t = torch.as_tensor(gait_clock, dtype=torch.float32)
        cnt_t = torch.as_tensor(foot_contact, dtype=torch.float32)
        frame = v3_proprio_frame(qpos_t, qvel_t, prev_t, qadr_t, vadr_t, neut_t, clk_t, cnt_t).numpy()
        if self.history is None:
            self.history = np.tile(frame, (V3_HISTORY, 1))
        else:
            self.history[:-1] = self.history[1:].copy()
            self.history[-1] = frame
        return self.history

    def set_phase_hz(self, phase_hz: float) -> None:
        """Dynamically update gait clock frequency (Hz) for multi-skill locomotion."""
        hz = float(phase_hz)
        if not math.isfinite(hz) or hz < 0.0:
            raise ValueError(f"phase_hz must be finite and >= 0.0, got {phase_hz!r}")
        self.phase_hz = hz

    def step_velocity(
        self,
        sensors: Mapping[str, Any],
        *,
        vx: float = 0.0,
        vy: float = 0.0,
        vyaw: float = 0.0,
        target_com_height: float | None = None,
        upper_6dof: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        reserved_jump: float = 0.0,
        mode: str | None = None,
        phase_hz_override: float | None = None,
    ) -> tuple[np.ndarray, V3Telemetry]:
        """Step CerebellumController in 3C velocity command mode."""
        return self._step_internal(
            sensors,
            api_mode="velocity_3c",
            vx=vx,
            vy=vy,
            vyaw=vyaw,
            target_com_height=target_com_height,
            upper_6dof=upper_6dof,
            reserved_jump=reserved_jump,
            requested_mode=mode,
            phase_hz_override=phase_hz_override,
        )

    def step_waypoint(
        self,
        sensors: Mapping[str, Any],
        *,
        dx_local: float,
        dy_local: float,
        dyaw_local: float,
        target_com_height: float | None = None,
        upper_6dof: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        reserved_jump: float = 0.0,
        phase_hz_override: float | None = None,
    ) -> tuple[np.ndarray, V3Telemetry]:
        """Step CerebellumController in VLA local waypoint/yaw closed-loop mode."""
        kx, ky, kyaw = self.safety.vla_waypoint_gains
        mx, my, myaw = self.safety.vla_max_vel
        dist = math.hypot(dx_local, dy_local)
        if dist < self.safety.vla_arrival_tol_m and abs(dyaw_local) < self.safety.vla_yaw_tol_rad:
            vx, vy, vyaw = 0.0, 0.0, 0.0
            req_mode = "stand"
        else:
            vx = float(np.clip(kx * dx_local, -mx, mx))
            vy = float(np.clip(ky * dy_local, -my, my))
            vyaw = float(np.clip(kyaw * dyaw_local, -myaw, myaw))
            req_mode = "locomotion"
        return self._step_internal(
            sensors,
            api_mode="vla_waypoint",
            vx=vx,
            vy=vy,
            vyaw=vyaw,
            target_com_height=target_com_height,
            upper_6dof=upper_6dof,
            reserved_jump=reserved_jump,
            requested_mode=req_mode,
            phase_hz_override=phase_hz_override,
        )

    def _step_internal(
        self,
        sensors: Mapping[str, Any],
        *,
        api_mode: str,
        vx: float,
        vy: float,
        vyaw: float,
        target_com_height: float | None,
        upper_6dof: Sequence[float],
        reserved_jump: float,
        requested_mode: str | None,
        phase_hz_override: float | None = None,
    ) -> tuple[np.ndarray, V3Telemetry]:
        t0 = perf_counter()
        qpos = np.asarray(sensors["qpos"], dtype=np.float32)
        qvel = np.asarray(sensors["qvel"], dtype=np.float32)
        sim_time_s = float(sensors.get("sim_time_s", self.tick_count * V3_POLICY_DT))
        extero_valid = 1.0 if float(sensors.get("extero_valid", 1.0)) > 0.5 else 0.0
        height_scan = sensors.get("height_scan")
        foot_contact = np.asarray(sensors.get("foot_contact", (1.0, 1.0)), dtype=np.float32)
        head_beak_force_n = float(sensors.get("head_beak_force_n", 0.0))
        self_pen_min_m = float(sensors.get("self_penetration_min_m", 0.0))
        positive_power_w = float(sensors.get("positive_power_w", 0.0))
        peak_torque_nm = float(sensors.get("peak_torque_nm", 0.0))
        max_thermal = float(sensors.get("max_thermal", 0.0))
        com_height_m = float(sensors.get("com_height_m", self.safety.nominal_com_height_m))

        qw, qx, qy, qz = map(float, qpos[3:7])
        up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        torso_z_m = float(qpos[2])

        # Auto-StandUp state machine
        if up_z < self.safety.auto_standup_up_z_threshold:
            self.fall_ticks += 1
        else:
            self.fall_ticks = 0
        fallen = self.fall_ticks >= self.safety.auto_standup_trigger_ticks

        if self.auto_standup_enabled and fallen and not self.standup_active:
            self.standup_active = True
            self.standup_settled_ticks = 0
            self.standup_risen = False
            self.standup_init_z = torso_z_m
            self.hb_high_streak = 0
            self.hb_unloaded_after_rise = False
            self.hb_low_streak = 0

        if self.standup_active:
            if up_z >= self.safety.standup_recovery_up_z:
                self.standup_settled_ticks += 1
                if self.standup_settled_ticks >= self.safety.standup_settle_ticks:
                    self.standup_active = False
            else:
                self.standup_settled_ticks = 0

        if self.standup_active:
            policy_mode = "standup"
            eff_api_mode = "auto_standup"
            eff_vx, eff_vy, eff_vyaw = 0.0, 0.0, 0.0
            eff_com_h = self.safety.nominal_com_height_m
        else:
            eff_api_mode = api_mode
            eff_vx, eff_vy, eff_vyaw = float(vx), float(vy), float(vyaw)
            if requested_mode is not None:
                policy_mode = requested_mode
            elif abs(eff_vx) > 0.02 or abs(eff_vy) > 0.02 or abs(eff_vyaw) > 0.03:
                policy_mode = "locomotion"
            else:
                policy_mode = "stand"
            raw_h = self.safety.nominal_com_height_m if target_com_height is None else float(target_com_height)
            eff_com_h = float(np.clip(raw_h, self.safety.min_com_height_m, self.safety.max_com_height_m))

        eff_phase_hz = self.phase_hz if phase_hz_override is None else float(phase_hz_override)
        if not math.isfinite(eff_phase_hz) or eff_phase_hz < 0.0:
            raise ValueError(f"phase_hz_override must be finite and >= 0.0, got {phase_hz_override!r}")

        if policy_mode == "locomotion" and eff_phase_hz > 0.0:
            clock = np.array([math.sin(self.phase), math.cos(self.phase)], dtype=np.float32)
            self.phase = (self.phase + math.tau * eff_phase_hz * V3_POLICY_DT) % math.tau
        else:
            clock = np.asarray(V3_NON_CYCLIC_CLOCK, dtype=np.float32)

        hist = self._update_history(qpos, qvel, clock, foot_contact)
        cmd = make_v3_command(
            vx=eff_vx,
            vy=eff_vy,
            vyaw=eff_vyaw,
            target_com_height=eff_com_h,
            upper_6dof=upper_6dof,
            reserved_jump=reserved_jump,
            mode=policy_mode,
        )
        obs = make_v3_observation(
            torch.from_numpy(hist),
            torch.from_numpy(cmd),
            extero_valid=extero_valid,
            height_scan=torch.as_tensor(height_scan, dtype=torch.float32) if height_scan is not None else None,
        ).numpy()

        if self.policy_fn is not None:
            out = np.asarray(self.policy_fn(obs), dtype=np.float32)
            if out.shape != (V3_N_JOINTS,):
                raise ValueError(f"Expected policy_fn output shape ({V3_N_JOINTS},), got {out.shape}")
            if self.policy_outputs_absolute_rad:
                targets = out.copy()
                if cmd[V3_BEAK_CMD_IDX] == 0.0:
                    targets[V3_BEAK_AXIS] = 0.0
                targets = np.clip(targets, self._cmd_lo, self._cmd_hi)
            else:
                with torch.no_grad():
                    targets = self.action_map(torch.from_numpy(out[None]), torch.from_numpy(obs[None]))[0].numpy()
        else:
            with torch.no_grad():
                raw_zero = torch.zeros((1, V3_N_JOINTS), dtype=torch.float32)
                targets = self.action_map(raw_zero, torch.from_numpy(obs[None]))[0].numpy()

        # Enforce smoothness slew limit and strict hard joint bounds
        delta = targets - self.last_targets
        max_delta = float(np.max(np.abs(delta)))
        slew_lim = self.safety.max_target_delta_rad
        if max_delta > slew_lim and not self.standup_active:
            targets = self.last_targets + np.clip(delta, -slew_lim, slew_lim)
            max_delta = float(np.max(np.abs(targets - self.last_targets)))
        if cmd[V3_BEAK_CMD_IDX] == 0.0:
            targets[V3_BEAK_AXIS] = 0.0
        targets = np.clip(targets, self._hard_lo, self._hard_hi).astype(np.float32)

        self.last_targets = targets.copy()
        self.prev_encoded = self.action_map.encode(torch.from_numpy(targets)).numpy()
        self.tick_count += 1

        # Safety checks
        qj = qpos[self.spec.qpos_adr]
        rom_excess = float(np.maximum(0.0, np.maximum(self._hard_lo - qj, qj - self._hard_hi)).max())
        rom_tol = self.safety.kipup_passive_rom_tol if self.standup_active else self.safety.post_stand_all18_rom_tol
        rom_ok = bool(rom_excess <= rom_tol)

        hb_violation = False
        if self.standup_active:
            init_z = torso_z_m if self.standup_init_z is None else self.standup_init_z
            if torso_z_m > init_z + 0.010:
                self.standup_risen = True
            if self.standup_risen:
                if head_beak_force_n < 2.0:
                    self.hb_low_streak += 1
                    if self.hb_low_streak * V3_SUBSTEPS >= self.safety.head_beak_sustained_substeps:
                        self.hb_unloaded_after_rise = True
                else:
                    self.hb_low_streak = 0
                if head_beak_force_n >= self.safety.head_beak_sustained_force_n:
                    self.hb_high_streak += 1
                    if self.hb_high_streak * V3_SUBSTEPS >= self.safety.head_beak_sustained_substeps:
                        hb_violation = True
                else:
                    self.hb_high_streak = 0
        else:
            if head_beak_force_n >= self.safety.head_beak_sustained_force_n:
                self.hb_high_streak += 1
                if self.hb_high_streak * V3_SUBSTEPS >= self.safety.head_beak_sustained_substeps:
                    hb_violation = True
            else:
                self.hb_high_streak = 0

        power_ok = bool(positive_power_w <= self.safety.max_positive_mech_power_w + 1e-6)
        thermal_ok = bool(max_thermal < self.safety.thermal_limit_threshold)
        self_pen_ok = bool(self_pen_min_m >= self.safety.self_penetration_tol_m)
        smoothness_ok = bool(max_delta <= self.safety.max_target_delta_rad + 1e-5 or self.standup_active)
        head_beak_ok = not hb_violation
        all_safe = bool(rom_ok and power_ok and thermal_ok and self_pen_ok and head_beak_ok and smoothness_ok)

        tel = V3Telemetry(
            tick=self.tick_count,
            sim_time_s=sim_time_s,
            control_api_mode=eff_api_mode,
            policy_mode=policy_mode,
            auto_standup_active=self.standup_active,
            fallen=fallen,
            up_z=up_z,
            torso_z_m=torso_z_m,
            com_height_m=com_height_m,
            cmd_vx=eff_vx,
            cmd_vy=eff_vy,
            cmd_vyaw=eff_vyaw,
            target_com_height=eff_com_h,
            extero_valid=extero_valid,
            targets_rad=targets,
            max_target_delta_rad=max_delta,
            beak_target_rad=float(targets[V3_BEAK_AXIS]),
            max_rom_excess_rad=rom_excess,
            rom_ok=rom_ok,
            peak_torque_nm=peak_torque_nm,
            positive_power_w=positive_power_w,
            power_ok=power_ok,
            max_thermal=max_thermal,
            thermal_ok=thermal_ok,
            head_beak_force_n=head_beak_force_n,
            head_beak_sustained_violation=hb_violation,
            head_beak_ok=head_beak_ok,
            self_penetration_min_m=self_pen_min_m,
            self_penetration_ok=self_pen_ok,
            smoothness_ok=smoothness_ok,
            all_safe=all_safe,
            step_ms=(perf_counter() - t0) * 1000.0,
        )
        return targets, tel
