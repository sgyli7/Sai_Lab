"""V3 Outer Runtime Protocol types, System 1.5 fixed-schema export, and PickupGoalAdapter.

Implements V3_ABI_SPEC.md Section 6 & ADR_RUA_ARCHITECTURE.md without modifying the
frozen 458-D -> 18-D ONNX ABI:
- DerateLevel (NORMAL=1.0, CAUTIOUS=0.6, CRAWL=0.3, HOLD=0.0)
- ROS 2 Action-compatible ActionGoal / ActionGoalStatus / ActionGoalFeedback
- Fixed-schema System 1.5 state summary JSON (`goose-v3-sys15-v1`, exact 23+4 key order)
- 17x11 height-scan terrain distillation (`ahead_max_step_m`, `ahead_min_drop_m`, `slope_deg`, `extero_valid`)
- PickupGoalAdapter & PickupPhase (`APPROACHING`, `SQUATTING`, `GRASPED`, `LIFTED`, `PLACED`, `DROPPED`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from ..abi import (
    V3_BEAK_MAX_RAD,
    V3_BEAK_MIN_RAD,
    V3_COMMAND_SLICE,
    V3_HEIGHT_SCAN_LOCAL_X,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_MODES,
    V3Telemetry,
    make_v3_command,
)

# ---------------------------------------------------------------------------
# Canonical Skill Registry & Watchdog Constants
# ---------------------------------------------------------------------------

CANONICAL_V3_SKILLS: tuple[str, ...] = ("standup", "locomotion", "pickup", "jump")
RESERVED_V3_SKILLS: frozenset[str] = frozenset(("jump",))

DEFAULT_SKILL_RELATIVE_PATHS: dict[str, tuple[str, str]] = {
    "standup": ("standup", "standup_v3.onnx"),
    "locomotion": ("locomotion", "locomotion_v3.onnx"),
    "pickup": ("pickup", "pickup_v3.onnx"),
    "jump": ("jump", "jump_v3.onnx"),
}

DEFAULT_CMD_LEASE_TIMEOUT_S: float = 0.5

# ---------------------------------------------------------------------------
# Fixed-Schema System 1.5 Constants (exact key order)
# ---------------------------------------------------------------------------

SYSTEM15_SCHEMA_VERSION: str = "goose-v3-sys15-v1"

SYSTEM15_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "schema_version",
    "tick_seq",
    "sim_time_s",
    "wall_ts_ms",
    "goal_id",
    "goal_status",
    "active_skill",
    "policy_mode",
    "derate_level",
    "up_z",
    "com_height_m",
    "vel_body_mps",
    "foot_contact",
    "terrain_summary",
    "all_safe",
    "hb_force_n",
    "max_thermal",
    "positive_power_w",
    "rom_ok",
    "self_pen_ok",
    "fall_streak_ticks",
    "lease_remaining_s",
    "hold_reason",
)

SYSTEM15_TERRAIN_SUMMARY_KEYS: tuple[str, ...] = (
    "ahead_max_step_m",
    "ahead_min_drop_m",
    "slope_deg",
    "extero_valid",
)

# ---------------------------------------------------------------------------
# PickupGoalAdapter Constants (synchronized with v3/pickup/task.py:44-65)
# ---------------------------------------------------------------------------

PICKUP_CARGO_KINDS: tuple[str, ...] = ("standard", "blue", "red")
PICKUP_OPERATIONS: tuple[str, ...] = ("pick", "place", "stand_only")

V3_PICKUP_NOMINAL_COM_H: float = 0.326
V3_PICKUP_SQUAT_COM_H: float = 0.148
V3_PICKUP_STANDOFF_OFFSET: float = 0.024
V3_PICKUP_DEFAULT_STANDOFF_R: float = 0.245

TAB_LOCAL_OFFSETS_TUPLE: tuple[tuple[float, float, float], ...] = (
    (-0.031, 0.0, 0.003),
    (-0.028, 0.0, 0.001),
    (-0.040, 0.0, 0.001),
)

TAB_LOCAL_OFFSETS: dict[str, tuple[float, float, float]] = {
    kind: offset for kind, offset in zip(PICKUP_CARGO_KINDS, TAB_LOCAL_OFFSETS_TUPLE, strict=True)
}

# ---------------------------------------------------------------------------
# HOMIE + FALCON + HiWET RUA Loco-Manipulation WBC Constants (Section 6.7)
# ---------------------------------------------------------------------------

BEAK_EE_FRAMES: tuple[str, ...] = ("world_stabilized", "torso")
BEAK_GRIP_TORQUE_DEFAULT_NM: float = 1.6  # STS3250 continuous design limit
BEAK_GRIP_TORQUE_MAX_NM: float = 4.9      # STS3250 hardware peak limit

LOCO_MANIP_TORSO_PITCH_MIN_RAD: float = -0.10
LOCO_MANIP_TORSO_PITCH_MAX_RAD: float = 0.65

V3_CMD10_INDEX: int = 10
V3_OBS_TORSO_PITCH_IDX: int = V3_COMMAND_SLICE.start + V3_CMD10_INDEX  # obs[266]

LOCO_MANIP_SCHEMA_VERSION: str = "goose-v3-loco-manip-v1"

LOCO_MANIP_FEEDBACK_KEYS: tuple[str, ...] = (
    "beak_ee_pos_local",
    "beak_ee_err_m",
    "reach_saturated",
    "stability_clamped",
    "com_support_margin_m",
    "beak_aperture_rad",
    "beak_pad_contact",
    "estimated_payload_kg",
)

LOCO_MANIP_STATE_KEYS: tuple[str, ...] = (
    "schema_version",
    "tick_seq",
    "sim_time_s",
    "wall_ts_ms",
    *LOCO_MANIP_FEEDBACK_KEYS,
)


# ---------------------------------------------------------------------------
# Dynamic DerateLevel (V3_ABI_SPEC.md Section 6.2)
# ---------------------------------------------------------------------------


class DerateLevel(str, Enum):
    """Runtime velocity, slew, and optional torque scaling without altering ONNX weights."""

    NORMAL = "NORMAL"
    CAUTIOUS = "CAUTIOUS"
    CRAWL = "CRAWL"
    HOLD = "HOLD"

    @property
    def scale(self) -> float:
        return DERATE_SCALES[self]

    @property
    def velocity_scale(self) -> float:
        return DERATE_SCALES[self]

    @property
    def slew_scale(self) -> float:
        # During HOLD, velocity envelope is 0.0 while joint slew remains tightly damped
        # (30%) so the robot smoothly settles into safe stand rather than freezing mid-stride.
        return DERATE_SLEW_SCALES[self]

    @property
    def torque_scale(self) -> float:
        return DERATE_TORQUE_SCALES[self]

    def __float__(self) -> float:
        return self.scale

    def __str__(self) -> str:
        return self.value

    @classmethod
    def from_any(cls, value: DerateLevel | str | float | int) -> DerateLevel:
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            norm = value.strip().upper()
            try:
                return cls(norm)
            except ValueError as exc:
                raise ValueError(
                    f"Unknown DerateLevel {value!r}; expected one of {[m.value for m in cls]}"
                ) from exc
        if isinstance(value, (int, float)):
            fval = float(value)
            for member, sc in DERATE_SCALES.items():
                if abs(fval - sc) <= 1e-6:
                    return member
            raise ValueError(
                f"Unknown DerateLevel numeric scale {value!r}; expected one of {tuple(DERATE_SCALES.values())}"
            )
        raise TypeError(f"Unsupported DerateLevel value type: {type(value).__name__}")


DERATE_SCALES: dict[DerateLevel, float] = {
    DerateLevel.NORMAL: 1.0,
    DerateLevel.CAUTIOUS: 0.6,
    DerateLevel.CRAWL: 0.3,
    DerateLevel.HOLD: 0.0,
}

DERATE_SLEW_SCALES: dict[DerateLevel, float] = {
    DerateLevel.NORMAL: 1.0,
    DerateLevel.CAUTIOUS: 0.6,
    DerateLevel.CRAWL: 0.3,
    DerateLevel.HOLD: 0.3,
}

DERATE_TORQUE_SCALES: dict[DerateLevel, float] = {
    DerateLevel.NORMAL: 1.0,
    DerateLevel.CAUTIOUS: 0.85,
    DerateLevel.CRAWL: 0.70,
    DerateLevel.HOLD: 0.70,
}


# ---------------------------------------------------------------------------
# ROS 2 Action-Compatible Async ActionGoal Shell (V3_ABI_SPEC.md Section 6.3)
# ---------------------------------------------------------------------------


class ActionGoalStatus(str, Enum):
    """Canonical ROS 2 Action-compatible goal lifecycle states."""

    IDLE = "IDLE"
    ACTIVE = "ACTIVE"
    SUCCEEDED = "SUCCEEDED"
    CANCELED = "CANCELED"
    PREEMPTED_BY_STANDUP = "PREEMPTED_BY_STANDUP"
    SAFE_HOLD = "SAFE_HOLD"
    ABORTED_SAFETY = "ABORTED_SAFETY"

    @property
    def is_terminal(self) -> bool:
        return self in (
            ActionGoalStatus.SUCCEEDED,
            ActionGoalStatus.CANCELED,
            ActionGoalStatus.PREEMPTED_BY_STANDUP,
            ActionGoalStatus.ABORTED_SAFETY,
        )

    def __str__(self) -> str:
        return self.value


class PickupPhase(str, Enum):
    """Canonical high-level PickupGoalAdapter feedback phases."""

    APPROACHING = "APPROACHING"
    SQUATTING = "SQUATTING"
    GRASPED = "GRASPED"
    LIFTED = "LIFTED"
    PLACED = "PLACED"
    DROPPED = "DROPPED"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class PickupGoal:
    """High-level cargo manipulation target for PickupGoalAdapter."""

    target_xyz_yaw: tuple[float, float, float, float]
    operation: str = "pick"  # "pick" | "place" | "stand_only"
    cargo_kind: str = "standard"  # "standard" | "blue" | "red"
    grasp_toggle: bool = True
    standoff_r_m: float = V3_PICKUP_DEFAULT_STANDOFF_R

    def __post_init__(self) -> None:
        if len(self.target_xyz_yaw) != 4:
            raise ValueError(
                f"Expected 4-tuple target_xyz_yaw=(x, y, z, yaw), got len={len(self.target_xyz_yaw)}"
            )
        vals = tuple(float(v) for v in self.target_xyz_yaw)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite values in target_xyz_yaw: {vals}")
        object.__setattr__(self, "target_xyz_yaw", vals)
        op = str(self.operation).strip().lower()
        if op not in PICKUP_OPERATIONS:
            raise ValueError(f"Unknown pickup operation {self.operation!r}; expected one of {PICKUP_OPERATIONS}")
        object.__setattr__(self, "operation", op)
        kind = str(self.cargo_kind).strip().lower()
        if kind not in PICKUP_CARGO_KINDS:
            raise ValueError(f"Unknown cargo_kind {self.cargo_kind!r}; expected one of {PICKUP_CARGO_KINDS}")
        object.__setattr__(self, "cargo_kind", kind)
        object.__setattr__(self, "grasp_toggle", bool(self.grasp_toggle))
        standoff = float(self.standoff_r_m)
        if not math.isfinite(standoff) or standoff <= 0.0:
            raise ValueError(f"standoff_r_m must be finite and > 0, got {self.standoff_r_m!r}")
        object.__setattr__(self, "standoff_r_m", standoff)


@dataclass(frozen=True)
class PickupCommand:
    """50 Hz cerebellar command tuple & phase emitted by PickupGoalAdapter."""

    vx: float
    vy: float
    vyaw: float
    target_com_height: float
    upper_6dof: tuple[float, float, float, float, float, float]
    mode: str
    phase: PickupPhase
    remaining_xy_m: float
    remaining_yaw_rad: float
    tab_target_local: tuple[float, float, float]
    done: bool = False

    def to_v3_command(self, *, reserved_jump: float = 0.0) -> np.ndarray:
        """Convert to canonical 14-D V3 command vector (obs[256:270])."""
        return make_v3_command(
            vx=self.vx,
            vy=self.vy,
            vyaw=self.vyaw,
            target_com_height=self.target_com_height,
            upper_6dof=self.upper_6dof,
            reserved_jump=reserved_jump,
            mode=self.mode,
        )


def _coerce_strict_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"{field_name} must be finite, got {value!r}")
        return bool(fval)
    raise TypeError(f"{field_name} must be a bool or numeric scalar, got {type(value).__name__}")


def resolve_cmd10_scalar(
    *,
    reserved_jump: float = 0.0,
    target_torso_pitch_rad: float | None = None,
    clamp_torso_pitch: bool = False,
) -> float:
    """Resolve ABI cmd[10] (`obs[266]`): legacy `reserved_jump` or WBC `target_torso_pitch_rad`.

    Preserves exact default `0.0` for standup/locomotion/run callers when `target_torso_pitch_rad`
    is omitted. Rejects non-finite values and contradictory non-zero `reserved_jump` vs
    `target_torso_pitch_rad` inputs.
    """
    rj = float(reserved_jump)
    if not math.isfinite(rj):
        raise ValueError(f"reserved_jump must be finite, got {reserved_jump!r}")
    if target_torso_pitch_rad is None:
        return rj
    tp = float(target_torso_pitch_rad)
    if not math.isfinite(tp):
        raise ValueError(
            f"target_torso_pitch_rad must be finite, got {target_torso_pitch_rad!r}"
        )
    if abs(rj) > 1e-9 and abs(rj - tp) > 1e-6:
        raise ValueError(
            f"Conflicting cmd[10] inputs: reserved_jump={rj} vs target_torso_pitch_rad={tp}"
        )
    if clamp_torso_pitch:
        return max(LOCO_MANIP_TORSO_PITCH_MIN_RAD, min(LOCO_MANIP_TORSO_PITCH_MAX_RAD, tp))
    return tp


@dataclass(frozen=True)
class BeakEEGoal:
    """High-level RUA end-effector manipulation target for HiWET DLS-IK + loco_manip_wbc_v3."""

    target_pos_xyz: tuple[float, float, float]
    target_pitch_rad: float = 0.0
    target_yaw_rad: float = 0.0
    beak_aperture_rad: float = 0.0
    frame: str = "world_stabilized"  # "world_stabilized" | "torso"
    grip_torque_limit_nm: float = BEAK_GRIP_TORQUE_DEFAULT_NM

    def __post_init__(self) -> None:
        if len(self.target_pos_xyz) != 3:
            raise ValueError(
                f"Expected 3-tuple target_pos_xyz=(x, y, z), got len={len(self.target_pos_xyz)}"
            )
        xyz = tuple(float(v) for v in self.target_pos_xyz)
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"Non-finite values in target_pos_xyz: {xyz}")
        object.__setattr__(self, "target_pos_xyz", xyz)

        pitch = float(self.target_pitch_rad)
        if not math.isfinite(pitch):
            raise ValueError(f"target_pitch_rad must be finite, got {self.target_pitch_rad!r}")
        object.__setattr__(self, "target_pitch_rad", pitch)

        yaw = float(self.target_yaw_rad)
        if not math.isfinite(yaw):
            raise ValueError(f"target_yaw_rad must be finite, got {self.target_yaw_rad!r}")
        object.__setattr__(self, "target_yaw_rad", yaw)

        aperture = float(self.beak_aperture_rad)
        if not math.isfinite(aperture) or aperture < V3_BEAK_MIN_RAD - 1e-6 or aperture > V3_BEAK_MAX_RAD + 1e-6:
            raise ValueError(
                f"beak_aperture_rad must be finite within [{V3_BEAK_MIN_RAD}, {V3_BEAK_MAX_RAD}], "
                f"got {self.beak_aperture_rad!r}"
            )
        aperture = max(V3_BEAK_MIN_RAD, min(V3_BEAK_MAX_RAD, aperture))
        object.__setattr__(self, "beak_aperture_rad", aperture)

        frame_norm = str(self.frame).strip().lower()
        if frame_norm not in BEAK_EE_FRAMES:
            raise ValueError(
                f"Unknown BeakEEGoal.frame {self.frame!r}; expected one of {BEAK_EE_FRAMES}"
            )
        object.__setattr__(self, "frame", frame_norm)

        grip = float(self.grip_torque_limit_nm)
        if not math.isfinite(grip) or grip <= 0.0 or grip > BEAK_GRIP_TORQUE_MAX_NM + 1e-6:
            raise ValueError(
                f"grip_torque_limit_nm must be finite in (0.0, {BEAK_GRIP_TORQUE_MAX_NM}], "
                f"got {self.grip_torque_limit_nm!r}"
            )
        object.__setattr__(self, "grip_torque_limit_nm", min(grip, BEAK_GRIP_TORQUE_MAX_NM))

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_pos_xyz": [float(v) for v in self.target_pos_xyz],
            "target_pitch_rad": float(self.target_pitch_rad),
            "target_yaw_rad": float(self.target_yaw_rad),
            "beak_aperture_rad": float(self.beak_aperture_rad),
            "frame": self.frame,
            "grip_torque_limit_nm": float(self.grip_torque_limit_nm),
        }


@dataclass(frozen=True)
class LocoManipFeedback:
    """Upward RUA / System 1.5 feedback emitted by HiWET IK + KMP limiter + FALCON payload observer."""

    beak_ee_pos_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    beak_ee_err_m: float = 0.0
    reach_saturated: bool = False
    stability_clamped: bool = False
    com_support_margin_m: float = 0.0
    beak_aperture_rad: float = 0.0
    beak_pad_contact: bool = False
    estimated_payload_kg: float = 0.0

    def __post_init__(self) -> None:
        if len(self.beak_ee_pos_local) != 3:
            raise ValueError(
                f"Expected 3-tuple beak_ee_pos_local=(x, y, z), got len={len(self.beak_ee_pos_local)}"
            )
        pos = tuple(float(v) for v in self.beak_ee_pos_local)
        if not all(math.isfinite(v) for v in pos):
            raise ValueError(f"Non-finite values in beak_ee_pos_local: {pos}")
        object.__setattr__(self, "beak_ee_pos_local", pos)

        err_m = float(self.beak_ee_err_m)
        if not math.isfinite(err_m) or err_m < 0.0:
            raise ValueError(f"beak_ee_err_m must be finite and >= 0.0, got {self.beak_ee_err_m!r}")
        object.__setattr__(self, "beak_ee_err_m", err_m)

        object.__setattr__(
            self,
            "reach_saturated",
            _coerce_strict_bool(self.reach_saturated, field_name="reach_saturated"),
        )
        object.__setattr__(
            self,
            "stability_clamped",
            _coerce_strict_bool(self.stability_clamped, field_name="stability_clamped"),
        )

        margin = float(self.com_support_margin_m)
        if not math.isfinite(margin):
            raise ValueError(
                f"com_support_margin_m must be finite, got {self.com_support_margin_m!r}"
            )
        object.__setattr__(self, "com_support_margin_m", margin)

        aperture = float(self.beak_aperture_rad)
        if not math.isfinite(aperture) or aperture < -1.60 or aperture > 0.05:
            raise ValueError(
                f"beak_aperture_rad must be finite within [-1.60, 0.05], got {self.beak_aperture_rad!r}"
            )
        object.__setattr__(self, "beak_aperture_rad", aperture)

        object.__setattr__(
            self,
            "beak_pad_contact",
            _coerce_strict_bool(self.beak_pad_contact, field_name="beak_pad_contact"),
        )

        payload_kg = float(self.estimated_payload_kg)
        if not math.isfinite(payload_kg) or payload_kg < 0.0:
            raise ValueError(
                f"estimated_payload_kg must be finite and >= 0.0, got {self.estimated_payload_kg!r}"
            )
        object.__setattr__(self, "estimated_payload_kg", payload_kg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "beak_ee_pos_local": [float(v) for v in self.beak_ee_pos_local],
            "beak_ee_err_m": float(self.beak_ee_err_m),
            "reach_saturated": bool(self.reach_saturated),
            "stability_clamped": bool(self.stability_clamped),
            "com_support_margin_m": float(self.com_support_margin_m),
            "beak_aperture_rad": float(self.beak_aperture_rad),
            "beak_pad_contact": bool(self.beak_pad_contact),
            "estimated_payload_kg": float(self.estimated_payload_kg),
        }


@dataclass(frozen=True)
class ActionGoal:
    """ROS 2 Action-compatible goal specification for DualPolicyCerebellumRunner."""

    skill: str = "locomotion"
    goal_id: str | None = None
    dx_local: float = 0.0
    dy_local: float = 0.0
    dyaw_local: float = 0.0
    target_world_xy: tuple[float, float] | None = None
    target_world_yaw: float | None = None
    target_com_height: float | None = None
    upper_6dof: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    reserved_jump: float = 0.0
    pickup_goal: PickupGoal | None = None
    timeout_s: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    beak_ee_goal: BeakEEGoal | None = None
    target_torso_pitch_rad: float | None = None

    def __post_init__(self) -> None:
        skill_norm = str(self.skill).strip()
        if not skill_norm:
            raise ValueError("ActionGoal.skill must be a non-empty string")
        object.__setattr__(self, "skill", skill_norm)
        if len(self.upper_6dof) != 6:
            raise ValueError(f"Expected 6-element upper_6dof, got {len(self.upper_6dof)}")
        object.__setattr__(self, "upper_6dof", tuple(float(v) for v in self.upper_6dof))
        if self.target_world_xy is not None:
            if len(self.target_world_xy) != 2:
                raise ValueError("target_world_xy must be a 2-tuple (x, y)")
            object.__setattr__(
                self,
                "target_world_xy",
                (float(self.target_world_xy[0]), float(self.target_world_xy[1])),
            )
        if self.target_world_yaw is not None:
            object.__setattr__(self, "target_world_yaw", float(self.target_world_yaw))
        if self.timeout_s is not None and float(self.timeout_s) <= 0.0:
            raise ValueError(f"timeout_s must be positive when set, got {self.timeout_s!r}")
        if self.beak_ee_goal is not None and not isinstance(self.beak_ee_goal, BeakEEGoal):
            raise TypeError(
                f"beak_ee_goal must be BeakEEGoal or None, got {type(self.beak_ee_goal).__name__}"
            )
        if self.target_torso_pitch_rad is not None:
            object.__setattr__(self, "target_torso_pitch_rad", float(self.target_torso_pitch_rad))
        resolve_cmd10_scalar(
            reserved_jump=self.reserved_jump,
            target_torso_pitch_rad=self.target_torso_pitch_rad,
        )

    @property
    def effective_cmd10(self) -> float:
        """Resolved ABI cmd[10] (`obs[266]`) scalar (`reserved_jump` or `target_torso_pitch_rad`)."""
        return resolve_cmd10_scalar(
            reserved_jump=self.reserved_jump,
            target_torso_pitch_rad=self.target_torso_pitch_rad,
            clamp_torso_pitch=(self.target_torso_pitch_rad is not None),
        )

    @property
    def effective_torso_pitch_rad(self) -> float:
        """Alias for `effective_cmd10` when targeting `loco_manip_wbc_v3`."""
        return self.effective_cmd10


@dataclass(frozen=True)
class ActionGoalFeedback:
    """Standardized ROS 2 Action feedback payload emitted by get_feedback()."""

    goal_id: str | None
    status: ActionGoalStatus
    active_skill: str
    remaining_xy_m: float
    remaining_yaw_rad: float
    elapsed_s: float
    hold_reason: str | None = None
    pickup_phase: PickupPhase | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "goal_id": self.goal_id,
            "status": self.status.value,
            "active_skill": self.active_skill,
            "remaining_xy_m": float(self.remaining_xy_m),
            "remaining_yaw_rad": float(self.remaining_yaw_rad),
            "elapsed_s": float(self.elapsed_s),
            "hold_reason": self.hold_reason,
        }
        if self.pickup_phase is not None:
            payload["pickup_phase"] = self.pickup_phase.value
        return payload


# ---------------------------------------------------------------------------
# PickupGoalAdapter (V3_ABI_SPEC.md Section 6.6)
# ---------------------------------------------------------------------------


def _clip(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _wrap_rad(angle: float) -> float:
    return (angle + math.pi) % math.tau - math.pi


def compute_cargo_tab_local(
    target_xyz_yaw: Sequence[float],
    cargo_kind: str = "standard",
) -> tuple[float, float, float]:
    """Compute local grasp-tab coordinates from cargo local (x, y, z, yaw) and TAB_LOCAL_OFFSETS."""
    kind = str(cargo_kind).strip().lower()
    if kind not in TAB_LOCAL_OFFSETS:
        raise ValueError(f"Unknown cargo_kind {cargo_kind!r}; expected one of {PICKUP_CARGO_KINDS}")
    x, y, z, yaw = (float(target_xyz_yaw[i]) for i in range(4))
    ox, oy, oz = TAB_LOCAL_OFFSETS[kind]
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        x + cy * ox - sy * oy,
        y + sy * ox + cy * oy,
        z + oz,
    )


class PickupGoalAdapter:
    """Thin high-level adapter mapping cargo goals -> 50 Hz v3_command & PickupPhase.

    Mirrors the exact command geometry and quiet-beak invariants of
    ``experiments/goose_v03_ppo/v3/pickup/task.py:compute_pickup_v3_command``:
    - Uses ``TAB_LOCAL_OFFSETS`` per cargo kind (``standard`` / ``blue`` / ``red``).
    - Uses ``V3_PICKUP_NOMINAL_COM_H = 0.326`` m and ``V3_PICKUP_SQUAT_COM_H = 0.148`` m.
    - Keeps ``upper_6dof[5]`` (beak) strictly ``0.0`` during approach, ``stand_only``,
      post-place quiet stand, and dropped recovery; uses ``-0.62`` rad when opening/aligning
      or releasing and ``-0.05`` rad when pinching/lifting/carrying.
    """

    def __init__(self) -> None:
        self.phase: PickupPhase = PickupPhase.APPROACHING
        self.squat_committed: bool = False
        self.release_committed: bool = False
        self.ever_grasped: bool = False
        self.ever_lifted: bool = False

    def reset(self) -> None:
        self.phase = PickupPhase.APPROACHING
        self.squat_committed = False
        self.release_committed = False
        self.ever_grasped = False
        self.ever_lifted = False

    def compute_command(
        self,
        goal: PickupGoal,
        *,
        com_height_m: float = V3_PICKUP_NOMINAL_COM_H,
        body_vel_norm: float = 0.0,
        grasped: bool = False,
        cargo_clearance_m: float = 0.0,
        cargo_ground_contact: bool = True,
        pad_tip_local: Sequence[float] | None = None,
    ) -> PickupCommand:
        """Translate a high-level PickupGoal + live state into a 50 Hz PickupCommand."""
        x, y, z, yaw = goal.target_xyz_yaw
        tab_x, tab_y, tab_z = compute_cargo_tab_local(goal.target_xyz_yaw, goal.cargo_kind)
        com_h = float(com_height_m)
        vel_norm = float(body_vel_norm)
        dual_now = bool(grasped)
        clr = float(cargo_clearance_m)
        on_ground = bool(cargo_ground_contact)

        if pad_tip_local is not None and len(pad_tip_local) == 3:
            pad_x, pad_y, pad_z = (float(pad_tip_local[0]), float(pad_tip_local[1]), float(pad_tip_local[2]))
        else:
            pad_x = 0.18
            pad_y = 0.0
            pad_z = max(0.04, com_h - 0.14)

        d_xy = math.hypot(x, y)
        yaw_err_target = _wrap_rad(math.atan2(y, x)) if d_xy > 1e-4 else _wrap_rad(yaw)

        # 1) Stand-only mode: quiet upright station-keeping (strict quiet beak when not holding)
        if goal.operation == "stand_only":
            if dual_now:
                self.ever_grasped = True
                if clr >= 0.030:
                    self.ever_lifted = True
                    phase = PickupPhase.LIFTED
                else:
                    phase = PickupPhase.GRASPED
                beak = -0.05 if goal.grasp_toggle else 0.0
            else:
                phase = PickupPhase.PLACED
                beak = 0.0
            self.phase = phase
            return PickupCommand(
                vx=0.0,
                vy=0.0,
                vyaw=0.0,
                target_com_height=V3_PICKUP_NOMINAL_COM_H,
                upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, beak),
                mode="stand",
                phase=phase,
                remaining_xy_m=0.0,
                remaining_yaw_rad=0.0,
                tab_target_local=(tab_x, tab_y, tab_z),
                done=True,
            )

        # 2) Pick operation: APPROACH -> SQUAT -> GRASPED -> LIFTED (or DROPPED on loss)
        if goal.operation == "pick":
            dist_err = d_xy - goal.standoff_r_m
            rem_xy = abs(dist_err)

            if self.ever_grasped and goal.grasp_toggle and (not dual_now) and clr < 0.025:
                self.squat_committed = False
                self.phase = PickupPhase.DROPPED
                return PickupCommand(
                    vx=0.0,
                    vy=0.0,
                    vyaw=0.0,
                    target_com_height=V3_PICKUP_NOMINAL_COM_H,
                    upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    mode="stand",
                    phase=PickupPhase.DROPPED,
                    remaining_xy_m=d_xy,
                    remaining_yaw_rad=yaw_err_target,
                    tab_target_local=(tab_x, tab_y, tab_z),
                    done=False,
                )

            if dual_now:
                self.ever_grasped = True
                beak = -0.05 if goal.grasp_toggle else 0.0
                if clr >= 0.030 and com_h >= 0.25:
                    self.ever_lifted = True
                    self.phase = PickupPhase.LIFTED
                    return PickupCommand(
                        vx=0.0,
                        vy=0.0,
                        vyaw=0.0,
                        target_com_height=V3_PICKUP_NOMINAL_COM_H,
                        upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, beak),
                        mode="stand",
                        phase=PickupPhase.LIFTED,
                        remaining_xy_m=0.0,
                        remaining_yaw_rad=0.0,
                        tab_target_local=(tab_x, tab_y, tab_z),
                        done=True,
                    )
                self.phase = PickupPhase.GRASPED
                return PickupCommand(
                    vx=0.0,
                    vy=0.0,
                    vyaw=0.0,
                    target_com_height=V3_PICKUP_NOMINAL_COM_H,
                    upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, beak),
                    mode="stand",
                    phase=PickupPhase.GRASPED,
                    remaining_xy_m=0.0,
                    remaining_yaw_rad=0.0,
                    tab_target_local=(tab_x, tab_y, tab_z),
                    done=False,
                )

            dir_x = x / max(d_xy, 1e-3)
            at_standoff_enter = abs(dist_err) <= 0.050 and abs(y) <= 0.045 and dir_x >= 0.96
            at_standoff_hold = abs(dist_err) <= 0.085 and abs(y) <= 0.075 and dir_x >= 0.90
            at_standoff = at_standoff_hold if self.squat_committed else at_standoff_enter
            already_low = com_h < 0.29 and d_xy <= goal.standoff_r_m + 0.12

            if (not at_standoff) and (not already_low):
                if abs(yaw_err_target) <= 0.45:
                    vx = _clip(0.95 * dist_err, -0.28, 0.36)
                else:
                    vx = _clip(0.20 * dist_err, -0.08, 0.15)
                vy = _clip(0.90 * y, -0.20, 0.20)
                vyaw = _clip(1.60 * yaw_err_target, -0.75, 0.75)
                self.phase = PickupPhase.APPROACHING
                return PickupCommand(
                    vx=vx,
                    vy=vy,
                    vyaw=vyaw,
                    target_com_height=V3_PICKUP_NOMINAL_COM_H,
                    upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    mode="locomotion",
                    phase=PickupPhase.APPROACHING,
                    remaining_xy_m=rem_xy,
                    remaining_yaw_rad=yaw_err_target,
                    tab_target_local=(tab_x, tab_y, tab_z),
                    done=False,
                )

            # Settle velocity before committing to squat
            if (not self.squat_committed) and (not already_low) and vel_norm > 0.09:
                self.phase = PickupPhase.APPROACHING
                return PickupCommand(
                    vx=0.0,
                    vy=0.0,
                    vyaw=0.0,
                    target_com_height=V3_PICKUP_NOMINAL_COM_H,
                    upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    mode="stand",
                    phase=PickupPhase.APPROACHING,
                    remaining_xy_m=rem_xy,
                    remaining_yaw_rad=yaw_err_target,
                    tab_target_local=(tab_x, tab_y, tab_z),
                    done=False,
                )

            # Squat & reach Jacobian servo toward cargo tab
            self.squat_committed = True
            dx_e = tab_x - pad_x
            dy_e = tab_y - pad_y
            dz_e = tab_z - pad_z
            d_pad_tab = math.sqrt(dx_e * dx_e + dy_e * dy_e + dz_e * dz_e)
            descending = com_h > 0.21
            neck_yaw = _clip(2.2 * dy_e, -0.45, 0.45)
            dp_trim = _clip(5.5 * dx_e - 4.8 * dz_e, -0.18, 0.05)
            dm_trim = _clip(-8.0 * dx_e + 3.8 * dz_e, -0.45, 0.06)
            dhp_trim = _clip(-(dp_trim + dm_trim), -0.06, 0.18)
            neck_pitch = 0.76 if descending else _clip(0.95 + dp_trim, -0.46, 0.99)
            neck_mid_pitch = 0.0 if descending else _clip(0.138 + dm_trim, -0.44, 0.195)
            head_pitch = -0.35 if descending else _clip(-1.534 + dhp_trim, -1.59, 0.45)
            ready_to_pinch = d_pad_tab < 0.055 and pad_z < 0.105
            beak = (-0.05 if ready_to_pinch else -0.62) if goal.grasp_toggle else 0.0

            self.phase = PickupPhase.SQUATTING
            return PickupCommand(
                vx=0.0,
                vy=0.0,
                vyaw=0.0,
                target_com_height=V3_PICKUP_SQUAT_COM_H,
                upper_6dof=(neck_yaw, neck_pitch, neck_mid_pitch, head_pitch, 0.0, beak),
                mode="stand",
                phase=PickupPhase.SQUATTING,
                remaining_xy_m=rem_xy,
                remaining_yaw_rad=yaw_err_target,
                tab_target_local=(tab_x, tab_y, tab_z),
                done=False,
            )

        # 3) Place operation: carry -> lower & open release -> PLACED (or DROPPED prematurely)
        if dual_now:
            self.ever_grasped = True

        near_zone = d_xy <= (0.19 if self.release_committed else 0.11)

        if (not dual_now) and ((not goal.grasp_toggle) or self.release_committed) and d_xy <= 0.19 and on_ground and clr < 0.035:
            self.phase = PickupPhase.PLACED
            return PickupCommand(
                vx=0.0,
                vy=0.0,
                vyaw=0.0,
                target_com_height=V3_PICKUP_NOMINAL_COM_H,
                upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                mode="stand",
                phase=PickupPhase.PLACED,
                remaining_xy_m=d_xy,
                remaining_yaw_rad=0.0,
                tab_target_local=(tab_x, tab_y, tab_z),
                done=True,
            )

        if self.ever_grasped and (not dual_now) and (not self.release_committed) and d_xy > 0.19:
            self.phase = PickupPhase.DROPPED
            return PickupCommand(
                vx=0.0,
                vy=0.0,
                vyaw=0.0,
                target_com_height=V3_PICKUP_NOMINAL_COM_H,
                upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                mode="stand",
                phase=PickupPhase.DROPPED,
                remaining_xy_m=d_xy,
                remaining_yaw_rad=yaw_err_target,
                tab_target_local=(tab_x, tab_y, tab_z),
                done=False,
            )

        if not near_zone:
            if abs(yaw_err_target) <= 0.55:
                vx = _clip(1.25 * x, -0.18, 0.42)
            else:
                vx = _clip(0.25 * x, -0.06, 0.16)
            vy = _clip(0.90 * y, -0.20, 0.20)
            vyaw = _clip(1.50 * yaw_err_target, -0.70, 0.70) if d_xy > 0.22 else 0.0
            beak = -0.05 if (goal.grasp_toggle and dual_now) else 0.0
            phase = PickupPhase.LIFTED if (dual_now and clr >= 0.030) else PickupPhase.APPROACHING
            self.phase = phase
            return PickupCommand(
                vx=vx,
                vy=vy,
                vyaw=vyaw,
                target_com_height=V3_PICKUP_NOMINAL_COM_H,
                upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, beak),
                mode="locomotion",
                phase=phase,
                remaining_xy_m=d_xy,
                remaining_yaw_rad=yaw_err_target,
                tab_target_local=(tab_x, tab_y, tab_z),
                done=False,
            )

        # Near placement zone: lower & release cargo cleanly
        self.release_committed = True
        on_floor_goal = d_xy <= 0.065 and clr < 0.035 and on_ground
        open_release = (not goal.grasp_toggle) or on_floor_goal or (clr < 0.045)
        if on_floor_goal and not dual_now:
            self.phase = PickupPhase.PLACED
            return PickupCommand(
                vx=0.0,
                vy=0.0,
                vyaw=0.0,
                target_com_height=V3_PICKUP_NOMINAL_COM_H,
                upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                mode="stand",
                phase=PickupPhase.PLACED,
                remaining_xy_m=d_xy,
                remaining_yaw_rad=0.0,
                tab_target_local=(tab_x, tab_y, tab_z),
                done=True,
            )

        self.phase = PickupPhase.SQUATTING
        return PickupCommand(
            vx=0.0,
            vy=0.0,
            vyaw=0.0,
            target_com_height=0.30 if on_floor_goal else 0.22,
            upper_6dof=(
                0.0,
                0.25 if on_floor_goal else 0.70,
                0.0 if on_floor_goal else 0.05,
                -0.20 if on_floor_goal else -0.65,
                0.0,
                -0.62 if open_release else -0.05,
            ),
            mode="stand",
            phase=PickupPhase.SQUATTING,
            remaining_xy_m=d_xy,
            remaining_yaw_rad=yaw_err_target,
            tab_target_local=(tab_x, tab_y, tab_z),
            done=False,
        )


# ---------------------------------------------------------------------------
# 17x11 Height-Scan Distillation & System 1.5 Fixed-Schema JSON (Section 6.4)
# ---------------------------------------------------------------------------


def body_frame_velocity_mps(qpos: Sequence[float] | np.ndarray, qvel: Sequence[float] | np.ndarray) -> list[float]:
    """Compute torso body-frame [vx, vy, vyaw] from MuJoCo freejoint qpos/qvel."""
    qp = np.asarray(qpos, dtype=np.float64)
    qv = np.asarray(qvel, dtype=np.float64)
    if qp.size < 7 or qv.size < 6:
        return [0.0, 0.0, 0.0]

    # Rotate world linear velocity qvel[0:3] by conjugate of torso quat wxyz
    w, x, y, z = float(qp[3]), float(qp[4]), float(qp[5]), float(qp[6])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm > 1e-9:
        inv = 1.0 / norm
        w, x, y, z = w * inv, -x * inv, -y * inv, -z * inv
    else:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0

    vx_w, vy_w, vz_w = float(qv[0]), float(qv[1]), float(qv[2])
    # q * [0, v] * q_conj using standard Rodrigues/quaternion vector rotation
    tx = 2.0 * (y * vz_w - z * vy_w)
    ty = 2.0 * (z * vx_w - x * vz_w)
    tz = 2.0 * (x * vy_w - y * vx_w)
    vx_b = vx_w + w * tx + (y * tz - z * ty)
    vy_b = vy_w + w * ty + (z * tx - x * tz)
    vyaw = float(qv[5])
    return [
        float(vx_b) if math.isfinite(vx_b) else 0.0,
        float(vy_b) if math.isfinite(vy_b) else 0.0,
        float(vyaw) if math.isfinite(vyaw) else 0.0,
    ]


def distill_terrain_summary(
    height_scan: np.ndarray | Sequence[float] | None,
    extero_valid: float | bool,
) -> dict[str, Any]:
    """Distill the 17x11 floor height scan into the exact 4-key System 1.5 terrain_summary.

    Exact key order: ["ahead_max_step_m", "ahead_min_drop_m", "slope_deg", "extero_valid"].
    """
    valid_flag = bool(extero_valid) if isinstance(extero_valid, bool) else (float(extero_valid) > 0.5)
    if (not valid_flag) or height_scan is None:
        return {
            "ahead_max_step_m": 0.0,
            "ahead_min_drop_m": 0.0,
            "slope_deg": 0.0,
            "extero_valid": False,
        }

    arr = np.asarray(height_scan, dtype=np.float64)
    if arr.size != V3_HEIGHT_SCAN_NX * V3_HEIGHT_SCAN_NY or not np.isfinite(arr).all():
        return {
            "ahead_max_step_m": 0.0,
            "ahead_min_drop_m": 0.0,
            "slope_deg": 0.0,
            "extero_valid": False,
        }

    grid = arr.reshape(V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)

    # Local support surface reference directly beneath torso (x in [-0.10, +0.10], y in [-0.10, +0.10])
    p3 = grid[3:6, 4:7].reshape(-1)
    v3 = p3 > -0.95
    if np.any(v3):
        base_rel = float(np.mean(p3[v3]))
    else:
        p5 = grid[2:7, 3:8].reshape(-1)
        v5 = p5 > -0.95
        if np.any(v5):
            base_rel = float(np.mean(p5[v5]))
        else:
            v_all = grid > -0.95
            base_rel = float(np.mean(grid[v_all])) if np.any(v_all) else 0.0

    # Forward corridor: x in [+0.10, +1.20] (ix=5..16), y in [-0.30, +0.30] (iy=2..8)
    ahead_patch = grid[5:, 2:9]
    rel_ahead = ahead_patch - base_rel
    valid_ahead = ahead_patch > -0.95
    if np.any(valid_ahead):
        ahead_max_step_m = max(0.0, float(np.max(rel_ahead[valid_ahead])))
    else:
        ahead_max_step_m = 0.0
    # Include voids/ray misses (-1.0) in drop detection so trenches/gaps register as negative drops
    ahead_min_drop_m = min(0.0, float(np.min(rel_ahead)))

    # Longitudinal slope (deg) fitted over valid hits in forward corridor x in [0.00, +0.70], y in [-0.20, +0.20]
    xs_vec = np.asarray(V3_HEIGHT_SCAN_LOCAL_X[4:12], dtype=np.float64)[:, None]
    slope_patch = grid[4:12, 3:8]
    slope_valid = slope_patch > -0.95
    xs_grid = np.broadcast_to(xs_vec, slope_patch.shape)
    if int(np.count_nonzero(slope_valid)) >= 2:
        xv = xs_grid[slope_valid]
        zv = slope_patch[slope_valid]
        x_mean = float(np.mean(xv))
        dx = xv - x_mean
        var_x = float(np.dot(dx, dx))
        if var_x > 1e-8:
            dz = zv - float(np.mean(zv))
            dz_dx = float(np.dot(dx, dz)) / var_x
            slope_deg = math.degrees(math.atan(dz_dx))
        else:
            slope_deg = 0.0
    else:
        slope_deg = 0.0

    return {
        "ahead_max_step_m": float(ahead_max_step_m),
        "ahead_min_drop_m": float(ahead_min_drop_m),
        "slope_deg": float(slope_deg),
        "extero_valid": True,
    }


def build_system15_state(
    *,
    tick_seq: int,
    sim_time_s: float,
    wall_ts_ms: int,
    goal_id: str | None,
    goal_status: ActionGoalStatus | str,
    active_skill: str,
    policy_mode: str,
    derate_level: DerateLevel | str,
    up_z: float,
    com_height_m: float,
    vel_body_mps: Sequence[float],
    foot_contact: Sequence[bool | float | int],
    terrain_summary: Mapping[str, Any],
    all_safe: bool,
    hb_force_n: float,
    max_thermal: float,
    positive_power_w: float,
    rom_ok: bool,
    self_pen_ok: bool,
    fall_streak_ticks: int,
    lease_remaining_s: float,
    hold_reason: str | None,
) -> dict[str, Any]:
    """Construct the deterministic 23-key + 4-key System 1.5 JSON dict (`goose-v3-sys15-v1`)."""
    status_str = goal_status.value if isinstance(goal_status, ActionGoalStatus) else str(goal_status)
    derate_str = derate_level.value if isinstance(derate_level, DerateLevel) else DerateLevel.from_any(derate_level).value

    vel3 = [float(vel_body_mps[i]) if i < len(vel_body_mps) else 0.0 for i in range(3)]
    fc2 = [
        bool(foot_contact[i] > 0.5) if isinstance(foot_contact[i], (int, float)) and not isinstance(foot_contact[i], bool)
        else bool(foot_contact[i])
        for i in range(2)
    ] if len(foot_contact) >= 2 else [False, False]

    ordered_terrain: dict[str, Any] = {
        "ahead_max_step_m": float(terrain_summary["ahead_max_step_m"]),
        "ahead_min_drop_m": float(terrain_summary["ahead_min_drop_m"]),
        "slope_deg": float(terrain_summary["slope_deg"]),
        "extero_valid": bool(terrain_summary["extero_valid"]),
    }

    return {
        "schema_version": SYSTEM15_SCHEMA_VERSION,
        "tick_seq": int(tick_seq),
        "sim_time_s": float(sim_time_s),
        "wall_ts_ms": int(wall_ts_ms),
        "goal_id": None if goal_id is None else str(goal_id),
        "goal_status": status_str,
        "active_skill": str(active_skill),
        "policy_mode": str(policy_mode),
        "derate_level": derate_str,
        "up_z": float(up_z),
        "com_height_m": float(com_height_m),
        "vel_body_mps": vel3,
        "foot_contact": fc2,
        "terrain_summary": ordered_terrain,
        "all_safe": bool(all_safe),
        "hb_force_n": float(hb_force_n),
        "max_thermal": float(max_thermal),
        "positive_power_w": float(positive_power_w),
        "rom_ok": bool(rom_ok),
        "self_pen_ok": bool(self_pen_ok),
        "fall_streak_ticks": int(fall_streak_ticks),
        "lease_remaining_s": max(0.0, float(lease_remaining_s)),
        "hold_reason": None if hold_reason is None else str(hold_reason),
    }


def serialize_system15_state(state: Mapping[str, Any]) -> str:
    """Serialize a System 1.5 state dict into deterministic, NaN-free compact JSON."""
    return json.dumps(state, allow_nan=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Additive RUA Loco-Manipulation WBC Upward State Export (Section 6.7)
# ---------------------------------------------------------------------------


def export_loco_manip_state(
    feedback: LocoManipFeedback | None = None,
    *,
    tick_seq: int = 0,
    sim_time_s: float = 0.0,
    wall_ts_ms: int = 0,
    beak_ee_pos_local: Sequence[float] | None = None,
    beak_ee_err_m: float | None = None,
    reach_saturated: bool | None = None,
    stability_clamped: bool | None = None,
    com_support_margin_m: float | None = None,
    beak_aperture_rad: float | None = None,
    beak_pad_contact: bool | None = None,
    estimated_payload_kg: float | None = None,
) -> dict[str, Any]:
    """Build deterministic additive RUA loco-manipulation feedback JSON dict (`goose-v3-loco-manip-v1`).

    Leaves `SYSTEM15_TOP_LEVEL_KEYS` (`goose-v3-sys15-v1`, 23+4 keys) 100% untouched while
    exposing time-aligned upward feedback (`beak_ee_pos_local`, `beak_ee_err_m`,
    `reach_saturated`, `stability_clamped`, `com_support_margin_m`, `beak_aperture_rad`,
    `beak_pad_contact`, `estimated_payload_kg`) for System 1.5 / System 2 RUA callers.
    """
    if feedback is not None and not isinstance(feedback, LocoManipFeedback):
        raise TypeError(
            f"feedback must be LocoManipFeedback or None, got {type(feedback).__name__}"
        )
    base = feedback if feedback is not None else LocoManipFeedback()
    resolved = LocoManipFeedback(
        beak_ee_pos_local=(
            tuple(float(v) for v in beak_ee_pos_local)  # type: ignore[arg-type]
            if beak_ee_pos_local is not None
            else base.beak_ee_pos_local
        ),
        beak_ee_err_m=base.beak_ee_err_m if beak_ee_err_m is None else beak_ee_err_m,
        reach_saturated=base.reach_saturated if reach_saturated is None else reach_saturated,
        stability_clamped=base.stability_clamped if stability_clamped is None else stability_clamped,
        com_support_margin_m=(
            base.com_support_margin_m if com_support_margin_m is None else com_support_margin_m
        ),
        beak_aperture_rad=base.beak_aperture_rad if beak_aperture_rad is None else beak_aperture_rad,
        beak_pad_contact=base.beak_pad_contact if beak_pad_contact is None else beak_pad_contact,
        estimated_payload_kg=(
            base.estimated_payload_kg if estimated_payload_kg is None else estimated_payload_kg
        ),
    )

    sim_t = float(sim_time_s)
    if not math.isfinite(sim_t):
        raise ValueError(f"sim_time_s must be finite, got {sim_time_s!r}")

    return {
        "schema_version": LOCO_MANIP_SCHEMA_VERSION,
        "tick_seq": int(tick_seq),
        "sim_time_s": sim_t,
        "wall_ts_ms": int(wall_ts_ms),
        "beak_ee_pos_local": [float(v) for v in resolved.beak_ee_pos_local],
        "beak_ee_err_m": float(resolved.beak_ee_err_m),
        "reach_saturated": bool(resolved.reach_saturated),
        "stability_clamped": bool(resolved.stability_clamped),
        "com_support_margin_m": float(resolved.com_support_margin_m),
        "beak_aperture_rad": float(resolved.beak_aperture_rad),
        "beak_pad_contact": bool(resolved.beak_pad_contact),
        "estimated_payload_kg": float(resolved.estimated_payload_kg),
    }


def serialize_loco_manip_state(state: Mapping[str, Any]) -> str:
    """Serialize a loco-manipulation feedback dict into deterministic, NaN-free compact JSON."""
    return json.dumps(state, allow_nan=False, separators=(",", ":"))
