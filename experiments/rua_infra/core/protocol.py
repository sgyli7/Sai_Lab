"""Robot-agnostic Three-Layer RUA Runtime Protocol (`rua-core-v1`).

Designed to be natively compatible with Goose V3's outer runtime contract
(`experiments/goose_v03_ppo/v3/runtime/protocol.py`) while generalizing across
embodied platforms (`sai_001`, `goose_v3`, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
from typing import Any, Mapping, Sequence

DEFAULT_CMD_LEASE_TIMEOUT_S: float = 0.5
RUA_SYS15_SCHEMA_VERSION: str = "rua-sys15-v1"
CARGO_MANIP_SCHEMA_VERSION: str = "rua-cargo-manip-v1"

SYSTEM15_TERRAIN_KEYS: tuple[str, ...] = (
    "ahead_max_step_m",
    "ahead_min_drop_m",
    "slope_deg",
    "extero_valid",
)


def wrap_angle_rad(angle: float) -> float:
    """Wrap angle in radians into [-pi, pi)."""
    return (float(angle) + math.pi) % math.tau - math.pi


def _require_finite(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def _require_finite_tuple(vals: Sequence[float], expected_len: int, name: str) -> tuple[float, ...]:
    if len(vals) != expected_len:
        raise ValueError(f"{name} expected length {expected_len}, got {len(vals)}")
    return tuple(_require_finite(v, f"{name}[{i}]") for i, v in enumerate(vals))


class DerateLevel(str, Enum):
    """Dynamic velocity, slew, and torque scaling without modifying ONNX weights."""

    NORMAL = "NORMAL"
    CAUTIOUS = "CAUTIOUS"
    CRAWL = "CRAWL"
    HOLD = "HOLD"

    @property
    def scale(self) -> float:
        return DERATE_VELOCITY_SCALES[self]

    @property
    def velocity_scale(self) -> float:
        return DERATE_VELOCITY_SCALES[self]

    @property
    def slew_scale(self) -> float:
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
                raise ValueError(f"Unknown DerateLevel {value!r}") from exc
        if isinstance(value, (int, float)):
            fval = float(value)
            for member, sc in DERATE_VELOCITY_SCALES.items():
                if abs(fval - sc) <= 1e-6:
                    return member
            raise ValueError(f"Unknown numeric DerateLevel {value!r}")
        raise TypeError(f"Unsupported DerateLevel type: {type(value).__name__}")


DERATE_VELOCITY_SCALES: dict[DerateLevel, float] = {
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


class BackendUnavailableError(RuntimeError):
    """Raised when a configured model backend, endpoint, or required schema API is unavailable."""


class ActionGoalStatus(str, Enum):
    """ROS 2 Action-compatible goal lifecycle states."""

    IDLE = "IDLE"
    ACTIVE = "ACTIVE"
    SUCCEEDED = "SUCCEEDED"
    CANCELED = "CANCELED"
    PREEMPTED_BY_SAFETY = "PREEMPTED_BY_SAFETY"
    SAFE_HOLD = "SAFE_HOLD"
    ABORTED_SAFETY = "ABORTED_SAFETY"
    FAILED = "FAILED"

    @property
    def is_terminal(self) -> bool:
        return self in (
            ActionGoalStatus.SUCCEEDED,
            ActionGoalStatus.CANCELED,
            ActionGoalStatus.PREEMPTED_BY_SAFETY,
            ActionGoalStatus.ABORTED_SAFETY,
            ActionGoalStatus.FAILED,
        )

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class SkillSpec:
    """Descriptor for one cerebellar skill registered in SkillRegistry."""

    name: str
    policy_kind: str  # "onnx" | "mlp_json" | "ik_scripted" | "brake"
    artifact_path: str | None = None
    sha256: str | None = None
    obs_dim: int = 0
    action_dim: int = 0
    is_experimental: bool = False
    description: str = ""


class SkillRegistry:
    """Extensible N-skill hot-swap registry shared across robot adapters."""

    def __init__(self, specs: Mapping[str, SkillSpec] | None = None) -> None:
        self._specs: dict[str, SkillSpec] = {}
        if specs:
            for k, v in specs.items():
                self.register(k, v)

    def register(self, name: str, spec: SkillSpec) -> None:
        key = str(name).strip()
        if not key:
            raise ValueError("Skill name must be non-empty")
        self._specs[key] = spec

    def get(self, name: str) -> SkillSpec:
        key = str(name).strip()
        if key not in self._specs:
            raise KeyError(f"Unknown skill {name!r}; available={tuple(self._specs.keys())}")
        return self._specs[key]

    def has(self, name: str) -> bool:
        return str(name).strip() in self._specs

    def list_skills(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def loaded_skills(self) -> tuple[str, ...]:
        return tuple(k for k in self._specs)


@dataclass(frozen=True)
class ActionGoal:
    """Robot-agnostic async goal submitted to Layer 1 cerebellum."""

    skill: str
    goal_id: str = ""
    dx_local: float = 0.0
    dy_local: float = 0.0
    dyaw_local: float = 0.0
    crouch: float = 0.0
    ee_offset_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    reclamp_only: bool = False
    timeout_s: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    task_epoch: int = 0
    cmd_seq: int = 0
    issued_wall_ms: int = 0
    expires_wall_ms: int = 0

    def __post_init__(self) -> None:
        sk = str(self.skill).strip()
        if not sk:
            raise ValueError("ActionGoal.skill must be non-empty")
        object.__setattr__(self, "skill", sk)
        object.__setattr__(self, "dx_local", _require_finite(self.dx_local, "dx_local"))
        object.__setattr__(self, "dy_local", _require_finite(self.dy_local, "dy_local"))
        object.__setattr__(self, "dyaw_local", _require_finite(self.dyaw_local, "dyaw_local"))
        c = _require_finite(self.crouch, "crouch")
        object.__setattr__(self, "crouch", max(0.0, min(1.0, c)))
        object.__setattr__(
            self,
            "ee_offset_xyz_m",
            _require_finite_tuple(self.ee_offset_xyz_m, 3, "ee_offset_xyz_m"),
        )
        if self.timeout_s is not None:
            ts = _require_finite(self.timeout_s, "timeout_s")
            if ts <= 0.0:
                raise ValueError(f"timeout_s must be > 0, got {ts}")
            object.__setattr__(self, "timeout_s", ts)
        object.__setattr__(self, "task_epoch", int(self.task_epoch))
        object.__setattr__(self, "cmd_seq", int(self.cmd_seq))
        object.__setattr__(self, "issued_wall_ms", int(self.issued_wall_ms))
        object.__setattr__(self, "expires_wall_ms", int(self.expires_wall_ms))


@dataclass(frozen=True)
class ActionGoalFeedback:
    """Standardized ROS 2 Action feedback payload from Layer 1."""

    goal_id: str
    status: ActionGoalStatus
    active_skill: str
    remaining_xy_m: float
    remaining_yaw_rad: float
    elapsed_s: float
    hold_reason: str = ""
    manip_phase: str = "IDLE"

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "status": self.status.value,
            "active_skill": self.active_skill,
            "remaining_xy_m": float(self.remaining_xy_m),
            "remaining_yaw_rad": float(self.remaining_yaw_rad),
            "elapsed_s": float(self.elapsed_s),
            "hold_reason": self.hold_reason,
            "manip_phase": self.manip_phase,
        }


@dataclass(frozen=True)
class RuaSystem15Snapshot:
    """Fixed-schema deterministic telemetry fed to System 1.5 and System 2."""

    schema_version: str = RUA_SYS15_SCHEMA_VERSION
    robot_id: str = "sai_001"
    tick_seq: int = 0
    sim_time_s: float = 0.0
    wall_ts_ms: int = 0
    goal_id: str = ""
    goal_status: str = "IDLE"
    active_skill: str = "safe_park"
    policy_mode: str = "stand"
    derate_level: str = "NORMAL"
    up_z: float = 1.0
    com_height_m: float = 0.2192
    vel_body_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    contact_mask: tuple[bool, ...] = (True, True, True, True)
    terrain_summary: dict[str, float | bool] = field(
        default_factory=lambda: {
            "ahead_max_step_m": 0.0,
            "ahead_min_drop_m": 0.0,
            "slope_deg": 0.0,
            "extero_valid": True,
        }
    )
    all_safe: bool = True
    actuator_peak_load: float = 0.0
    lease_remaining_s: float = DEFAULT_CMD_LEASE_TIMEOUT_S
    hold_reason: str = ""

    def __post_init__(self) -> None:
        _require_finite(self.sim_time_s, "sim_time_s")
        _require_finite(self.up_z, "up_z")
        _require_finite(self.com_height_m, "com_height_m")
        _require_finite_tuple(self.vel_body_mps, 3, "vel_body_mps")
        _require_finite(self.actuator_peak_load, "actuator_peak_load")
        _require_finite(self.lease_remaining_s, "lease_remaining_s")
        ts = dict(self.terrain_summary)
        for k in ("ahead_max_step_m", "ahead_min_drop_m", "slope_deg"):
            ts[k] = _require_finite(float(ts.get(k, 0.0)), f"terrain_summary.{k}")
        ts["extero_valid"] = bool(ts.get("extero_valid", True))
        object.__setattr__(self, "terrain_summary", ts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "robot_id": self.robot_id,
            "tick_seq": int(self.tick_seq),
            "sim_time_s": float(self.sim_time_s),
            "wall_ts_ms": int(self.wall_ts_ms),
            "goal_id": self.goal_id,
            "goal_status": self.goal_status,
            "active_skill": self.active_skill,
            "policy_mode": self.policy_mode,
            "derate_level": self.derate_level,
            "up_z": float(self.up_z),
            "com_height_m": float(self.com_height_m),
            "vel_body_mps": [float(v) for v in self.vel_body_mps],
            "contact_mask": [bool(c) for c in self.contact_mask],
            "terrain_summary": {
                "ahead_max_step_m": float(self.terrain_summary["ahead_max_step_m"]),
                "ahead_min_drop_m": float(self.terrain_summary["ahead_min_drop_m"]),
                "slope_deg": float(self.terrain_summary["slope_deg"]),
                "extero_valid": bool(self.terrain_summary["extero_valid"]),
            },
            "all_safe": bool(self.all_safe),
            "actuator_peak_load": float(self.actuator_peak_load),
            "lease_remaining_s": float(self.lease_remaining_s),
            "hold_reason": self.hold_reason,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class CargoManipSideband:
    """Additive manipulation & cargo clamp sideband telemetry (`rua-cargo-manip-v1`)."""

    schema_version: str = CARGO_MANIP_SCHEMA_VERSION
    tick_seq: int = 0
    sim_time_s: float = 0.0
    manip_phase: str = "IDLE"
    ee_pos_local_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ee_target_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gripper_aperture_deg: float = 0.0
    gripper_has_contact: bool = False
    cargo_in_bay_bounds: bool = False
    clamp_pad_forces_n: tuple[float, float] = (0.0, 0.0)
    cargo_secured: bool = False
    item_local_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        _require_finite(self.sim_time_s, "sim_time_s")
        _require_finite_tuple(self.ee_pos_local_m, 3, "ee_pos_local_m")
        _require_finite_tuple(self.ee_target_offset_m, 3, "ee_target_offset_m")
        _require_finite(self.gripper_aperture_deg, "gripper_aperture_deg")
        _require_finite_tuple(self.clamp_pad_forces_n, 2, "clamp_pad_forces_n")
        _require_finite_tuple(self.item_local_m, 3, "item_local_m")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tick_seq": int(self.tick_seq),
            "sim_time_s": float(self.sim_time_s),
            "manip_phase": self.manip_phase,
            "ee_pos_local_m": [float(v) for v in self.ee_pos_local_m],
            "ee_target_offset_m": [float(v) for v in self.ee_target_offset_m],
            "gripper_aperture_deg": float(self.gripper_aperture_deg),
            "gripper_has_contact": bool(self.gripper_has_contact),
            "cargo_in_bay_bounds": bool(self.cargo_in_bay_bounds),
            "clamp_pad_forces_n": [float(v) for v in self.clamp_pad_forces_n],
            "cargo_secured": bool(self.cargo_secured),
            "item_local_m": [float(v) for v in self.item_local_m],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class System15Decision:
    """Single-forward non-autoregressive tactical decision from System 1.5."""

    backend_name: str
    cancel_prob: float
    should_cancel: bool
    derate_level: DerateLevel
    recommended_skill: str
    conformal_set: tuple[str, ...]
    ood_score: float
    ood_abstain: bool
    latency_ms: float
    reason: str = ""
    raw_probs: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        cp = _require_finite(self.cancel_prob, "cancel_prob")
        object.__setattr__(self, "cancel_prob", max(0.0, min(1.0, cp)))
        object.__setattr__(self, "ood_score", _require_finite(self.ood_score, "ood_score"))
        object.__setattr__(self, "latency_ms", max(0.0, _require_finite(self.latency_ms, "latency_ms")))
        object.__setattr__(self, "derate_level", DerateLevel.from_any(self.derate_level))

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_name": self.backend_name,
            "cancel_prob": float(self.cancel_prob),
            "should_cancel": bool(self.should_cancel),
            "derate_level": self.derate_level.value,
            "recommended_skill": self.recommended_skill,
            "conformal_set": list(self.conformal_set),
            "ood_score": float(self.ood_score),
            "ood_abstain": bool(self.ood_abstain),
            "latency_ms": float(self.latency_ms),
            "reason": self.reason,
            "raw_probs": {str(k): float(v) for k, v in self.raw_probs.items()},
        }


@dataclass(frozen=True)
class System2CommandPrimitive:
    """Typed, boundary-checked action primitive emitted by System 2 planner."""

    primitive: str  # "issue_drive_goal" | "issue_pickup_goal" | "issue_reclamp_and_verify" | "clear_hold_and_resume"
    args: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""

    VALID_PRIMITIVES = frozenset(
        {
            "issue_drive_goal",
            "issue_pickup_goal",
            "issue_unload_goal",
            "issue_reclamp_and_verify",
            "clear_hold_and_resume",
        }
    )

    def __post_init__(self) -> None:
        p = str(self.primitive).strip()
        if p not in self.VALID_PRIMITIVES:
            raise ValueError(f"Unsupported System2 primitive {self.primitive!r}")
        object.__setattr__(self, "primitive", p)

    @classmethod
    def issue_drive_goal(
        cls,
        *,
        dx_local: float,
        dy_local: float = 0.0,
        dyaw_local: float = 0.0,
        skill: str = "flat_drive",
        crouch: float = 0.0,
        max_derate: DerateLevel = DerateLevel.NORMAL,
        rationale: str = "",
    ) -> System2CommandPrimitive:
        return cls(
            primitive="issue_drive_goal",
            args={
                "dx_local": max(-3.0, min(5.0, _require_finite(dx_local, "dx_local"))),
                "dy_local": max(-2.0, min(2.0, _require_finite(dy_local, "dy_local"))),
                "dyaw_local": max(-math.pi, min(math.pi, _require_finite(dyaw_local, "dyaw_local"))),
                "skill": str(skill).strip(),
                "crouch": max(0.0, min(1.0, _require_finite(crouch, "crouch"))),
                "max_derate": DerateLevel.from_any(max_derate).value,
            },
            rationale=rationale,
        )

    @classmethod
    def issue_pickup_goal(
        cls,
        *,
        offset_xyz_m: Sequence[float] = (0.0, 0.0, 0.0),
        re_approach: bool = False,
        rationale: str = "",
    ) -> System2CommandPrimitive:
        ox, oy, oz = _require_finite_tuple(offset_xyz_m, 3, "offset_xyz_m")
        clamped = (
            max(-0.15, min(0.15, ox)),
            max(-0.15, min(0.15, oy)),
            max(-0.08, min(0.08, oz)),
        )
        return cls(
            primitive="issue_pickup_goal",
            args={
                "offset_xyz_m": list(clamped),
                "re_approach": bool(re_approach),
            },
            rationale=rationale,
        )

    @classmethod
    def issue_unload_goal(
        cls,
        *,
        offset_xyz_m: Sequence[float] = (0.0, 0.0, 0.0),
        rationale: str = "",
    ) -> System2CommandPrimitive:
        ox, oy, oz = _require_finite_tuple(offset_xyz_m, 3, "offset_xyz_m")
        clamped = (
            max(-0.15, min(0.15, ox)),
            max(-0.15, min(0.15, oy)),
            max(-0.08, min(0.08, oz)),
        )
        return cls(
            primitive="issue_unload_goal",
            args={"offset_xyz_m": list(clamped)},
            rationale=rationale,
        )

    @classmethod
    def issue_reclamp_and_verify(cls, *, rationale: str = "") -> System2CommandPrimitive:
        return cls(primitive="issue_reclamp_and_verify", args={}, rationale=rationale)

    @classmethod
    def clear_hold_and_resume(cls, *, reason: str = "system2_cleared", rationale: str = "") -> System2CommandPrimitive:
        return cls(
            primitive="clear_hold_and_resume",
            args={"reason": str(reason).strip() or "system2_cleared"},
            rationale=rationale,
        )


def _require_non_nan(val: float, name: str) -> float:
    fval = float(val)
    if math.isnan(fval):
        raise ValueError(f"{name} must not be NaN, got {val!r}")
    return fval


@dataclass(frozen=True)
class ContainmentState:
    """Four-state physical containment report separating grasp, bay, clamp, and transport readiness."""

    grasped: bool = False
    in_bay: bool = False
    clamped: bool | None = None
    occupied_slots: tuple[bool, ...] = (False, False)
    transport_ready: bool = False
    pad_forces_n: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "grasped", bool(self.grasped))
        object.__setattr__(self, "in_bay", bool(self.in_bay))
        object.__setattr__(self, "clamped", None if self.clamped is None else bool(self.clamped))
        object.__setattr__(self, "occupied_slots", tuple(bool(x) for x in self.occupied_slots))
        object.__setattr__(self, "transport_ready", bool(self.transport_ready))
        object.__setattr__(
            self,
            "pad_forces_n",
            _require_finite_tuple(self.pad_forces_n, 2, "pad_forces_n"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "grasped": self.grasped,
            "in_bay": self.in_bay,
            "clamped": self.clamped,
            "occupied_slots": list(self.occupied_slots),
            "transport_ready": self.transport_ready,
            "pad_forces_n": [float(v) for v in self.pad_forces_n],
        }


@dataclass(frozen=True)
class EntityAffordance:
    """Creator/environment-declared interactive object affordance (never leaks task answers)."""

    entity_id: str
    kind: str
    display_label: str
    color_tags: tuple[str, ...] = ()
    mass_kg: float = 0.05
    size_m: tuple[float, float, float] = (0.04, 0.04, 0.04)
    graspable: bool = True

    def __post_init__(self) -> None:
        eid = str(self.entity_id).strip()
        if not eid:
            raise ValueError("EntityAffordance.entity_id must be non-empty")
        kind = str(self.kind).strip()
        if not kind:
            raise ValueError("EntityAffordance.kind must be non-empty")
        object.__setattr__(self, "entity_id", eid)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "display_label", str(self.display_label))
        object.__setattr__(self, "color_tags", tuple(str(t) for t in self.color_tags))
        mass = _require_finite(self.mass_kg, "mass_kg")
        if mass < 0.0:
            raise ValueError(f"mass_kg must be >= 0, got {mass}")
        object.__setattr__(self, "mass_kg", mass)
        object.__setattr__(self, "size_m", _require_finite_tuple(self.size_m, 3, "size_m"))
        object.__setattr__(self, "graspable", bool(self.graspable))

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "kind": self.kind,
            "display_label": self.display_label,
            "color_tags": list(self.color_tags),
            "mass_kg": float(self.mass_kg),
            "size_m": [float(v) for v in self.size_m],
            "graspable": self.graspable,
        }


@dataclass(frozen=True)
class PerceivedEntity:
    """Observed interactive entity under an explicit observation condition."""

    affordance: EntityAffordance
    pos_world_m: tuple[float, float, float] | None
    pos_local_m: tuple[float, float, float] | None
    distance_m: float
    visible: bool
    occluded_by: str = ""
    in_bay_slot: int | None = None
    obs_mode: str = "engine_assisted"

    def __post_init__(self) -> None:
        if not isinstance(self.affordance, EntityAffordance):
            raise TypeError(f"affordance must be EntityAffordance, got {type(self.affordance).__name__}")
        if self.pos_world_m is not None:
            object.__setattr__(
                self,
                "pos_world_m",
                _require_finite_tuple(self.pos_world_m, 3, "pos_world_m"),
            )
        if self.pos_local_m is not None:
            object.__setattr__(
                self,
                "pos_local_m",
                _require_finite_tuple(self.pos_local_m, 3, "pos_local_m"),
            )
        object.__setattr__(self, "distance_m", _require_non_nan(self.distance_m, "distance_m"))
        object.__setattr__(self, "visible", bool(self.visible))
        object.__setattr__(self, "occluded_by", str(self.occluded_by))
        object.__setattr__(
            self,
            "in_bay_slot",
            None if self.in_bay_slot is None else int(self.in_bay_slot),
        )
        object.__setattr__(self, "obs_mode", str(self.obs_mode))

    def to_dict(self) -> dict[str, Any]:
        dist = float(self.distance_m) if math.isfinite(self.distance_m) else None
        return {
            "affordance": self.affordance.to_dict(),
            "pos_world_m": None if self.pos_world_m is None else [float(v) for v in self.pos_world_m],
            "pos_local_m": None if self.pos_local_m is None else [float(v) for v in self.pos_local_m],
            "distance_m": dist,
            "visible": self.visible,
            "occluded_by": self.occluded_by,
            "in_bay_slot": self.in_bay_slot,
            "obs_mode": self.obs_mode,
        }


@dataclass(frozen=True)
class CharacterCapabilityManifest:
    """Per-embodiment skill inventory and physical geometry limits."""

    robot_id: str
    skills: tuple[str, ...]
    dock_standoff_range_m: tuple[float, float] = (0.20, 0.27)
    max_pick_range_m: float = 1.60
    bay_open_gap_m: float = 0.164
    bay_slider_stroke_m: float = 0.067
    min_clamped_width_m: float = 0.030
    bay_slot_count: int = 2
    has_active_clamp: bool = True

    def __post_init__(self) -> None:
        rid = str(self.robot_id).strip()
        if not rid:
            raise ValueError("CharacterCapabilityManifest.robot_id must be non-empty")
        object.__setattr__(self, "robot_id", rid)
        object.__setattr__(self, "skills", tuple(str(s) for s in self.skills))
        object.__setattr__(
            self,
            "dock_standoff_range_m",
            _require_finite_tuple(self.dock_standoff_range_m, 2, "dock_standoff_range_m"),
        )
        object.__setattr__(self, "max_pick_range_m", _require_finite(self.max_pick_range_m, "max_pick_range_m"))
        object.__setattr__(self, "bay_open_gap_m", _require_finite(self.bay_open_gap_m, "bay_open_gap_m"))
        object.__setattr__(
            self,
            "bay_slider_stroke_m",
            _require_finite(self.bay_slider_stroke_m, "bay_slider_stroke_m"),
        )
        object.__setattr__(
            self,
            "min_clamped_width_m",
            _require_finite(self.min_clamped_width_m, "min_clamped_width_m"),
        )
        object.__setattr__(self, "bay_slot_count", int(self.bay_slot_count))
        object.__setattr__(self, "has_active_clamp", bool(self.has_active_clamp))

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "skills": list(self.skills),
            "dock_standoff_range_m": [float(v) for v in self.dock_standoff_range_m],
            "max_pick_range_m": float(self.max_pick_range_m),
            "bay_open_gap_m": float(self.bay_open_gap_m),
            "bay_slider_stroke_m": float(self.bay_slider_stroke_m),
            "min_clamped_width_m": float(self.min_clamped_width_m),
            "bay_slot_count": int(self.bay_slot_count),
            "has_active_clamp": self.has_active_clamp,
        }


@dataclass(frozen=True)
class TaskSubgoal:
    """Single ordered subgoal inside a TaskIntentPlan."""

    subgoal_id: str
    op: str
    target_query: str
    target_zone: str = "blue_bay"
    constraints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "subgoal_id", str(self.subgoal_id))
        object.__setattr__(self, "op", str(self.op))
        object.__setattr__(self, "target_query", str(self.target_query))
        object.__setattr__(self, "target_zone", str(self.target_zone))
        object.__setattr__(self, "constraints", tuple(str(c) for c in self.constraints))

    def to_dict(self) -> dict[str, Any]:
        return {
            "subgoal_id": self.subgoal_id,
            "op": self.op,
            "target_query": self.target_query,
            "target_zone": self.target_zone,
            "constraints": list(self.constraints),
        }


@dataclass(frozen=True)
class TaskIntentPlan:
    """Epoch-versioned long-horizon task intent emitted by System 2 or local parser."""

    task_epoch: int
    raw_instruction: str
    subgoals: tuple[TaskSubgoal, ...]
    forbidden_kinds: tuple[str, ...] = ()
    forbidden_ids: tuple[str, ...] = ()
    on_complete: str = "wait_here"
    decision_source: str = "local_rule:parser"

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_epoch", int(self.task_epoch))
        object.__setattr__(self, "raw_instruction", str(self.raw_instruction))
        object.__setattr__(self, "subgoals", tuple(self.subgoals))
        object.__setattr__(self, "forbidden_kinds", tuple(str(k) for k in self.forbidden_kinds))
        object.__setattr__(self, "forbidden_ids", tuple(str(i) for i in self.forbidden_ids))
        object.__setattr__(self, "on_complete", str(self.on_complete))
        object.__setattr__(self, "decision_source", str(self.decision_source))

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_epoch": int(self.task_epoch),
            "raw_instruction": self.raw_instruction,
            "subgoals": [sg.to_dict() for sg in self.subgoals],
            "forbidden_kinds": list(self.forbidden_kinds),
            "forbidden_ids": list(self.forbidden_ids),
            "on_complete": self.on_complete,
            "decision_source": self.decision_source,
        }


@dataclass(frozen=True)
class CandidateAction:
    """Feasibility-filtered candidate action evaluated by Level 1.5 Midbrain."""

    candidate_id: str
    subgoal_id: str
    entity_id: str
    entity_kind: str
    display_label: str
    skill: str
    target_pos_world_m: tuple[float, float, float] | None
    bay_slot: int | None
    distance_m: float
    feasible: bool
    reject_reasons: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidate_id", str(self.candidate_id))
        object.__setattr__(self, "subgoal_id", str(self.subgoal_id))
        object.__setattr__(self, "entity_id", str(self.entity_id))
        object.__setattr__(self, "entity_kind", str(self.entity_kind))
        object.__setattr__(self, "display_label", str(self.display_label))
        object.__setattr__(self, "skill", str(self.skill))
        if self.target_pos_world_m is not None:
            object.__setattr__(
                self,
                "target_pos_world_m",
                _require_finite_tuple(self.target_pos_world_m, 3, "target_pos_world_m"),
            )
        object.__setattr__(self, "bay_slot", None if self.bay_slot is None else int(self.bay_slot))
        object.__setattr__(self, "distance_m", _require_non_nan(self.distance_m, "distance_m"))
        object.__setattr__(self, "feasible", bool(self.feasible))
        object.__setattr__(self, "reject_reasons", tuple(str(r) for r in self.reject_reasons))

    def to_dict(self) -> dict[str, Any]:
        dist = float(self.distance_m) if math.isfinite(self.distance_m) else None
        return {
            "candidate_id": self.candidate_id,
            "subgoal_id": self.subgoal_id,
            "entity_id": self.entity_id,
            "entity_kind": self.entity_kind,
            "display_label": self.display_label,
            "skill": self.skill,
            "target_pos_world_m": None
            if self.target_pos_world_m is None
            else [float(v) for v in self.target_pos_world_m],
            "bay_slot": self.bay_slot,
            "distance_m": dist,
            "feasible": self.feasible,
            "reject_reasons": list(self.reject_reasons),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MidbrainDecision:
    """Epoch-versioned, time-bounded Level 1.5 decision emitted to the executor."""

    task_epoch: int
    cmd_seq: int
    decision_source: str
    obs_mode: str
    action: str
    selected_candidate_id: str | None
    skill: str
    params: dict[str, Any] = field(default_factory=dict)
    user_message: str = ""
    issued_wall_ms: int = 0
    expires_wall_ms: int = 0
    wall_latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw_model_output: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_epoch", int(self.task_epoch))
        object.__setattr__(self, "cmd_seq", int(self.cmd_seq))
        object.__setattr__(self, "decision_source", str(self.decision_source))
        object.__setattr__(self, "obs_mode", str(self.obs_mode))
        object.__setattr__(self, "action", str(self.action))
        object.__setattr__(
            self,
            "selected_candidate_id",
            None if self.selected_candidate_id is None else str(self.selected_candidate_id),
        )
        object.__setattr__(self, "skill", str(self.skill))
        object.__setattr__(self, "user_message", str(self.user_message))
        object.__setattr__(self, "issued_wall_ms", int(self.issued_wall_ms))
        object.__setattr__(self, "expires_wall_ms", int(self.expires_wall_ms))
        object.__setattr__(
            self,
            "wall_latency_ms",
            max(0.0, _require_finite(self.wall_latency_ms, "wall_latency_ms")),
        )
        object.__setattr__(
            self,
            "prompt_tokens",
            None if self.prompt_tokens is None else int(self.prompt_tokens),
        )
        object.__setattr__(
            self,
            "completion_tokens",
            None if self.completion_tokens is None else int(self.completion_tokens),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_epoch": self.task_epoch,
            "cmd_seq": self.cmd_seq,
            "decision_source": self.decision_source,
            "obs_mode": self.obs_mode,
            "action": self.action,
            "selected_candidate_id": self.selected_candidate_id,
            "skill": self.skill,
            "params": dict(self.params),
            "user_message": self.user_message,
            "issued_wall_ms": self.issued_wall_ms,
            "expires_wall_ms": self.expires_wall_ms,
            "wall_latency_ms": float(self.wall_latency_ms),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "raw_model_output": self.raw_model_output,
        }
