"""V3 100 Hz N-skill cerebellar runtime routing StandUp, Locomotion, Pickup & Jump ONNX actors.

Implements V3_ABI_SPEC.md Section 6 & ADR_RUA_ARCHITECTURE.md while keeping the frozen
458-D -> 18-D ONNX ABI and all backward-compatible `vla_*` / `V3PolicyRegistry` /
`DualPolicyCerebellumRunner` symbols intact.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import onnxruntime as ort

from ...direct_locomotion import resting_center
from ...plant import RobotSpec, digest, load_model, spec_for
from ..abi import (
    CerebellumController,
    V3_ABI_VERSION,
    V3_BEAK_AXIS,
    V3_BEAK_MAX_RAD,
    V3_BEAK_MIN_RAD,
    V3_COMMAND_SLICE,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HISTORY,
    V3_MODES,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_POLICY_DT,
    V3SafetyConfig,
    V3Telemetry,
    V3UnifiedTargets,
    v3_artifacts_root,
)
from ..terrain_arena import V3_ALL_TILES, V3_TERRAIN_CATEGORIES, V3CPUTerrainWorld
from .protocol import (
    ActionGoal,
    ActionGoalFeedback,
    ActionGoalStatus,
    BeakEEGoal,
    CANONICAL_V3_SKILLS,
    DEFAULT_CMD_LEASE_TIMEOUT_S,
    DEFAULT_SKILL_RELATIVE_PATHS,
    DerateLevel,
    LOCO_MANIP_SCHEMA_VERSION,
    LocoManipFeedback,
    PickupCommand,
    PickupGoal,
    PickupGoalAdapter,
    PickupPhase,
    RESERVED_V3_SKILLS,
    SYSTEM15_SCHEMA_VERSION,
    V3_CMD10_INDEX,
    V3_OBS_TORSO_PITCH_IDX,
    V3_PICKUP_DEFAULT_STANDOFF_R,
    body_frame_velocity_mps,
    build_system15_state,
    distill_terrain_summary,
    export_loco_manip_state,
    resolve_cmd10_scalar,
    serialize_loco_manip_state,
    serialize_system15_state,
)

DEFAULT_BLEND_TICKS = 4
DEFAULT_MAX_BLEND_DELTA_RAD = 0.15

DEFAULT_WALK_PHASE_HZ = 0.95
DEFAULT_RUN_PHASE_HZ = 1.85

# Exact V2 WALK <-> RUN seamless handoff parameters (v2/runtime/unified_runner.py)
SPRINT_GATHER_MIN_TICKS = 22
SPRINT_GATHER_MAX_TICKS = 28
SPRINT_VX_RAMP_S = 0.25
SPRINT_VX_RAMP_START_MPS = 0.40
SPRINT_VX_MIN_MPS = 0.70
SPRINT_VX_MAX_MPS = 1.00
SPRINT_TURN_CLAMP_RAD_S = 0.25
RUN_STOP_MIN_TICKS = 45
RUN_STOP_SETTLE_TICKS = 10
RUN_STOP_MAX_TICKS = 85
RUN_STOP_SPEED_MAX_MPS = 0.12
RUN_STOP_YAW_RATE_MAX_RAD_S = 0.25
RUN_STOP_UP_Z_MIN = 0.985

# Wave 7 RUN safety clamp + cyclic RUN_DECEL braking + smooth RUN->WALK handoff
RUN_NOMINAL_COM_HEIGHT_M = 0.326
RUN_ZERO_UPPER_6DOF: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
RUN_DECEL_CYCLIC_SPEED_MPS = 0.15
RUN_TO_WALK_HANDOFF_BVX_MPS = 0.48
RUN_TO_WALK_MIN_TICKS = 5
RUN_TO_WALK_UP_Z_MIN = 0.96
RUN_TO_WALK_YAW_RATE_MAX_RAD_S = 0.45
CROUCH_DEFAULT_COM_HEIGHT_M = 0.220
OMNI_WBC_REVERSE_VX_THRESHOLD_MPS = -0.05
OMNI_WBC_STRAFE_VY_THRESHOLD_MPS = 0.05
OMNI_WBC_STRAFE_MAX_FWD_VX_MPS = 0.08
OMNI_TO_LOCO_TRIGGER_BVX_MPS = -0.05
OMNI_TO_LOCO_TRIGGER_ABS_BVY_MPS = 0.12
OMNI_TO_LOCO_MIN_TICKS = 15
OMNI_TO_LOCO_MAX_TICKS = 40
OMNI_TO_LOCO_SETTLE_TICKS = 6
OMNI_TO_LOCO_WALK_MIN_BVX_MPS = 0.0
OMNI_TO_LOCO_STAND_MIN_BVX_MPS = -0.06
OMNI_TO_LOCO_MAX_ABS_BVY_MPS = 0.25
OMNI_TO_LOCO_UP_Z_MIN = 0.96
OMNI_TO_LOCO_MIN_HEIGHT_M = 0.295
OMNI_VEL_EMA_ALPHA = 0.25
SPRINT_MAX_SLOPE_DEG = 7.0
SPRINT_MAX_STEP_M = 0.045
SPRINT_MAX_DROP_M = 0.055
SPRINT_MAX_PLANE_RMS_M = 0.015
SPRINT_MIN_UP_Z = 0.90
SPRINT_MAX_PITCH_RATE_RAD_S = 3.5
SPRINT_MAX_ROLL_RATE_RAD_S = 5.0
SPRINT_MAX_ABS_BVY_MPS = 1.35
SPRINT_FALLBACK_COOLDOWN_TICKS = 25
SPRINT_FALLBACK_WALK_VX_MPS = 0.45
SPRINT_FALLBACK_DECEL_MIN_TICKS = 20
SPRINT_FALLBACK_DECEL_MAX_BVX_MPS = 0.55
SPRINT_FALLBACK_DECEL_MIN_UP_Z = 0.85
OMNI_PURE_MAX_REVERSE_VX_MPS = 0.22
OMNI_REVERSE_GOV_START_MPS = 0.40
OMNI_REVERSE_GOV_GAIN = 0.80
OMNI_COMBO_MAX_REVERSE_VX_MPS = 0.22
OMNI_REVERSE_MAX_ABS_VYAW_RAD_S = 0.50
OMNI_REVERSE_MAX_ABS_VY_MPS = 0.16
OMNI_VX_SLEW_PER_TICK = 0.025
OMNI_EXIT_WALK_RAMP_TICKS = 18
LOCO_TO_OMNI_TRIGGER_BVX_MPS = 0.08
LOCO_TO_OMNI_MIN_TICKS = 8
LOCO_TO_OMNI_MAX_TICKS = 30
LOCO_TO_OMNI_SETTLE_TICKS = 4
LOCO_TO_OMNI_MAX_BVX_MPS = 0.06
LOCO_TO_OMNI_MAX_ABS_BVY_MPS = 0.20
LOCO_TO_OMNI_UP_Z_MIN = 0.96
LOCO_TO_OMNI_MAX_PITCH_RATE_RAD_S = 1.2


def _clamp_omni_command(vx: float, vy: float, vyaw: float) -> tuple[float, float, float]:
    """Clamp reverse commands strictly inside loco_manip_wbc_v3.onnx training distribution."""
    vx_f, vy_f, vyaw_f = float(vx), float(vy), float(vyaw)
    if vx_f < OMNI_WBC_REVERSE_VX_THRESHOLD_MPS:
        if abs(vyaw_f) > 0.05 or abs(vy_f) > 0.05:
            return (
                max(vx_f, -OMNI_COMBO_MAX_REVERSE_VX_MPS),
                max(-OMNI_REVERSE_MAX_ABS_VY_MPS, min(OMNI_REVERSE_MAX_ABS_VY_MPS, vy_f)),
                max(-OMNI_REVERSE_MAX_ABS_VYAW_RAD_S, min(OMNI_REVERSE_MAX_ABS_VYAW_RAD_S, vyaw_f)),
            )
        return max(vx_f, -OMNI_PURE_MAX_REVERSE_VX_MPS), vy_f, vyaw_f
    return vx_f, vy_f, vyaw_f
DEFAULT_STANDUP_RECOVERY_UP_Z = 0.92
STANDUP_EXIT_MIN_COM_HEIGHT_M = 0.24
STANDUP_EXIT_MAX_SPEED_XY_MPS = 0.35
STANDUP_EXIT_FOOT_FORCE_THRESHOLD_N = 5.0
STANDUP_UNFOLD_START_TICKS = 12
STANDUP_UNFOLD_RATE_RAD = 0.06
STANDUP_EXIT_MAX_UPPER_RAD = 0.22
STANDUP_UNFOLD_CMD_DONE_RAD = 0.02
STANDUP_UNFOLD_MAX_TICKS = 45
STANDUP_STEEP_SLOPE_HOLD_DEG = 6.0
STANDUP_STEEP_SLOPE_MAX_PLANE_RMS_M = 0.020
STANDUP_MOTION_CMD_EPS = 0.05
STANDUP_REACTIVE_REFALL_WINDOW_TICKS = 150


def _local_support_plane_slope(height_scan: Any, extero_valid: float) -> tuple[float, float]:
    """Fit 2D plane h = bx*x + by*y + c on 5x5 stance patch (ix=2..6, iy=3..7); return (slope_deg, rms_m)."""
    if extero_valid <= 0.5 or height_scan is None:
        return 0.0, 0.0
    scan = np.asarray(height_scan, dtype=np.float64).reshape(-1)
    if scan.size != V3_HEIGHT_SCAN_NX * V3_HEIGHT_SCAN_NY:
        return 0.0, 0.0
    pts: list[tuple[float, float, float]] = []
    for ix in range(2, 7):
        x = (ix - 4) * 0.10
        base = ix * V3_HEIGHT_SCAN_NY
        for iy in range(3, 8):
            v = float(scan[base + iy])
            if math.isfinite(v) and v > -0.95:
                pts.append((x, (iy - 5) * 0.10, v))
    if len(pts) < 9:
        return 0.0, 0.0
    arr = np.asarray(pts, dtype=np.float64)
    mx, my, mh = arr.mean(axis=0)
    dx = arr[:, 0] - mx
    dy = arr[:, 1] - my
    dh = arr[:, 2] - mh
    sxx = float(np.dot(dx, dx))
    syy = float(np.dot(dy, dy))
    sxy = float(np.dot(dx, dy))
    sxh = float(np.dot(dx, dh))
    syh = float(np.dot(dy, dh))
    det = sxx * syy - sxy * sxy
    if abs(det) < 1e-12:
        return 0.0, 0.0
    bx = (syy * sxh - sxy * syh) / det
    by = (sxx * syh - sxy * sxh) / det
    resid = dh - (bx * dx + by * dy)
    slope_deg = math.degrees(math.atan(math.hypot(bx, by)))
    rms_m = math.sqrt(float(np.mean(resid * resid)))
    return slope_deg, rms_m
STUCK_WINDOW_TICKS = 50
STUCK_TRIGGER_ATTEMPT_TICKS = 130
STUCK_TRIGGER_MAX_UP_Z = 0.70
STUCK_TRIGGER_MAX_UP_Z_SPAN = 0.10
STUCK_TRIGGER_MAX_COM_H_SPAN_M = 0.035
STUCK_HARD_TIMEOUT_TICKS = 180
STUCK_HARD_MAX_UP_Z = 0.55
STUCK_WEDGED_ATTEMPT_TICKS = 150
STUCK_WEDGED_MAX_UP_Z_SPAN = 0.06
STUCK_WEDGED_MAX_COM_H_SPAN_M = 0.025
UNSTICK_REFLEX_TICKS = 32
UNSTICK_PHASE1_TICKS = 16
_LATEST_CLOCK_OBS_START = (V3_HISTORY - 1) * V3_FRAME_DIM + 60  # 252:254 in 458-D obs
_FRAME_CLOCK_START = 60  # 60:62 in 64-D proprio frame

OPTIONAL_SKILL_RELATIVE_PATHS: dict[str, tuple[str, str]] = {
    "run": ("run", "run_v3.onnx"),
    "loco_manip": ("wbc", "loco_manip_wbc_v3.onnx"),
}

_CANONICAL_ONNX_NAMES = frozenset(fname for _, fname in DEFAULT_SKILL_RELATIVE_PATHS.values()) | frozenset(
    fname for _, fname in OPTIONAL_SKILL_RELATIVE_PATHS.values()
)


def get_obs_cmd10(obs_458: np.ndarray | Sequence[float]) -> float:
    """Read ABI cmd[10] (`obs[266]`): `reserved_jump` or WBC `target_torso_pitch_rad`."""
    arr = np.asarray(obs_458, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 1 and arr.shape[1] == V3_OBS_DIM:
        return float(arr[0, V3_OBS_TORSO_PITCH_IDX])
    if arr.shape != (V3_OBS_DIM,):
        raise ValueError(f"Expected ({V3_OBS_DIM},) observation, got {arr.shape}")
    return float(arr[V3_OBS_TORSO_PITCH_IDX])


def _wrap_angle_rad(angle: float) -> float:
    return (angle + math.pi) % math.tau - math.pi


def _validate_skill_name(name: str) -> str:
    cleaned = str(name).strip()
    if not cleaned:
        raise ValueError("Skill name must be a non-empty string")
    return cleaned


@dataclass(frozen=True)
class V3PolicySpec:
    """Resolved V3 ONNX actor artifact metadata."""

    name: str  # "standup" | "locomotion" | "pickup" | "jump" | "run" | "loco_manip" | custom skill
    onnx_path: Path
    sha256: str
    policy_json: Path | None = None
    action_gain: float | None = None
    knee_bend: float | None = None
    phase_hz: float | None = None
    source: str = "auto"
    status: str = "loaded"  # "certified" | "loaded" | "override"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "onnx_path": str(self.onnx_path),
            "sha256": self.sha256,
            "policy_json": str(self.policy_json) if self.policy_json is not None else None,
            "action_gain": self.action_gain,
            "knee_bend": self.knee_bend,
            "phase_hz": self.phase_hz,
            "source": self.source,
            "status": self.status,
        }


class SkillRegistry:
    """Extensible N-skill hot-swap registry for Goose V3 ONNX actors.

    Pre-registers canonical V3 slots (``"standup"``, ``"locomotion"``, ``"pickup"``,
    and reserved ``"jump"``) while supporting optional ``"run"`` / ``"loco_manip"`` and
    dynamic registration of additional skills. Preserves ``CANONICAL_V3_SKILLS`` and
    backward-compatible ``.standup`` / ``.locomotion`` properties for callers using
    ``V3PolicyRegistry``.
    """

    def __init__(
        self,
        artifacts_root: Path | str,
        standup: V3PolicySpec | None = None,
        locomotion: V3PolicySpec | None = None,
        pickup: V3PolicySpec | None = None,
        jump: V3PolicySpec | None = None,
        *,
        run: V3PolicySpec | None = None,
        loco_manip: V3PolicySpec | None = None,
        skills: Mapping[str, V3PolicySpec | None] | None = None,
        relative_paths: Mapping[str, tuple[str, str]] | None = None,
    ) -> None:
        self.artifacts_root: Path = Path(artifacts_root)
        self.specs: dict[str, V3PolicySpec | None] = {
            "standup": standup,
            "locomotion": locomotion,
            "pickup": pickup,
            "jump": jump,
        }
        if run is not None:
            self.specs["run"] = run
        if loco_manip is not None:
            self.specs["loco_manip"] = loco_manip
        self.relative_paths: dict[str, tuple[str, str]] = {
            **DEFAULT_SKILL_RELATIVE_PATHS,
            **OPTIONAL_SKILL_RELATIVE_PATHS,
        }
        if skills is not None:
            for k, v in skills.items():
                self.specs[_validate_skill_name(k)] = v
        if relative_paths is not None:
            for k, rel in relative_paths.items():
                self.relative_paths[_validate_skill_name(k)] = (str(rel[0]), str(rel[1]))

    @property
    def standup(self) -> V3PolicySpec | None:
        return self.specs["standup"]

    @standup.setter
    def standup(self, value: V3PolicySpec | None) -> None:
        self.specs["standup"] = value

    @property
    def locomotion(self) -> V3PolicySpec | None:
        return self.specs["locomotion"]

    @locomotion.setter
    def locomotion(self, value: V3PolicySpec | None) -> None:
        self.specs["locomotion"] = value

    @property
    def pickup(self) -> V3PolicySpec | None:
        return self.specs["pickup"]

    @pickup.setter
    def pickup(self, value: V3PolicySpec | None) -> None:
        self.specs["pickup"] = value

    @property
    def jump(self) -> V3PolicySpec | None:
        return self.specs["jump"]

    @jump.setter
    def jump(self, value: V3PolicySpec | None) -> None:
        self.specs["jump"] = value

    @property
    def run(self) -> V3PolicySpec | None:
        return self.specs.get("run")

    @run.setter
    def run(self, value: V3PolicySpec | None) -> None:
        if value is None:
            if "run" in self.specs:
                self.specs["run"] = None
        else:
            self.specs["run"] = value

    @property
    def loco_manip(self) -> V3PolicySpec | None:
        return self.specs.get("loco_manip")

    @loco_manip.setter
    def loco_manip(self, value: V3PolicySpec | None) -> None:
        if value is None:
            if "loco_manip" in self.specs:
                self.specs["loco_manip"] = None
        else:
            self.specs["loco_manip"] = value

    def get(self, name: str) -> V3PolicySpec | None:
        key = _validate_skill_name(name)
        if key not in self.specs:
            raise ValueError(
                f"Unknown V3 policy slot {name!r}; registered skills: {tuple(self.specs.keys())}"
            )
        return self.specs[key]

    def has(self, name: str) -> bool:
        return self.specs.get(str(name).strip()) is not None

    def is_registered(self, name: str) -> bool:
        return str(name).strip() in self.specs

    def list_skills(self) -> tuple[str, ...]:
        return tuple(self.specs.keys())

    def loaded_skills(self) -> tuple[str, ...]:
        return tuple(k for k, v in self.specs.items() if v is not None)

    def default_onnx_path(self, name: str) -> Path | None:
        rel = self.relative_paths.get(str(name).strip())
        if rel is None:
            return None
        return self.artifacts_root / rel[0] / rel[1]

    def register(
        self,
        name: str,
        spec: V3PolicySpec | None = None,
        *,
        onnx_path: Path | str | None = None,
        policy_json: Path | str | None = None,
        source: str = "registered",
        status: str = "override",
        relative_path: tuple[str, str] | None = None,
    ) -> V3PolicySpec | None:
        """Register or update a skill slot in the N-skill registry."""
        key = _validate_skill_name(name)
        if spec is None and onnx_path is not None:
            spec = _build_v3_policy_spec(
                key,
                Path(onnx_path),
                policy_json=Path(policy_json) if policy_json is not None else None,
                source=source,
                status=status,
            )
        self.specs[key] = spec
        if relative_path is not None:
            self.relative_paths[key] = (str(relative_path[0]), str(relative_path[1]))
        return spec

    def unregister(self, name: str) -> V3PolicySpec | None:
        """Unload a canonical skill slot (sets to None) or remove a custom skill slot."""
        key = _validate_skill_name(name)
        if key not in self.specs:
            raise ValueError(
                f"Unknown V3 policy slot {name!r}; registered skills: {tuple(self.specs.keys())}"
            )
        prev = self.specs[key]
        if key in CANONICAL_V3_SKILLS:
            self.specs[key] = None
        else:
            self.specs.pop(key, None)
            if key not in OPTIONAL_SKILL_RELATIVE_PATHS:
                self.relative_paths.pop(key, None)
        return prev

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifacts_root": str(self.artifacts_root),
            "skills": {
                k: (v.to_dict() if v is not None else None)
                for k, v in self.specs.items()
            },
            "reserved_skills": sorted(RESERVED_V3_SKILLS),
        }


# Backward-compatible alias for existing callers
V3PolicyRegistry = SkillRegistry


def _find_v3_policy_json(onnx_path: Path, explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_file() else None
    stem = onnx_path.stem
    candidates: list[Path] = []
    if stem == "best_actor":
        candidates.append(onnx_path.with_name("best_policy_v3.json"))
    candidates.append(onnx_path.with_name(f"policy_{stem}.json"))
    candidates.append(onnx_path.with_name("policy_v3.json"))
    candidates.append(onnx_path.with_name("policy.json"))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _build_v3_policy_spec(
    name: str,
    onnx_path: Path,
    *,
    policy_json: Path | None = None,
    source: str = "auto",
    status: str = "loaded",
) -> V3PolicySpec:
    resolved = Path(onnx_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"V3 {name} ONNX not found: {resolved}")
    pjson = _find_v3_policy_json(resolved, policy_json)
    action_gain: float | None = None
    knee_bend: float | None = None
    phase_hz: float | None = None
    if pjson is not None:
        try:
            payload = json.loads(pjson.read_text(encoding="utf-8"))
            contract = payload.get("actor_contract", {})
            meta = payload.get("metadata", {})
            if "action_gain" in contract:
                action_gain = float(contract["action_gain"])
            if "knee_bend_rad" in contract:
                knee_bend = float(contract["knee_bend_rad"])
            raw_hz = payload.get("phase_hz")
            if raw_hz is None and isinstance(contract, Mapping):
                raw_hz = contract.get("phase_hz")
            if raw_hz is None and isinstance(meta, Mapping):
                raw_hz = meta.get("phase_hz")
            if raw_hz is not None:
                hz_val = float(raw_hz)
                if math.isfinite(hz_val) and hz_val > 0.0:
                    phase_hz = hz_val
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return V3PolicySpec(
        name=name,
        onnx_path=resolved,
        sha256=digest(resolved),
        policy_json=pjson,
        action_gain=action_gain,
        knee_bend=knee_bend,
        phase_hz=phase_hz,
        source=source,
        status=status,
    )


def resolve_v3_artifacts_root(artifacts_root: Path | str | None = None) -> Path:
    """Resolve V3 artifacts root honoring explicit path, GOOSE_V3_ARTIFACTS_DIR, and GOOSE_V3_ARTIFACTS_ROOT."""
    if artifacts_root is not None:
        return Path(artifacts_root)
    for env_key in ("GOOSE_V3_ARTIFACTS_DIR", "GOOSE_V3_ARTIFACTS_ROOT"):
        env_val = os.environ.get(env_key)
        if env_val:
            return Path(env_val)
    return v3_artifacts_root()


def resolve_v3_policy_registry(
    *,
    artifacts_root: Path | str | None = None,
    standup_onnx: Path | str | None = None,
    locomotion_onnx: Path | str | None = None,
    pickup_onnx: Path | str | None = None,
    jump_onnx: Path | str | None = None,
    run_onnx: Path | str | None = None,
    loco_manip_onnx: Path | str | None = None,
    extra_onnx: Mapping[str, Path | str | None] | None = None,
) -> SkillRegistry:
    """Discover certified V3 ONNX actors across canonical, optional run/loco_manip & extra skills."""
    root = resolve_v3_artifacts_root(artifacts_root)
    overrides: dict[str, Path | str | None] = {
        "standup": standup_onnx,
        "locomotion": locomotion_onnx,
        "pickup": pickup_onnx,
        "jump": jump_onnx,
    }
    resolved_specs: dict[str, V3PolicySpec | None] = {}

    for skill_name in CANONICAL_V3_SKILLS:
        override = overrides.get(skill_name)
        if override is not None:
            resolved_specs[skill_name] = _build_v3_policy_spec(
                skill_name,
                Path(override),
                source="explicit_override",
                status="override",
            )
        else:
            rel_dir, rel_file = DEFAULT_SKILL_RELATIVE_PATHS[skill_name]
            default_path = root / rel_dir / rel_file
            if default_path.is_file():
                resolved_specs[skill_name] = _build_v3_policy_spec(
                    skill_name,
                    default_path,
                    source=f"artifacts/{rel_dir}/{rel_file}",
                    status="certified",
                )
            else:
                resolved_specs[skill_name] = None

    run_spec: V3PolicySpec | None = None
    if run_onnx is not None:
        run_spec = _build_v3_policy_spec(
            "run",
            Path(run_onnx),
            source="explicit_override",
            status="override",
        )
    else:
        rel_dir, rel_file = OPTIONAL_SKILL_RELATIVE_PATHS["run"]
        default_run = root / rel_dir / rel_file
        if default_run.is_file():
            run_spec = _build_v3_policy_spec(
                "run",
                default_run,
                source=f"artifacts/{rel_dir}/{rel_file}",
                status="certified",
            )

    loco_manip_spec: V3PolicySpec | None = None
    if loco_manip_onnx is not None:
        loco_manip_spec = _build_v3_policy_spec(
            "loco_manip",
            Path(loco_manip_onnx),
            source="explicit_override",
            status="override",
        )
    else:
        rel_dir, rel_file = OPTIONAL_SKILL_RELATIVE_PATHS["loco_manip"]
        default_lm = root / rel_dir / rel_file
        if default_lm.is_file():
            loco_manip_spec = _build_v3_policy_spec(
                "loco_manip",
                default_lm,
                source=f"artifacts/{rel_dir}/{rel_file}",
                status="certified",
            )

    if extra_onnx is not None:
        for skill_name, path_val in extra_onnx.items():
            key = _validate_skill_name(skill_name)
            if path_val is None:
                resolved_specs[key] = None
            else:
                resolved_specs[key] = _build_v3_policy_spec(
                    key,
                    Path(path_val),
                    source="explicit_override",
                    status="override",
                )

    return SkillRegistry(
        artifacts_root=root,
        standup=resolved_specs.pop("standup"),
        locomotion=resolved_specs.pop("locomotion"),
        pickup=resolved_specs.pop("pickup"),
        jump=resolved_specs.pop("jump"),
        run=run_spec,
        loco_manip=loco_manip_spec,
        skills=resolved_specs,
    )


resolve_skill_registry = resolve_v3_policy_registry


class _LoadedV3Policy:
    """Stateless 458-D -> 18-D absolute-radian ONNX actor enforcing V3 ABI and quiet-beak."""

    def __init__(
        self,
        spec: V3PolicySpec,
        *,
        verify_receipt: bool = True,
        verify_quiet_beak: bool = True,
    ) -> None:
        self.spec = spec
        if verify_receipt and spec.policy_json is not None and spec.policy_json.is_file():
            receipt = json.loads(spec.policy_json.read_text(encoding="utf-8"))
            if "abi_version" in receipt and int(receipt["abi_version"]) != V3_ABI_VERSION:
                raise ValueError(
                    f"V3 policy {spec.name} ABI {receipt['abi_version']} != {V3_ABI_VERSION}"
                )
            actor_name = receipt.get("actor")
            expected_sha = receipt.get("actor_sha256")
            if expected_sha is not None and (
                actor_name == spec.onnx_path.name
                or spec.onnx_path.name in _CANONICAL_ONNX_NAMES
            ):
                if expected_sha != spec.sha256:
                    raise ValueError(
                        f"V3 policy {spec.name} SHA-256 mismatch against {spec.policy_json}"
                    )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(spec.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        in_meta = self.session.get_inputs()
        out_meta = self.session.get_outputs()
        if (
            len(in_meta) != 1
            or len(out_meta) != 1
            or in_meta[0].name != "obs"
            or out_meta[0].name != "targets"
            or in_meta[0].shape[-1] != V3_OBS_DIM
            or out_meta[0].shape[-1] != V3_N_JOINTS
        ):
            raise ValueError(
                f"Actor {spec.onnx_path} does not match 458-D -> 18-D V3 ABI"
            )
        if verify_quiet_beak:
            self._verify_quiet_beak_probe()

    def _verify_quiet_beak_probe(self) -> None:
        probe = np.zeros((2, V3_OBS_DIM), dtype=np.float32)
        probe[:, 234:252] = -0.5  # newest prev_act slot
        probe[0, 256 + 11] = 1.0  # stand
        probe[1, 256 + 12] = 1.0  # locomotion
        out = self.session.run(["targets"], {"obs": probe})[0]
        if out.shape != (2, V3_N_JOINTS) or not np.isfinite(out).all():
            raise ValueError(f"V3 actor {self.spec.onnx_path} failed finiteness probe")
        if np.any(out[:, V3_BEAK_AXIS] != 0.0):
            raise ValueError(
                f"V3 actor {self.spec.onnx_path} violated quiet-beak probe: {out[:, V3_BEAK_AXIS]}"
            )

    def predict(self, obs_458: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs_458, dtype=np.float32)
        if obs.shape == (V3_OBS_DIM,):
            obs = obs[None, :]
        elif obs.shape != (1, V3_OBS_DIM):
            raise ValueError(f"Expected ({V3_OBS_DIM},) observation, got {obs.shape}")
        out = self.session.run(["targets"], {"obs": obs})[0][0]
        return np.asarray(out, dtype=np.float32)


def local_floor_height_cpu(world: V3CPUTerrainWorld, clean_scan: np.ndarray) -> float:
    """Estimate local support surface Z (m) under torso from a clean 17x11 floor scan."""
    grid = np.asarray(clean_scan, dtype=np.float32).reshape(V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
    p3 = grid[3:6, 4:7].reshape(-1)
    v3 = p3 > -0.95
    if np.any(v3):
        rel = float(np.mean(p3[v3]))
    else:
        p5 = grid[2:7, 3:8].reshape(-1)
        v5 = p5 > -0.95
        if np.any(v5):
            rel = float(np.mean(p5[v5]))
        else:
            fz = min(float(world.data.xipos[b, 2]) for b in world.feet_ids)
            rel = fz - 0.020 - float(world.data.qpos[2])
    return float(world.data.qpos[2]) + rel


def collect_world_sensors(
    world: V3CPUTerrainWorld,
    *,
    extero_valid: float = 1.0,
    last_step_out: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the sensor dictionary expected by CerebellumController from V3CPUTerrainWorld."""
    eff_valid = 1.0 if float(extero_valid) > 0.5 else 0.0
    clean_scan = world.query_height_scan(extero_valid=1.0)
    floor_z = local_floor_height_cpu(world, clean_scan)
    actor_scan = clean_scan if eff_valid > 0.5 else np.zeros_like(clean_scan)
    com_h = float(world.data.subtree_com[world.torso_id, 2]) - floor_z

    if last_step_out is not None:
        foot_contact = np.asarray(last_step_out["foot_contact"], dtype=np.float32)
        hb_force = float(last_step_out["head_beak_force_n"])
        self_pen = float(last_step_out["self_penetration_min_m"])
        pos_power = float(last_step_out["positive_power_w"])
        peak_torque = float(last_step_out["peak_torque_nm"])
        max_thermal = float(last_step_out["max_thermal"])
    else:
        foot_contact = np.ones(2, dtype=np.float32)
        hb_force = 0.0
        self_pen = 0.0
        pos_power = 0.0
        peak_torque = 0.0
        max_thermal = float(np.max(world.drive.thermal)) if world.drive.thermal.size else 0.0

    return {
        "qpos": world.data.qpos.copy(),
        "qvel": world.data.qvel.copy(),
        "sim_time_s": float(world.steps) * float(world.drive.dt),
        "extero_valid": eff_valid,
        "height_scan": actor_scan,
        "clean_height_scan": clean_scan,
        "floor_z_m": floor_z,
        "com_height_m": com_h,
        "foot_contact": foot_contact,
        "head_beak_force_n": hb_force,
        "self_penetration_min_m": self_pen,
        "positive_power_w": pos_power,
        "peak_torque_nm": peak_torque,
        "max_thermal": max_thermal,
    }


def build_v3_world(
    *,
    mass: str = "light",
    tile_id: str = "flat_micro",
    hot: bool = False,
    seed: int = 17,
    arena: bool = False,
    categories: Sequence[str] | None = None,
) -> V3CPUTerrainWorld:
    """Create a 100 Hz implicit-PD V3CPUTerrainWorld on any V3 terrain tile or multi-tile arena."""
    if tile_id not in V3_ALL_TILES:
        raise ValueError(f"Unknown V3 tile {tile_id!r}; expected one of {V3_ALL_TILES}")
    if arena:
        arena_cats = V3_TERRAIN_CATEGORIES if categories is None else tuple(categories)
        if tile_id not in arena_cats:
            raise ValueError(
                f"Arena mode requires a tile in {arena_cats}, got {tile_id!r}"
            )
    return V3CPUTerrainWorld(
        mass=mass,
        tile_id=tile_id,
        hot=hot,
        seed=seed,
        arena=arena,
        categories=categories,
    )


class DualPolicyCerebellumRunner:
    """Hot-swappable V3 100 Hz N-skill cerebellar runtime over CerebellumController.

    Supports:
    - Dynamic N-skill registration & hot-swapping across ``"standup"``, ``"locomotion"``,
      ``"pickup"``, reserved ``"jump"``, and custom skills via ``SkillRegistry``.
    - Strict preemption invariant: fall/tilt recovery (``"standup"``) ALWAYS outranks
      all other skills and transitions any active goal to ``PREEMPTED_BY_STANDUP``.
    - ``cancel_and_hold(reason)`` emergency safe-hold and dynamic ``DerateLevel`` scaling.
    - ROS 2 Action-compatible async ``ActionGoal`` lifecycle (``send_goal`` / ``cancel_goal``
      / ``get_feedback`` / ``step_goal``).
    - Fixed-schema System 1.5 state summary export (``export_system15_state()``,
      ``schema_version = "goose-v3-sys15-v1"``).
    - Command lease watchdog (``cmd_lease_timeout_s = 0.5`` s default) and synchronized
      ``(tick_seq, sim_time_s, wall_ts_ms)`` timestamps.
    - ``PickupGoalAdapter`` high-level manipulation wrapper (``step_pickup`` / ``step_world_pickup``).
    """

    def __init__(
        self,
        spec: RobotSpec | None = None,
        *,
        mass: str = "light",
        registry: SkillRegistry | None = None,
        artifacts_root: Path | str | None = None,
        standup_onnx: Path | str | None = None,
        locomotion_onnx: Path | str | None = None,
        pickup_onnx: Path | str | None = None,
        jump_onnx: Path | str | None = None,
        run_onnx: Path | str | None = None,
        loco_manip_onnx: Path | str | None = None,
        extra_onnx: Mapping[str, Path | str | None] | None = None,
        action_map: V3UnifiedTargets | None = None,
        safety: V3SafetyConfig | None = None,
        phase_hz: float | None = None,
        run_phase_hz: float = DEFAULT_RUN_PHASE_HZ,
        auto_standup_enabled: bool = True,
        require_foot_contact_for_standup_exit: bool = True,
        blend_ticks: int = DEFAULT_BLEND_TICKS,
        max_blend_delta_rad: float = DEFAULT_MAX_BLEND_DELTA_RAD,
        verify_receipt: bool = True,
        verify_quiet_beak: bool = True,
        cmd_lease_timeout_s: float | None = DEFAULT_CMD_LEASE_TIMEOUT_S,
        default_derate_level: DerateLevel | str = DerateLevel.NORMAL,
        wall_clock_ms_fn: Callable[[], int] | None = None,
    ) -> None:
        if spec is None:
            spec = spec_for(mass, load_model(mass))
        self.spec = spec
        self.safety = (
            safety
            if safety is not None
            else V3SafetyConfig(standup_recovery_up_z=DEFAULT_STANDUP_RECOVERY_UP_Z)
        )
        self._auto_standup_enabled = bool(auto_standup_enabled)
        self._require_foot_contact_for_standup_exit = bool(
            getattr(
                self.safety,
                "require_foot_contact_for_standup_exit",
                require_foot_contact_for_standup_exit,
            )
            and require_foot_contact_for_standup_exit
        )
        self.blend_ticks = max(0, int(blend_ticks))
        self.max_blend_delta_rad = float(max_blend_delta_rad)
        self.verify_receipt = bool(verify_receipt)
        self.verify_quiet_beak = bool(verify_quiet_beak)
        self._default_walk_phase_hz: float = (
            DEFAULT_WALK_PHASE_HZ if phase_hz is None else float(phase_hz)
        )
        self._default_run_phase_hz: float = float(run_phase_hz)

        if cmd_lease_timeout_s is None or float(cmd_lease_timeout_s) <= 0.0:
            self.cmd_lease_timeout_s: float | None = None
        else:
            self.cmd_lease_timeout_s = float(cmd_lease_timeout_s)

        self._default_derate_level: DerateLevel = DerateLevel.from_any(default_derate_level)

        if registry is not None:
            self.registry = registry
            for skill_name, path_val in (
                ("standup", standup_onnx),
                ("locomotion", locomotion_onnx),
                ("pickup", pickup_onnx),
                ("jump", jump_onnx),
                ("run", run_onnx),
                ("loco_manip", loco_manip_onnx),
            ):
                if path_val is not None:
                    self.registry.register(
                        skill_name,
                        onnx_path=path_val,
                        source="explicit_override",
                        status="override",
                        relative_path=OPTIONAL_SKILL_RELATIVE_PATHS.get(skill_name),
                    )
            if extra_onnx is not None:
                for skill_name, path_val in extra_onnx.items():
                    self.registry.register(
                        skill_name,
                        onnx_path=path_val,
                        source="explicit_override",
                        status="override",
                    )
        else:
            self.registry = resolve_v3_policy_registry(
                artifacts_root=artifacts_root,
                standup_onnx=standup_onnx,
                locomotion_onnx=locomotion_onnx,
                pickup_onnx=pickup_onnx,
                jump_onnx=jump_onnx,
                run_onnx=run_onnx,
                loco_manip_onnx=loco_manip_onnx,
                extra_onnx=extra_onnx,
            )

        self.policies: dict[str, _LoadedV3Policy | None] = {}
        for skill_name, policy_spec in self.registry.specs.items():
            self.policies[skill_name] = (
                _LoadedV3Policy(
                    policy_spec,
                    verify_receipt=self.verify_receipt,
                    verify_quiet_beak=self.verify_quiet_beak,
                )
                if policy_spec is not None
                else None
            )

        self._neutral = np.asarray(spec.neutral, dtype=np.float32).copy()
        self._cmd_lo = np.asarray(spec.command_ranges[:, 0], dtype=np.float32).copy()
        self._cmd_hi = np.asarray(spec.command_ranges[:, 1], dtype=np.float32).copy()
        self._hard_lo = np.asarray(spec.hard_ranges[:, 0], dtype=np.float32).copy()
        self._hard_hi = np.asarray(spec.hard_ranges[:, 1], dtype=np.float32).copy()
        hold_pose = resting_center(spec, knee_bend=0.15).astype(np.float32)
        hold_pose[V3_BEAK_AXIS] = 0.0
        self._neutral_hold_targets = np.clip(
            hold_pose,
            self._cmd_lo,
            self._cmd_hi,
        )
        self.controller = CerebellumController(
            spec,
            policy_fn=self._route_policy,
            action_map=action_map or V3UnifiedTargets(spec),
            safety=self.safety,
            phase_hz=self.walk_phase_hz,
            auto_standup_enabled=auto_standup_enabled,
            policy_outputs_absolute_rad=True,
        )

        # Track A.3: Stricter StandUp exit gate & Closed-Loop Stuck-Recovery Reflex Supervisor
        self._standup_active: bool = False
        self._fall_ticks: int = 0
        self._standup_settled_ticks: int = 0
        self._standup_attempt_ticks: int = 0
        self._standup_retry_count: int = 0
        self._standup_unfold_active: bool = False
        self._standup_unfold_ticks: int = 0
        self._standup_unfold_targets: np.ndarray = np.zeros(6, dtype=np.float32)
        self._standup_in_calm_hold: bool = False
        self._standup_hold_until_motion: bool = False
        self._ticks_since_standup_exit: int = 1000
        self._unstick_ticks_remaining: int = 0
        self._unstick_roll_sign: float = 1.0
        self._unstick_reflex_active_this_tick: bool = False
        self._stuck_up_z_window: deque[float] = deque(maxlen=STUCK_WINDOW_TICKS)
        self._stuck_com_h_window: deque[float] = deque(maxlen=STUCK_WINDOW_TICKS)
        self._unstick_start_targets: np.ndarray = self._neutral.copy()
        self._unstick_phase2_start_targets: np.ndarray = self._neutral.copy()

        # Runtime routing, outer protocol, ActionGoal, watchdog & System 1.5 state
        self.active_policy_slot: str = "neutral_hold"
        self._prev_policy_slot: str | None = None
        self.last_routed_mode: str = "stand"
        self.blend_remaining: int = 0
        self.last_world_out: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []

        # V2-parity WALK <-> RUN <-> RUN_DECEL seamless handoff & STAND_HOLD state
        self._gait_state: str = "STAND"
        self._sprint_gather_ticks: int = 0
        self._sprint_run_ticks: int = 0
        self._run_stop_ticks: int = 0
        self._run_stop_settle_ticks: int = 0
        self._active_phase_hz: float = self.walk_phase_hz
        self._stand_hold_active: bool = False
        self._run_decel_cyclic_clock_active: bool = False
        self._last_run_decel_cyclic_clock: bool = False
        self._crouch_active: bool = False
        self._omni_bridge_active: bool = False
        self._omni_bridge_ticks: int = 0
        self._omni_bridge_settle_ticks: int = 0
        self._omni_bvx_ema: float = 0.0
        self._omni_bvy_ema: float = 0.0
        self._loco_to_omni_bridge_active: bool = False
        self._loco_to_omni_bridge_ticks: int = 0
        self._loco_to_omni_bridge_settle_ticks: int = 0
        self._omni_cmd_vx: float = 0.0
        self._omni_exit_walk_ramp_active: bool = False
        self._omni_exit_walk_ramp_ticks: int = 0
        self._sprint_fallback_cooldown_ticks: int = 0

        self._requested_skill: str | None = None
        self._step_skill_override: str | None = None
        self._derate_level: DerateLevel = self._default_derate_level
        self._safe_hold_active: bool = False
        self._hold_reason: str | None = None

        self._goal_counter: int = 0
        self._active_goal: ActionGoal | None = None
        self._active_goal_running: bool = False
        self._goal_id: str | None = None
        self._goal_status: ActionGoalStatus = ActionGoalStatus.IDLE
        self._goal_elapsed_s: float = 0.0
        self._goal_remaining_xy_m: float = 0.0
        self._goal_remaining_yaw_rad: float = 0.0
        self._goal_anchor_pose: tuple[float, float, float] | None = None

        self._pickup_adapter: PickupGoalAdapter = PickupGoalAdapter()
        self._pickup_phase: PickupPhase | None = None

        self._wall_clock_ms_fn: Callable[[], int] = (
            wall_clock_ms_fn if wall_clock_ms_fn is not None else (lambda: int(time.time() * 1000))
        )
        self.tick_seq: int = 0
        self.last_sim_time_s: float = 0.0
        self.last_wall_ts_ms: int = int(self._wall_clock_ms_fn())

        self._lease_armed: bool = False
        self._lease_elapsed_s: float = 0.0
        self._last_lease_sim_time_s: float | None = None
        self._last_step_sim_time_s: float | None = None

        self._last_telemetry: V3Telemetry | None = None
        self._last_vel_body_mps: list[float] = [0.0, 0.0, 0.0]
        self._last_foot_contact: list[bool] = [True, True]
        self._last_terrain_summary: dict[str, Any] = distill_terrain_summary(None, False)
        self._last_cmd10: float = 0.0
        self._last_loco_manip_feedback: LocoManipFeedback = LocoManipFeedback()

    # -----------------------------------------------------------------------
    # Skill Registry Inspection & Dynamic Hot-Swapping (Section 6.1)
    # -----------------------------------------------------------------------

    @property
    def has_standup_policy(self) -> bool:
        return self.policies.get("standup") is not None

    @property
    def has_locomotion_policy(self) -> bool:
        return self.policies.get("locomotion") is not None

    @property
    def has_pickup_policy(self) -> bool:
        return self.policies.get("pickup") is not None

    @property
    def has_jump_policy(self) -> bool:
        return self.policies.get("jump") is not None

    @property
    def has_run_policy(self) -> bool:
        return self.policies.get("run") is not None

    @property
    def has_loco_manip_policy(self) -> bool:
        return self.policies.get("loco_manip") is not None

    @property
    def last_cmd10(self) -> float:
        """Last cmd[10] (`obs[266]`) scalar forwarded (`reserved_jump` or `target_torso_pitch_rad`)."""
        return float(self._last_cmd10)

    @property
    def last_target_torso_pitch_rad(self) -> float:
        """Alias for `last_cmd10` representing `target_torso_pitch_rad` in `loco_manip_wbc_v3`."""
        return float(self._last_cmd10)

    @property
    def last_loco_manip_feedback(self) -> LocoManipFeedback:
        """Latest RUA / HiWET loco-manipulation feedback snapshot."""
        return self._last_loco_manip_feedback

    def _skill_phase_hz(self, skill_name: str | None) -> float:
        key = str(skill_name).strip() if skill_name else "locomotion"
        spec = self.registry.specs.get(key)
        if spec is not None and spec.phase_hz is not None and spec.phase_hz > 0.0:
            return float(spec.phase_hz)
        if key == "run":
            return self._default_run_phase_hz
        return self._default_walk_phase_hz

    @property
    def walk_phase_hz(self) -> float:
        return self._skill_phase_hz("locomotion")

    @property
    def run_phase_hz(self) -> float:
        return self._skill_phase_hz("run")

    @property
    def gait_state(self) -> str:
        return self._gait_state

    @property
    def active_phase_hz(self) -> float:
        return float(self._active_phase_hz)

    @property
    def stand_hold_active(self) -> bool:
        return bool(self._stand_hold_active)

    @property
    def require_foot_contact_for_standup_exit(self) -> bool:
        return bool(self._require_foot_contact_for_standup_exit)

    @require_foot_contact_for_standup_exit.setter
    def require_foot_contact_for_standup_exit(self, value: bool) -> None:
        self._require_foot_contact_for_standup_exit = bool(value)

    @property
    def standup_retry_count(self) -> int:
        return int(self._standup_retry_count)

    @property
    def unstick_reflex_active(self) -> bool:
        return bool(self._unstick_reflex_active_this_tick)

    @property
    def standup_attempt_ticks(self) -> int:
        return int(self._standup_attempt_ticks)

    @property
    def unstick_ticks_remaining(self) -> int:
        return int(self._unstick_ticks_remaining)

    @property
    def unstick_roll_sign(self) -> float:
        return float(self._unstick_roll_sign)

    def preferred_crouch_skill(self) -> str:
        """Return 'loco_manip' when loaded, else 'locomotion' for C crouch/sit routing."""
        return "loco_manip" if self.has_loco_manip_policy else "locomotion"

    def preferred_omni_skill(self, vx: float, vy: float) -> str:
        """Route reverse (S) and pure/lateral strafe (Q/E) to 'loco_manip' when loaded, keeping big-stride W forward on 'locomotion'."""
        if self.has_loco_manip_policy and (
            float(vx) < OMNI_WBC_REVERSE_VX_THRESHOLD_MPS
            or (
                abs(float(vy)) > OMNI_WBC_STRAFE_VY_THRESHOLD_MPS
                and float(vx) <= OMNI_WBC_STRAFE_MAX_FWD_VX_MPS
            )
        ):
            return "loco_manip"
        return "locomotion"

    def has_skill(self, skill_name: str) -> bool:
        return self.policies.get(str(skill_name).strip()) is not None

    @property
    def registered_skills(self) -> tuple[str, ...]:
        return self.registry.list_skills()

    @property
    def loaded_skills(self) -> tuple[str, ...]:
        return tuple(k for k, v in self.policies.items() if v is not None)

    @property
    def derate_level(self) -> DerateLevel:
        return self._derate_level

    @property
    def safe_hold_active(self) -> bool:
        return self._safe_hold_active

    @property
    def hold_reason(self) -> str | None:
        return self._hold_reason

    @property
    def effective_max_target_delta_rad(self) -> float:
        return max(0.02, float(self.safety.max_target_delta_rad) * self._derate_level.scale)

    @property
    def effective_torque_scale(self) -> float:
        return self._derate_level.torque_scale

    @property
    def lease_remaining_s(self) -> float:
        if self.cmd_lease_timeout_s is None:
            return 0.0
        if not self._lease_armed:
            return float(self.cmd_lease_timeout_s)
        return max(0.0, float(self.cmd_lease_timeout_s) - self._lease_elapsed_s)

    def scale_torque_limits(self, torque_limits: np.ndarray | Sequence[float]) -> np.ndarray:
        """Apply optional runtime DerateLevel torque scaling without altering ONNX weights."""
        arr = np.asarray(torque_limits, dtype=np.float32)
        return (arr * np.float32(self.effective_torque_scale)).astype(np.float32)

    def reset(self) -> None:
        """Reset CerebellumController history, auto-standup, ActionGoal, watchdog & hold state."""
        self.controller.reset()
        self._standup_active = False
        self._standup_hold_until_motion = False
        self._ticks_since_standup_exit = 1000
        self._fall_ticks = 0
        self._reset_standup_supervisor_state(reset_retries=True)
        self._unstick_start_targets = self._neutral.copy()
        self._unstick_phase2_start_targets = self._neutral.copy()
        self.active_policy_slot = "neutral_hold"
        self._prev_policy_slot = None
        self.last_routed_mode = "stand"
        self.blend_remaining = 0
        self.last_world_out = None
        self.events.clear()
        self._reset_gait_handoff(state="STAND")
        self.controller.set_phase_hz(self.walk_phase_hz)
        self._stand_hold_active = False
        self._run_decel_cyclic_clock_active = False
        self._last_run_decel_cyclic_clock = False
        self._crouch_active = False
        self._sprint_fallback_cooldown_ticks = 0

        self._requested_skill = None
        self._step_skill_override = None
        self._derate_level = self._default_derate_level
        self._safe_hold_active = False
        self._hold_reason = None

        self._active_goal = None
        self._active_goal_running = False
        self._goal_id = None
        self._goal_status = ActionGoalStatus.IDLE
        self._goal_elapsed_s = 0.0
        self._goal_remaining_xy_m = 0.0
        self._goal_remaining_yaw_rad = 0.0
        self._goal_anchor_pose = None

        self._pickup_adapter.reset()
        self._pickup_phase = None

        self.tick_seq = 0
        self.last_sim_time_s = 0.0
        self.last_wall_ts_ms = max(self.last_wall_ts_ms, int(self._wall_clock_ms_fn()))

        self._lease_armed = False
        self._lease_elapsed_s = 0.0
        self._last_lease_sim_time_s = None
        self._last_step_sim_time_s = None

        self._last_telemetry = None
        self._last_vel_body_mps = [0.0, 0.0, 0.0]
        self._last_foot_contact = [True, True]
        self._last_terrain_summary = distill_terrain_summary(None, False)
        self._last_cmd10 = 0.0
        self._last_loco_manip_feedback = LocoManipFeedback()

    def select_skill(self, skill_name: str | None) -> None:
        """Set preferred active skill slot (always preempted by standup on fall/recovery)."""
        if skill_name is None:
            self._requested_skill = None
            return
        key = _validate_skill_name(skill_name)
        if not self.registry.is_registered(key):
            raise ValueError(
                f"Unknown V3 skill slot {skill_name!r}; registered skills: {self.registered_skills}"
            )
        self._requested_skill = key

    def register_skill(
        self,
        skill_name: str,
        onnx_path: Path | str | None = None,
        *,
        policy_json: Path | str | None = None,
        status: str = "override",
        source: str = "register_skill",
        relative_path: tuple[str, str] | None = None,
    ) -> V3PolicySpec | None:
        """Dynamically register a new (or update an existing) skill slot and optionally load ONNX."""
        key = _validate_skill_name(skill_name)
        if relative_path is not None:
            self.registry.relative_paths[key] = (str(relative_path[0]), str(relative_path[1]))
        if key not in self.registry.specs:
            self.registry.specs[key] = None
            self.policies[key] = None
        return self.hot_swap(
            key,
            onnx_path,
            policy_json=policy_json,
            status=status,
            source=source,
        )

    def unregister_skill(self, skill_name: str) -> V3PolicySpec | None:
        """Unload a canonical skill or remove a dynamically registered custom skill."""
        key = _validate_skill_name(skill_name)
        prev = self.registry.unregister(key)
        if key in CANONICAL_V3_SKILLS:
            self.policies[key] = None
        else:
            self.policies.pop(key, None)
        if self._requested_skill == key:
            self._requested_skill = None
        self.events.append(
            {
                "tick": self.controller.tick_count,
                "event": "unregister_skill",
                "skill": key,
            }
        )
        return prev

    def hot_swap(
        self,
        skill_name: str,
        onnx_path: Path | str | None,
        *,
        policy_json: Path | str | None = None,
        status: str = "override",
        source: str = "hot_swap",
    ) -> V3PolicySpec | None:
        """Hot-swap any registered skill ONNX live without resetting proprio history."""
        key = _validate_skill_name(skill_name)
        if not self.registry.is_registered(key):
            if key in OPTIONAL_SKILL_RELATIVE_PATHS:
                self.registry.specs[key] = None
                self.policies[key] = None
            else:
                raise ValueError(
                    f"Unknown V3 policy slot {skill_name!r}; registered skills: {self.registered_skills}"
                )

        if onnx_path is None:
            self.policies[key] = None
            self.registry.specs[key] = None
            new_spec: V3PolicySpec | None = None
        else:
            new_spec = _build_v3_policy_spec(
                key,
                Path(onnx_path),
                policy_json=Path(policy_json) if policy_json is not None else None,
                source=source,
                status=status,
            )
            loaded = _LoadedV3Policy(
                new_spec,
                verify_receipt=self.verify_receipt,
                verify_quiet_beak=self.verify_quiet_beak,
            )
            self.policies[key] = loaded
            self.registry.specs[key] = new_spec

        if key == "locomotion":
            self.controller.set_phase_hz(self.walk_phase_hz)
        elif key == "run" and new_spec is None and self._gait_state in ("SPRINT_GATHER", "RUN", "RUN_DECEL", "STOP_BRAKE"):
            self._reset_gait_handoff(state="STAND_HOLD" if self._stand_hold_active else "STAND")

        if self.blend_ticks > 0 and self.last_routed_mode != "standup":
            if self.active_policy_slot == key or (
                key != "standup" and self.active_policy_slot == "neutral_hold"
            ):
                self.blend_remaining = self.blend_ticks

        self.events.append(
            {
                "tick": self.controller.tick_count,
                "event": "hot_swap",
                "skill": key,
                "onnx_path": str(new_spec.onnx_path) if new_spec is not None else None,
                "sha256": new_spec.sha256 if new_spec is not None else None,
            }
        )
        return new_spec

    def reload_if_changed(self) -> list[str]:
        """Hot-load any registered or optional skill ONNX whose canonical file newly landed or changed SHA-256."""
        swapped: list[str] = []
        candidates = list(self.registry.list_skills())
        for opt_skill in OPTIONAL_SKILL_RELATIVE_PATHS:
            if opt_skill not in candidates:
                candidates.append(opt_skill)
        for skill_name in candidates:
            candidate = self.registry.default_onnx_path(skill_name)
            if candidate is None or not candidate.is_file():
                continue
            current_spec = self.registry.specs.get(skill_name)
            cand_sha = digest(candidate)
            if current_spec is None or current_spec.sha256 != cand_sha:
                self.hot_swap(
                    skill_name,
                    candidate,
                    status="certified",
                    source=f"auto_reload:{candidate.name}",
                )
                swapped.append(skill_name)
        return swapped

    # -----------------------------------------------------------------------
    # Preemption, Emergency Hold, DerateLevel & Lease Watchdog (Sections 6.2 & 6.5)
    # -----------------------------------------------------------------------

    def _clear_omni_bridge(self) -> None:
        self._omni_bridge_active = False
        self._omni_bridge_ticks = 0
        self._omni_bridge_settle_ticks = 0
        self._omni_bvx_ema = 0.0
        self._omni_bvy_ema = 0.0

    def _clear_loco_to_omni_bridge(self) -> None:
        self._loco_to_omni_bridge_active = False
        self._loco_to_omni_bridge_ticks = 0
        self._loco_to_omni_bridge_settle_ticks = 0

    def _reset_gait_handoff(self, *, state: str = "STAND") -> None:
        self._gait_state = str(state)
        self._sprint_gather_ticks = 0
        self._sprint_run_ticks = 0
        self._run_stop_ticks = 0
        self._run_stop_settle_ticks = 0
        self._active_phase_hz = self.walk_phase_hz
        self._run_decel_cyclic_clock_active = False
        self._clear_omni_bridge()
        self._clear_loco_to_omni_bridge()
        self._omni_cmd_vx = 0.0
        self._omni_exit_walk_ramp_active = False
        self._omni_exit_walk_ramp_ticks = 0

    def _set_gait_state(self, new_state: str) -> None:
        if new_state != self._gait_state:
            prev = self._gait_state
            self._gait_state = new_state
            self.events.append(
                {
                    "tick": self.controller.tick_count,
                    "event": "gait_state_change",
                    "from": prev,
                    "to": new_state,
                }
            )

    def trigger_stand_hold(self) -> None:
        """Engage explicit STAND_HOLD (7) bilateral stand, strictly distinct from emergency STANDUP (F)."""
        if self.controller.standup_active:
            return
        self._stand_hold_active = True
        self._crouch_active = False
        self._requested_skill = None
        if self._goal_status == ActionGoalStatus.ACTIVE:
            self._goal_status = ActionGoalStatus.CANCELED
            self._active_goal_running = False
        if self._gait_state == "RUN" and self.has_run_policy:
            self._sprint_run_ticks = 0
            self._run_stop_ticks = 0
            self._run_stop_settle_ticks = 0
            self._set_gait_state("RUN_DECEL")
        elif self._gait_state != "RUN_DECEL":
            self._reset_gait_handoff(state="STAND_HOLD")
        self.events.append(
            {
                "tick": self.controller.tick_count,
                "event": "stand_hold_trigger",
            }
        )

    def clear_stand_hold(self) -> None:
        """Release explicit STAND_HOLD back to normal STAND/locomotion routing."""
        if not self._stand_hold_active:
            return
        self._stand_hold_active = False
        if self._gait_state == "STAND_HOLD":
            self._set_gait_state("STAND")
        self.events.append(
            {
                "tick": self.controller.tick_count,
                "event": "stand_hold_clear",
            }
        )

    def _resolve_gait_handoff(
        self,
        sensors: Mapping[str, Any],
        *,
        eff_vx: float,
        eff_vy: float,
        eff_vyaw: float,
        eff_mode: str | None,
        skill: str | None,
        sprint: bool,
        crouch: bool = False,
        stand_hold: bool = False,
    ) -> tuple[float, float, float, str | None, str | None, float]:
        """Execute V2 + run_v3_s5 WALK <-> RUN <-> RUN_DECEL handoff, STAND_HOLD, and crouch routing."""
        self._run_decel_cyclic_clock_active = False

        if self.controller.standup_active or eff_mode == "standup" or skill == "standup":
            self._stand_hold_active = False
            self._crouch_active = False
            self._reset_gait_handoff(state="STANDUP")
            return eff_vx, eff_vy, eff_vyaw, eff_mode, skill, self.walk_phase_hz

        if self._safe_hold_active or self._derate_level == DerateLevel.HOLD:
            self._stand_hold_active = False
            self._crouch_active = False
            self._reset_gait_handoff(state="STAND")
            return eff_vx, eff_vy, eff_vyaw, eff_mode, skill, self.walk_phase_hz

        wants_move = (eff_mode != "stand") and (
            abs(eff_vx) > 0.02 or abs(eff_vy) > 0.02 or abs(eff_vyaw) > 0.03
        )

        if stand_hold:
            if not self._stand_hold_active:
                self.trigger_stand_hold()
        elif self._stand_hold_active and (
            wants_move
            or sprint
            or crouch
            or (skill is not None and skill not in ("locomotion",))
        ):
            self.clear_stand_hold()

        if self._stand_hold_active and self._gait_state != "RUN_DECEL":
            self._set_gait_state("STAND_HOLD")
            return 0.0, 0.0, 0.0, "stand", "locomotion", self.walk_phase_hz

        # Direct non-locomotion skill overrides (pickup, jump, loco_manip, custom)
        if skill is not None and skill not in ("locomotion", "run"):
            self._reset_gait_handoff(state="WALK" if wants_move else "STAND")
            return eff_vx, eff_vy, eff_vyaw, eff_mode, skill, self._skill_phase_hz(skill)

        if self._requested_skill is not None and self._requested_skill not in ("locomotion", "run"):
            self._reset_gait_handoff(state="WALK" if wants_move else "STAND")
            return eff_vx, eff_vy, eff_vyaw, eff_mode, skill, self._skill_phase_hz(self._requested_skill)

        # Clean C crouch/sit routing: use loco_manip when loaded, else locomotion height command
        if (
            crouch
            and not sprint
            and skill is None
            and self._gait_state not in ("SPRINT_GATHER", "RUN", "RUN_DECEL", "STOP_BRAKE")
        ):
            self._clear_omni_bridge()
            crouch_slot = self.preferred_crouch_skill()
            self._set_gait_state("WALK" if wants_move else "STAND")
            return eff_vx, eff_vy, eff_vyaw, eff_mode, crouch_slot, self._skill_phase_hz(crouch_slot)

        qpos = np.asarray(sensors["qpos"], dtype=np.float64)
        qvel = np.asarray(sensors["qvel"], dtype=np.float64)
        _, qx, qy, _ = map(float, qpos[3:7])
        up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll_rate = float(qvel[3]) if qvel.size >= 4 else 0.0
        pitch_rate = float(qvel[4]) if qvel.size >= 5 else 0.0
        yaw_rate = float(qvel[5]) if qvel.size >= 6 else 0.0
        bvel_xy = body_frame_velocity_mps(qpos, qvel)
        bvx = float(bvel_xy[0])
        bvy = float(bvel_xy[1])
        com_height_m = float(sensors.get("com_height_m", float(qpos[2])))
        speed_xy = math.hypot(bvx, bvy)

        # Issue #4: terrain & instability guard with cooldown hysteresis to keep RUN on flat ground.
        extero_valid = float(sensors.get("extero_valid", 1.0))
        height_scan = sensors.get("height_scan")
        ts = distill_terrain_summary(height_scan, extero_valid)
        support_slope_deg, support_plane_rms_m = _local_support_plane_slope(
            height_scan,
            extero_valid,
        )
        terrain_unsafe = bool(
            ts.get("extero_valid", False)
            and (
                abs(float(ts.get("slope_deg", 0.0))) >= SPRINT_MAX_SLOPE_DEG
                or support_slope_deg >= SPRINT_MAX_SLOPE_DEG
                or float(ts.get("ahead_max_step_m", 0.0)) >= SPRINT_MAX_STEP_M
                or abs(float(ts.get("ahead_min_drop_m", 0.0))) >= SPRINT_MAX_DROP_M
                or support_plane_rms_m >= SPRINT_MAX_PLANE_RMS_M
            )
        )
        posture_unsafe = (
            up_z < SPRINT_MIN_UP_Z
            or abs(pitch_rate) > SPRINT_MAX_PITCH_RATE_RAD_S
            or abs(roll_rate) > SPRINT_MAX_ROLL_RATE_RAD_S
            or abs(bvy) > SPRINT_MAX_ABS_BVY_MPS
        )
        sprint_env_unsafe = terrain_unsafe or posture_unsafe
        if sprint_env_unsafe:
            self._sprint_fallback_cooldown_ticks = SPRINT_FALLBACK_COOLDOWN_TICKS
        else:
            self._sprint_fallback_cooldown_ticks = max(0, self._sprint_fallback_cooldown_ticks - 1)
        sprint_blocked = sprint_env_unsafe or (self._sprint_fallback_cooldown_ticks > 0)
        safe_walk_vx = min(eff_vx, SPRINT_FALLBACK_WALK_VX_MPS) if (sprint and sprint_blocked) else eff_vx

        if sprint:
            self._clear_omni_bridge()
            self._clear_loco_to_omni_bridge()
            self._omni_cmd_vx = 0.0
            self._omni_exit_walk_ramp_active = False
            self._omni_exit_walk_ramp_ticks = 0

        # Clean S reverse & Q/E lateral strafe routing: use loco_manip when loaded,
        # guarded by LOCO_TO_OMNI braking bridge, in-distribution combo clamp, and vx slew ramp.
        in_run_flow = self._gait_state in ("SPRINT_GATHER", "RUN", "RUN_DECEL", "STOP_BRAKE")
        omni_wanted = (
            wants_move
            and not sprint
            and skill is None
            and not in_run_flow
            and self.preferred_omni_skill(eff_vx, eff_vy) == "loco_manip"
        )
        if omni_wanted:
            self._clear_omni_bridge()
            self._omni_exit_walk_ramp_active = False
            self._omni_exit_walk_ramp_ticks = 0
            if (
                not self._loco_to_omni_bridge_active
                and self._prev_policy_slot != "loco_manip"
                and (
                    bvx > LOCO_TO_OMNI_TRIGGER_BVX_MPS
                    or (
                        self._prev_policy_slot == "locomotion"
                        and abs(pitch_rate) > LOCO_TO_OMNI_MAX_PITCH_RATE_RAD_S
                    )
                )
            ):
                self._loco_to_omni_bridge_active = True
                self._loco_to_omni_bridge_ticks = 0
                self._loco_to_omni_bridge_settle_ticks = 0
            if self._loco_to_omni_bridge_active:
                self._loco_to_omni_bridge_ticks += 1
                settled = (
                    bvx <= LOCO_TO_OMNI_MAX_BVX_MPS
                    and abs(bvy) <= LOCO_TO_OMNI_MAX_ABS_BVY_MPS
                    and up_z >= LOCO_TO_OMNI_UP_Z_MIN
                    and abs(pitch_rate) <= LOCO_TO_OMNI_MAX_PITCH_RATE_RAD_S
                )
                self._loco_to_omni_bridge_settle_ticks = (
                    self._loco_to_omni_bridge_settle_ticks + 1
                ) if settled else 0
                bridge_done = (self._loco_to_omni_bridge_ticks >= LOCO_TO_OMNI_MAX_TICKS) or (
                    self._loco_to_omni_bridge_ticks >= LOCO_TO_OMNI_MIN_TICKS
                    and self._loco_to_omni_bridge_settle_ticks >= LOCO_TO_OMNI_SETTLE_TICKS
                )
                if not bridge_done:
                    self._omni_cmd_vx = 0.0
                    self._set_gait_state("STAND")
                    return 0.0, 0.0, 0.0, "stand", "locomotion", self.walk_phase_hz
                self._clear_loco_to_omni_bridge()
                self._omni_cmd_vx = 0.0
            elif self._prev_policy_slot != "loco_manip":
                self._omni_cmd_vx = 0.0

            tgt_vx, tgt_vy, tgt_vyaw = _clamp_omni_command(eff_vx, eff_vy, eff_vyaw)
            if tgt_vx < OMNI_WBC_REVERSE_VX_THRESHOLD_MPS and bvx < -OMNI_REVERSE_GOV_START_MPS:
                excess = -bvx - OMNI_REVERSE_GOV_START_MPS
                tgt_vx = min(0.0, tgt_vx + excess * OMNI_REVERSE_GOV_GAIN)
            dvx = max(-OMNI_VX_SLEW_PER_TICK, min(OMNI_VX_SLEW_PER_TICK, tgt_vx - self._omni_cmd_vx))
            self._omni_cmd_vx += dvx

            self._omni_bvx_ema = (1.0 - OMNI_VEL_EMA_ALPHA) * self._omni_bvx_ema + OMNI_VEL_EMA_ALPHA * bvx
            self._omni_bvy_ema = (1.0 - OMNI_VEL_EMA_ALPHA) * self._omni_bvy_ema + OMNI_VEL_EMA_ALPHA * bvy
            self._set_gait_state("WALK")
            return self._omni_cmd_vx, tgt_vy, tgt_vyaw, eff_mode, "loco_manip", self._skill_phase_hz("loco_manip")
        self._clear_loco_to_omni_bridge()
        self._omni_cmd_vx = 0.0

        # Phase-immune momentum bridge when leaving loco_manip (S/Q/E) toward locomotion (W or stand)
        if self.has_loco_manip_policy and not sprint and not crouch and skill is None and not in_run_flow:
            if not self._omni_bridge_active and self._prev_policy_slot == "loco_manip":
                if (
                    bvx < OMNI_TO_LOCO_TRIGGER_BVX_MPS
                    or abs(bvy) > OMNI_TO_LOCO_TRIGGER_ABS_BVY_MPS
                    or self._omni_bvx_ema < OMNI_TO_LOCO_TRIGGER_BVX_MPS
                    or abs(self._omni_bvy_ema) > OMNI_TO_LOCO_TRIGGER_ABS_BVY_MPS
                    or com_height_m < OMNI_TO_LOCO_MIN_HEIGHT_M
                    or up_z < OMNI_TO_LOCO_UP_Z_MIN
                ):
                    self._omni_bridge_active = True
                    self._omni_bridge_ticks = 0
                    self._omni_bridge_settle_ticks = 0
            if self._omni_bridge_active:
                self._omni_bridge_ticks += 1
                self._omni_bvx_ema = (1.0 - OMNI_VEL_EMA_ALPHA) * self._omni_bvx_ema + OMNI_VEL_EMA_ALPHA * bvx
                self._omni_bvy_ema = (1.0 - OMNI_VEL_EMA_ALPHA) * self._omni_bvy_ema + OMNI_VEL_EMA_ALPHA * bvy
                min_bvx = (
                    OMNI_TO_LOCO_WALK_MIN_BVX_MPS
                    if (wants_move and eff_vx > 0.02)
                    else OMNI_TO_LOCO_STAND_MIN_BVX_MPS
                )
                settled = (
                    bvx >= min_bvx
                    and abs(bvy) <= OMNI_TO_LOCO_MAX_ABS_BVY_MPS
                    and up_z >= OMNI_TO_LOCO_UP_Z_MIN
                    and com_height_m >= OMNI_TO_LOCO_MIN_HEIGHT_M
                )
                self._omni_bridge_settle_ticks = (self._omni_bridge_settle_ticks + 1) if settled else 0
                bridge_done = (self._omni_bridge_ticks >= OMNI_TO_LOCO_MAX_TICKS) or (
                    self._omni_bridge_ticks >= OMNI_TO_LOCO_MIN_TICKS
                    and self._omni_bridge_settle_ticks >= OMNI_TO_LOCO_SETTLE_TICKS
                )
                if not bridge_done:
                    self._set_gait_state("STAND")
                    return 0.0, 0.0, 0.0, "stand", "loco_manip", self._skill_phase_hz("loco_manip")
                self._clear_omni_bridge()
                if wants_move and eff_vx > 0.02:
                    self._omni_exit_walk_ramp_active = True
                    self._omni_exit_walk_ramp_ticks = 0

        loco_vx = safe_walk_vx
        if self._omni_exit_walk_ramp_active:
            if wants_move and loco_vx > 0.02 and not sprint and not in_run_flow:
                self._omni_exit_walk_ramp_ticks += 1
                ramp_u = min(1.0, self._omni_exit_walk_ramp_ticks / float(OMNI_EXIT_WALK_RAMP_TICKS))
                loco_vx *= ramp_u
                if self._omni_exit_walk_ramp_ticks >= OMNI_EXIT_WALK_RAMP_TICKS:
                    self._omni_exit_walk_ramp_active = False
                    self._omni_exit_walk_ramp_ticks = 0
            else:
                self._omni_exit_walk_ramp_active = False
                self._omni_exit_walk_ramp_ticks = 0

        if not self.has_run_policy:
            if self._gait_state in ("SPRINT_GATHER", "RUN", "RUN_DECEL", "STOP_BRAKE", "STANDUP", "STAND_HOLD"):
                self._reset_gait_handoff(state="WALK" if wants_move else "STAND")
            else:
                self._set_gait_state("WALK" if wants_move else "STAND")
            hz = self.run_phase_hz if skill == "run" else self.walk_phase_hz
            return loco_vx, eff_vy, eff_vyaw, eff_mode, skill, hz

        if skill == "run" and (not sprint) and self._gait_state not in ("SPRINT_GATHER", "RUN", "RUN_DECEL", "STOP_BRAKE"):
            self._set_gait_state("RUN" if wants_move else "STAND")
            return eff_vx, eff_vy, eff_vyaw, eff_mode, "run", self.run_phase_hz

        wants_sprint = (
            bool(sprint)
            and (eff_mode != "stand")
            and (eff_vx > 0.02)
            and (self._derate_level == DerateLevel.NORMAL)
            and (not self._stand_hold_active)
            and (not sprint_blocked)
        )

        if self._gait_state in ("STANDUP", "STAND_HOLD"):
            self._reset_gait_handoff(state="STAND")

        # 1) STAND / WALK entry transitions
        if self._gait_state == "STAND":
            if wants_sprint:
                self._set_gait_state("RUN")
                self._sprint_run_ticks = 0
            elif wants_move:
                self._set_gait_state("WALK")
                return loco_vx, eff_vy, eff_vyaw, eff_mode, skill, self.walk_phase_hz
            else:
                return loco_vx, eff_vy, eff_vyaw, eff_mode, skill, self.walk_phase_hz
        elif self._gait_state == "WALK":
            if wants_sprint:
                self._set_gait_state("SPRINT_GATHER")
                self._sprint_gather_ticks = 0
            elif not wants_move:
                self._set_gait_state("STAND")
                return loco_vx, eff_vy, eff_vyaw, eff_mode, skill, self.walk_phase_hz
            else:
                return loco_vx, eff_vy, eff_vyaw, eff_mode, skill, self.walk_phase_hz

        # 2) SPRINT_GATHER: 22-28 ticks stand gather on walk actor before aerial run launch
        if self._gait_state == "SPRINT_GATHER":
            if not wants_sprint:
                self._sprint_gather_ticks = 0
                self._set_gait_state("WALK" if wants_move else "STAND")
                return loco_vx, eff_vy, eff_vyaw, eff_mode, skill, self.walk_phase_hz
            self._sprint_gather_ticks += 1
            gather_done = (self._sprint_gather_ticks >= SPRINT_GATHER_MAX_TICKS) or (
                self._sprint_gather_ticks >= SPRINT_GATHER_MIN_TICKS
                and up_z >= 0.98
                and abs(pitch_rate) < 0.65
            )
            if gather_done:
                self._sprint_gather_ticks = 0
                self._sprint_run_ticks = 0
                self._set_gait_state("RUN")
            else:
                return 0.0, 0.0, 0.0, "stand", "locomotion", self.walk_phase_hz

        # 3) RUN: 0.25 s vx ramp (0.40 -> target_vx), 1.85 Hz, vy=0, |vyaw| <= 0.25
        if self._gait_state == "RUN":
            if not wants_sprint:
                self._sprint_run_ticks = 0
                self._run_stop_ticks = 0
                self._run_stop_settle_ticks = 0
                self._set_gait_state("RUN_DECEL")
                self._run_decel_cyclic_clock_active = bool(speed_xy > RUN_DECEL_CYCLIC_SPEED_MPS)
                return 0.0, 0.0, 0.0, "stand", "run", self.run_phase_hz
            ramp_u = min(1.0, (self._sprint_run_ticks * V3_POLICY_DT) / SPRINT_VX_RAMP_S)
            run_vx_target = max(SPRINT_VX_MIN_MPS, min(SPRINT_VX_MAX_MPS, abs(eff_vx)))
            ramped_vx = SPRINT_VX_RAMP_START_MPS + (run_vx_target - SPRINT_VX_RAMP_START_MPS) * ramp_u
            clamped_vyaw = float(np.clip(eff_vyaw, -SPRINT_TURN_CLAMP_RAD_S, SPRINT_TURN_CLAMP_RAD_S))
            self._sprint_run_ticks += 1
            return ramped_vx, 0.0, clamped_vyaw, "locomotion", "run", self.run_phase_hz

        # 4) RUN_DECEL: cyclic-clock braking while speed_xy > 0.15 m/s + smooth WALK handoff when W held & bvx < 0.48
        if self._gait_state in ("RUN_DECEL", "STOP_BRAKE"):
            self._run_stop_ticks += 1
            normal_to_walk = (
                self._run_stop_ticks >= RUN_TO_WALK_MIN_TICKS
                and bvx < RUN_TO_WALK_HANDOFF_BVX_MPS
                and abs(yaw_rate) <= RUN_TO_WALK_YAW_RATE_MAX_RAD_S
                and up_z >= RUN_TO_WALK_UP_Z_MIN
            )
            fallback_to_walk = (
                self._sprint_fallback_cooldown_ticks > 0
                and self._run_stop_ticks >= SPRINT_FALLBACK_DECEL_MIN_TICKS
                and bvx < SPRINT_FALLBACK_DECEL_MAX_BVX_MPS
                and up_z >= SPRINT_FALLBACK_DECEL_MIN_UP_Z
            )
            if (
                wants_move
                and eff_vx > 0.02
                and (not wants_sprint)
                and (not self._stand_hold_active)
                and (not crouch)
                and (normal_to_walk or fallback_to_walk)
            ):
                self._run_stop_ticks = 0
                self._run_stop_settle_ticks = 0
                self._set_gait_state("WALK")
                return safe_walk_vx, eff_vy, eff_vyaw, eff_mode, "locomotion", self.walk_phase_hz

            settled_now = (
                speed_xy <= RUN_STOP_SPEED_MAX_MPS
                and abs(yaw_rate) <= RUN_STOP_YAW_RATE_MAX_RAD_S
                and up_z >= RUN_STOP_UP_Z_MIN
            )
            if settled_now:
                self._run_stop_settle_ticks += 1
            else:
                self._run_stop_settle_ticks = 0

            brake_done = (self._run_stop_ticks >= RUN_STOP_MAX_TICKS) or (
                self._run_stop_ticks >= RUN_STOP_MIN_TICKS
                and self._run_stop_settle_ticks >= RUN_STOP_SETTLE_TICKS
            )
            if brake_done:
                self._run_stop_ticks = 0
                self._run_stop_settle_ticks = 0
                if self._stand_hold_active:
                    self._set_gait_state("STAND_HOLD")
                    return 0.0, 0.0, 0.0, "stand", "locomotion", self.walk_phase_hz
                if wants_sprint:
                    self._sprint_run_ticks = 1
                    self._set_gait_state("RUN")
                    clamped_vyaw = float(np.clip(eff_vyaw, -SPRINT_TURN_CLAMP_RAD_S, SPRINT_TURN_CLAMP_RAD_S))
                    return SPRINT_VX_RAMP_START_MPS, 0.0, clamped_vyaw, "locomotion", "run", self.run_phase_hz
                if wants_move:
                    self._set_gait_state("WALK")
                    next_slot = self.preferred_omni_skill(eff_vx, eff_vy) if skill is None else skill
                    if next_slot == "loco_manip":
                        self._omni_cmd_vx = 0.0
                        tgt_vx, tgt_vy, tgt_vyaw = _clamp_omni_command(eff_vx, eff_vy, eff_vyaw)
                        dvx = max(-OMNI_VX_SLEW_PER_TICK, min(OMNI_VX_SLEW_PER_TICK, tgt_vx - self._omni_cmd_vx))
                        self._omni_cmd_vx += dvx
                        return self._omni_cmd_vx, tgt_vy, tgt_vyaw, eff_mode, next_slot, self._skill_phase_hz(next_slot)
                    return safe_walk_vx, eff_vy, eff_vyaw, eff_mode, next_slot, self._skill_phase_hz(next_slot)
                self._set_gait_state("STAND")
                return 0.0, 0.0, 0.0, "stand", "locomotion", self.walk_phase_hz

            self._run_decel_cyclic_clock_active = bool(speed_xy > RUN_DECEL_CYCLIC_SPEED_MPS)
            return 0.0, 0.0, 0.0, "stand", "run", self.run_phase_hz

        return loco_vx, eff_vy, eff_vyaw, eff_mode, skill, self.walk_phase_hz

    def _clear_stuck_window(self) -> None:
        self._stuck_up_z_window.clear()
        self._stuck_com_h_window.clear()

    def _reset_standup_supervisor_state(self, *, reset_retries: bool) -> None:
        self._standup_settled_ticks = 0
        self._standup_attempt_ticks = 0
        self._standup_unfold_active = False
        self._standup_unfold_ticks = 0
        self._standup_unfold_targets = np.zeros(6, dtype=np.float32)
        self._standup_in_calm_hold = False
        self._unstick_ticks_remaining = 0
        self._unstick_reflex_active_this_tick = False
        self._clear_stuck_window()
        if reset_retries:
            self._standup_retry_count = 0
            self._unstick_roll_sign = 1.0

    def _clamp_to_joint_rom(self, targets: np.ndarray) -> np.ndarray:
        arr = np.asarray(targets, dtype=np.float32).copy()
        nonfinite = ~np.isfinite(arr)
        if np.any(nonfinite):
            arr[nonfinite] = self._neutral[nonfinite]
        arr = np.clip(arr, self._cmd_lo, self._cmd_hi)
        arr = np.clip(arr, self._hard_lo, self._hard_hi).astype(np.float32)
        arr[V3_BEAK_AXIS] = 0.0
        return arr

    @staticmethod
    def _has_foot_contact(sensors: Mapping[str, Any]) -> bool:
        if "left_sole_force_n" in sensors or "right_sole_force_n" in sensors:
            lf = float(sensors.get("left_sole_force_n", 0.0))
            rf = float(sensors.get("right_sole_force_n", 0.0))
            return (
                (math.isfinite(lf) and lf > STANDUP_EXIT_FOOT_FORCE_THRESHOLD_N)
                or (math.isfinite(rf) and rf > STANDUP_EXIT_FOOT_FORCE_THRESHOLD_N)
            )
        if "foot_load" in sensors:
            fl = np.asarray(sensors["foot_load"], dtype=np.float32).reshape(-1)
            if fl.size >= 2:
                return (
                    (math.isfinite(float(fl[0])) and float(fl[0]) > STANDUP_EXIT_FOOT_FORCE_THRESHOLD_N)
                    or (math.isfinite(float(fl[1])) and float(fl[1]) > STANDUP_EXIT_FOOT_FORCE_THRESHOLD_N)
                )
        fc = np.asarray(sensors.get("foot_contact", (1.0, 1.0)), dtype=np.float32).reshape(-1)
        if fc.size >= 2:
            return bool(float(fc[0]) > 0.5 or float(fc[1]) > 0.5)
        return False

    def _update_standup_supervisor_pre_step(
        self,
        sensors: Mapping[str, Any],
        *,
        mode_override: str | None,
        requested_skill: str | None = None,
        motion_requested: bool = False,
    ) -> None:
        qpos = np.asarray(sensors["qpos"], dtype=np.float64)
        qvel = np.asarray(sensors["qvel"], dtype=np.float64)
        _, qx, qy, _ = map(float, qpos[3:7])
        up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        com_h = float(sensors.get("com_height_m", self.safety.nominal_com_height_m))
        speed_xy = math.hypot(float(qvel[0]), float(qvel[1])) if qvel.size >= 2 else 0.0
        eff_req_skill = requested_skill if requested_skill is not None else self._requested_skill
        will_handoff_to_other_skill = (mode_override != "standup") and (eff_req_skill != "standup")
        extero_valid = float(sensors.get("extero_valid", 1.0))
        support_slope_deg, support_plane_rms_m = _local_support_plane_slope(
            sensors.get("height_scan"),
            extero_valid,
        )
        steep_slope_static_hold = (
            (not motion_requested)
            and (support_slope_deg >= STANDUP_STEEP_SLOPE_HOLD_DEG)
            and (support_plane_rms_m <= STANDUP_STEEP_SLOPE_MAX_PLANE_RMS_M)
        )

        if motion_requested:
            self._standup_hold_until_motion = False
        if not self._standup_active:
            self._ticks_since_standup_exit += 1

        # Auto-StandUp latch (exact parity with Rust v3_policy.rs).
        if (
            self._auto_standup_enabled
            and (not self._standup_active)
            and mode_override != "standup"
        ):
            if up_z < self.safety.auto_standup_up_z_threshold:
                self._fall_ticks += 1
                if self._fall_ticks >= self.safety.auto_standup_trigger_ticks:
                    reactive_refall = (
                        self._ticks_since_standup_exit <= STANDUP_REACTIVE_REFALL_WINDOW_TICKS
                        and (not motion_requested)
                    )
                    self._standup_active = True
                    self._reset_standup_supervisor_state(reset_retries=True)
                    if reactive_refall:
                        self._standup_hold_until_motion = True
                    self._stand_hold_active = False
                    self._crouch_active = False
                    self._reset_gait_handoff(state="STANDUP")
                    c = self.controller
                    c.standup_risen = False
                    c.standup_init_z = float(qpos[2])
                    c.hb_high_streak = 0
                    c.hb_unloaded_after_rise = False
                    c.hb_low_streak = 0
            else:
                self._fall_ticks = 0

        static_standup_hold = (not motion_requested) and (
            self._standup_hold_until_motion or steep_slope_static_hold
        )

        # Stricter StandUp exit gate + Closed-Loop Stuck-Recovery Reflex Supervisor.
        if self._standup_active:
            if self._unstick_ticks_remaining == 0:
                up_ok = up_z >= self.safety.standup_recovery_up_z
                com_ok = math.isfinite(com_h) and com_h >= STANDUP_EXIT_MIN_COM_HEIGHT_M
                foot_ok = (not self._require_foot_contact_for_standup_exit) or self._has_foot_contact(sensors)
                speed_ok = math.isfinite(speed_xy) and speed_xy <= STANDUP_EXIT_MAX_SPEED_XY_MPS
                unfold_up_floor = max(0.82, float(self.safety.standup_recovery_up_z) - 0.07)
                unfold_stable = (up_z >= unfold_up_floor) and com_ok and foot_ok
                upper_q = np.asarray(qpos[7:12], dtype=np.float64) if qpos.size >= 12 else np.zeros(5, dtype=np.float64)
                max_upper_q = float(np.max(np.abs(upper_q[np.isfinite(upper_q)]))) if np.any(np.isfinite(upper_q)) else 0.0
                last_u = np.asarray(self.controller.last_targets[:5], dtype=np.float64)
                max_last_u_cmd = float(np.max(np.abs(last_u[np.isfinite(last_u)]))) if np.any(np.isfinite(last_u)) else 0.0
                upper_already_neutral = (
                    max_upper_q <= STANDUP_EXIT_MAX_UPPER_RAD
                    and max_last_u_cmd <= STANDUP_UNFOLD_CMD_DONE_RAD
                )

                if self._standup_unfold_active:
                    self._standup_in_calm_hold = False
                    if (not will_handoff_to_other_skill) or (not unfold_stable):
                        self._standup_unfold_active = False
                        self._standup_unfold_ticks = 0
                        self._standup_unfold_targets = np.zeros(6, dtype=np.float32)
                        self._standup_settled_ticks = 0
                    else:
                        for i in range(5):
                            cur = float(self._standup_unfold_targets[i])
                            nxt = cur - max(-STANDUP_UNFOLD_RATE_RAD, min(STANDUP_UNFOLD_RATE_RAD, cur))
                            nxt = max(float(self._cmd_lo[i]), min(float(self._cmd_hi[i]), nxt))
                            nxt = max(float(self._hard_lo[i]), min(float(self._hard_hi[i]), nxt))
                            self._standup_unfold_targets[i] = np.float32(nxt)
                        self._standup_unfold_targets[V3_BEAK_AXIS] = np.float32(0.0)
                        self._standup_unfold_ticks += 1
                        max_u_cmd = float(np.max(np.abs(self._standup_unfold_targets[:5])))
                        if max_u_cmd <= STANDUP_UNFOLD_CMD_DONE_RAD and (
                            max_upper_q <= STANDUP_EXIT_MAX_UPPER_RAD
                            or self._standup_unfold_ticks >= STANDUP_UNFOLD_MAX_TICKS
                        ):
                            self._standup_active = False
                            self._fall_ticks = 0
                            self._ticks_since_standup_exit = 0
                            self._reset_standup_supervisor_state(reset_retries=True)
                            self.controller.history = None
                elif up_ok and com_ok and foot_ok and speed_ok:
                    unfold_start_ticks = min(STANDUP_UNFOLD_START_TICKS, int(self.safety.standup_settle_ticks))
                    if will_handoff_to_other_skill and static_standup_hold:
                        hold_cap = max(0, unfold_start_ticks - 1)
                        self._standup_settled_ticks = min(self._standup_settled_ticks + 1, hold_cap)
                        if self._standup_settled_ticks >= hold_cap:
                            self._standup_in_calm_hold = True
                    else:
                        self._standup_in_calm_hold = False
                        self._standup_settled_ticks += 1
                        if will_handoff_to_other_skill:
                            if upper_already_neutral:
                                if self._standup_settled_ticks >= self.safety.standup_settle_ticks:
                                    self._standup_active = False
                                    self._fall_ticks = 0
                                    self._ticks_since_standup_exit = 0
                                    self._reset_standup_supervisor_state(reset_retries=True)
                                    self.controller.history = None
                            elif self._standup_settled_ticks >= unfold_start_ticks:
                                clamped = self._clamp_to_joint_rom(self.controller.last_targets)
                                self._standup_unfold_targets = clamped[:6].astype(np.float32).copy()
                                for i in range(5):
                                    cur = float(self._standup_unfold_targets[i])
                                    nxt = cur - max(-STANDUP_UNFOLD_RATE_RAD, min(STANDUP_UNFOLD_RATE_RAD, cur))
                                    nxt = max(float(self._cmd_lo[i]), min(float(self._cmd_hi[i]), nxt))
                                    nxt = max(float(self._hard_lo[i]), min(float(self._hard_hi[i]), nxt))
                                    self._standup_unfold_targets[i] = np.float32(nxt)
                                self._standup_unfold_targets[V3_BEAK_AXIS] = np.float32(0.0)
                                self._standup_unfold_active = True
                                self._standup_unfold_ticks = 1
                                max_u_cmd = float(np.max(np.abs(self._standup_unfold_targets[:5])))
                                if (
                                    max_u_cmd <= STANDUP_UNFOLD_CMD_DONE_RAD
                                    and max_upper_q <= STANDUP_EXIT_MAX_UPPER_RAD
                                ):
                                    self._standup_active = False
                                    self._fall_ticks = 0
                                    self._ticks_since_standup_exit = 0
                                    self._reset_standup_supervisor_state(reset_retries=True)
                                    self.controller.history = None
                        elif self._standup_settled_ticks >= self.safety.standup_settle_ticks:
                            self._standup_active = False
                            self._fall_ticks = 0
                            self._ticks_since_standup_exit = 0
                            self._reset_standup_supervisor_state(reset_retries=True)
                else:
                    if up_z < 0.85 or (not com_ok):
                        self._standup_in_calm_hold = False
                    self._standup_settled_ticks = 0

                holding_static_upright = (
                    (up_ok and com_ok and foot_ok and speed_ok and static_standup_hold)
                    or (self._standup_in_calm_hold and up_z >= 0.85 and com_ok and static_standup_hold)
                )
                if (
                    self._standup_active
                    and (not self._standup_unfold_active)
                    and (not holding_static_upright)
                ):
                    self._standup_attempt_ticks += 1
                    self._stuck_up_z_window.append(float(up_z))
                    self._stuck_com_h_window.append(float(com_h) if math.isfinite(com_h) else 0.0)

                    if (
                        self._standup_attempt_ticks >= STUCK_TRIGGER_ATTEMPT_TICKS
                        and len(self._stuck_up_z_window) >= STUCK_WINDOW_TICKS
                        and len(self._stuck_com_h_window) >= STUCK_WINDOW_TICKS
                    ):
                        max_up = max(self._stuck_up_z_window)
                        min_up = min(self._stuck_up_z_window)
                        up_span = max_up - min_up
                        ch_span = max(self._stuck_com_h_window) - min(self._stuck_com_h_window)
                        fast_stagnation_stuck = (
                            up_z < STUCK_TRIGGER_MAX_UP_Z
                            and up_span < STUCK_TRIGGER_MAX_UP_Z_SPAN
                            and ch_span < STUCK_TRIGGER_MAX_COM_H_SPAN_M
                        )
                        hard_timeout_stuck = (
                            self._standup_attempt_ticks >= STUCK_HARD_TIMEOUT_TICKS
                            and max_up < STUCK_HARD_MAX_UP_Z
                        )
                        wedged_stagnation_stuck = (
                            self._standup_attempt_ticks >= STUCK_WEDGED_ATTEMPT_TICKS
                            and ((not up_ok) or (not com_ok) or (not foot_ok))
                            and up_span < STUCK_WEDGED_MAX_UP_Z_SPAN
                            and ch_span < STUCK_WEDGED_MAX_COM_H_SPAN_M
                        )
                        if fast_stagnation_stuck or hard_timeout_stuck or wedged_stagnation_stuck:
                            self._unstick_ticks_remaining = UNSTICK_REFLEX_TICKS
                            self._standup_settled_ticks = 0
                            self._unstick_start_targets = self._clamp_to_joint_rom(
                                self.controller.last_targets
                            )
            else:
                self._standup_settled_ticks = 0

        self._unstick_reflex_active_this_tick = bool(
            self._standup_active and self._unstick_ticks_remaining > 0
        )
        c = self.controller
        c.standup_active = self._standup_active
        c.standup_settled_ticks = self._standup_settled_ticks
        c.fall_ticks = self._fall_ticks

    def _compute_unstick_reflex_targets(self) -> np.ndarray:
        """Exact 1:1 parity with Rust `GooseDualPolicyController::compute_unstick_reflex_targets`."""
        k = max(0, UNSTICK_REFLEX_TICKS - self._unstick_ticks_remaining)
        roll_sign = 1.0 if self._unstick_roll_sign >= 0.0 else -1.0

        p1_r_hr = float(np.clip(0.45 * roll_sign, -0.18, 0.35))
        p1_l_hr = float(np.clip(0.45 * roll_sign, -0.35, 0.18))
        phase1 = np.array(
            [
                0.0, -0.35, -0.20, -0.35, 0.0, 0.0,
                0.0, p1_r_hr, -0.35, 0.55, -0.25, 0.0,
                0.0, p1_l_hr, 0.35, -0.55, 0.25, 0.0,
            ],
            dtype=np.float32,
        )
        if roll_sign >= 0.0:
            phase2 = np.array(
                [
                    0.0, -0.35, -0.20, -0.35, 0.0, 0.0,
                    0.15, 0.35, -1.25, 1.35, -0.45, 0.25,
                    0.35, 0.18, 0.05, -0.15, 0.10, 0.25,
                ],
                dtype=np.float32,
            )
        else:
            phase2 = np.array(
                [
                    0.0, -0.35, -0.20, -0.35, 0.0, 0.0,
                    -0.35, -0.18, -0.05, 0.15, -0.10, -0.25,
                    -0.15, -0.35, 1.25, -1.35, 0.45, -0.25,
                ],
                dtype=np.float32,
            )

        if k == UNSTICK_PHASE1_TICKS:
            self._unstick_phase2_start_targets = self._clamp_to_joint_rom(
                self.controller.last_targets
            )

        if k < UNSTICK_PHASE1_TICKS:
            start_pose = self._unstick_start_targets
            goal_pose = phase1
            phase_step = k
        else:
            start_pose = self._unstick_phase2_start_targets
            goal_pose = phase2
            phase_step = k - UNSTICK_PHASE1_TICKS

        frac = min(1.0, max(0.0, (phase_step + 1) / float(UNSTICK_PHASE1_TICKS)))
        alpha = np.float32(0.5 * (1.0 - math.cos(math.pi * frac)))
        desired = start_pose + alpha * (goal_pose - start_pose)

        slew_lim = max(0.02, float(self.safety.max_target_delta_rad))
        last = np.asarray(self.controller.last_targets, dtype=np.float32)
        step = np.clip(desired - last, -slew_lim, slew_lim)
        out = last + step
        out = np.clip(out, self._cmd_lo, self._cmd_hi)
        out = np.clip(out, self._hard_lo, self._hard_hi).astype(np.float32)
        out[V3_BEAK_AXIS] = 0.0
        return out

    def _finish_standup_supervisor_post_step(self, tel: V3Telemetry) -> None:
        if self._unstick_reflex_active_this_tick:
            self._unstick_ticks_remaining = max(0, self._unstick_ticks_remaining - 1)
            if self._unstick_ticks_remaining == 0:
                # On reflex exit (1 -> 0): clear 4x64 proprio history, reset attempt timer &
                # stuck rolling window, increment retry counter, and flip lateral roll sign.
                self.controller.history = None
                self._standup_attempt_ticks = 0
                self._clear_stuck_window()
                self._standup_retry_count += 1
                self._unstick_roll_sign = -self._unstick_roll_sign

        c = self.controller
        c.standup_active = self._standup_active
        c.standup_settled_ticks = self._standup_settled_ticks
        c.fall_ticks = self._fall_ticks
        tel.auto_standup_active = bool(self._standup_active)
        tel.fallen = bool(self._fall_ticks >= self.safety.auto_standup_trigger_ticks)

    def trigger_standup(self) -> None:
        """Engage latched StandUp recovery mode; strictly preempts any active goal, stand-hold, or sprint."""
        self._stand_hold_active = False
        self._crouch_active = False
        self._run_decel_cyclic_clock_active = False
        was_active = self._standup_active
        self._standup_active = True
        self._reset_standup_supervisor_state(reset_retries=False)
        c = self.controller
        c.standup_active = True
        c.standup_settled_ticks = 0
        c.standup_risen = False
        c.standup_init_z = None
        c.hb_high_streak = 0
        c.hb_low_streak = 0
        c.hb_unloaded_after_rise = False
        if not was_active:
            self.events.append(
                {
                    "tick": c.tick_count,
                    "event": "manual_standup_trigger",
                }
            )
        self._reset_gait_handoff(state="STANDUP")
        self._preempt_active_goal_by_standup()

    def _preempt_active_goal_by_standup(self) -> None:
        if (
            self._goal_status == ActionGoalStatus.ACTIVE
            and self._active_goal is not None
            and self._active_goal.skill != "standup"
        ):
            self._goal_status = ActionGoalStatus.PREEMPTED_BY_STANDUP
            self._active_goal_running = False
            self._requested_skill = None
            self.events.append(
                {
                    "tick": self.controller.tick_count,
                    "event": "goal_preempted_by_standup",
                    "goal_id": self._goal_id,
                    "preempted_skill": self._active_goal.skill,
                }
            )

    def set_derate_level(
        self,
        level: DerateLevel | str | float,
        *,
        reason: str | None = None,
    ) -> DerateLevel:
        """Dynamically set runtime DerateLevel (`NORMAL`, `CAUTIOUS`, `CRAWL`, `HOLD`)."""
        parsed = DerateLevel.from_any(level)
        if parsed == DerateLevel.HOLD:
            self.cancel_and_hold(reason or "derate_hold")
            return self._derate_level
        if self._safe_hold_active:
            raise RuntimeError(
                "Runner is locked in SAFE_HOLD; call clear_hold() before restoring derate_level"
            )
        prev = self._derate_level
        self._derate_level = parsed
        self.events.append(
            {
                "tick": self.controller.tick_count,
                "event": "derate_level_change",
                "from": prev.value,
                "to": parsed.value,
            }
        )
        return self._derate_level

    def cancel_and_hold(self, reason: str) -> ActionGoalFeedback:
        """First-class emergency preemption: decelerate safely to stand and lock SAFE_HOLD."""
        clean_reason = str(reason).strip() or "manual_hold"
        self._safe_hold_active = True
        self._stand_hold_active = False
        self._crouch_active = False
        self._run_decel_cyclic_clock_active = False
        self._hold_reason = clean_reason
        self._derate_level = DerateLevel.HOLD
        self._active_goal_running = False
        self._goal_status = ActionGoalStatus.SAFE_HOLD
        self._requested_skill = None
        self._reset_gait_handoff(state="STAND")
        if self.blend_ticks > 0 and self.last_routed_mode != "standup":
            self.blend_remaining = max(self.blend_remaining, self.blend_ticks)
        self.events.append(
            {
                "tick": self.controller.tick_count,
                "event": "cancel_and_hold",
                "goal_id": self._goal_id,
                "reason": clean_reason,
            }
        )
        return self.get_feedback()

    def clear_hold(
        self,
        *,
        derate_level: DerateLevel | str = DerateLevel.NORMAL,
        sim_time_s: float | None = None,
    ) -> ActionGoalFeedback:
        """Explicitly unlock SAFE_HOLD and restore operational derate_level."""
        restored = DerateLevel.from_any(derate_level)
        if restored == DerateLevel.HOLD:
            raise ValueError("clear_hold() requires a non-HOLD derate_level")
        self._safe_hold_active = False
        self._hold_reason = None
        self._derate_level = restored
        if self._goal_status == ActionGoalStatus.SAFE_HOLD:
            self._goal_status = ActionGoalStatus.IDLE
            self._active_goal = None
            self._active_goal_running = False
            self._goal_id = None
            self._goal_elapsed_s = 0.0
            self._goal_remaining_xy_m = 0.0
            self._goal_remaining_yaw_rad = 0.0
            self._goal_anchor_pose = None
            self._pickup_phase = None
        self.renew_cmd_lease(sim_time_s=sim_time_s)
        self.events.append(
            {
                "tick": self.controller.tick_count,
                "event": "clear_hold",
                "derate_level": restored.value,
            }
        )
        return self.get_feedback()

    def renew_cmd_lease(self, sim_time_s: float | None = None) -> float:
        """Refresh the upper-layer command lease watchdog (heartbeat from System 1.5 / 2)."""
        self._lease_armed = True
        self._lease_elapsed_s = 0.0
        self._last_lease_sim_time_s = (
            float(sim_time_s) if sim_time_s is not None else float(self.last_sim_time_s)
        )
        return self.lease_remaining_s

    heartbeat = renew_cmd_lease

    def check_cmd_lease(self, sim_time_s: float | None = None) -> bool:
        """Evaluate lease expiration at ``sim_time_s``; returns True if SAFE_HOLD was triggered."""
        if self.cmd_lease_timeout_s is None or not self._lease_armed:
            return False
        now_s = float(sim_time_s) if sim_time_s is not None else float(self.last_sim_time_s)
        if self._last_lease_sim_time_s is not None and now_s > self._last_lease_sim_time_s:
            elapsed = max(self._lease_elapsed_s, now_s - self._last_lease_sim_time_s)
        else:
            elapsed = self._lease_elapsed_s
        self._lease_elapsed_s = elapsed
        if elapsed > self.cmd_lease_timeout_s + 1e-9:
            if not self._safe_hold_active:
                self.cancel_and_hold("cmd_lease_expired")
            return True
        return False

    def _process_lease_before_step(
        self,
        sim_time_s: float,
        *,
        refresh_lease: bool,
        cmd_sim_time_s: float | None = None,
    ) -> bool:
        if self.cmd_lease_timeout_s is None:
            return False
        if cmd_sim_time_s is not None:
            age = max(0.0, float(sim_time_s) - float(cmd_sim_time_s))
            self._lease_armed = True
            self._lease_elapsed_s = age
            self._last_lease_sim_time_s = float(cmd_sim_time_s)
            if age > self.cmd_lease_timeout_s + 1e-9:
                if not self._safe_hold_active:
                    self.cancel_and_hold("cmd_lease_expired")
                return True
            return False
        if refresh_lease:
            self._lease_armed = True
            self._lease_elapsed_s = 0.0
            self._last_lease_sim_time_s = float(sim_time_s)
            return False
        if not self._lease_armed:
            return False

        if self._last_step_sim_time_s is not None and float(sim_time_s) > self._last_step_sim_time_s + 1e-9:
            dt = float(sim_time_s) - self._last_step_sim_time_s
        elif (
            self._last_lease_sim_time_s is not None
            and float(sim_time_s) > self._last_lease_sim_time_s + self._lease_elapsed_s + 1e-9
        ):
            dt = (float(sim_time_s) - self._last_lease_sim_time_s) - self._lease_elapsed_s
        else:
            dt = V3_POLICY_DT
        self._lease_elapsed_s += dt
        if self._lease_elapsed_s > self.cmd_lease_timeout_s + 1e-9:
            if not self._safe_hold_active:
                self.cancel_and_hold("cmd_lease_expired")
            return True
        return False

    # -----------------------------------------------------------------------
    # ROS 2 Action-Compatible Async ActionGoal Shell (Section 6.3)
    # -----------------------------------------------------------------------

    def send_goal(
        self,
        goal: ActionGoal | Mapping[str, Any] | None = None,
        *,
        skill: str | None = None,
        goal_id: str | None = None,
        dx_local: float = 0.0,
        dy_local: float = 0.0,
        dyaw_local: float = 0.0,
        target_world_xy: tuple[float, float] | None = None,
        target_world_yaw: float | None = None,
        target_com_height: float | None = None,
        upper_6dof: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        reserved_jump: float = 0.0,
        target_torso_pitch_rad: float | None = None,
        pickup_goal: PickupGoal | None = None,
        beak_ee_goal: BeakEEGoal | None = None,
        timeout_s: float | None = None,
        sim_time_s: float | None = None,
    ) -> ActionGoalFeedback:
        """Accept a ROS 2 Action-compatible goal and begin async execution."""
        if self._safe_hold_active:
            raise RuntimeError(
                f"Cannot accept new goal while locked in SAFE_HOLD (reason={self._hold_reason!r}); call clear_hold() first"
            )

        if isinstance(goal, ActionGoal):
            resolved_goal = goal
        elif isinstance(goal, Mapping):
            pg = goal.get("pickup_goal")
            if isinstance(pg, Mapping):
                pg = PickupGoal(**pg)
            bg = goal.get("beak_ee_goal")
            if isinstance(bg, Mapping):
                bg = BeakEEGoal(**bg)
            resolved_goal = ActionGoal(
                skill=str(goal.get("skill", "locomotion")),
                goal_id=goal.get("goal_id"),
                dx_local=float(goal.get("dx_local", 0.0)),
                dy_local=float(goal.get("dy_local", 0.0)),
                dyaw_local=float(goal.get("dyaw_local", 0.0)),
                target_world_xy=goal.get("target_world_xy"),
                target_world_yaw=goal.get("target_world_yaw"),
                target_com_height=goal.get("target_com_height"),
                upper_6dof=tuple(goal.get("upper_6dof", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))),
                reserved_jump=float(goal.get("reserved_jump", 0.0)),
                pickup_goal=pg,
                timeout_s=goal.get("timeout_s"),
                metadata=dict(goal.get("metadata", {})),
                beak_ee_goal=bg,
                target_torso_pitch_rad=goal.get("target_torso_pitch_rad"),
            )
        else:
            default_skill = (
                "pickup"
                if pickup_goal is not None
                else ("loco_manip" if beak_ee_goal is not None else "locomotion")
            )
            resolved_goal = ActionGoal(
                skill=skill if skill is not None else default_skill,
                goal_id=goal_id,
                dx_local=dx_local,
                dy_local=dy_local,
                dyaw_local=dyaw_local,
                target_world_xy=target_world_xy,
                target_world_yaw=target_world_yaw,
                target_com_height=target_com_height,
                upper_6dof=tuple(float(v) for v in upper_6dof),
                reserved_jump=reserved_jump,
                pickup_goal=pickup_goal,
                timeout_s=timeout_s,
                beak_ee_goal=beak_ee_goal,
                target_torso_pitch_rad=target_torso_pitch_rad,
            )

        if not self.registry.is_registered(resolved_goal.skill) and resolved_goal.skill not in OPTIONAL_SKILL_RELATIVE_PATHS:
            raise ValueError(
                f"Unknown skill {resolved_goal.skill!r} in ActionGoal; registered: {self.registered_skills}"
            )

        self._goal_counter += 1
        assigned_id = resolved_goal.goal_id or f"goal-{self._goal_counter:04d}"
        self._active_goal = resolved_goal
        self._goal_id = assigned_id
        self._goal_elapsed_s = 0.0
        self._goal_anchor_pose = None
        self._hold_reason = None

        if resolved_goal.skill == "pickup":
            self._pickup_adapter.reset()
            self._pickup_phase = PickupPhase.APPROACHING
            if resolved_goal.pickup_goal is not None:
                px, py, _, pyaw = resolved_goal.pickup_goal.target_xyz_yaw
                self._goal_remaining_xy_m = math.hypot(px, py)
                self._goal_remaining_yaw_rad = _wrap_angle_rad(pyaw)
            else:
                self._goal_remaining_xy_m = math.hypot(resolved_goal.dx_local, resolved_goal.dy_local)
                self._goal_remaining_yaw_rad = _wrap_angle_rad(resolved_goal.dyaw_local)
        else:
            self._pickup_phase = None
            self._goal_remaining_xy_m = math.hypot(resolved_goal.dx_local, resolved_goal.dy_local)
            self._goal_remaining_yaw_rad = _wrap_angle_rad(resolved_goal.dyaw_local)

        self.renew_cmd_lease(sim_time_s=sim_time_s)

        if self.controller.standup_active and resolved_goal.skill != "standup":
            self._goal_status = ActionGoalStatus.PREEMPTED_BY_STANDUP
            self._active_goal_running = False
            self._requested_skill = None
        else:
            self._goal_status = ActionGoalStatus.ACTIVE
            self._active_goal_running = True
            self._requested_skill = resolved_goal.skill

        self.events.append(
            {
                "tick": self.controller.tick_count,
                "event": "send_goal",
                "goal_id": self._goal_id,
                "skill": resolved_goal.skill,
                "status": self._goal_status.value,
            }
        )
        return self.get_feedback()

    def cancel_goal(self, goal_id: str | None = None) -> ActionGoalFeedback:
        """Cancel the currently active ActionGoal cleanly into CANCELED (without locking SAFE_HOLD)."""
        if goal_id is not None and self._goal_id is not None and str(goal_id) != self._goal_id:
            raise ValueError(f"Goal ID mismatch: active={self._goal_id!r}, requested={goal_id!r}")
        if self._goal_status == ActionGoalStatus.ACTIVE:
            self._goal_status = ActionGoalStatus.CANCELED
            self._active_goal_running = False
            self._requested_skill = None
            self.events.append(
                {
                    "tick": self.controller.tick_count,
                    "event": "cancel_goal",
                    "goal_id": self._goal_id,
                }
            )
        return self.get_feedback()

    def get_feedback(self) -> ActionGoalFeedback:
        """Return canonical ROS 2 Action feedback payload for the current goal/runtime state."""
        return ActionGoalFeedback(
            goal_id=self._goal_id,
            status=self._goal_status,
            active_skill=self.active_policy_slot,
            remaining_xy_m=float(self._goal_remaining_xy_m),
            remaining_yaw_rad=float(self._goal_remaining_yaw_rad),
            elapsed_s=float(self._goal_elapsed_s),
            hold_reason=self._hold_reason,
            pickup_phase=self._pickup_phase,
        )

    # -----------------------------------------------------------------------
    # Internal Policy Routing & Telemetry Enrichment
    # -----------------------------------------------------------------------

    def _mode_from_obs(self, obs_458: np.ndarray) -> str:
        mode_oh = obs_458[V3_COMMAND_SLICE][11:14]
        idx = int(np.argmax(mode_oh))
        if float(mode_oh[idx]) > 0.5:
            return V3_MODES[idx]
        return "stand"

    def _route_policy(self, obs_458: np.ndarray) -> np.ndarray:
        mode = self._mode_from_obs(obs_458)

        if self._unstick_reflex_active_this_tick:
            targets = self._compute_unstick_reflex_targets()
            self._last_run_decel_cyclic_clock = False
            effective_slot = "standup"
            if self._prev_policy_slot is not None and effective_slot != self._prev_policy_slot:
                self.events.append(
                    {
                        "tick": self.controller.tick_count,
                        "event": "policy_switch",
                        "from": self._prev_policy_slot,
                        "to": effective_slot,
                        "mode": "standup",
                    }
                )
            self._prev_policy_slot = effective_slot
            self.active_policy_slot = effective_slot
            self.last_routed_mode = "standup"
            return targets

        # Strict Preemption Invariant: standup ALWAYS outranks every other skill.
        # Under SAFE_HOLD / HOLD derate, force neutral stand/locomotion routing (never pickup/jump).
        if mode == "standup" or self.controller.standup_active:
            desired_slot = "standup"
        elif self._safe_hold_active or self._derate_level == DerateLevel.HOLD:
            desired_slot = "locomotion"
        elif self._step_skill_override is not None:
            desired_slot = self._step_skill_override
        elif self._requested_skill is not None:
            desired_slot = self._requested_skill
        else:
            desired_slot = "locomotion"

        loaded = self.policies.get(desired_slot)

        # Ensure emergency StandUp never receives non-zero WBC torso pitch on obs[266],
        # and ensure active `run` skill ALWAYS sees target_com_height=0.326, upper_6dof=0, cmd10=0
        # plus continuous cyclic gait clock during RUN_DECEL while speed_xy > 0.15 m/s.
        obs_eval = obs_458
        self._last_run_decel_cyclic_clock = False
        if desired_slot == "standup" and float(obs_458[V3_OBS_TORSO_PITCH_IDX]) != 0.0:
            obs_eval = np.asarray(obs_458, dtype=np.float32).copy()
            obs_eval[V3_OBS_TORSO_PITCH_IDX] = 0.0
            self._last_cmd10 = 0.0
        elif desired_slot == "run":
            cmd_s = V3_COMMAND_SLICE.start
            needs_clamp = (
                abs(float(obs_458[cmd_s + 3]) - RUN_NOMINAL_COM_HEIGHT_M) > 1e-6
                or bool(np.any(np.abs(obs_458[cmd_s + 4 : cmd_s + 11]) > 1e-6))
            )
            needs_cyclic_decel = bool(self._run_decel_cyclic_clock_active and mode == "stand" and self._active_phase_hz > 0.0)
            if needs_clamp or needs_cyclic_decel:
                obs_eval = np.asarray(obs_458, dtype=np.float32).copy()
                if needs_clamp:
                    obs_eval[cmd_s + 3] = RUN_NOMINAL_COM_HEIGHT_M
                    obs_eval[cmd_s + 4 : cmd_s + 11] = 0.0
                    self._last_cmd10 = 0.0
                if needs_cyclic_decel:
                    clk = np.array(
                        [math.sin(self.controller.phase), math.cos(self.controller.phase)],
                        dtype=np.float32,
                    )
                    self.controller.phase = (
                        self.controller.phase + math.tau * self._active_phase_hz * V3_POLICY_DT
                    ) % math.tau
                    if self.controller.history is not None:
                        self.controller.history[-1, _FRAME_CLOCK_START : _FRAME_CLOCK_START + 2] = clk
                    obs_eval[_LATEST_CLOCK_OBS_START : _LATEST_CLOCK_OBS_START + 2] = clk
                    self._last_run_decel_cyclic_clock = True

        if loaded is not None:
            raw_targets = loaded.predict(obs_eval)
            effective_slot = desired_slot
        else:
            raw_targets = self._neutral_hold_targets.copy()
            effective_slot = "neutral_hold"

        if (
            self.controller.standup_active
            and self._standup_unfold_active
            and (not self._unstick_reflex_active_this_tick)
        ):
            raw_targets = np.asarray(raw_targets, dtype=np.float32).copy()
            raw_targets[:6] = self._standup_unfold_targets

        if self._prev_policy_slot is not None and effective_slot != self._prev_policy_slot:
            self.events.append(
                {
                    "tick": self.controller.tick_count,
                    "event": "policy_switch",
                    "from": self._prev_policy_slot,
                    "to": effective_slot,
                    "mode": mode,
                }
            )
            if mode != "standup" and self.blend_ticks > 0:
                self.blend_remaining = self.blend_ticks

        self._prev_policy_slot = effective_slot
        self.active_policy_slot = effective_slot
        self.last_routed_mode = mode

        targets = np.asarray(raw_targets, dtype=np.float32).copy()
        if self.blend_remaining > 0 and mode != "standup":
            alpha = (self.blend_ticks - self.blend_remaining + 1) / float(self.blend_ticks)
            blended = (1.0 - alpha) * self.controller.last_targets + alpha * targets
            blend_lim = min(self.max_blend_delta_rad, self.effective_max_target_delta_rad)
            delta = np.clip(
                blended - self.controller.last_targets,
                -blend_lim,
                blend_lim,
            )
            targets = self.controller.last_targets + delta
            self.blend_remaining -= 1

        # Apply DerateLevel tightened slew clamp outside standup
        eff_slew = self.effective_max_target_delta_rad
        if mode != "standup" and eff_slew < self.safety.max_target_delta_rad - 1e-9:
            delta = np.clip(
                targets - self.controller.last_targets,
                -eff_slew,
                eff_slew,
            )
            targets = self.controller.last_targets + delta

        return targets

    def _post_step_update(
        self,
        sensors: Mapping[str, Any],
        tel: V3Telemetry,
        *,
        prev_targets: np.ndarray,
        beak_cmd: float,
    ) -> None:
        # Compute max_target_delta_rad & quiet-beak telemetry consistently AFTER beak zeroing.
        # Intentional quiet-beak snap-to-zero on release (beak_cmd: <0 -> 0.0) must not trip
        # non-beak smoothness / spurious ABORTED_SAFETY; validate non-beak slew against derated cap.
        deltas = np.abs(tel.targets_rad - prev_targets)
        beak_quiet_release = (
            float(beak_cmd) == 0.0
            and float(prev_targets[V3_BEAK_AXIS]) < -1e-6
            and float(tel.targets_rad[V3_BEAK_AXIS]) == 0.0
        )
        if beak_quiet_release:
            slew_deltas = deltas.copy()
            slew_deltas[V3_BEAK_AXIS] = 0.0
            eff_delta = float(np.max(slew_deltas))
        else:
            eff_delta = float(np.max(deltas))
        eff_max_delta = self.effective_max_target_delta_rad
        tel.max_target_delta_rad = eff_delta
        tel.smoothness_ok = bool(eff_delta <= eff_max_delta + 1e-5 or tel.auto_standup_active)
        tel.extra["beak_quiet_release_snap_rad"] = (
            float(deltas[V3_BEAK_AXIS]) if beak_quiet_release else 0.0
        )
        if float(beak_cmd) == 0.0:
            beak_quiet = bool(tel.beak_target_rad == 0.0)
        else:
            beak_quiet = bool(V3_BEAK_MIN_RAD - 1e-6 <= tel.beak_target_rad <= V3_BEAK_MAX_RAD + 1e-6)
        tel.extra["beak_quiet"] = beak_quiet
        tel.all_safe = bool(
            tel.rom_ok
            and tel.power_ok
            and tel.thermal_ok
            and tel.self_penetration_ok
            and tel.head_beak_ok
            and tel.smoothness_ok
            and beak_quiet
        )

        self.tick_seq += 1
        self.last_sim_time_s = float(tel.sim_time_s)
        self._last_step_sim_time_s = self.last_sim_time_s
        now_ms = int(self._wall_clock_ms_fn())
        self.last_wall_ts_ms = max(self.last_wall_ts_ms, now_ms)

        self._last_telemetry = tel
        self._last_vel_body_mps = body_frame_velocity_mps(sensors["qpos"], sensors["qvel"])
        fc_arr = np.asarray(sensors.get("foot_contact", (1.0, 1.0)), dtype=np.float32)
        if fc_arr.size >= 2:
            self._last_foot_contact = [bool(float(fc_arr[0]) > 0.5), bool(float(fc_arr[1]) > 0.5)]
        else:
            self._last_foot_contact = [False, False]
        self._last_terrain_summary = distill_terrain_summary(sensors.get("height_scan"), tel.extero_valid)

        # Preempt active non-standup goal if fall/auto-standup or standup mode engaged.
        # Upright guard (fall_ticks == 0 and up_z >= 0.80) prevents knockdowns from latching
        # ABORTED_SAFETY instead of PREEMPTED_BY_STANDUP.
        if tel.auto_standup_active or tel.policy_mode == "standup":
            self._stand_hold_active = False
            self._crouch_active = False
            self._reset_gait_handoff(state="STANDUP")
            self._preempt_active_goal_by_standup()
        elif (
            self._goal_status == ActionGoalStatus.ACTIVE
            and not tel.all_safe
            and self.controller.fall_ticks == 0
            and tel.up_z >= 0.80
        ):
            failed = [
                flag
                for flag, ok in (
                    ("rom", tel.rom_ok),
                    ("head_beak", tel.head_beak_ok),
                    ("self_pen", tel.self_penetration_ok),
                    ("power", tel.power_ok),
                    ("thermal", tel.thermal_ok),
                    ("smoothness", tel.smoothness_ok),
                    ("beak_quiet", beak_quiet),
                )
                if not ok
            ]
            self._goal_status = ActionGoalStatus.ABORTED_SAFETY
            self._hold_reason = "safety_abort:" + (",".join(failed) if failed else "unknown")
            self._active_goal_running = False
            self._requested_skill = None
            self.events.append(
                {
                    "tick": self.controller.tick_count,
                    "event": "goal_aborted_safety",
                    "goal_id": self._goal_id,
                    "reason": self._hold_reason,
                }
            )

        self._enrich_telemetry(tel)

    def _enrich_telemetry(self, tel: V3Telemetry) -> None:
        tel.extra["active_policy"] = self.active_policy_slot
        tel.extra["active_skill"] = self.active_policy_slot
        tel.extra["standup_loaded"] = self.has_standup_policy
        tel.extra["locomotion_loaded"] = self.has_locomotion_policy
        tel.extra["pickup_loaded"] = self.has_pickup_policy
        tel.extra["jump_loaded"] = self.has_jump_policy
        tel.extra["run_loaded"] = self.has_run_policy
        tel.extra["loco_manip_loaded"] = self.has_loco_manip_policy
        tel.extra["loaded_skills"] = list(self.loaded_skills)
        tel.extra["blend_remaining"] = self.blend_remaining
        tel.extra["standup_onnx"] = (
            str(self.registry.standup.onnx_path) if self.registry.standup is not None else None
        )
        tel.extra["locomotion_onnx"] = (
            str(self.registry.locomotion.onnx_path) if self.registry.locomotion is not None else None
        )
        tel.extra["pickup_onnx"] = (
            str(self.registry.pickup.onnx_path) if self.registry.pickup is not None else None
        )
        tel.extra["jump_onnx"] = (
            str(self.registry.jump.onnx_path) if self.registry.jump is not None else None
        )
        tel.extra["run_onnx"] = (
            str(self.registry.run.onnx_path) if self.registry.run is not None else None
        )
        tel.extra["loco_manip_onnx"] = (
            str(self.registry.loco_manip.onnx_path) if self.registry.loco_manip is not None else None
        )
        tel.extra["cmd10"] = float(self._last_cmd10)
        tel.extra["target_torso_pitch_rad"] = float(self._last_cmd10)
        tel.extra["gait_state"] = self._gait_state
        tel.extra["active_phase_hz"] = float(self._active_phase_hz)
        tel.extra["stand_hold_active"] = bool(self._stand_hold_active)
        tel.extra["run_decel_cyclic_clock"] = bool(self._last_run_decel_cyclic_clock)
        tel.extra["crouch_active"] = bool(self._crouch_active)
        tel.extra["actual_speed_mps"] = float(
            math.hypot(self._last_vel_body_mps[0], self._last_vel_body_mps[1])
        )
        tel.extra["tick_seq"] = self.tick_seq
        tel.extra["wall_ts_ms"] = self.last_wall_ts_ms
        tel.extra["derate_level"] = self._derate_level.value
        tel.extra["torque_scale"] = self.effective_torque_scale
        tel.extra["goal_id"] = self._goal_id
        tel.extra["goal_status"] = self._goal_status.value
        tel.extra["hold_reason"] = self._hold_reason
        tel.extra["lease_remaining_s"] = self.lease_remaining_s
        tel.extra["standup_retry_count"] = int(self._standup_retry_count)
        tel.extra["unstick_reflex_active"] = bool(self._unstick_reflex_active_this_tick)
        if self._pickup_phase is not None:
            tel.extra["pickup_phase"] = self._pickup_phase.value

    # -----------------------------------------------------------------------
    # Fixed-Schema System 1.5 State Summary Export (Section 6.4)
    # -----------------------------------------------------------------------

    def export_system15_state(self) -> dict[str, Any]:
        """Export deterministic 23-key + 4-key System 1.5 JSON dict (`goose-v3-sys15-v1`)."""
        tel = self._last_telemetry
        if tel is None:
            return build_system15_state(
                tick_seq=self.tick_seq,
                sim_time_s=self.last_sim_time_s,
                wall_ts_ms=self.last_wall_ts_ms,
                goal_id=self._goal_id,
                goal_status=self._goal_status,
                active_skill=self.active_policy_slot,
                policy_mode=self.last_routed_mode,
                derate_level=self._derate_level,
                up_z=1.0,
                com_height_m=float(self.safety.nominal_com_height_m),
                vel_body_mps=self._last_vel_body_mps,
                foot_contact=self._last_foot_contact,
                terrain_summary=self._last_terrain_summary,
                all_safe=True,
                hb_force_n=0.0,
                max_thermal=0.0,
                positive_power_w=0.0,
                rom_ok=True,
                self_pen_ok=True,
                fall_streak_ticks=int(self.controller.fall_ticks),
                lease_remaining_s=self.lease_remaining_s,
                hold_reason=self._hold_reason,
            )

        return build_system15_state(
            tick_seq=self.tick_seq,
            sim_time_s=self.last_sim_time_s,
            wall_ts_ms=self.last_wall_ts_ms,
            goal_id=self._goal_id,
            goal_status=self._goal_status,
            active_skill=self.active_policy_slot,
            policy_mode=tel.policy_mode,
            derate_level=self._derate_level,
            up_z=tel.up_z,
            com_height_m=tel.com_height_m,
            vel_body_mps=self._last_vel_body_mps,
            foot_contact=self._last_foot_contact,
            terrain_summary=self._last_terrain_summary,
            all_safe=tel.all_safe,
            hb_force_n=tel.head_beak_force_n,
            max_thermal=tel.max_thermal,
            positive_power_w=tel.positive_power_w,
            rom_ok=tel.rom_ok,
            self_pen_ok=tel.self_penetration_ok,
            fall_streak_ticks=int(self.controller.fall_ticks),
            lease_remaining_s=self.lease_remaining_s,
            hold_reason=self._hold_reason,
        )

    def export_system15_state_json(self) -> str:
        """Serialize export_system15_state() into deterministic compact JSON."""
        return serialize_system15_state(self.export_system15_state())

    def update_loco_manip_feedback(
        self,
        feedback: LocoManipFeedback | None = None,
        *,
        beak_ee_pos_local: Sequence[float] | None = None,
        beak_ee_err_m: float | None = None,
        reach_saturated: bool | None = None,
        stability_clamped: bool | None = None,
        com_support_margin_m: float | None = None,
        beak_aperture_rad: float | None = None,
        beak_pad_contact: bool | None = None,
        estimated_payload_kg: float | None = None,
    ) -> LocoManipFeedback:
        """Record latest HiWET IK / KMP / FALCON feedback for additive upward export."""
        if feedback is not None and not isinstance(feedback, LocoManipFeedback):
            raise TypeError(
                f"feedback must be LocoManipFeedback or None, got {type(feedback).__name__}"
            )
        base = feedback if feedback is not None else self._last_loco_manip_feedback
        updated = LocoManipFeedback(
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
        self._last_loco_manip_feedback = updated
        return updated

    def export_loco_manip_state(
        self,
        feedback: LocoManipFeedback | None = None,
    ) -> dict[str, Any]:
        """Export time-aligned additive RUA loco-manipulation feedback (`goose-v3-loco-manip-v1`)."""
        return export_loco_manip_state(
            feedback if feedback is not None else self._last_loco_manip_feedback,
            tick_seq=self.tick_seq,
            sim_time_s=self.last_sim_time_s,
            wall_ts_ms=self.last_wall_ts_ms,
        )

    def export_loco_manip_state_json(
        self,
        feedback: LocoManipFeedback | None = None,
    ) -> str:
        """Serialize export_loco_manip_state() into deterministic compact JSON."""
        return serialize_loco_manip_state(self.export_loco_manip_state(feedback=feedback))

    # -----------------------------------------------------------------------
    # 50 Hz Step Entrypoints (3C Velocity, RUA Waypoint, Pickup, Async Goal)
    # -----------------------------------------------------------------------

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
        target_torso_pitch_rad: float | None = None,
        mode: str | None = None,
        skill: str | None = None,
        sprint: bool = False,
        crouch: bool = False,
        stand_hold: bool = False,
        refresh_lease: bool = True,
        cmd_sim_time_s: float | None = None,
        _skip_lease_check: bool = False,
    ) -> tuple[np.ndarray, V3Telemetry]:
        """Step 50 Hz cerebellum in 3C velocity command mode with derating, lease watchdog & WALK<->RUN handoff."""
        sim_time_s = float(sensors.get("sim_time_s", self.controller.tick_count * V3_POLICY_DT))
        if not _skip_lease_check:
            self._process_lease_before_step(
                sim_time_s,
                refresh_lease=refresh_lease,
                cmd_sim_time_s=cmd_sim_time_s,
            )

        if skill is not None and not self.registry.is_registered(skill):
            if skill not in OPTIONAL_SKILL_RELATIVE_PATHS:
                raise ValueError(f"Unknown V3 skill slot {skill!r}; registered: {self.registered_skills}")

        eff_upper = tuple(float(v) for v in upper_6dof)
        if self._safe_hold_active or self._derate_level == DerateLevel.HOLD:
            eff_vx, eff_vy, eff_vyaw = 0.0, 0.0, 0.0
            eff_mode = "standup" if mode == "standup" else "stand"
            eff_h = self.safety.nominal_com_height_m
            eff_upper = RUN_ZERO_UPPER_6DOF
            eff_jump = 0.0
        else:
            vel_scale = self._derate_level.velocity_scale
            eff_vx = float(vx) * vel_scale
            eff_vy = float(vy) * vel_scale
            eff_vyaw = float(vyaw) * vel_scale
            eff_mode = mode
            eff_h = target_com_height
            eff_jump = resolve_cmd10_scalar(
                reserved_jump=reserved_jump,
                target_torso_pitch_rad=target_torso_pitch_rad,
                clamp_torso_pitch=(target_torso_pitch_rad is not None),
            )

        motion_req = (
            abs(eff_vx) >= STANDUP_MOTION_CMD_EPS
            or abs(eff_vy) >= STANDUP_MOTION_CMD_EPS
            or abs(eff_vyaw) >= STANDUP_MOTION_CMD_EPS
        )
        self._update_standup_supervisor_pre_step(
            sensors,
            mode_override=eff_mode,
            requested_skill=skill,
            motion_requested=motion_req,
        )

        eff_vx, eff_vy, eff_vyaw, eff_mode, routed_skill, eff_phase_hz = self._resolve_gait_handoff(
            sensors,
            eff_vx=eff_vx,
            eff_vy=eff_vy,
            eff_vyaw=eff_vyaw,
            eff_mode=eff_mode,
            skill=skill,
            sprint=sprint,
            crouch=crouch,
            stand_hold=stand_hold,
        )
        self._active_phase_hz = float(eff_phase_hz)

        effective_run_active = (
            (routed_skill == "run" or (routed_skill is None and self._requested_skill == "run"))
            and not self.controller.standup_active
            and eff_mode != "standup"
        )
        self._crouch_active = bool(
            crouch
            and not effective_run_active
            and not self._stand_hold_active
            and not self.controller.standup_active
            and eff_mode != "standup"
        )

        if self.controller.standup_active or eff_mode == "standup":
            eff_upper = RUN_ZERO_UPPER_6DOF
            eff_jump = 0.0
        elif effective_run_active:
            # Hard Wave 7 invariant: run skill ALWAYS receives 0.326 m nominal height & zero upper_6dof/cmd10
            eff_h = RUN_NOMINAL_COM_HEIGHT_M
            eff_upper = RUN_ZERO_UPPER_6DOF
            eff_jump = 0.0
        elif self._stand_hold_active:
            eff_h = self.safety.nominal_com_height_m
            eff_upper = RUN_ZERO_UPPER_6DOF
            eff_jump = 0.0
        elif self._crouch_active and eff_h is None:
            eff_h = CROUCH_DEFAULT_COM_HEIGHT_M

        self._last_cmd10 = float(eff_jump)

        prev_targets = self.controller.last_targets.copy()
        prev_override = self._step_skill_override
        saved_auto = self.controller.auto_standup_enabled
        self._step_skill_override = routed_skill
        self.controller.auto_standup_enabled = False
        self.controller.standup_active = self._standup_active
        if self._standup_active:
            self.controller.standup_settled_ticks = -1
        try:
            targets, tel = self.controller.step_velocity(
                sensors,
                vx=eff_vx,
                vy=eff_vy,
                vyaw=eff_vyaw,
                target_com_height=eff_h,
                upper_6dof=eff_upper,
                reserved_jump=eff_jump,
                mode=eff_mode,
                phase_hz_override=eff_phase_hz,
            )
        finally:
            self.controller.auto_standup_enabled = saved_auto
            self._step_skill_override = prev_override

        self._finish_standup_supervisor_post_step(tel)
        self._post_step_update(sensors, tel, prev_targets=prev_targets, beak_cmd=eff_upper[5])
        return targets, tel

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
        target_torso_pitch_rad: float | None = None,
        skill: str | None = None,
        refresh_lease: bool = True,
        cmd_sim_time_s: float | None = None,
        _skip_lease_check: bool = False,
    ) -> tuple[np.ndarray, V3Telemetry]:
        """Step 50 Hz cerebellum in RUA local waypoint/yaw closed-loop mode."""
        sim_time_s = float(sensors.get("sim_time_s", self.controller.tick_count * V3_POLICY_DT))
        if not _skip_lease_check:
            self._process_lease_before_step(
                sim_time_s,
                refresh_lease=refresh_lease,
                cmd_sim_time_s=cmd_sim_time_s,
            )

        if skill is not None and not self.registry.is_registered(skill):
            if skill not in OPTIONAL_SKILL_RELATIVE_PATHS:
                raise ValueError(f"Unknown V3 skill slot {skill!r}; registered: {self.registered_skills}")

        wp_motion_req = (
            math.hypot(float(dx_local), float(dy_local)) >= self.safety.vla_arrival_tol_m
            or abs(float(dyaw_local)) >= self.safety.vla_yaw_tol_rad
        )
        self._update_standup_supervisor_pre_step(
            sensors,
            mode_override=None,
            requested_skill=skill,
            motion_requested=wp_motion_req,
        )

        eff_upper = tuple(float(v) for v in upper_6dof)
        eff_h = target_com_height
        if self._safe_hold_active or self._derate_level == DerateLevel.HOLD:
            eff_upper = RUN_ZERO_UPPER_6DOF
            eff_cmd10 = 0.0
        elif self.controller.standup_active:
            eff_upper = RUN_ZERO_UPPER_6DOF
            eff_cmd10 = 0.0
        elif skill == "run" or (skill is None and self._requested_skill == "run"):
            eff_h = RUN_NOMINAL_COM_HEIGHT_M
            eff_upper = RUN_ZERO_UPPER_6DOF
            eff_cmd10 = 0.0
        else:
            eff_cmd10 = resolve_cmd10_scalar(
                reserved_jump=reserved_jump,
                target_torso_pitch_rad=target_torso_pitch_rad,
                clamp_torso_pitch=(target_torso_pitch_rad is not None),
            )
        self._last_cmd10 = float(eff_cmd10)

        prev_targets = self.controller.last_targets.copy()
        prev_override = self._step_skill_override
        saved_auto = self.controller.auto_standup_enabled
        self._step_skill_override = skill
        eff_phase_hz = self._skill_phase_hz(skill or self._requested_skill)
        self._active_phase_hz = float(eff_phase_hz)
        self.controller.auto_standup_enabled = False
        self.controller.standup_active = self._standup_active
        if self._standup_active:
            self.controller.standup_settled_ticks = -1
        try:
            if self._safe_hold_active or self._derate_level == DerateLevel.HOLD:
                targets, tel = self.controller._step_internal(
                    sensors,
                    api_mode="vla_waypoint",
                    vx=0.0,
                    vy=0.0,
                    vyaw=0.0,
                    target_com_height=self.safety.nominal_com_height_m,
                    upper_6dof=eff_upper,
                    reserved_jump=0.0,
                    requested_mode="stand",
                    phase_hz_override=eff_phase_hz,
                )
            elif self._derate_level == DerateLevel.NORMAL:
                targets, tel = self.controller.step_waypoint(
                    sensors,
                    dx_local=dx_local,
                    dy_local=dy_local,
                    dyaw_local=dyaw_local,
                    target_com_height=eff_h,
                    upper_6dof=eff_upper,
                    reserved_jump=eff_cmd10,
                    phase_hz_override=eff_phase_hz,
                )
            else:
                vel_scale = self._derate_level.velocity_scale
                kx, ky, kyaw = self.safety.vla_waypoint_gains
                mx, my, myaw = (v * vel_scale for v in self.safety.vla_max_vel)
                dist = math.hypot(dx_local, dy_local)
                if dist < self.safety.vla_arrival_tol_m and abs(dyaw_local) < self.safety.vla_yaw_tol_rad:
                    vx, vy, vyaw = 0.0, 0.0, 0.0
                    req_mode = "stand"
                else:
                    vx = float(np.clip(kx * dx_local * vel_scale, -mx, mx))
                    vy = float(np.clip(ky * dy_local * vel_scale, -my, my))
                    vyaw = float(np.clip(kyaw * dyaw_local * vel_scale, -myaw, myaw))
                    req_mode = "locomotion"
                targets, tel = self.controller._step_internal(
                    sensors,
                    api_mode="vla_waypoint",
                    vx=vx,
                    vy=vy,
                    vyaw=vyaw,
                    target_com_height=eff_h,
                    upper_6dof=eff_upper,
                    reserved_jump=eff_cmd10,
                    requested_mode=req_mode,
                    phase_hz_override=eff_phase_hz,
                )
        finally:
            self.controller.auto_standup_enabled = saved_auto
            self._step_skill_override = prev_override

        self._finish_standup_supervisor_post_step(tel)
        self._post_step_update(sensors, tel, prev_targets=prev_targets, beak_cmd=eff_upper[5])
        tel.extra["upper_layer"] = "RUA"
        return targets, tel

    def step_rua_waypoint(
        self,
        sensors: Mapping[str, Any],
        *,
        dx_local: float,
        dy_local: float,
        dyaw_local: float,
        target_com_height: float | None = None,
        upper_6dof: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        reserved_jump: float = 0.0,
        target_torso_pitch_rad: float | None = None,
        skill: str | None = None,
        refresh_lease: bool = True,
        cmd_sim_time_s: float | None = None,
    ) -> tuple[np.ndarray, V3Telemetry]:
        """Step 50 Hz RUA + V3 Perceptive PPO Cerebellum in local waypoint/yaw closed-loop mode."""
        return self.step_waypoint(
            sensors,
            dx_local=dx_local,
            dy_local=dy_local,
            dyaw_local=dyaw_local,
            target_com_height=target_com_height,
            upper_6dof=upper_6dof,
            reserved_jump=reserved_jump,
            target_torso_pitch_rad=target_torso_pitch_rad,
            skill=skill,
            refresh_lease=refresh_lease,
            cmd_sim_time_s=cmd_sim_time_s,
        )

    def step_pickup(
        self,
        sensors: Mapping[str, Any],
        *,
        target_xyz_yaw: tuple[float, float, float, float] | Sequence[float] | None = None,
        operation: str = "pick",
        cargo_kind: str = "standard",
        grasp_toggle: bool = True,
        standoff_r_m: float = V3_PICKUP_DEFAULT_STANDOFF_R,
        pickup_goal: PickupGoal | None = None,
        grasped: bool = False,
        cargo_clearance_m: float = 0.0,
        cargo_ground_contact: bool = True,
        pad_tip_local: Sequence[float] | None = None,
        adapter: PickupGoalAdapter | None = None,
        refresh_lease: bool = True,
        cmd_sim_time_s: float | None = None,
        _skip_lease_check: bool = False,
    ) -> tuple[np.ndarray, V3Telemetry, PickupCommand]:
        """Sibling to step_rua_waypoint: drives 50 Hz pickup_v3 command via PickupGoalAdapter."""
        sim_time_s = float(sensors.get("sim_time_s", self.controller.tick_count * V3_POLICY_DT))
        if not _skip_lease_check:
            self._process_lease_before_step(
                sim_time_s,
                refresh_lease=refresh_lease,
                cmd_sim_time_s=cmd_sim_time_s,
            )

        if pickup_goal is None:
            if target_xyz_yaw is None:
                raise ValueError("step_pickup requires either target_xyz_yaw or pickup_goal")
            pickup_goal = PickupGoal(
                target_xyz_yaw=tuple(float(v) for v in target_xyz_yaw),  # type: ignore[arg-type]
                operation=operation,
                cargo_kind=cargo_kind,
                grasp_toggle=grasp_toggle,
                standoff_r_m=standoff_r_m,
            )

        use_adapter = adapter if adapter is not None else self._pickup_adapter
        com_h = float(sensors.get("com_height_m", self.safety.nominal_com_height_m))
        qvel = np.asarray(sensors["qvel"], dtype=np.float64)
        vel_norm = float(math.hypot(float(qvel[0]), float(qvel[1]))) if qvel.size >= 2 else 0.0

        pcmd = use_adapter.compute_command(
            pickup_goal,
            com_height_m=com_h,
            body_vel_norm=vel_norm,
            grasped=grasped,
            cargo_clearance_m=cargo_clearance_m,
            cargo_ground_contact=cargo_ground_contact,
            pad_tip_local=pad_tip_local,
        )
        self._pickup_phase = pcmd.phase

        targets, tel = self.step_velocity(
            sensors,
            vx=pcmd.vx,
            vy=pcmd.vy,
            vyaw=pcmd.vyaw,
            target_com_height=pcmd.target_com_height,
            upper_6dof=pcmd.upper_6dof,
            mode=pcmd.mode,
            skill="pickup",
            refresh_lease=False,
            _skip_lease_check=True,
        )
        tel.extra["upper_layer"] = "RUA"
        tel.extra["pickup_phase"] = pcmd.phase.value
        tel.extra["pickup_operation"] = pickup_goal.operation
        tel.extra["cargo_kind"] = pickup_goal.cargo_kind
        return targets, tel, pcmd

    def step_goal(
        self,
        sensors: Mapping[str, Any],
        *,
        refresh_lease: bool = False,
        pickup_state: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, V3Telemetry, ActionGoalFeedback]:
        """Advance the current async ActionGoal by one 50 Hz tick with lease watchdog enforcement."""
        sim_time_s = float(sensors.get("sim_time_s", self.controller.tick_count * V3_POLICY_DT))

        if (not self._active_goal_running) or self._active_goal is None or self._goal_status != ActionGoalStatus.ACTIVE:
            targets, tel = self.step_velocity(
                sensors,
                vx=0.0,
                vy=0.0,
                vyaw=0.0,
                mode="stand",
                refresh_lease=False,
                _skip_lease_check=True,
            )
            return targets, tel, self.get_feedback()

        # Check deadman lease watchdog BEFORE executing the goal tick
        if self._process_lease_before_step(sim_time_s, refresh_lease=refresh_lease):
            targets, tel = self.step_velocity(
                sensors,
                vx=0.0,
                vy=0.0,
                vyaw=0.0,
                mode="stand",
                refresh_lease=False,
                _skip_lease_check=True,
            )
            return targets, tel, self.get_feedback()

        goal = self._active_goal
        self._goal_elapsed_s += V3_POLICY_DT

        if goal.timeout_s is not None and self._goal_elapsed_s > float(goal.timeout_s) + 1e-9:
            self.cancel_and_hold("goal_timeout")
            targets, tel = self.step_velocity(
                sensors,
                vx=0.0,
                vy=0.0,
                vyaw=0.0,
                mode="stand",
                refresh_lease=False,
                _skip_lease_check=True,
            )
            return targets, tel, self.get_feedback()

        if goal.skill == "standup":
            if not self.controller.standup_active and self._goal_elapsed_s <= V3_POLICY_DT + 1e-9:
                self.trigger_standup()
            targets, tel = self.step_velocity(
                sensors,
                vx=0.0,
                vy=0.0,
                vyaw=0.0,
                mode="standup" if self.controller.standup_active else "stand",
                skill="standup",
                refresh_lease=False,
                _skip_lease_check=True,
            )
            self._goal_remaining_xy_m = 0.0
            self._goal_remaining_yaw_rad = 0.0
            if (
                self._goal_status == ActionGoalStatus.ACTIVE
                and not tel.auto_standup_active
                and tel.up_z >= self.safety.standup_recovery_up_z
            ):
                self._goal_status = ActionGoalStatus.SUCCEEDED
                self._active_goal_running = False
                self._requested_skill = None
            return targets, tel, self.get_feedback()

        if goal.skill == "pickup":
            pstate = pickup_state or {}
            pgoal = goal.pickup_goal or PickupGoal(
                target_xyz_yaw=(goal.dx_local, goal.dy_local, 0.0, goal.dyaw_local),
                operation="pick",
                cargo_kind="standard",
                grasp_toggle=True,
            )
            targets, tel, pcmd = self.step_pickup(
                sensors,
                pickup_goal=pgoal,
                grasped=bool(pstate.get("grasped", False)),
                cargo_clearance_m=float(pstate.get("cargo_clearance_m", 0.0)),
                cargo_ground_contact=bool(pstate.get("cargo_ground_contact", True)),
                pad_tip_local=pstate.get("pad_tip_local"),
                adapter=self._pickup_adapter,
                refresh_lease=False,
                _skip_lease_check=True,
            )
            self._goal_remaining_xy_m = pcmd.remaining_xy_m
            self._goal_remaining_yaw_rad = pcmd.remaining_yaw_rad
            self._pickup_phase = pcmd.phase
            if self._goal_status == ActionGoalStatus.ACTIVE and pcmd.done:
                self._goal_status = ActionGoalStatus.SUCCEEDED
                self._active_goal_running = False
                self._requested_skill = None
            return targets, tel, self.get_feedback()

        # Waypoint-driven skills ("locomotion", "jump", or custom registered skills)
        qpos = np.asarray(sensors["qpos"], dtype=np.float64)
        rx, ry = float(qpos[0]), float(qpos[1])
        ryaw = qpos_yaw_rad(qpos)

        if goal.target_world_xy is not None:
            wx, wy = goal.target_world_xy
            wyaw = goal.target_world_yaw if goal.target_world_yaw is not None else ryaw
        else:
            if self._goal_anchor_pose is None:
                self._goal_anchor_pose = (rx, ry, ryaw)
            ax, ay, ayaw = self._goal_anchor_pose
            ca, sa = math.cos(ayaw), math.sin(ayaw)
            wx = ax + ca * goal.dx_local - sa * goal.dy_local
            wy = ay + sa * goal.dx_local + ca * goal.dy_local
            wyaw = _wrap_angle_rad(ayaw + goal.dyaw_local)

        dx_w = wx - rx
        dy_w = wy - ry
        cr, sr = math.cos(ryaw), math.sin(ryaw)
        dx_loc = cr * dx_w + sr * dy_w
        dy_loc = -sr * dx_w + cr * dy_w
        dyaw_loc = _wrap_angle_rad(wyaw - ryaw)

        rem_xy = math.hypot(dx_loc, dy_loc)
        self._goal_remaining_xy_m = rem_xy
        self._goal_remaining_yaw_rad = dyaw_loc

        targets, tel = self.step_waypoint(
            sensors,
            dx_local=dx_loc,
            dy_local=dy_loc,
            dyaw_local=dyaw_loc,
            target_com_height=goal.target_com_height,
            upper_6dof=goal.upper_6dof,
            reserved_jump=goal.reserved_jump,
            target_torso_pitch_rad=goal.target_torso_pitch_rad,
            skill=goal.skill,
            refresh_lease=False,
            _skip_lease_check=True,
        )
        if (
            self._goal_status == ActionGoalStatus.ACTIVE
            and rem_xy < self.safety.vla_arrival_tol_m
            and abs(dyaw_loc) < self.safety.vla_yaw_tol_rad
        ):
            self._goal_status = ActionGoalStatus.SUCCEEDED
            self._active_goal_running = False
            self._requested_skill = None
        return targets, tel, self.get_feedback()

    # -----------------------------------------------------------------------
    # World-Stepping Helpers (MuJoCo 100 Hz Implicit-PD Integration)
    # -----------------------------------------------------------------------

    def step_world_velocity(
        self,
        world: V3CPUTerrainWorld,
        *,
        extero_valid: float = 1.0,
        wrench: np.ndarray | None = None,
        vx: float = 0.0,
        vy: float = 0.0,
        vyaw: float = 0.0,
        target_com_height: float | None = None,
        upper_6dof: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        reserved_jump: float = 0.0,
        target_torso_pitch_rad: float | None = None,
        mode: str | None = None,
        skill: str | None = None,
        sprint: bool = False,
        crouch: bool = False,
        stand_hold: bool = False,
        refresh_lease: bool = True,
        cmd_sim_time_s: float | None = None,
    ) -> tuple[np.ndarray, V3Telemetry, dict[str, Any]]:
        """Collect live world sensors, compute 50 Hz targets, and step 100 Hz MuJoCo world."""
        sensors = collect_world_sensors(
            world,
            extero_valid=extero_valid,
            last_step_out=self.last_world_out,
        )
        targets, tel = self.step_velocity(
            sensors,
            vx=vx,
            vy=vy,
            vyaw=vyaw,
            target_com_height=target_com_height,
            upper_6dof=upper_6dof,
            reserved_jump=reserved_jump,
            target_torso_pitch_rad=target_torso_pitch_rad,
            mode=mode,
            skill=skill,
            sprint=sprint,
            crouch=crouch,
            stand_hold=stand_hold,
            refresh_lease=refresh_lease,
            cmd_sim_time_s=cmd_sim_time_s,
        )
        out = world.step(targets, wrench=wrench)
        self.last_world_out = out
        tel.extra["floor_z_m"] = sensors["floor_z_m"]
        tel.extra["tile_id"] = world.tile_id
        return targets, tel, out

    def step_world_waypoint(
        self,
        world: V3CPUTerrainWorld,
        *,
        dx_local: float,
        dy_local: float,
        dyaw_local: float,
        extero_valid: float = 1.0,
        wrench: np.ndarray | None = None,
        target_com_height: float | None = None,
        upper_6dof: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        reserved_jump: float = 0.0,
        target_torso_pitch_rad: float | None = None,
        skill: str | None = None,
        refresh_lease: bool = True,
        cmd_sim_time_s: float | None = None,
    ) -> tuple[np.ndarray, V3Telemetry, dict[str, Any]]:
        """Collect live world sensors, compute RUA waypoint targets, and step 100 Hz MuJoCo world."""
        sensors = collect_world_sensors(
            world,
            extero_valid=extero_valid,
            last_step_out=self.last_world_out,
        )
        targets, tel = self.step_waypoint(
            sensors,
            dx_local=dx_local,
            dy_local=dy_local,
            dyaw_local=dyaw_local,
            target_com_height=target_com_height,
            upper_6dof=upper_6dof,
            reserved_jump=reserved_jump,
            target_torso_pitch_rad=target_torso_pitch_rad,
            skill=skill,
            refresh_lease=refresh_lease,
            cmd_sim_time_s=cmd_sim_time_s,
        )
        out = world.step(targets, wrench=wrench)
        self.last_world_out = out
        tel.extra["floor_z_m"] = sensors["floor_z_m"]
        tel.extra["tile_id"] = world.tile_id
        return targets, tel, out

    def step_world_rua_waypoint(
        self,
        world: V3CPUTerrainWorld,
        *,
        dx_local: float,
        dy_local: float,
        dyaw_local: float,
        extero_valid: float = 1.0,
        wrench: np.ndarray | None = None,
        target_com_height: float | None = None,
        upper_6dof: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        reserved_jump: float = 0.0,
        target_torso_pitch_rad: float | None = None,
        skill: str | None = None,
        refresh_lease: bool = True,
        cmd_sim_time_s: float | None = None,
    ) -> tuple[np.ndarray, V3Telemetry, dict[str, Any]]:
        """Collect live sensors, run RUA + V3 Cerebellum waypoint control, and step 100 Hz world."""
        return self.step_world_waypoint(
            world,
            dx_local=dx_local,
            dy_local=dy_local,
            dyaw_local=dyaw_local,
            extero_valid=extero_valid,
            wrench=wrench,
            target_com_height=target_com_height,
            upper_6dof=upper_6dof,
            reserved_jump=reserved_jump,
            target_torso_pitch_rad=target_torso_pitch_rad,
            skill=skill,
            refresh_lease=refresh_lease,
            cmd_sim_time_s=cmd_sim_time_s,
        )

    def step_world_pickup(
        self,
        world: V3CPUTerrainWorld,
        *,
        target_xyz_yaw: tuple[float, float, float, float] | Sequence[float] | None = None,
        operation: str = "pick",
        cargo_kind: str = "standard",
        grasp_toggle: bool = True,
        standoff_r_m: float = V3_PICKUP_DEFAULT_STANDOFF_R,
        pickup_goal: PickupGoal | None = None,
        grasped: bool = False,
        cargo_clearance_m: float = 0.0,
        cargo_ground_contact: bool = True,
        pad_tip_local: Sequence[float] | None = None,
        adapter: PickupGoalAdapter | None = None,
        extero_valid: float = 1.0,
        wrench: np.ndarray | None = None,
        refresh_lease: bool = True,
        cmd_sim_time_s: float | None = None,
    ) -> tuple[np.ndarray, V3Telemetry, dict[str, Any], PickupCommand]:
        """Collect live world sensors, compute PickupGoalAdapter command, and step 100 Hz world."""
        sensors = collect_world_sensors(
            world,
            extero_valid=extero_valid,
            last_step_out=self.last_world_out,
        )
        targets, tel, pcmd = self.step_pickup(
            sensors,
            target_xyz_yaw=target_xyz_yaw,
            operation=operation,
            cargo_kind=cargo_kind,
            grasp_toggle=grasp_toggle,
            standoff_r_m=standoff_r_m,
            pickup_goal=pickup_goal,
            grasped=grasped,
            cargo_clearance_m=cargo_clearance_m,
            cargo_ground_contact=cargo_ground_contact,
            pad_tip_local=pad_tip_local,
            adapter=adapter,
            refresh_lease=refresh_lease,
            cmd_sim_time_s=cmd_sim_time_s,
        )
        out = world.step(targets, wrench=wrench)
        self.last_world_out = out
        tel.extra["floor_z_m"] = sensors["floor_z_m"]
        tel.extra["tile_id"] = world.tile_id
        return targets, tel, out, pcmd

    def step_world_goal(
        self,
        world: V3CPUTerrainWorld,
        *,
        extero_valid: float = 1.0,
        wrench: np.ndarray | None = None,
        refresh_lease: bool = False,
        pickup_state: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, V3Telemetry, dict[str, Any], ActionGoalFeedback]:
        """Collect live world sensors, step active async ActionGoal, and advance 100 Hz world."""
        sensors = collect_world_sensors(
            world,
            extero_valid=extero_valid,
            last_step_out=self.last_world_out,
        )
        targets, tel, fb = self.step_goal(
            sensors,
            refresh_lease=refresh_lease,
            pickup_state=pickup_state,
        )
        out = world.step(targets, wrench=wrench)
        self.last_world_out = out
        tel.extra["floor_z_m"] = sensors["floor_z_m"]
        tel.extra["tile_id"] = world.tile_id
        return targets, tel, out, fb


# Backward-compatible / N-skill alias
SkillCerebellumRunner = DualPolicyCerebellumRunner


def qpos_yaw_rad(qpos: np.ndarray) -> float:
    """Extract torso heading yaw (rad) from MuJoCo wxyz root quaternion."""
    w, x, y, z = map(float, qpos[3:7])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
