"""Unified hot-swappable multi-skill 50 Hz runtime for Goose V0.3R3 280 V2.

Owns:
- Hot-swappable skill registry (reading release/manifest.json when present or auto-resolving
  best verified / fallback_wip ONNX actors with explicit CLI overrides).
- Release manifest generation with SHA-256 checksums and honest verification status.
- C3 Character controller & seamless multi-model switching:
  STAND <-> WALK <-> RUN <-> STOP_BRAKE <-> BROOD_SQUAT <-> STANDUP <-> PICKUP
  over ONE shared continuous 4x60 proprio ring buffer, continuous last_targets, continuous
  2D phase oscillator, and a 4-tick (80 ms) slew-limited blend (|dq| <= 0.12 rad/tick)
  across every model boundary, strictly preserving joint limits and quiet-beak == 0.0
  outside PICKUP / explicit safe-guarded B beak probe.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np
import onnxruntime as ort
import torch

from ...cargo import CargoPose, CargoWorld, KINDS as CARGO_KINDS, PickupGrader
from ...phase_squat_cycle import (
    ENTER_TICKS as SQUAT_ENTER_TICKS,
    EXIT_TICKS as SQUAT_EXIT_TICKS,
    RELEASE as SQUAT_RELEASE_DIR,
    TICKS as SQUAT_TICKS,
    verified_files as verify_squat_manifest,
)
from ...plant import NativeWorld, OUTPUT as V1_OUTPUT, POLICY_DT, digest, write_json
from ...policy import (
    BEAK_AXIS,
    BEAK_COMMAND,
    COMMAND_DIM,
    MODES,
    N_JOINTS,
    OBS_DIM,
    TRANSPORT_MODE,
    body_vector,
)
from ...qualification import CMD, yaw as qpos_yaw
from ...squat_phase import measure_state as squat_measure_state
from ...terrain import load_terrain_model
from ..common.abi import NON_CYCLIC_CLOCK, V2_ABI_VERSION, V2_OBS_DIM, shared_artifacts_root
from ..eval.gait_checks import (
    CFImplicitBeakCargoWorld,
    CFImplicitBeakWorld,
    _CFImplicitBeakMixin,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BLEND_TICKS = 4
MAX_BLEND_DELTA_RAD = 0.12
PHASE_HZ_SLEW_PER_TICK = 0.08
DEFAULT_WALK_PHASE_HZ = 1.2
DEFAULT_RUN_PHASE_HZ = 1.85

LOOK_INTO_TURN_MAX_RAD = 0.18
LOOK_INTO_TURN_TAU_S = 0.18
LOOK_INTO_TURN_CMD_GAIN = 0.28
LOOK_INTO_TURN_VEL_GAIN = 0.08

AUTO_FALL_UP_Z = 0.55
AUTO_FALL_TICKS = 10

FALL_PUSH_TICKS = 10
FALL_PUSH_ROLL_TORQUE_NM = 56.0

SPRINT_GATHER_MIN_TICKS = 22
SPRINT_GATHER_MAX_TICKS = 28
SPRINT_VX_RAMP_S = 0.25

RUN_STOP_MIN_TICKS = 45
RUN_STOP_SETTLE_TICKS = 10
RUN_STOP_MAX_TICKS = 85
WALK_STOP_SETTLE_TICKS = 10
WALK_STOP_MAX_TICKS = 110

SQUAT_HOLD_PHASE_TICK = 375
SQUAT_DESCENT_COMMIT_TICK = 270
SQUAT_EARLY_ABORT_TICK = 50

BEAK_PROBE_MIN_RAD = -0.45
BEAK_PROBE_SLEW_RAD = 0.045

MANIFEST_SCHEMA = "goose-v03r3-v2-runtime-manifest-v1"

CORNER_MAP: dict[str, tuple[str, bool]] = {
    "light_cold": ("light", False),
    "light_hot": ("light", True),
    "heavy_cold": ("heavy", False),
    "heavy_hot": ("heavy", True),
}

_MAIN_V1_ARTIFACTS = Path.home() / "Projects/Sai_Lab/Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_20261202"


class SkillState(str, Enum):
    STAND = "STAND"
    WALK = "WALK"
    RUN = "RUN"
    STOP_BRAKE = "STOP_BRAKE"
    BROOD_SQUAT = "BROOD_SQUAT"
    STANDUP = "STANDUP"
    PICKUP = "PICKUP"


@dataclass(frozen=True)
class SkillSpec:
    """Resolved skill policy entry with provenance, SHA-256, and verification status."""

    name: str
    onnx_path: Path
    sha256: str
    status: str  # "verified" | "fallback_wip" | "custom_override"
    source: str
    policy_json: Path | None = None
    phase_hz: float = 0.0
    clock_mode: str = "fixed_non_cyclic"
    abi: str = "v2_266"
    squat_manifest: Path | None = None
    notes: str = ""

    @property
    def hud_tag(self) -> str:
        return "[VERIFIED]" if self.status == "verified" else "[WIP]"

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "onnx_path": str(self.onnx_path),
            "sha256": self.sha256,
            "status": self.status,
            "verified": self.status == "verified",
            "source": self.source,
            "policy_json": str(self.policy_json) if self.policy_json is not None else None,
            "phase_hz": float(self.phase_hz),
            "clock_mode": self.clock_mode,
            "abi": self.abi,
            "squat_manifest": str(self.squat_manifest) if self.squat_manifest is not None else None,
            "notes": self.notes,
        }


@dataclass
class SkillRegistry:
    """Hot-swappable mapping of the 5 unified Goose V0.3R3 V2 skills."""

    skills: dict[str, SkillSpec]
    artifacts_root: Path
    manifest_path: Path | None = None
    loaded_from_manifest: bool = False
    candidates: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def get(self, name: str) -> SkillSpec:
        return self.skills[name]


@dataclass
class ControlInput:
    """Per-tick 50 Hz high-level character control command (from TeleopInputController or script)."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    sprint: bool = False
    movement_active: bool = False
    request_squat_toggle: bool = False
    request_standup: bool = False
    request_fall_push: bool = False
    request_pickup_toggle: bool = False
    manual_neck_active: bool = False
    neck_yaw: float = 0.0
    neck_pitch: float = 0.0
    neck_mid_pitch: float = 0.0
    head_pitch: float = 0.0
    head_roll: float = 0.0
    beak_probe: bool = False
    beak_probe_target: float = -0.35


@dataclass
class StepTelemetry:
    """Complete per-tick physics, character, actuator, and timing telemetry."""

    tick: int
    sim_time_s: float
    state: SkillState
    active_skill: str
    skill_status: str
    skill_hud_tag: str
    blend_remaining: int
    max_target_delta_rad: float
    beak_target_rad: float
    speed_m_s: float
    body_vx_m_s: float
    body_vy_m_s: float
    yaw_rate_rad_s: float
    torso_z_m: float
    z_err_mm: float
    up_z: float
    phase_hz: float
    neck_yaw_cmd_rad: float
    procedural_look_rad: float
    battery_v: float
    battery_pct: float
    thermal_pct: float
    cargo_state: str
    fallen: bool
    step_ms: float
    status_banner: str
    targets: np.ndarray


# ---------------------------------------------------------------------------
# Policy Receipt & Registry Resolution
# ---------------------------------------------------------------------------


def _find_policy_json(onnx_path: Path, explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return Path(explicit) if Path(explicit).is_file() else None
    stem = onnx_path.stem
    candidates: list[Path] = []
    if stem == "locomotion_run":
        candidates.append(onnx_path.with_name("policy_locomotion_run.json"))
    if stem == "bc_actor":
        candidates.append(onnx_path.with_name("bc_policy.json"))
    if stem == "actor_best":
        candidates.append(onnx_path.with_name("policy_best.json"))
    if stem.startswith("actor_"):
        suffix = stem.removeprefix("actor_")
        candidates.append(onnx_path.with_name(f"policy_{suffix}.json"))
    candidates.append(onnx_path.with_name("policy.json"))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _read_policy_meta(policy_json: Path | None, default_phase_hz: float) -> tuple[float, str]:
    if policy_json is None or not policy_json.is_file():
        mode = "cyclic" if default_phase_hz > 0.0 else "fixed_non_cyclic"
        return default_phase_hz, mode
    data = json.loads(policy_json.read_text(encoding="utf-8"))
    phase_hz = float(data.get("phase_hz", default_phase_hz))
    clock_mode = str(data.get("clock_mode", "cyclic" if phase_hz > 0.0 else "fixed_non_cyclic"))
    return phase_hz, clock_mode


def _resolve_eval_final(eval_json: Path, *, allow_option_a: bool = False) -> tuple[Path, bool, str] | None:
    if not eval_json.is_file():
        return None
    try:
        data = json.loads(eval_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    passed = bool(data.get("pass"))
    option_a = bool(allow_option_a and data.get("option_a_pass"))
    if not (passed or option_a):
        return None
    actor_str = data.get("actor")
    if not actor_str:
        return None
    actor_path = Path(actor_str)
    if not actor_path.is_file():
        return None
    if passed:
        return actor_path, True, f"eval:{eval_json.name} (pass=true)"
    return actor_path, False, f"eval:{eval_json.name} (option_a_pass=true)"


def _default_squat_manifest() -> Path:
    for base in (V1_OUTPUT, SQUAT_RELEASE_DIR.parent, _MAIN_V1_ARTIFACTS):
        rel = base / "squat_phase_release/release.json"
        if rel.is_file():
            return rel
    for base in (V1_OUTPUT, SQUAT_RELEASE_DIR.parent, _MAIN_V1_ARTIFACTS):
        actor = base / "squat_phase_ppo_round2/actor.onnx"
        if actor.is_file():
            return actor
    doc_actor = Path(__file__).resolve().parents[4] / "Bevy_Sim2Sim/docs/goose_v03r3_ppo_v2/models/brood_squat/actor.onnx"
    if doc_actor.is_file():
        return doc_actor
    return V1_OUTPUT / "squat_phase_release/release.json"


def _build_v2_spec(
    name: str,
    onnx_path: Path,
    *,
    status: str,
    source: str,
    default_phase_hz: float,
    policy_json: Path | None = None,
    notes: str = "",
) -> SkillSpec:
    resolved = Path(onnx_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Skill {name!r} ONNX not found: {resolved}")
    pjson = _find_policy_json(resolved, policy_json)
    phase_hz, clock_mode = _read_policy_meta(pjson, default_phase_hz)
    return SkillSpec(
        name=name,
        onnx_path=resolved,
        sha256=digest(resolved),
        status=status,
        source=source,
        policy_json=pjson,
        phase_hz=phase_hz,
        clock_mode=clock_mode,
        abi="v2_266",
        notes=notes,
    )


def _build_squat_spec(squat_manifest: Path, *, status: str = "verified", source: str = "squat_phase_release") -> SkillSpec:
    mpath = Path(squat_manifest).resolve()
    if mpath.is_file() and mpath.suffix == ".json":
        files = verify_squat_manifest(mpath)
        squat_onnx = files["squat_actor"]
        squat_policy = files.get("squat_policy")
        return SkillSpec(
            name="brood_squat",
            onnx_path=squat_onnx,
            sha256=digest(squat_onnx),
            status=status,
            source=source,
            policy_json=squat_policy,
            phase_hz=0.0,
            clock_mode="phase_spline_11s",
            abi="squat_phase_v1",
            squat_manifest=mpath,
            notes="Verified 96/96 PASS finite brood-squat phase actor",
        )
    if mpath.is_file() and mpath.suffix == ".onnx":
        pjson = mpath.with_name("policy.json")
        is_verified_round2 = (
            source == "squat_phase_release"
            and mpath.parent.name in ("squat_phase_ppo_round2", "brood_squat")
        )
        return SkillSpec(
            name="brood_squat",
            onnx_path=mpath,
            sha256=digest(mpath),
            status=status,
            source=source,
            policy_json=pjson if pjson.is_file() else None,
            phase_hz=0.0,
            clock_mode="phase_spline_11s",
            abi="squat_phase_v1",
            squat_manifest=None,
            notes=(
                "Verified 96/96 PASS finite brood-squat phase actor"
                if is_verified_round2
                else "Direct brood-squat ONNX override"
            ),
        )
    raise FileNotFoundError(f"Brood squat manifest or ONNX not found: {mpath}")


def _load_registry_from_manifest(manifest_path: Path, root: Path) -> SkillRegistry | None:
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    raw_skills = data.get("skills")
    if not isinstance(raw_skills, dict):
        return None
    required = ("walk", "run", "brood_squat", "standup", "pickup")
    if not all(k in raw_skills for k in required):
        return None
    skills: dict[str, SkillSpec] = {}
    for name in required:
        entry = raw_skills[name]
        onnx_p = Path(entry["onnx_path"])
        if not onnx_p.is_file():
            return None
        actual_sha = digest(onnx_p)
        expected_sha = entry.get("sha256")
        if expected_sha and actual_sha != expected_sha:
            return None
        pjson = Path(entry["policy_json"]) if entry.get("policy_json") else None
        sq_man = Path(entry["squat_manifest"]) if entry.get("squat_manifest") else None
        skills[name] = SkillSpec(
            name=name,
            onnx_path=onnx_p.resolve(),
            sha256=actual_sha,
            status=str(entry.get("status", "fallback_wip")),
            source=str(entry.get("source", f"manifest:{manifest_path.name}")),
            policy_json=pjson if (pjson is not None and pjson.is_file()) else None,
            phase_hz=float(entry.get("phase_hz", 0.0)),
            clock_mode=str(entry.get("clock_mode", "fixed_non_cyclic")),
            abi=str(entry.get("abi", "v2_266")),
            squat_manifest=sq_man if (sq_man is not None and sq_man.is_file()) else None,
            notes=str(entry.get("notes", "")),
        )
    return SkillRegistry(
        skills=skills,
        artifacts_root=root,
        manifest_path=manifest_path.resolve(),
        loaded_from_manifest=True,
        candidates=dict(data.get("candidates", {})),
    )


def resolve_skill_registry(
    *,
    artifacts_root: Path | str | None = None,
    manifest_path: Path | str | None = None,
    use_manifest: bool = True,
    walk_onnx: Path | str | None = None,
    run_onnx: Path | str | None = None,
    standup_onnx: Path | str | None = None,
    pickup_onnx: Path | str | None = None,
    squat_manifest: Path | str | None = None,
    prefer_stately_walk: bool = False,
) -> SkillRegistry:
    """Resolve the 5 runtime skills from manifest.json or best available checkpoints + CLI overrides."""
    root = Path(artifacts_root) if artifacts_root is not None else shared_artifacts_root()
    mpath = Path(manifest_path) if manifest_path is not None else root / "release/manifest.json"

    registry: SkillRegistry | None = None
    if use_manifest:
        registry = _load_registry_from_manifest(mpath, root)

    if registry is None:
        eval_dir = root / "eval"
        candidates: dict[str, list[dict[str, Any]]] = {"walk": [], "run": [], "standup": [], "pickup": []}

        # 1. RUN (VERIFIED 235/240 PASS, phase_hz=1.85)
        run_eval = _resolve_eval_final(eval_dir / "run_final.json")
        if run_eval is not None:
            run_path, is_ver, src = run_eval
            run_spec = _build_v2_spec(
                "run",
                run_path,
                status="verified" if is_ver else "fallback_wip",
                source=src,
                default_phase_hz=DEFAULT_RUN_PHASE_HZ,
                notes="Verified 235/240 blind PASS anti-race-walk running policy",
            )
        else:
            run_path = root / "run/iter32_24v_final_cpu/locomotion_run.onnx"
            run_spec = _build_v2_spec(
                "run",
                run_path,
                status="verified",
                source="run/iter32_24v_final_cpu/locomotion_run.onnx",
                default_phase_hz=DEFAULT_RUN_PHASE_HZ,
                notes="Verified 235/240 blind PASS anti-race-walk running policy",
            )

        # 2. BROOD_SQUAT (VERIFIED 96/96 PASS)
        squat_spec = _build_squat_spec(_default_squat_manifest())

        # 3. WALK (prefer eval/walk_final.json pass=true -> optional stately v6 -> fallback v41/actor_00012.onnx)
        stately_v6 = root / "walk/stage1_stately_v6/actor.onnx"
        v41_012 = root / "walk/stage2_terrain_v41/actor_00012.onnx"
        if stately_v6.is_file():
            candidates["walk"].append(
                {
                    "path": str(stately_v6.resolve()),
                    "sha256": digest(stately_v6),
                    "notes": "stage1_stately_v6 training candidate (not yet blind-verified; pass --walk-onnx to test)",
                }
            )
        if v41_012.is_file():
            candidates["walk"].append(
                {
                    "path": str(v41_012.resolve()),
                    "sha256": digest(v41_012),
                    "notes": "stage2_terrain_v41 actor_00012 omni-walk + full-height stop fallback",
                }
            )
        walk_eval = _resolve_eval_final(eval_dir / "walk_final.json")
        if walk_eval is not None:
            w_path, is_ver, src = walk_eval
            walk_spec = _build_v2_spec(
                "walk",
                w_path,
                status="verified" if is_ver else "fallback_wip",
                source=src,
                default_phase_hz=DEFAULT_WALK_PHASE_HZ,
                notes="Verified blind PASS walk policy",
            )
        elif prefer_stately_walk and stately_v6.is_file():
            walk_spec = _build_v2_spec(
                "walk",
                stately_v6,
                status="fallback_wip",
                source="walk/stage1_stately_v6/actor.onnx",
                default_phase_hz=0.95,
                notes="Explicitly requested stage1_stately_v6 WIP candidate",
            )
        else:
            walk_spec = _build_v2_spec(
                "walk",
                v41_012,
                status="fallback_wip",
                source="walk/stage2_terrain_v41/actor_00012.onnx",
                default_phase_hz=DEFAULT_WALK_PHASE_HZ,
                notes="Omni-walk + full-height stand fallback pending Wave 1 walk_final.json",
            )

        # 4. STANDUP (prefer eval/standup_final.json -> fallback ppo_4dir_noninv_v16/actor_best.onnx)
        su_v16 = root / "standup/ppo_4dir_noninv_v16/actor_best.onnx"
        if su_v16.is_file():
            candidates["standup"].append(
                {
                    "path": str(su_v16.resolve()),
                    "sha256": digest(su_v16),
                    "notes": "ppo_4dir_noninv_v16 actor_best (4/4 directions smoke-tested)",
                }
            )
        su_eval = _resolve_eval_final(eval_dir / "standup_final.json", allow_option_a=True)
        if su_eval is not None:
            su_path, is_ver, src = su_eval
            standup_spec = _build_v2_spec(
                "standup",
                su_path,
                status="verified" if is_ver else "fallback_wip",
                source=src,
                default_phase_hz=0.0,
                notes="Standup policy from standup_final.json",
            )
        else:
            standup_spec = _build_v2_spec(
                "standup",
                su_v16,
                status="fallback_wip",
                source="standup/ppo_4dir_noninv_v16/actor_best.onnx",
                default_phase_hz=0.0,
                notes="4-direction non-inverted standup fallback pending Wave 1 standup_final.json",
            )

        # 5. PICKUP (prefer eval/pickup_final.json -> iter12_v50_bc_ready/bc_actor.onnx -> iter11_cf_pickup/bc_actor.onnx)
        pu_v50 = root / "pickup/iter12_v50_bc_ready/bc_actor.onnx"
        pu_v11 = root / "pickup/iter11_cf_pickup/bc_actor.onnx"
        if pu_v50.is_file():
            candidates["pickup"].append(
                {
                    "path": str(pu_v50.resolve()),
                    "sha256": digest(pu_v50),
                    "notes": "iter12_v50_bc_ready 7/7 BC-CHECK verified warmstart fallback",
                }
            )
        if pu_v11.is_file():
            candidates["pickup"].append(
                {
                    "path": str(pu_v11.resolve()),
                    "sha256": digest(pu_v11),
                    "notes": "iter11_cf_pickup bc_actor warmstart fallback",
                }
            )
        pu_eval = _resolve_eval_final(eval_dir / "pickup_final.json")
        if pu_eval is not None:
            pu_path, is_ver, src = pu_eval
            pickup_spec = _build_v2_spec(
                "pickup",
                pu_path,
                status="verified" if is_ver else "fallback_wip",
                source=src,
                default_phase_hz=0.0,
                notes="Verified blind PASS pickup policy",
            )
        elif pu_v50.is_file():
            pickup_spec = _build_v2_spec(
                "pickup",
                pu_v50,
                status="fallback_wip",
                source="pickup/iter12_v50_bc_ready/bc_actor.onnx",
                default_phase_hz=0.0,
                notes="7/7 BC-CHECK verified v50 CF pickup warmstart fallback pending Wave 1 pickup_final.json",
            )
        else:
            pickup_spec = _build_v2_spec(
                "pickup",
                pu_v11,
                status="fallback_wip",
                source="pickup/iter11_cf_pickup/bc_actor.onnx",
                default_phase_hz=0.0,
                notes="CF pickup BC fallback pending Wave 1 pickup_final.json",
            )

        registry = SkillRegistry(
            skills={
                "walk": walk_spec,
                "run": run_spec,
                "brood_squat": squat_spec,
                "standup": standup_spec,
                "pickup": pickup_spec,
            },
            artifacts_root=root,
            manifest_path=mpath,
            loaded_from_manifest=False,
            candidates=candidates,
        )

    # Apply explicit CLI overrides
    if walk_onnx is not None:
        registry.skills["walk"] = _build_v2_spec(
            "walk",
            Path(walk_onnx),
            status="fallback_wip",
            source="cli:--walk-onnx",
            default_phase_hz=DEFAULT_WALK_PHASE_HZ,
            notes="CLI override",
        )
    if run_onnx is not None:
        registry.skills["run"] = _build_v2_spec(
            "run",
            Path(run_onnx),
            status="fallback_wip",
            source="cli:--run-onnx",
            default_phase_hz=DEFAULT_RUN_PHASE_HZ,
            notes="CLI override",
        )
    if standup_onnx is not None:
        registry.skills["standup"] = _build_v2_spec(
            "standup",
            Path(standup_onnx),
            status="fallback_wip",
            source="cli:--standup-onnx",
            default_phase_hz=0.0,
            notes="CLI override",
        )
    if pickup_onnx is not None:
        registry.skills["pickup"] = _build_v2_spec(
            "pickup",
            Path(pickup_onnx),
            status="fallback_wip",
            source="cli:--pickup-onnx",
            default_phase_hz=0.0,
            notes="CLI override",
        )
    if squat_manifest is not None:
        registry.skills["brood_squat"] = _build_squat_spec(
            Path(squat_manifest),
            status="verified",
            source="cli:--squat-manifest",
        )

    return registry


def write_release_manifest(registry: SkillRegistry, out_path: Path | str | None = None) -> Path:
    """Write release/manifest.json with SHA-256 checksums and honest verification status."""
    dest = Path(out_path) if out_path is not None else registry.artifacts_root / "release/manifest.json"
    payload = {
        "schema": MANIFEST_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifacts_root": str(registry.artifacts_root),
        "abi_version": V2_ABI_VERSION,
        "control_hz": round(1.0 / POLICY_DT),
        "transition_blend_ticks": BLEND_TICKS,
        "transition_max_delta_rad": MAX_BLEND_DELTA_RAD,
        "all_verified": all(s.status == "verified" for s in registry.skills.values()),
        "skills": {name: spec.to_manifest_dict() for name, spec in registry.skills.items()},
        "candidates": registry.candidates,
    }
    write_json(dest, payload)
    registry.manifest_path = dest.resolve()
    return dest


# ---------------------------------------------------------------------------
# World Builder (Corner + Scene + Cargo + CF Implicit Beak KD)
# ---------------------------------------------------------------------------


class _CFImplicitTerrainWorld(_CFImplicitBeakMixin, NativeWorld):
    """NativeWorld on a pinned terrain model with CF implicit beak damping."""

    def __init__(self, mass: str = "light", hot: bool = False, model: Any = None) -> None:
        self._base_beak_damping = None
        super().__init__(mass=mass, hot=hot, model=model)


def build_runtime_world(
    *,
    corner: str = "light_cold",
    scene: str = "flat",
    cargo: str | None = None,
    cf_implicit_beak_kd: bool = False,
    cargo_pose: CargoPose | None = None,
) -> NativeWorld:
    """Build the shared MuJoCo 3.15.0 CPU world matching corner, terrain, cargo, and beak damping flags."""
    if corner not in CORNER_MAP:
        raise ValueError(f"Unknown corner {corner!r}; expected one of {sorted(CORNER_MAP)}")
    mass, hot = CORNER_MAP[corner]

    if cargo is not None:
        if cargo not in CARGO_KINDS:
            raise ValueError(f"Unknown cargo {cargo!r}; expected one of {CARGO_KINDS}")
        if scene != "flat":
            raise ValueError("Cargo worlds currently support scene='flat' only")
        pose = cargo_pose if cargo_pose is not None else CargoPose(x=0.40, y=0.0, yaw=0.0, drop_height=0.0001)
        if cf_implicit_beak_kd:
            return CFImplicitBeakCargoWorld(kind=cargo, pose=pose, mass=mass, hot=hot)
        return CargoWorld(kind=cargo, pose=pose, mass=mass, hot=hot)

    if scene == "flat":
        if cf_implicit_beak_kd:
            return CFImplicitBeakWorld(mass=mass, hot=hot)
        return NativeWorld(mass=mass, hot=hot)

    model = load_terrain_model(mass, scene)
    if cf_implicit_beak_kd:
        return _CFImplicitTerrainWorld(mass=mass, hot=hot, model=model)
    return NativeWorld(mass=mass, hot=hot, model=model)


# ---------------------------------------------------------------------------
# Loaded Policy Adapters (Stateless Inference; Runtime Owns Shared State)
# ---------------------------------------------------------------------------


class _LoadedV2Policy:
    """Stateless 266-D -> 18-D ONNX actor enforcing V2 ABI, receipt SHA-256, and quiet-beak probe."""

    def __init__(self, spec: SkillSpec, *, verify_receipt: bool = True) -> None:
        self.spec = spec
        if verify_receipt and spec.policy_json is not None and spec.policy_json.is_file():
            receipt = json.loads(spec.policy_json.read_text(encoding="utf-8"))
            if "abi_version" in receipt and int(receipt["abi_version"]) != V2_ABI_VERSION:
                raise ValueError(f"Policy {spec.name} ABI {receipt['abi_version']} != {V2_ABI_VERSION}")
            if receipt.get("actor") == spec.onnx_path.name and receipt.get("actor_sha256") not in (None, spec.sha256):
                raise ValueError(f"Policy {spec.name} SHA-256 mismatch against {spec.policy_json}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(spec.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        in_meta = self.session.get_inputs()
        out_meta = self.session.get_outputs()
        if (
            len(in_meta) != 1
            or len(out_meta) != 1
            or in_meta[0].name != "obs"
            or out_meta[0].name != "targets"
            or in_meta[0].shape[-1] != V2_OBS_DIM
            or out_meta[0].shape[-1] != N_JOINTS
        ):
            raise ValueError(f"Actor {spec.onnx_path} does not match 266-D -> 18-D V2 ABI")
        self._verify_quiet_beak_probe()

    def _verify_quiet_beak_probe(self) -> None:
        probe = np.zeros((2, V2_OBS_DIM), dtype=np.float32)
        probe[:, OBS_DIM - COMMAND_DIM - N_JOINTS : OBS_DIM - COMMAND_DIM] = -0.5
        probe[0, OBS_DIM - COMMAND_DIM + MODES.index("stand")] = 1.0
        probe[1, OBS_DIM - COMMAND_DIM + MODES.index("velocity")] = 1.0
        probe[:, OBS_DIM:] = np.asarray(NON_CYCLIC_CLOCK, dtype=np.float32)
        out = self.session.run(["targets"], {"obs": probe})[0]
        if out.shape != (2, N_JOINTS) or not np.isfinite(out).all():
            raise ValueError(f"Actor {self.spec.onnx_path} failed finiteness probe")
        if np.any(out[:, BEAK_AXIS] != 0.0):
            raise ValueError(f"Actor {self.spec.onnx_path} violated quiet-beak probe")

    def predict(self, obs_266: np.ndarray) -> np.ndarray:
        out = self.session.run(["targets"], {"obs": obs_266[None, :].astype(np.float32, copy=False)})[0][0]
        return np.asarray(out, dtype=np.float32)


class _LoadedSquatPolicy:
    """Faithful adapter for verified squat_phase_ppo_round2/actor.onnx over shared NativeWorld."""

    def __init__(self, spec: SkillSpec) -> None:
        self.spec = spec
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(spec.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inputs = [(i.name, i.shape[-1]) for i in self.session.get_inputs()]
        outputs = [(o.name, o.shape[-1]) for o in self.session.get_outputs()]
        if inputs != [("command", 2), ("encoders", 36), ("balance", 6)] or outputs != [("targets", N_JOINTS)]:
            raise ValueError(f"Unexpected squat ONNX signature: {inputs} -> {outputs}")

    def predict(self, world: NativeWorld, phase_tick: int, look_yaw_rad: float = 0.0) -> np.ndarray:
        clamped_tick = int(np.clip(phase_tick, 0, SQUAT_TICKS - 1))
        yaw_clamped = float(np.clip(look_yaw_rad, -math.pi / 12.0, math.pi / 12.0))
        qpos, qvel = world.data.qpos, world.data.qvel
        command = np.array([[POLICY_DT * clamped_tick, yaw_clamped]], dtype=np.float32)
        encoders = squat_measure_state(world.spec, qpos, qvel).astype(np.float32)[None]
        qw, qx, qy, qz = qpos[3:7].astype(np.float32)
        down = np.array(
            [2.0 * (qw * qy - qx * qz), -2.0 * (qw * qx + qy * qz), 2.0 * (qx * qx + qy * qy) - 1.0],
            dtype=np.float32,
        )
        balance = np.concatenate((down, qvel[3:6].astype(np.float32)))[None]
        out = self.session.run(["targets"], {"command": command, "encoders": encoders, "balance": balance})[0][0]
        targets = np.asarray(out, dtype=np.float32)
        targets[BEAK_AXIS] = 0.0
        return targets


# ---------------------------------------------------------------------------
# Unified Runtime (C3 Character & Seamless Multi-Model Switching)
# ---------------------------------------------------------------------------


class UnifiedRuntime:
    """50 Hz multi-skill Goose V0.3R3 character runtime with hot-swappable policies."""

    def __init__(
        self,
        world: NativeWorld,
        registry: SkillRegistry,
        *,
        auto_fall_enabled: bool = True,
        placement_xy: tuple[float, float] | None = None,
    ) -> None:
        self.world = world
        self.registry = registry
        self.auto_fall_enabled = bool(auto_fall_enabled)

        self.policies: dict[str, _LoadedV2Policy] = {
            name: _LoadedV2Policy(registry.skills[name])
            for name in ("walk", "run", "standup", "pickup")
        }
        self.squat_policy = _LoadedSquatPolicy(registry.skills["brood_squat"])

        self._lo = self.world.spec.command_ranges[:, 0].astype(np.float32)
        self._hi = self.world.spec.command_ranges[:, 1].astype(np.float32)
        self._neutral = self.world.spec.neutral.astype(np.float32)
        self._torso_id = int(self.world.model.body("torso").id)

        self.has_cargo = hasattr(self.world, "cargo")
        self.placement_xy: tuple[float, float] = (
            placement_xy if placement_xy is not None else (0.40, 0.28)
        )
        self.pickup_grader: PickupGrader | None = None

        self.reset()

    def reset(self, *, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None) -> None:
        """Reset MuJoCo plant, shared proprio buffer, oscillator, and state machine."""
        self.world.reset(qpos=qpos, qvel=qvel)
        self.state = SkillState.STAND
        self.active_actor_key = "walk"
        self.tick_count = 0
        self.history: np.ndarray | None = None
        self.last_targets = self._neutral.copy()
        self.prev_encoded = np.zeros(N_JOINTS, dtype=np.float32)
        self.phase = 0.0
        self.phase_hz = max(0.5, float(self.registry.skills["walk"].phase_hz or DEFAULT_WALK_PHASE_HZ))
        self.blend_remaining = 0

        self.procedural_neck_yaw = 0.0
        self.fall_counter = 0
        self.fall_push_remaining = 0
        self.fall_push_sign = 1.0

        self.sprint_gather_ticks = 0
        self.sprint_ticks = 0
        self.stop_source = "walk"
        self.stop_ticks = 0
        self.stop_settled_ticks = 0

        self.squat_phase_tick = 0
        self.squat_substate = "descend"
        self.squat_entry_anchor: np.ndarray | None = None
        self.squat_exit_tick = 0
        self.squat_rise_requested = False
        self.squat_pending_after_stop = False

        self.standup_ticks = 0
        self.standup_settled_ticks = 0

        self.pickup_pending_after_stop = False
        self.pickup_ticks = 0
        if self.has_cargo:
            self.pickup_grader = PickupGrader(self.world, placement_xy=self.placement_xy)
        else:
            self.pickup_grader = None

        self.status_banner = ""
        self._banner_ticks = 0
        self.events: list[dict[str, Any]] = []
        self._last_thermal_pct = 0.0
        self._last_battery_v = float(np.mean(self.world.drive.motor_v))

    def hot_swap(
        self,
        skill_name: str,
        onnx_or_manifest_path: Path | str,
        *,
        policy_json: Path | str | None = None,
        status: str = "fallback_wip",
        source: str = "hot_swap",
    ) -> SkillSpec:
        """Hot-swap a skill policy live without resetting physics or proprio history."""
        if skill_name not in self.registry.skills:
            raise ValueError(f"Unknown skill {skill_name!r}")
        if skill_name == "brood_squat":
            new_spec = _build_squat_spec(Path(onnx_or_manifest_path), status=status, source=source)
            new_policy = _LoadedSquatPolicy(new_spec)
            self.squat_policy = new_policy
        else:
            default_hz = (
                DEFAULT_RUN_PHASE_HZ
                if skill_name == "run"
                else DEFAULT_WALK_PHASE_HZ
                if skill_name == "walk"
                else 0.0
            )
            new_spec = _build_v2_spec(
                skill_name,
                Path(onnx_or_manifest_path),
                status=status,
                source=source,
                default_phase_hz=default_hz,
                policy_json=Path(policy_json) if policy_json is not None else None,
            )
            new_policy = _LoadedV2Policy(new_spec)
            self.policies[skill_name] = new_policy

        self.registry.skills[skill_name] = new_spec
        if self.active_actor_key == skill_name:
            self.blend_remaining = BLEND_TICKS
        self._set_banner(f"Hot-swapped {skill_name} -> {new_spec.onnx_path.name} {new_spec.hud_tag}")
        self.events.append(
            {
                "tick": self.tick_count,
                "event": "hot_swap",
                "skill": skill_name,
                "onnx_path": str(new_spec.onnx_path),
                "sha256": new_spec.sha256,
                "status": new_spec.status,
            }
        )
        return new_spec

    def reload_from_manifest(self, manifest_path: Path | str | None = None) -> list[str]:
        """Reload any skills whose ONNX SHA-256 changed in release/manifest.json."""
        mpath = Path(manifest_path) if manifest_path is not None else self.registry.manifest_path
        if mpath is None or not mpath.is_file():
            return []
        fresh = _load_registry_from_manifest(mpath, self.registry.artifacts_root)
        if fresh is None:
            return []
        swapped: list[str] = []
        for name, spec in fresh.skills.items():
            cur = self.registry.skills[name]
            if spec.sha256 != cur.sha256 or spec.status != cur.status:
                target = spec.squat_manifest if (name == "brood_squat" and spec.squat_manifest is not None) else spec.onnx_path
                self.hot_swap(name, target, policy_json=spec.policy_json, status=spec.status, source=spec.source)
                swapped.append(name)
        return swapped

    def _set_banner(self, text: str, ticks: int = 125) -> None:
        self.status_banner = text
        self._banner_ticks = ticks

    def _encode_targets(self, targets: np.ndarray) -> np.ndarray:
        offset = targets.astype(np.float32) - self._neutral
        span = np.maximum(np.where(offset < 0.0, self._neutral - self._lo, self._hi - self._neutral), 1e-8)
        return np.clip(offset / span, -1.0, 1.0)

    def _update_shared_history(self) -> tuple[np.ndarray, np.ndarray]:
        d, s = self.world.data, self.world.spec
        qw, qx, qy, qz = d.qpos[3:7].astype(np.float32)
        gravity = np.array(
            [2.0 * (qw * qy - qx * qz), -2.0 * (qw * qx + qy * qz), 2.0 * (qx * qx + qy * qy) - 1.0],
            dtype=np.float32,
        )
        angvel = d.qvel[3:6].astype(np.float32)
        frame = np.concatenate(
            (
                gravity,
                angvel,
                (d.qpos[s.qpos_adr] - s.neutral).astype(np.float32),
                d.qvel[s.qvel_adr].astype(np.float32),
                self.prev_encoded,
            )
        ).astype(np.float32)
        if self.history is None:
            self.history = np.tile(frame, (4, 1))
        else:
            self.history[:-1] = self.history[1:].copy()
            self.history[-1] = frame
        return gravity, angvel

    def _advance_clock(self, target_hz: float, *, cyclic: bool) -> np.ndarray:
        if not cyclic or target_hz <= 0.0:
            return np.asarray(NON_CYCLIC_CLOCK, dtype=np.float32)
        delta_hz = float(np.clip(target_hz - self.phase_hz, -PHASE_HZ_SLEW_PER_TICK, PHASE_HZ_SLEW_PER_TICK))
        self.phase_hz = max(0.25, self.phase_hz + delta_hz)
        clock = np.array([math.sin(self.phase), math.cos(self.phase)], dtype=np.float32)
        self.phase = (self.phase + math.tau * self.phase_hz * POLICY_DT) % math.tau
        return clock

    def _switch_state(self, new_state: SkillState, reason: str = "") -> None:
        if new_state == self.state:
            return
        old = self.state
        self.state = new_state
        self.events.append(
            {
                "tick": self.tick_count,
                "event": "state_transition",
                "from": old.value,
                "to": new_state.value,
                "reason": reason,
            }
        )

    def _switch_actor(self, new_actor_key: str) -> None:
        if new_actor_key != self.active_actor_key:
            old = self.active_actor_key
            self.active_actor_key = new_actor_key
            self.blend_remaining = BLEND_TICKS
            self.events.append(
                {
                    "tick": self.tick_count,
                    "event": "model_switch",
                    "from": old,
                    "to": new_actor_key,
                    "blend_ticks": BLEND_TICKS,
                }
            )

    def _torso_kinematics(self) -> tuple[float, float, float, float, float, float]:
        d = self.world.data
        qw, qx, qy, qz = map(float, d.qpos[3:7])
        up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        yaw = float(qpos_yaw(d.qpos))
        cy, sy = math.cos(yaw), math.sin(yaw)
        vx_w, vy_w = float(d.qvel[0]), float(d.qvel[1])
        body_vx = cy * vx_w + sy * vy_w
        body_vy = -sy * vx_w + cy * vy_w
        speed = math.hypot(vx_w, vy_w)
        yaw_rate = float(d.qvel[5])
        z_err_mm = (float(d.qpos[2]) - float(self.world.spec.stand[2])) * 1000.0
        return up_z, speed, body_vx, body_vy, yaw_rate, z_err_mm

    def _build_command(
        self,
        mode: str,
        *,
        vx: float = 0.0,
        vy: float = 0.0,
        wz: float = 0.0,
        neck_yaw: float = 0.0,
        neck_pitch: float = 0.0,
        neck_mid_pitch: float = 0.0,
        head_pitch: float = 0.0,
        head_roll: float = 0.0,
        beak_cmd: float = 0.0,
    ) -> np.ndarray:
        cmd = np.zeros(COMMAND_DIM, dtype=np.float32)
        cmd[MODES.index(mode)] = 1.0
        cmd[CMD["body_vx"]] = float(vx)
        cmd[CMD["body_vy"]] = float(vy)
        cmd[CMD["body_yaw_rate"]] = float(wz)
        cmd[CMD["neck_yaw"]] = float(neck_yaw)
        cmd[CMD["neck_pitch"]] = float(neck_pitch)
        cmd[CMD["neck_mid_pitch"]] = float(neck_mid_pitch)
        cmd[CMD["head_pitch"]] = float(head_pitch)
        cmd[CMD["head_roll"]] = float(head_roll)
        cmd[CMD["beak"]] = float(beak_cmd)
        return cmd

    def _enter_stop_brake(self, source_actor: str, reason: str) -> None:
        self.stop_source = source_actor
        self.stop_ticks = 0
        self.stop_settled_ticks = 0
        self.sprint_gather_ticks = 0
        self._switch_state(SkillState.STOP_BRAKE, reason)

    def _enter_brood_squat(self) -> None:
        self.squat_phase_tick = 0
        self.squat_substate = "descend"
        self.squat_entry_anchor = self.last_targets.copy()
        self.squat_exit_tick = 0
        self.squat_rise_requested = False
        self.squat_pending_after_stop = False
        self._switch_state(SkillState.BROOD_SQUAT, "brood_squat_start")

    def _enter_standup(self, reason: str) -> None:
        self.standup_ticks = 0
        self.standup_settled_ticks = 0
        self.squat_pending_after_stop = False
        self.pickup_pending_after_stop = False
        self.sprint_gather_ticks = 0
        self._switch_state(SkillState.STANDUP, reason)

    def _enter_pickup(self) -> None:
        self.pickup_pending_after_stop = False
        self.pickup_ticks = 0
        if self.has_cargo:
            self.pickup_grader = PickupGrader(self.world, placement_xy=self.placement_xy)
        self._switch_state(SkillState.PICKUP, "pickup_start")

    def _cargo_status_label(self) -> str:
        if not self.has_cargo:
            return "NONE"
        if self.pickup_grader is None:
            return "READY"
        if self.pickup_grader.place_at is not None:
            return "PLACED"
        if self.pickup_grader.pickup_at is not None:
            return "CARRYING"
        if self.state == SkillState.PICKUP:
            return "APPROACHING"
        return f"READY ({self.world.cargo.kind})"

    def _compute_fall_push_wrench(self) -> np.ndarray | None:
        if self.fall_push_remaining <= 0:
            return None
        self.fall_push_remaining -= 1
        yaw = float(qpos_yaw(self.world.data.qpos))
        cy, sy = math.cos(yaw), math.sin(yaw)
        # Apply body-frame roll torque around robot forward (+X) axis so robot tips cleanly onto its side
        tx_body = self.fall_push_sign * FALL_PUSH_ROLL_TORQUE_NM
        wrench = np.zeros((self.world.model.nbody, 6), dtype=np.float64)
        wrench[self._torso_id, 3] = cy * tx_body
        wrench[self._torso_id, 4] = sy * tx_body
        return wrench

    def step(self, ctrl: ControlInput) -> StepTelemetry:
        """Execute one deterministic 50 Hz control + physics tick."""
        t0 = time.perf_counter()
        if self._banner_ticks > 0:
            self._banner_ticks -= 1
            if self._banner_ticks == 0:
                self.status_banner = ""

        # 1. Update shared continuous 4x60 proprioception history BEFORE state inference
        self._update_shared_history()
        up_z, speed, body_vx, body_vy, yaw_rate, z_err_mm = self._torso_kinematics()

        # 2. Handle test fall push trigger (X)
        if ctrl.request_fall_push:
            self.fall_push_remaining = FALL_PUSH_TICKS
            self.fall_push_sign = -self.fall_push_sign
            self._set_banner("Test lateral fall push applied (X)")

        # 3. Auto-fall detection (up_z < 0.55 for >= 10 ticks -> STANDUP)
        if up_z < AUTO_FALL_UP_Z:
            self.fall_counter += 1
        else:
            self.fall_counter = 0

        fallen_detected = self.fall_counter >= AUTO_FALL_TICKS
        if (
            self.auto_fall_enabled
            and fallen_detected
            and self.fall_push_remaining == 0
            and self.state != SkillState.STANDUP
            and (float(np.linalg.norm(self.world.data.qvel[:6])) < 0.85 or self.fall_counter >= AUTO_FALL_TICKS + 12)
        ):
            self._enter_standup("auto_fall_detected")
            self._set_banner("Auto-fall detected -> STANDUP")

        # 4. Manual standup trigger (F)
        if ctrl.request_standup and self.state != SkillState.STANDUP:
            self._enter_standup("manual_F")
            self._set_banner("Manual STANDUP triggered (F)")

        # 5. Handle pickup toggle (G)
        if ctrl.request_pickup_toggle:
            if not self.has_cargo:
                self._set_banner("No cargo loaded (launch with --cargo standard|blue|red)")
            elif self.state == SkillState.PICKUP:
                self._switch_state(SkillState.STAND, "manual_G_cancel")
                self._set_banner("PICKUP canceled -> STAND")
            elif self.state in (SkillState.WALK, SkillState.RUN):
                self.pickup_pending_after_stop = True
                self._enter_stop_brake("run" if self.state == SkillState.RUN else "walk", "stop_for_pickup")
            elif self.state == SkillState.STAND:
                self._enter_pickup()

        # 6. Handle brood squat toggle (C)
        if ctrl.request_squat_toggle:
            if self.state == SkillState.BROOD_SQUAT:
                self.squat_rise_requested = True
            elif self.state in (SkillState.WALK, SkillState.RUN):
                self.squat_pending_after_stop = True
                self._enter_stop_brake("run" if self.state == SkillState.RUN else "walk", "stop_for_squat")
            elif self.state == SkillState.STOP_BRAKE:
                self.squat_pending_after_stop = True
            elif self.state == SkillState.STAND:
                self._enter_brood_squat()

        # 7. Procedural Look-Into-Turn with 100% instant manual Arrow/neck override
        if ctrl.manual_neck_active:
            self.procedural_neck_yaw = 0.0
            eff_neck_yaw = float(np.clip(ctrl.neck_yaw, -0.45, 0.45))
            eff_neck_pitch = float(np.clip(ctrl.neck_pitch, -0.40, 0.40))
            eff_neck_mid_pitch = float(np.clip(ctrl.neck_mid_pitch, -0.35, 0.20))
            eff_head_pitch = float(np.clip(ctrl.head_pitch, -0.45, 0.45))
            eff_head_roll = float(np.clip(ctrl.head_roll, -0.35, 0.35))
        else:
            raw_look = LOOK_INTO_TURN_CMD_GAIN * ctrl.wz + LOOK_INTO_TURN_VEL_GAIN * yaw_rate
            target_look = float(np.clip(raw_look, -LOOK_INTO_TURN_MAX_RAD, LOOK_INTO_TURN_MAX_RAD))
            if self.state in (SkillState.STAND, SkillState.STOP_BRAKE, SkillState.STANDUP, SkillState.PICKUP):
                target_look = 0.0
            alpha_look = POLICY_DT / (LOOK_INTO_TURN_TAU_S + POLICY_DT)
            self.procedural_neck_yaw += alpha_look * (target_look - self.procedural_neck_yaw)
            eff_neck_yaw = float(np.clip(self.procedural_neck_yaw, -LOOK_INTO_TURN_MAX_RAD, LOOK_INTO_TURN_MAX_RAD))
            eff_neck_pitch = 0.0
            eff_neck_mid_pitch = 0.0
            eff_head_pitch = 0.0
            eff_head_roll = 0.0

        # 8. State Machine Transitions & Policy Target Computation
        wants_move = bool(
            ctrl.movement_active
            or abs(ctrl.vx) > 0.02
            or abs(ctrl.vy) > 0.02
            or abs(ctrl.wz) > 0.03
        )
        wants_sprint = bool(ctrl.sprint and ctrl.vx > 0.20)

        walk_hz = max(0.5, float(self.registry.skills["walk"].phase_hz or DEFAULT_WALK_PHASE_HZ))
        run_hz = max(0.5, float(self.registry.skills["run"].phase_hz or DEFAULT_RUN_PHASE_HZ))

        raw_targets: np.ndarray
        chosen_actor = self.active_actor_key

        if self.state == SkillState.STAND:
            self.sprint_gather_ticks = 0
            if wants_sprint:
                self.sprint_ticks = 0
                self._switch_state(SkillState.RUN, "stand_to_run")
            elif wants_move:
                self._switch_state(SkillState.WALK, "stand_to_walk")

        elif self.state == SkillState.WALK:
            if not wants_move:
                self._enter_stop_brake("walk", "walk_release_stop")
            elif wants_sprint:
                # Brief pre-sprint gather ensures 100% reliable sprint launch from any walk gait phase
                self.sprint_gather_ticks += 1
                settled_gather = (
                    self.sprint_gather_ticks >= SPRINT_GATHER_MIN_TICKS
                    and up_z >= 0.98
                    and abs(float(self.world.data.qvel[4])) < 0.65
                )
                if settled_gather or self.sprint_gather_ticks >= SPRINT_GATHER_MAX_TICKS:
                    self.sprint_gather_ticks = 0
                    self.sprint_ticks = 0
                    self._switch_state(SkillState.RUN, "walk_to_run")
            else:
                self.sprint_gather_ticks = 0

        elif self.state == SkillState.RUN:
            if not wants_move:
                self._enter_stop_brake("run", "run_release_stop")
            elif not wants_sprint:
                # Releasing Shift while keeping W held: smoothly brake down before walk handoff
                self._enter_stop_brake("run", "run_to_walk_decel")

        elif self.state == SkillState.STOP_BRAKE:
            self.stop_ticks += 1
            if self.stop_source == "run":
                run_settled = speed <= 0.12 and abs(yaw_rate) <= 0.25 and up_z >= 0.985
                self.stop_settled_ticks = self.stop_settled_ticks + 1 if run_settled else 0
                if (
                    self.stop_ticks >= RUN_STOP_MIN_TICKS
                    and self.stop_settled_ticks >= RUN_STOP_SETTLE_TICKS
                ) or self.stop_ticks >= RUN_STOP_MAX_TICKS:
                    self.stop_source = "walk"
                    self.stop_ticks = 0
                    self.stop_settled_ticks = 0
                    if wants_move and not wants_sprint and not self.squat_pending_after_stop and not self.pickup_pending_after_stop:
                        self._switch_state(SkillState.WALK, "run_decel_to_walk")
            else:
                if wants_move and not self.squat_pending_after_stop and not self.pickup_pending_after_stop:
                    if wants_sprint:
                        self.sprint_ticks = 0
                        self._switch_state(SkillState.RUN, "brake_resume_run")
                    else:
                        self._switch_state(SkillState.WALK, "brake_resume_walk")
                else:
                    settled = speed <= 0.06 and abs(yaw_rate) <= 0.10 and up_z >= 0.985 and abs(z_err_mm) <= 10.0
                    self.stop_settled_ticks = self.stop_settled_ticks + 1 if settled else 0
                    if self.stop_settled_ticks >= WALK_STOP_SETTLE_TICKS or self.stop_ticks >= WALK_STOP_MAX_TICKS:
                        if self.squat_pending_after_stop:
                            self._enter_brood_squat()
                        elif self.pickup_pending_after_stop and self.has_cargo:
                            self._enter_pickup()
                        else:
                            self._switch_state(SkillState.STAND, "stop_settled")

        elif self.state == SkillState.BROOD_SQUAT:
            if wants_move:
                self.squat_rise_requested = True

        elif self.state == SkillState.STANDUP:
            self.standup_ticks += 1
            upright_stood = (
                up_z >= 0.96
                and abs(z_err_mm) <= 30.0
                and speed <= 0.15
            )
            self.standup_settled_ticks = self.standup_settled_ticks + 1 if upright_stood else 0
            if self.standup_settled_ticks >= 25 or self.standup_ticks >= 350:
                self._switch_state(SkillState.STAND, "standup_complete")

        elif self.state == SkillState.PICKUP:
            self.pickup_ticks += 1
            if self.pickup_grader is not None and self.pickup_grader.place_at is not None:
                self._switch_state(SkillState.STAND, "pickup_placed")
                self._set_banner("Cargo placed -> quiet STAND")
            elif self.pickup_ticks >= 900:
                self._switch_state(SkillState.STAND, "pickup_timeout")

        # 9. Evaluate the active state's policy
        if self.state == SkillState.STAND:
            chosen_actor = "walk"
            self._switch_actor(chosen_actor)
            clock = self._advance_clock(walk_hz, cyclic=True)
            cmd = self._build_command(
                "stand",
                neck_yaw=eff_neck_yaw,
                neck_pitch=eff_neck_pitch,
                neck_mid_pitch=eff_neck_mid_pitch,
                head_pitch=eff_head_pitch,
                head_roll=eff_head_roll,
            )
            obs = np.concatenate((self.history.ravel(), cmd, clock))
            raw_targets = self.policies["walk"].predict(obs)

        elif self.state == SkillState.WALK:
            chosen_actor = "walk"
            self._switch_actor(chosen_actor)
            clock = self._advance_clock(walk_hz, cyclic=True)
            if self.sprint_gather_ticks > 0:
                # Gathering feet smoothly under COM right before launching RUN
                cmd = self._build_command(
                    "stand",
                    neck_yaw=eff_neck_yaw,
                    neck_pitch=eff_neck_pitch,
                    neck_mid_pitch=eff_neck_mid_pitch,
                    head_pitch=eff_head_pitch,
                    head_roll=eff_head_roll,
                )
            else:
                cmd = self._build_command(
                    "velocity",
                    vx=ctrl.vx,
                    vy=ctrl.vy,
                    wz=ctrl.wz,
                    neck_yaw=eff_neck_yaw,
                    neck_pitch=eff_neck_pitch,
                    neck_mid_pitch=eff_neck_mid_pitch,
                    head_pitch=eff_head_pitch,
                    head_roll=eff_head_roll,
                )
            obs = np.concatenate((self.history.ravel(), cmd, clock))
            raw_targets = self.policies["walk"].predict(obs)

        elif self.state == SkillState.RUN:
            chosen_actor = "run"
            self._switch_actor(chosen_actor)
            clock = self._advance_clock(run_hz, cyclic=True)
            ramp_u = min(1.0, (self.sprint_ticks * POLICY_DT) / SPRINT_VX_RAMP_S)
            run_vx_target = max(0.70, min(0.80, float(ctrl.vx)))
            ramped_vx = 0.40 + (run_vx_target - 0.40) * ramp_u
            safe_wz = float(np.clip(ctrl.wz, -0.25, 0.25))
            self.sprint_ticks += 1
            cmd = self._build_command(
                "velocity",
                vx=ramped_vx,
                vy=0.0,
                wz=safe_wz,
                neck_yaw=eff_neck_yaw,
                neck_pitch=eff_neck_pitch,
                neck_mid_pitch=eff_neck_mid_pitch,
                head_pitch=eff_head_pitch,
                head_roll=eff_head_roll,
            )
            obs = np.concatenate((self.history.ravel(), cmd, clock))
            raw_targets = self.policies["run"].predict(obs)

        elif self.state == SkillState.STOP_BRAKE:
            if self.stop_source == "run":
                chosen_actor = "run"
                self._switch_actor(chosen_actor)
                clock = self._advance_clock(run_hz, cyclic=True)
                cmd = self._build_command("stand")
                obs = np.concatenate((self.history.ravel(), cmd, clock))
                raw_targets = self.policies["run"].predict(obs)
            else:
                chosen_actor = "walk"
                self._switch_actor(chosen_actor)
                clock = self._advance_clock(walk_hz, cyclic=True)
                cmd = self._build_command(
                    "stand",
                    neck_yaw=eff_neck_yaw,
                    neck_pitch=eff_neck_pitch,
                    neck_mid_pitch=eff_neck_mid_pitch,
                    head_pitch=eff_head_pitch,
                    head_roll=eff_head_roll,
                )
                obs = np.concatenate((self.history.ravel(), cmd, clock))
                raw_targets = self.policies["walk"].predict(obs)

        elif self.state == SkillState.BROOD_SQUAT:
            chosen_actor = "brood_squat"
            self._switch_actor(chosen_actor)
            sq_yaw = float(np.clip(eff_neck_yaw, -math.pi / 12.0, math.pi / 12.0))
            if self.squat_substate == "descend":
                sq_t = self.squat_policy.predict(self.world, self.squat_phase_tick, sq_yaw)
                if self.squat_phase_tick < SQUAT_ENTER_TICKS and self.squat_entry_anchor is not None:
                    u = self.squat_phase_tick / float(SQUAT_ENTER_TICKS)
                    alpha = u * u * (3.0 - 2.0 * u)
                    raw_targets = (1.0 - alpha) * self.squat_entry_anchor + alpha * sq_t
                else:
                    raw_targets = sq_t
                self.squat_phase_tick += 1
                if self.squat_rise_requested and self.squat_phase_tick < SQUAT_EARLY_ABORT_TICK:
                    # Still upright near start of squat: abort cleanly back to STAND
                    self._switch_state(SkillState.STAND, "squat_early_abort")
                elif self.squat_phase_tick >= SQUAT_DESCENT_COMMIT_TICK:
                    if self.squat_rise_requested:
                        self.squat_substate = "rise"
                        self.squat_phase_tick = SQUAT_HOLD_PHASE_TICK
                        self.blend_remaining = max(self.blend_remaining, BLEND_TICKS)
                    else:
                        self.squat_substate = "hold"
                        self.squat_phase_tick = SQUAT_HOLD_PHASE_TICK
                        self.blend_remaining = max(self.blend_remaining, BLEND_TICKS)

            elif self.squat_substate == "hold":
                raw_targets = self.squat_policy.predict(self.world, SQUAT_HOLD_PHASE_TICK, sq_yaw)
                if self.squat_rise_requested:
                    self.squat_substate = "rise"
                    self.squat_phase_tick = SQUAT_HOLD_PHASE_TICK

            elif self.squat_substate == "rise":
                raw_targets = self.squat_policy.predict(self.world, self.squat_phase_tick, sq_yaw)
                self.squat_phase_tick += 1
                if self.squat_phase_tick >= SQUAT_TICKS:
                    self.squat_substate = "exit"
                    self.squat_exit_tick = 0

            else:  # "exit" smoothstep blend back to walk STAND
                sq_t = self.squat_policy.predict(self.world, SQUAT_TICKS - 1, sq_yaw)
                clock = self._advance_clock(walk_hz, cyclic=True)
                cmd = self._build_command(
                    "stand",
                    neck_yaw=eff_neck_yaw,
                    neck_pitch=eff_neck_pitch,
                    neck_mid_pitch=eff_neck_mid_pitch,
                    head_pitch=eff_head_pitch,
                    head_roll=eff_head_roll,
                )
                obs = np.concatenate((self.history.ravel(), cmd, clock))
                stand_t = self.policies["walk"].predict(obs)
                u = self.squat_exit_tick / float(SQUAT_EXIT_TICKS)
                alpha = u * u * (3.0 - 2.0 * u)
                raw_targets = (1.0 - alpha) * sq_t + alpha * stand_t
                self.squat_exit_tick += 1
                if self.squat_exit_tick >= SQUAT_EXIT_TICKS:
                    self._switch_state(SkillState.STAND, "squat_exit_complete")

        elif self.state == SkillState.STANDUP:
            chosen_actor = "standup"
            self._switch_actor(chosen_actor)
            clock = self._advance_clock(0.0, cyclic=False)
            cmd = self._build_command("recover")
            obs = np.concatenate((self.history.ravel(), cmd, clock))
            raw_targets = self.policies["standup"].predict(obs)

        else:  # SkillState.PICKUP
            chosen_actor = "pickup"
            self._switch_actor(chosen_actor)
            clock = self._advance_clock(0.0, cyclic=False)
            cmd = self._build_command("transport")
            if self.has_cargo:
                quat = torch.as_tensor(self.world.data.qpos[3:7], dtype=torch.float32)
                origin = torch.as_tensor(self.world.data.qpos[:3], dtype=torch.float32)
                obj_world = torch.as_tensor(self.world.data.xipos[self.world.cargo.body], dtype=torch.float32)
                zone_world = torch.tensor(
                    [self.placement_xy[0], self.placement_xy[1], self.world.cargo.floor],
                    dtype=torch.float32,
                )
                cmd[CMD["object_x"] : CMD["object_z"] + 1] = body_vector(quat, obj_world - origin).numpy()
                cmd[CMD["zone_x"] : CMD["zone_z"] + 1] = body_vector(quat, zone_world - origin).numpy()
                cmd[CMD["object_present"]] = 1.0
                cmd[CMD["zone_present"]] = 1.0
            obs = np.concatenate((self.history.ravel(), cmd, clock))
            raw_targets = self.policies["pickup"].predict(obs)

        # 10. 4-tick (80 ms) slew-limited boundary blend (|dq| <= 0.12 rad/tick)
        targets = np.asarray(raw_targets, dtype=np.float32).copy()
        blend_used = self.blend_remaining
        if self.blend_remaining > 0:
            alpha = (BLEND_TICKS - self.blend_remaining + 1) / float(BLEND_TICKS)
            blended = (1.0 - alpha) * self.last_targets + alpha * targets
            delta = np.clip(blended - self.last_targets, -MAX_BLEND_DELTA_RAD, MAX_BLEND_DELTA_RAD)
            targets = self.last_targets + delta
            self.blend_remaining -= 1

        # 11. Strict quiet-beak & safe-guarded B beak probe enforcement + hard command_ranges clamp
        if self.state == SkillState.PICKUP:
            targets[BEAK_AXIS] = float(np.clip(targets[BEAK_AXIS], -0.65, 0.0))
        elif ctrl.beak_probe and self.state in (SkillState.STAND, SkillState.WALK):
            desired_beak = float(np.clip(ctrl.beak_probe_target, BEAK_PROBE_MIN_RAD, 0.0))
            step_beak = float(np.clip(desired_beak - self.last_targets[BEAK_AXIS], -BEAK_PROBE_SLEW_RAD, BEAK_PROBE_SLEW_RAD))
            targets[BEAK_AXIS] = float(np.clip(self.last_targets[BEAK_AXIS] + step_beak, BEAK_PROBE_MIN_RAD, 0.0))
        else:
            targets[BEAK_AXIS] = 0.0

        targets = np.clip(targets, self._lo, self._hi).astype(np.float32)
        if not np.isfinite(targets).all():
            raise RuntimeError(f"Non-finite targets produced in state {self.state.value}")
        max_delta = float(np.max(np.abs(targets - self.last_targets)))

        # 12. Advance physics (4 x 5ms = 20ms) with optional fall push wrench & pickup grader observer
        wrench = self._compute_fall_push_wrench()
        obs_cb = self.pickup_grader if (self.pickup_grader is not None and self.state == SkillState.PICKUP) else None
        self.world.step(targets, observer=obs_cb, wrench=wrench)

        self.last_targets = targets.copy()
        self.prev_encoded = self._encode_targets(targets)
        self.tick_count += 1

        # 13. Read updated telemetry
        up_z_post, speed_post, body_vx_post, body_vy_post, yaw_rate_post, z_err_mm_post = self._torso_kinematics()
        thermal_arr = np.asarray(self.world.drive.thermal, dtype=np.float64)
        self._last_thermal_pct = float(np.clip(np.max(thermal_arr) * 100.0, 0.0, 100.0)) if thermal_arr.size else 0.0
        self._last_battery_v = float(np.mean(self.world.drive.motor_v))
        # Official pack nominal 22.4V (cold) .. 19.0V (depleted) -> clean display %
        battery_pct = float(np.clip((self._last_battery_v - 18.0) / (22.4 - 18.0) * 100.0, 0.0, 100.0))

        active_spec = self.registry.skills[chosen_actor]
        step_ms = (time.perf_counter() - t0) * 1000.0

        return StepTelemetry(
            tick=self.tick_count,
            sim_time_s=float(self.world.data.time),
            state=self.state,
            active_skill=chosen_actor,
            skill_status=active_spec.status,
            skill_hud_tag=active_spec.hud_tag,
            blend_remaining=blend_used,
            max_target_delta_rad=max_delta,
            beak_target_rad=float(targets[BEAK_AXIS]),
            speed_m_s=speed_post,
            body_vx_m_s=body_vx_post,
            body_vy_m_s=body_vy_post,
            yaw_rate_rad_s=yaw_rate_post,
            torso_z_m=float(self.world.data.qpos[2]),
            z_err_mm=z_err_mm_post,
            up_z=up_z_post,
            phase_hz=float(self.phase_hz),
            neck_yaw_cmd_rad=eff_neck_yaw,
            procedural_look_rad=float(self.procedural_neck_yaw),
            battery_v=self._last_battery_v,
            battery_pct=battery_pct,
            thermal_pct=self._last_thermal_pct,
            cargo_state=self._cargo_status_label(),
            fallen=bool(up_z_post < AUTO_FALL_UP_Z),
            step_ms=step_ms,
            status_banner=self.status_banner,
            targets=targets.copy(),
        )


# ---------------------------------------------------------------------------
# Shared CLI Argument Helper & Manifest CLI Entrypoint
# ---------------------------------------------------------------------------


def add_runtime_args(parser: argparse.ArgumentParser) -> None:
    """Attach standard runtime skill-registry & plant CLI overrides to an ArgumentParser."""
    parser.add_argument("--manifest", type=Path, default=None, help="Path to release/manifest.json")
    parser.add_argument("--no-manifest", action="store_true", help="Ignore existing release/manifest.json and re-resolve")
    parser.add_argument("--walk-onnx", type=Path, default=None, help="Override walk ONNX path")
    parser.add_argument("--run-onnx", type=Path, default=None, help="Override run ONNX path")
    parser.add_argument("--standup-onnx", type=Path, default=None, help="Override standup ONNX path")
    parser.add_argument("--pickup-onnx", type=Path, default=None, help="Override pickup ONNX path")
    parser.add_argument("--squat-manifest", type=Path, default=None, help="Override brood squat release.json or actor.onnx")
    parser.add_argument("--prefer-stately-walk", action="store_true", help="Prefer walk/stage1_stately_v6/actor.onnx when unverified")
    parser.add_argument("--cf-implicit-beak-kd", action="store_true", help="Use CFImplicitBeakWorld / CFImplicitBeakCargoWorld")
    parser.add_argument("--cargo", choices=CARGO_KINDS, default=None, help="Load free cargo payload (standard|blue|red)")
    parser.add_argument("--corner", choices=tuple(CORNER_MAP), default="light_cold", help="Mass/thermal plant corner")
    parser.add_argument("--scene", type=str, default="flat", help="Terrain scene ('flat' or 'heldout-*')")
    parser.add_argument("--no-auto-fall", action="store_true", help="Disable automatic STANDUP on up_z < 0.55")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect/write Goose V0.3R3 V2 unified runtime manifest.")
    add_runtime_args(parser)
    parser.add_argument("--write-manifest", type=Path, nargs="?", const=Path("AUTO"), default=None)
    args = parser.parse_args(argv)

    registry = resolve_skill_registry(
        manifest_path=args.manifest,
        use_manifest=not args.no_manifest,
        walk_onnx=args.walk_onnx,
        run_onnx=args.run_onnx,
        standup_onnx=args.standup_onnx,
        pickup_onnx=args.pickup_onnx,
        squat_manifest=args.squat_manifest,
        prefer_stately_walk=args.prefer_stately_walk,
    )
    if args.write_manifest is not None:
        out = None if args.write_manifest == Path("AUTO") else args.write_manifest
        written = write_release_manifest(registry, out)
        print(f"Wrote manifest: {written}")
    print(json.dumps({k: v.to_manifest_dict() for k, v in registry.skills.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
