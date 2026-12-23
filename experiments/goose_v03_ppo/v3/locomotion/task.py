"""Goose V3 100 Hz Unified 12-Terrain Perceptive Locomotion GPU PPO Task (458-D -> 18-D)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from tensordict import TensorDict
import torch
from torch import Tensor

from ...direct_locomotion import preserve_footprint, resting_center
from ...qualification import UPPER_AMPLITUDE
from ..abi import (
    V3_BEAK_AXIS,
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
    V3_POLICY_DT,
    V3_UNIFIED_SCALE,
    V3UnifiedTargets,
    make_v3_observation,
    mirror_v3_actions,
    mirror_v3_actor_obs,
    v3_height_scan_points_local,
    v3_proprio_frame,
)
from ..terrain_arena import (
    FLOOR_Z_BASE,
    GRADED_LANE_YS,
    SLOPES_GRADED_DEGS,
    STAIRS_GRADED_RISERS_M,
    V3_GRADED_TRAINING_TILES,
    V3_TERRAIN_CATEGORIES,
    compute_sole_toe_heel_clearance,
)

LOCO_PHASE_HZ = 0.95
LOCO_ACTION_GAIN = 0.35
LOCO_KNEE_BEND = 0.18
LOCO_NOMINAL_COM_H = 0.326
LOCO_CROUCH_MIN_H = 0.20
LOCO_CROUCH_MAX_H = 0.34
LOCO_PRIVILEGED_DIM = 230

# SOLE (arXiv:2612.01397v1) 6-point sole perimeter footprint in ankle_roll body frame:
# [-5.5, +12.5] cm x +-4.5 cm at sole bottom z = -0.071 m.
SOLE_FOOTPRINT_LOCAL_XYZ: tuple[tuple[float, float, float], ...] = (
    (0.125, 0.045, -0.071),
    (0.125, -0.045, -0.071),
    (0.035, 0.045, -0.071),
    (0.035, -0.045, -0.071),
    (-0.055, 0.045, -0.071),
    (-0.055, -0.045, -0.071),
)
OPEN_OMNI_CATS: frozenset[str] = frozenset(
    {"flat_micro", "friction_compliance", "sensor_actuator_dr", "rough_cobbles", "dynamic_perturb", "standup_clutter"}
)

# 4-Lane Parallel Independent Curriculum (Track B.2): active from Update 0 without global flat lock.
#   Lane 0 (30%): flat_micro, open_rough_flat, friction_compliance, sensor_actuator_dr
#   Lane 1 (25%): slopes_multi (progressive 4 -> 18 deg exposure/speed)
#   Lane 2 (25%): stairs_varied, curbs_dropoffs (progressive 3 -> 14 cm risers/curbs)
#   Lane 3 (20%): gaps_trenches, stepping_stones_beams, rough_cobbles (progressive 8 -> 26 cm gaps/stones)
LOCO_LANE_PROBS: tuple[float, float, float, float] = (0.30, 0.25, 0.25, 0.20)
LOCO_LANE_CATEGORIES: tuple[tuple[str, ...], ...] = (
    ("flat_micro", "open_rough_flat", "friction_compliance", "sensor_actuator_dr"),
    ("slopes_graded", "slopes_multi"),
    ("stairs_graded", "stairs_varied", "curbs_dropoffs"),
    ("gaps_graded", "gaps_trenches", "stepping_stones_beams", "rough_cobbles"),
)
LOCO_CAT_TO_LANE: dict[str, int] = {
    "flat_micro": 0,
    "open_rough_flat": 0,
    "friction_compliance": 0,
    "sensor_actuator_dr": 0,
    "dynamic_perturb": 0,
    "standup_clutter": 0,
    "slopes_graded": 1,
    "slopes_multi": 1,
    "stairs_graded": 2,
    "stairs_varied": 2,
    "curbs_dropoffs": 2,
    "overhangs": 2,
    "gaps_graded": 3,
    "gaps_trenches": 3,
    "stepping_stones_beams": 3,
    "rough_cobbles": 3,
}


def _graded_sublane_probs(lv: float) -> tuple[float, float, float, float]:
    """Smooth progressive mix across the 4 sub-lanes (0=easiest .. 3=hardest) from (0.70, 0.25, 0.05, 0.00) at lv=0."""
    lv = min(1.0, max(0.0, float(lv)))
    anchors = (
        (0.00, (0.70, 0.25, 0.05, 0.00)),
        (0.35, (0.30, 0.45, 0.20, 0.05)),
        (0.70, (0.15, 0.25, 0.40, 0.20)),
        (1.00, (0.10, 0.15, 0.30, 0.45)),
    )
    for i in range(len(anchors) - 1):
        l0, p0 = anchors[i]
        l1, p1 = anchors[i + 1]
        if lv <= l1:
            t = (lv - l0) / max(1e-6, l1 - l0)
            return tuple((1.0 - t) * a + t * b for a, b in zip(p0, p1, strict=True))  # type: ignore[return-value]
    return anchors[-1][1]

VEL_EMA_ALPHA = 0.14
DISP_WINDOW_TICKS = 10
ANKLE_JOINT_IDX: tuple[int, ...] = (10, 11, 16, 17)
NON_BEAK_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)
LEG_CONT_TORQUE_NM: tuple[float, ...] = (3.5, 9.0, 9.0, 9.0, 8.0, 2.5, 3.5, 9.0, 9.0, 9.0, 8.0, 2.5)
ANKLE_CONT_TORQUE_NM: tuple[float, ...] = (8.0, 2.5, 8.0, 2.5)

STAND_MODE_CMD_IDX = 11 + V3_MODES.index("stand")
LOCO_MODE_CMD_IDX = 11 + V3_MODES.index("locomotion")

DISCRETE_OBSTACLE_CATS: frozenset[str] = frozenset(
    {"stairs_varied", "gaps_trenches", "stepping_stones_beams", "curbs_dropoffs", "stairs_graded", "gaps_graded"}
)
DIRECTIONAL_LANE_CATS: frozenset[str] = frozenset(
    {
        "slopes_multi",
        "stairs_varied",
        "stepping_stones_beams",
        "gaps_trenches",
        "curbs_dropoffs",
        "overhangs",
        "slopes_graded",
        "stairs_graded",
        "gaps_graded",
    }
)

# Per-tile upright spawns: (local_x, local_y, surface_top_z, yaw, yaw_jitter, xy_jitter)
# Derived directly from terrain_arena._populate_tile geometry.
TILE_SPAWN_SPECS: dict[str, tuple[tuple[float, float, float, float, float, float], ...]] = {
    "flat_micro": (
        (-0.25, 0.00, FLOOR_Z_BASE, 0.0, math.pi, 0.25),
        (-0.25, 0.40, FLOOR_Z_BASE, 0.0, math.pi, 0.20),
        (-0.25, -0.40, FLOOR_Z_BASE, 0.0, math.pi, 0.20),
    ),
    "slopes_multi": (
        (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.25, 0.08),
        (1.75, 0.00, FLOOR_Z_BASE + 0.38, 0.0, 0.20, 0.06),
        (1.75, 0.00, FLOOR_Z_BASE + 0.38, math.pi, 0.20, 0.06),
    ),
    "stairs_varied": (
        (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.06),
        (1.81, 0.00, FLOOR_Z_BASE + 0.35, math.pi, 0.20, 0.06),
    ),
    "stepping_stones_beams": (
        (-0.25, 0.00, FLOOR_Z_BASE, 0.0, 0.15, 0.05),
        (-0.15, 0.75, FLOOR_Z_BASE, 0.0, 0.10, 0.03),
    ),
    "gaps_trenches": (
        (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.06),
        (0.60, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.05),
        (1.53, 0.00, FLOOR_Z_BASE, math.pi, 0.20, 0.05),
    ),
    "curbs_dropoffs": (
        (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.06),
        (1.65, 0.00, FLOOR_Z_BASE + 0.18, 0.0, 0.20, 0.05),
        (1.65, 0.00, FLOOR_Z_BASE + 0.18, math.pi, 0.20, 0.05),
    ),
    "rough_cobbles": (
        (0.00, 0.00, FLOOR_Z_BASE, 0.0, math.pi, 0.08),
    ),
    "overhangs": (
        (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.06),
        (2.15, 0.00, FLOOR_Z_BASE, math.pi, 0.20, 0.06),
    ),
    "friction_compliance": (
        (-0.35, 0.00, FLOOR_Z_BASE, 0.0, 0.40, 0.08),
        (0.65, 0.55, FLOOR_Z_BASE, 0.0, math.pi, 0.10),
        (0.65, -0.55, FLOOR_Z_BASE, 0.0, math.pi, 0.10),
        (2.00, 0.00, FLOOR_Z_BASE, 0.0, math.pi, 0.10),
    ),
    "dynamic_perturb": (
        (0.00, 0.00, FLOOR_Z_BASE, 0.0, math.pi, 0.20),
    ),
    "standup_clutter": (
        (0.00, 0.00, FLOOR_Z_BASE, 0.0, math.pi, 0.18),
    ),
    "sensor_actuator_dr": (
        (-0.20, 0.00, FLOOR_Z_BASE, 0.0, 0.35, 0.10),
        (0.20, 0.00, FLOOR_Z_BASE, 0.0, math.pi, 0.15),
    ),
    "open_rough_flat": (
        (0.00, 0.00, FLOOR_Z_BASE, 0.0, math.pi, 0.25),
    ),
    "slopes_graded": tuple(
        (-0.16, ly, FLOOR_Z_BASE, 0.0, 0.08, 0.04) for ly in GRADED_LANE_YS
    ),
    "stairs_graded": tuple(
        (-0.16, ly, FLOOR_Z_BASE, 0.0, 0.08, 0.04) for ly in GRADED_LANE_YS
    ),
    "gaps_graded": tuple(
        (-0.16, ly, FLOOR_Z_BASE, 0.0, 0.08, 0.04) for ly in GRADED_LANE_YS
    ),
}

# Mid-obstacle training spawns (50% of training resets at curr_level >= 0.45) to break the flat-approach
# respawn exploit while keeping TILE_SPAWN_SPECS[tile_id][0] 100% untouched for deterministic eval invariance.
# Every coordinate below is validated on real CPU V3CPUTerrainWorld (light + heavy, 0 interpenetration, 0 void, 0 HB).
_P18_RAD = math.radians(18.0)
_Z_UP18 = lambda _x: round(FLOOR_Z_BASE + 0.06 + (0.12 + (_x - 0.85) * math.sin(_P18_RAD)) / math.cos(_P18_RAD) + 0.058, 4)
_Z_DN18 = lambda _x: round(FLOOR_Z_BASE + 0.06 + (0.12 - (_x - 2.45) * math.sin(_P18_RAD)) / math.cos(_P18_RAD) + 0.040, 4)
MID_OBSTACLE_SPAWN_SPECS: dict[str, tuple[tuple[float, float, float, float, float, float], ...]] = {
    "stairs_varied": (
        (-0.05, 0.00, FLOOR_Z_BASE, 0.0, 0.10, 0.02),
        (0.24, 0.00, FLOOR_Z_BASE + 0.06, 0.0, 0.08, 0.015),
        (0.58, 0.00, FLOOR_Z_BASE + 0.15, 0.0, 0.08, 0.015),
        (0.93, 0.00, FLOOR_Z_BASE + 0.27, 0.0, 0.08, 0.02),
        (1.31, 0.00, FLOOR_Z_BASE + 0.35, 0.0, 0.10, 0.02),
    ),
    "slopes_multi": (
        (0.05, 0.00, FLOOR_Z_BASE, 0.0, 0.12, 0.03),
        (0.55, 0.00, _Z_UP18(0.55), 0.0, 0.10, 0.02),
        (0.95, 0.00, _Z_UP18(0.95), 0.0, 0.10, 0.02),
        (1.65, 0.00, FLOOR_Z_BASE + 0.392, 0.0, 0.10, 0.02),
        (2.35, 0.00, _Z_DN18(2.35), 0.0, 0.10, 0.02),
    ),
    "gaps_trenches": (
        (-0.04, 0.00, FLOOR_Z_BASE, 0.0, 0.10, 0.02),
        (0.61, 0.00, FLOOR_Z_BASE, 0.0, 0.12, 0.03),
        (0.75, 0.00, FLOOR_Z_BASE, 0.0, 0.10, 0.02),
        (1.56, 0.00, FLOOR_Z_BASE, 0.0, 0.12, 0.03),
    ),
    "stepping_stones_beams": (
        (0.04, 0.00, FLOOR_Z_BASE, 0.0, 0.08, 0.02),
        (0.46, -0.14, FLOOR_Z_BASE + 0.01, 0.0, 0.06, 0.01),
        (0.90, 0.14, FLOOR_Z_BASE - 0.02, 0.0, 0.06, 0.01),
        (1.36, -0.12, FLOOR_Z_BASE + 0.03, 0.0, 0.06, 0.01),
        (1.82, 0.12, FLOOR_Z_BASE + 0.00, 0.0, 0.06, 0.01),
    ),
    "curbs_dropoffs": (
        (0.02, 0.00, FLOOR_Z_BASE, 0.0, 0.10, 0.02),
        (0.70, 0.00, FLOOR_Z_BASE + 0.12, 0.0, 0.12, 0.04),
        (0.98, 0.00, FLOOR_Z_BASE + 0.12, 0.0, 0.10, 0.02),
        (1.82, 0.00, FLOOR_Z_BASE + 0.18, 0.0, 0.12, 0.03),
    ),
    "overhangs": (
        (0.10, 0.00, FLOOR_Z_BASE, 0.0, 0.12, 0.03),
        (0.45, 0.00, FLOOR_Z_BASE, 0.0, 0.10, 0.02),
        (0.66, 0.00, FLOOR_Z_BASE, 0.0, 0.08, 0.02),
        (2.26, 0.00, FLOOR_Z_BASE, math.pi, 0.10, 0.02),
    ),
    "rough_cobbles": (
        (0.48, 0.00, FLOOR_Z_BASE + 0.092, 0.0, math.pi, 0.04),
        (0.96, 0.00, FLOOR_Z_BASE + 0.092, 0.0, math.pi, 0.04),
        (0.48, 0.46, FLOOR_Z_BASE + 0.092, 0.0, math.pi, 0.04),
        (0.48, -0.46, FLOOR_Z_BASE + 0.092, 0.0, math.pi, 0.04),
    ),
}

# Safe local XY completion bounds: (xmin, xmax, ymin, ymax)
TILE_SAFE_BOUNDS: dict[str, tuple[float, float, float, float]] = {
    "flat_micro": (-0.85, 2.15, -0.85, 0.85),
    "slopes_multi": (-0.65, 2.85, -0.70, 0.70),
    "stairs_varied": (-0.65, 2.00, -0.75, 0.75),
    "stepping_stones_beams": (-0.55, 1.92, -0.75, 0.85),
    "gaps_trenches": (-0.75, 2.75, -0.95, 0.95),
    "curbs_dropoffs": (-0.70, 2.80, -1.05, 1.05),
    "rough_cobbles": (-0.90, 1.85, -0.95, 0.95),
    "overhangs": (-1.25, 2.25, -1.10, 1.10),
    "friction_compliance": (-0.70, 2.55, -0.95, 0.95),
    "dynamic_perturb": (-0.95, 2.20, -0.95, 0.95),
    "standup_clutter": (-1.45, 1.45, -1.45, 1.45),
    "sensor_actuator_dr": (-1.00, 1.70, -1.15, 1.15),
    "open_rough_flat": (-11.0, 11.0, -11.0, 11.0),
    "slopes_graded": (-0.50, 3.60, -2.18, 2.18),
    "stairs_graded": (-1.15, 4.55, -2.18, 2.18),
    "gaps_graded": (-1.15, 1.38, -2.18, 2.18),
}


def mirror_locomotion_actor_obs(obs: Tensor) -> Tensor:
    """Mirror (..., 458) V3 locomotion actor obs, flipping gait clock ONLY when mode_locomotion==1."""
    mirrored_static = mirror_v3_actor_obs(obs, flip_gait_clock=False)
    is_loco = obs[..., V3_COMMAND_SLICE.start + 12] > 0.5
    if not bool(is_loco.any()):
        return mirrored_static
    mirrored_cyclic = mirror_v3_actor_obs(obs, flip_gait_clock=True)
    return torch.where(is_loco.unsqueeze(-1), mirrored_cyclic, mirrored_static)


def mirror_locomotion_privileged_obs(priv: Tensor) -> Tensor:
    """Mirror a (..., 230) Locomotion privileged observation across the XZ symmetry plane."""
    if priv.shape[-1] != LOCO_PRIVILEGED_DIM:
        raise ValueError(f"Expected {LOCO_PRIVILEGED_DIM}-D Locomotion privileged obs, got {priv.shape[-1]}")
    prefix = priv.shape[:-1]
    vel_m = priv[..., 0:3] * priv.new_tensor((1.0, -1.0, 1.0))
    heights = priv[..., 3:5]
    clear_m = torch.stack((priv[..., 6], priv[..., 5]), dim=-1)
    load_m = torch.stack((priv[..., 8], priv[..., 7]), dim=-1)
    slip_m = torch.stack((priv[..., 10], priv[..., 9]), dim=-1)
    mid_block = priv[..., 11:18]
    wrench_m = priv[..., 18:20] * priv.new_tensor((1.0, -1.0))
    flags_tiles = priv[..., 20:34]
    clean_scan_m = (
        priv[..., 34:221]
        .reshape(*prefix, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        .flip(-1)
        .reshape(*prefix, V3_HEIGHT_SCAN_DIM)
    )
    swing_w_m = torch.stack((priv[..., 222], priv[..., 221]), dim=-1)
    sole_aff_m = torch.stack((priv[..., 224], priv[..., 223]), dim=-1)
    sole_ovh_m = torch.stack((priv[..., 226], priv[..., 225]), dim=-1)
    sole_span_m = torch.stack((priv[..., 228], priv[..., 227]), dim=-1)
    bd_flag = priv[..., 229:230]
    return torch.cat(
        (
            vel_m,
            heights,
            clear_m,
            load_m,
            slip_m,
            mid_block,
            wrench_m,
            flags_tiles,
            clean_scan_m,
            swing_w_m,
            sole_aff_m,
            sole_ovh_m,
            sole_span_m,
            bd_flag,
        ),
        dim=-1,
    )


def locomotion_symmetry_augment(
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
            data: dict[str, Tensor] = {"actor": mirror_locomotion_actor_obs(obs["actor"])}
            if "teacher_actor" in obs.keys():
                data["teacher_actor"] = mirror_locomotion_actor_obs(obs["teacher_actor"])
            if "teacher_lane" in obs.keys():
                data["teacher_lane"] = obs["teacher_lane"]
            if "privileged" in obs.keys():
                data["privileged"] = mirror_locomotion_privileged_obs(obs["privileged"])
            mirror_td = TensorDict(data, batch_size=obs.batch_size, device=obs.device)
            out_obs = torch.cat([obs, mirror_td], dim=0)
        else:
            out_obs = torch.cat([obs, mirror_locomotion_actor_obs(obs)], dim=0)
    if actions is not None:
        out_act = torch.cat([actions, mirror_v3_actions(actions)], dim=0)
    return out_obs, out_act


def _curriculum_cat_weights(level: float, categories: Sequence[str]) -> list[float]:
    """4-stage category sampling weights keeping >= 40% open/apron omnidirectional share across all stages."""
    lv = min(1.0, max(0.0, float(level)))
    stage0 = {
        "flat_micro": 0.42,
        "friction_compliance": 0.24,
        "sensor_actuator_dr": 0.20,
        "overhangs": 0.20,
        "dynamic_perturb": 0.14,
    }
    stage1 = {
        "flat_micro": 0.28,
        "slopes_multi": 0.24,
        "rough_cobbles": 0.16,
        "curbs_dropoffs": 0.24,
        "overhangs": 0.22,
        "friction_compliance": 0.16,
        "dynamic_perturb": 0.12,
        "standup_clutter": 0.08,
        "sensor_actuator_dr": 0.10,
    }
    stage2 = {
        "flat_micro": 0.24,
        "slopes_multi": 0.20,
        "stairs_varied": 0.30,
        "stepping_stones_beams": 0.08,
        "gaps_trenches": 0.08,
        "rough_cobbles": 0.16,
        "curbs_dropoffs": 0.22,
        "overhangs": 0.20,
        "friction_compliance": 0.12,
        "dynamic_perturb": 0.12,
        "standup_clutter": 0.06,
        "sensor_actuator_dr": 0.08,
    }
    stage3 = {
        "flat_micro": 0.26,
        "slopes_multi": 0.18,
        "stairs_varied": 0.24,
        "stepping_stones_beams": 0.20,
        "gaps_trenches": 0.22,
        "curbs_dropoffs": 0.16,
        "rough_cobbles": 0.14,
        "overhangs": 0.16,
        "friction_compliance": 0.12,
        "dynamic_perturb": 0.18,
        "standup_clutter": 0.06,
        "sensor_actuator_dr": 0.08,
    }
    if lv < 0.25:
        t = lv / 0.25
        a, b = stage0, stage1
    elif lv < 0.55:
        t = (lv - 0.25) / 0.30
        a, b = stage1, stage2
    elif lv < 0.80:
        t = (lv - 0.55) / 0.25
        a, b = stage2, stage3
    else:
        t, a, b = 1.0, stage3, stage3
    weights = [max(1e-4, float(a.get(c, 0.0)) + t * (float(b.get(c, 0.0)) - float(a.get(c, 0.0)))) for c in categories]
    s = sum(weights)
    return [w / s for w in weights]


def _euler_yaw_quat_wxyz(yaw: Tensor) -> Tensor:
    half = 0.5 * yaw
    return torch.stack((torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)), dim=-1)


def _body_frame_xy(vec_world_xy: Tensor, torso_rot: Tensor) -> Tensor:
    # Forward axis = torso_rot[:, :2, 0] normalized; left axis = [-fwd_y, fwd_x]
    fwd = torso_rot[:, :2, 0]
    fwd = fwd / torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
    vx = (vec_world_xy * fwd).sum(dim=-1)
    vy = -vec_world_xy[:, 0] * fwd[:, 1] + vec_world_xy[:, 1] * fwd[:, 0]
    return torch.stack((vx, vy), dim=-1)


def compute_target_clear(ahead_step: Tensor, ahead_gap: Tensor) -> Tensor:
    """Compute height-scan-driven swing apex clearance target (m): 0.045 + 1.15*ahead_step + gap leap."""
    return (0.045 + 1.15 * ahead_step + 0.08 * (ahead_gap > 0.15).float()).clamp(0.045, 0.20)


class V3LocomotionTask:
    """Vectorized 458-D V3 Unified 12-Terrain Perceptive Locomotion & Stand/Crouch GPU PPO task."""

    def __init__(
        self,
        world: Any,
        *,
        episode_s: float = 12.0,
        action_gain: float = LOCO_ACTION_GAIN,
        knee_bend: float = LOCO_KNEE_BEND,
        phase_hz: float = LOCO_PHASE_HZ,
        init_curr_level: float = 0.0,
        init_lane_levels: Sequence[float] | None = None,
        seed: int = 17,
        beamdojo_enabled: bool = True,
        stumble_dr_enabled: bool = True,
        parallel_lanes: bool = False,
        include_teacher_obs: bool = False,
        fail_penalty: float | None = None,
        jolt_polish: bool = False,
        lane_probs: Sequence[float] | None = None,
        stair_focus: bool = False,
    ) -> None:
        self.world = world
        self.dev = torch.device(world.device)
        self.num_envs = int(world.num_envs)
        self.episode_ticks = max(1, round(float(episode_s) / V3_POLICY_DT))
        self.phase_hz = float(phase_hz)
        self.rng = torch.Generator(device=self.dev).manual_seed(int(seed))
        self.progress = 0.0
        self.curr_level = min(1.0, max(0.0, float(init_curr_level)))
        if init_lane_levels is not None:
            lv_tuple = tuple(min(1.0, max(0.0, float(x))) for x in init_lane_levels)
            if len(lv_tuple) != 4:
                raise ValueError(f"init_lane_levels must have length 4, got {len(lv_tuple)}")
            self.init_lane_levels: tuple[float, float, float, float] | None = lv_tuple
        else:
            self.init_lane_levels = None
        self.beamdojo_enabled = bool(beamdojo_enabled)
        self.stumble_dr_enabled = bool(stumble_dr_enabled)
        self.parallel_lanes = bool(parallel_lanes)
        self.include_teacher_obs = bool(include_teacher_obs)
        self.jolt_polish = bool(jolt_polish)
        self.stair_focus = bool(stair_focus)
        if lane_probs is not None:
            lp = tuple(float(x) for x in lane_probs)
            if len(lp) != 4 or any((not math.isfinite(x)) or x <= 0.0 for x in lp):
                raise ValueError(f"lane_probs must be 4 finite positive floats, got {lane_probs!r}")
            lp_sum = sum(lp)
            self.lane_probs: tuple[float, float, float, float] = (
                lp[0] / lp_sum,
                lp[1] / lp_sum,
                lp[2] / lp_sum,
                lp[3] / lp_sum,
            )
        else:
            self.lane_probs = LOCO_LANE_PROBS
        self.fail_penalty = float(fail_penalty) if fail_penalty is not None else (-18.0 if self.parallel_lanes else -45.0)
        self.obstacle_fail_penalty = (
            float(fail_penalty) if fail_penalty is not None else (-35.0 if self.parallel_lanes else -45.0)
        )
        self.course_completed_bonus = 60.0 if self.parallel_lanes else 30.0
        self.nb_rknee_col = NON_BEAK_IDX.index(9)
        self.nb_lknee_col = NON_BEAK_IDX.index(15)
        self.sole_local_pts = torch.tensor(SOLE_FOOTPRINT_LOCAL_XYZ, dtype=torch.float32, device=self.dev)
        self.scan_local_xy = torch.as_tensor(v3_height_scan_points_local(), dtype=torch.float32, device=self.dev)

        self.actions = V3UnifiedTargets(
            world.spec,
            action_gain=float(action_gain),
            knee_bend=float(knee_bend),
            scale=V3_UNIFIED_SCALE,
        ).to(self.dev)
        self.neutral = self.actions.neutral
        self.center = self.actions.center
        self.qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long, device=self.dev)
        self.vadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long, device=self.dev)
        self.hard_lo = torch.as_tensor(world.spec.hard_ranges[:, 0], dtype=torch.float32, device=self.dev)
        self.hard_hi = torch.as_tensor(world.spec.hard_ranges[:, 1], dtype=torch.float32, device=self.dev)
        self.spec_kp = torch.as_tensor(world.spec.kp, dtype=torch.float32, device=self.dev)
        self.spec_kd = torch.as_tensor(world.spec.kd, dtype=torch.float32, device=self.dev)
        self.non_beak_idx = torch.as_tensor(NON_BEAK_IDX, dtype=torch.long, device=self.dev)
        self.ankle_idx = torch.as_tensor(ANKLE_JOINT_IDX, dtype=torch.long, device=self.dev)
        self.leg_cont = torch.as_tensor(LEG_CONT_TORQUE_NM, dtype=torch.float32, device=self.dev)
        self.ankle_cont = torch.as_tensor(ANKLE_CONT_TORQUE_NM, dtype=torch.float32, device=self.dev)
        self.upper_amp = torch.as_tensor(UPPER_AMPLITUDE, dtype=torch.float32, device=self.dev)

        if hasattr(world, "env_mass_id"):
            self.env_mass_id = world.env_mass_id.to(dtype=torch.long, device=self.dev)
        else:
            m_val = 1 if getattr(world, "mass", "light") == "heavy" else 0
            self.env_mass_id = torch.full((self.num_envs,), m_val, dtype=torch.long, device=self.dev)
        if hasattr(world, "env_corner_id"):
            self.env_corner_id = world.env_corner_id.to(dtype=torch.long, device=self.dev)
        else:
            self.env_corner_id = self.env_mass_id * 2

        # Prepare upright kb-bent joint templates (0.18 rad knee bend -> 0.326 m CoM height above floor)
        base_qpos: list[Tensor] = []
        for m_name in ("light", "heavy"):
            try:
                q_np = preserve_footprint(world.spec, m_name, resting_center(world.spec, float(knee_bend)))
            except Exception:
                q_np = world.spec.stand.copy()
                q_np[self.qadr.cpu().numpy()] = self.center.cpu().numpy()
                q_np[2] = 0.009
            q_np[2] = float(q_np[2]) + 0.002  # 2 mm clean settle offset above surface top_z
            base_qpos.append(torch.as_tensor(q_np, dtype=torch.float32, device=self.dev))
        self.base_qpos_by_mass = torch.stack(base_qpos, dim=0)  # (2, 27)
        self.encoded_center = self.actions.encode(self.center)

        # Map all active categories (12 canonical + optional open_rough_flat / graded training tiles) to world layout tiles
        world_tile_map = {t.tile_id: (idx, t.center_xy) for idx, t in enumerate(world.layout.tiles)}
        extra_train_tiles = ("open_rough_flat",) + V3_GRADED_TRAINING_TILES
        self.active_categories: tuple[str, ...] = V3_TERRAIN_CATEGORIES + tuple(
            c for c in extra_train_tiles if c in world_tile_map
        )
        canonical_oh_fallback = {
            "open_rough_flat": V3_TERRAIN_CATEGORIES.index("flat_micro"),
            "slopes_graded": V3_TERRAIN_CATEGORIES.index("slopes_multi"),
            "stairs_graded": V3_TERRAIN_CATEGORIES.index("stairs_varied"),
            "gaps_graded": V3_TERRAIN_CATEGORIES.index("gaps_trenches"),
        }
        n_cats = len(self.active_categories)
        self.cat_to_world_tile = torch.zeros(n_cats, dtype=torch.long, device=self.dev)
        self.cat_to_oh_idx = torch.zeros(n_cats, dtype=torch.long, device=self.dev)
        self.cat_to_lane = torch.zeros(n_cats, dtype=torch.long, device=self.dev)
        self.cat_center_xy = torch.zeros((n_cats, 2), dtype=torch.float32, device=self.dev)
        bounds_list: list[tuple[float, float, float, float]] = []
        for cat_idx, cat in enumerate(self.active_categories):
            if cat in world_tile_map:
                w_idx, (wx, wy) = world_tile_map[cat]
            else:
                w_idx = 0
                wx, wy = world.layout.tiles[0].center_xy
            self.cat_to_world_tile[cat_idx] = w_idx
            # Preserve frozen 12-class tile_oh dimension (LOCO_PRIVILEGED_DIM == 230)
            self.cat_to_oh_idx[cat_idx] = (
                V3_TERRAIN_CATEGORIES.index(cat)
                if cat in V3_TERRAIN_CATEGORIES
                else canonical_oh_fallback.get(cat, 0)
            )
            self.cat_to_lane[cat_idx] = int(LOCO_CAT_TO_LANE.get(cat, 0))
            self.cat_center_xy[cat_idx, 0] = float(wx)
            self.cat_center_xy[cat_idx, 1] = float(wy)
            bounds_list.append(TILE_SAFE_BOUNDS[cat])
        self.cat_bounds = torch.tensor(bounds_list, dtype=torch.float32, device=self.dev)  # (n_cats, 4)

        self.lane_cat_indices: list[list[int]] = []
        for lane_cats in LOCO_LANE_CATEGORIES:
            ids = [self.active_categories.index(c) for c in lane_cats if c in self.active_categories]
            if not ids:
                ids = [0]
            self.lane_cat_indices.append(ids)
        self.lane_probs_t = torch.tensor(self.lane_probs, dtype=torch.float32, device=self.dev)
        self.stairs_graded_risers_t = torch.tensor(STAIRS_GRADED_RISERS_M, dtype=torch.float32, device=self.dev)

        self.cat_spawns: list[Tensor] = []
        self.cat_mid_spawns: list[Tensor | None] = []
        for cat in self.active_categories:
            sp = TILE_SPAWN_SPECS[cat]
            self.cat_spawns.append(torch.tensor(sp, dtype=torch.float32, device=self.dev))
            msp = MID_OBSTACLE_SPAWN_SPECS.get(cat)
            self.cat_mid_spawns.append(torch.tensor(msp, dtype=torch.float32, device=self.dev) if msp is not None else None)
        self.perturb_pitch_spawns = torch.tensor(
            (
                (0.00, 0.00, FLOOR_Z_BASE, 0.0, 0.12, 0.05),
                (0.00, 0.00, FLOOR_Z_BASE, math.pi, 0.12, 0.05),
            ),
            dtype=torch.float32,
            device=self.dev,
        )
        self.is_discrete_cat = torch.tensor(
            [c in DISCRETE_OBSTACLE_CATS for c in self.active_categories],
            dtype=torch.bool,
            device=self.dev,
        )
        self.is_lane_cat = torch.tensor(
            [c in DIRECTIONAL_LANE_CATS for c in self.active_categories],
            dtype=torch.bool,
            device=self.dev,
        )
        self.is_open_cat = torch.tensor(
            [(c in OPEN_OMNI_CATS) or (c == "open_rough_flat") for c in self.active_categories],
            dtype=torch.bool,
            device=self.dev,
        )
        self.flat_micro_cat_idx = self.active_categories.index("flat_micro")
        self.slopes_multi_cat_idx = self.active_categories.index("slopes_multi")
        self.stairs_varied_cat_idx = self.active_categories.index("stairs_varied")
        self.stepping_stones_cat_idx = self.active_categories.index("stepping_stones_beams")
        self.gaps_trenches_cat_idx = self.active_categories.index("gaps_trenches")
        self.curbs_dropoffs_cat_idx = self.active_categories.index("curbs_dropoffs")
        self.rough_cobbles_cat_idx = self.active_categories.index("rough_cobbles")
        self.overhangs_cat_idx = self.active_categories.index("overhangs")
        self.dynamic_perturb_cat_idx = self.active_categories.index("dynamic_perturb")
        self.slopes_graded_cat_idx = (
            self.active_categories.index("slopes_graded") if "slopes_graded" in self.active_categories else -1
        )
        self.stairs_graded_cat_idx = (
            self.active_categories.index("stairs_graded") if "stairs_graded" in self.active_categories else -1
        )
        self.gaps_graded_cat_idx = (
            self.active_categories.index("gaps_graded") if "gaps_graded" in self.active_categories else -1
        )

        # Episode & command buffers
        n = self.num_envs
        self.age = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.env_cat_id = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.env_lane_id = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.lane_ema = torch.zeros(4, dtype=torch.float32, device=self.dev)
        if self.init_lane_levels is not None:
            self.lane_level = torch.tensor(self.init_lane_levels, dtype=torch.float32, device=self.dev)
            if self.parallel_lanes:
                self.curr_level = float(self.lane_level.mean().item())
        else:
            self.lane_level = torch.full((4,), float(self.curr_level), dtype=torch.float32, device=self.dev)
        if self.parallel_lanes and (self.jolt_polish or self.stair_focus):
            l1_f = 0.80 if self.jolt_polish else 0.0
            l2_f = 0.95 if self.stair_focus else 0.75
            l3_f = 0.85 if self.jolt_polish else 0.0
            jp_floor = self.lane_level.new_tensor((0.0, l1_f, l2_f, l3_f))
            self.lane_level = torch.maximum(self.lane_level, jp_floor)
            self.curr_level = float(self.lane_level.mean().item())
        self.shallow_gap_depth = torch.full((n,), -1.0, dtype=torch.float32, device=self.dev)
        self.lane_ep_dur_ema = torch.full(
            (4,), float(self.episode_ticks) * V3_POLICY_DT, dtype=torch.float32, device=self.dev
        )
        self.lane_ep_done_count = torch.zeros(4, dtype=torch.long, device=self.dev)
        self.lane_target_yaw = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.lane_side_offset = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.seg_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.seg_len = torch.full((n,), 150, dtype=torch.long, device=self.dev)

        self.in_stand = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.slope_static_stand = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.slopes_graded_degs_t = torch.tensor(SLOPES_GRADED_DEGS, dtype=torch.float32, device=self.dev)
        self.cmd_vel = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)  # vx, vy, vyaw
        self.target_yaw = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.cmd_height_base = torch.full((n,), LOCO_NOMINAL_COM_H, dtype=torch.float32, device=self.dev)
        self.cmd_height = torch.full((n,), LOCO_NOMINAL_COM_H, dtype=torch.float32, device=self.dev)
        self.cmd_upper = torch.zeros((n, 6), dtype=torch.float32, device=self.dev)
        self.upper_active = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.upper_freq = torch.full((n, 6), 0.28, dtype=torch.float32, device=self.dev)
        self.upper_phase = torch.zeros((n, 6), dtype=torch.float32, device=self.dev)
        self.beak_probe = torch.zeros(n, dtype=torch.bool, device=self.dev)

        self.phase = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.clock = torch.tensor(V3_NON_CYCLIC_CLOCK, dtype=torch.float32, device=self.dev).repeat(n, 1)
        self.history = torch.zeros((n, V3_HISTORY, V3_FRAME_DIM), dtype=torch.float32, device=self.dev)
        self.command = torch.zeros((n, V3_COMMAND_DIM), dtype=torch.float32, device=self.dev)
        self.previous = self.encoded_center.unsqueeze(0).expand(n, -1).clone()
        self.last_target = self.center.unsqueeze(0).expand(n, -1).clone()
        self.prev_target_delta = torch.zeros((n, V3_N_JOINTS), dtype=torch.float32, device=self.dev)
        self.extero_valid = torch.ones((n, 1), dtype=torch.float32, device=self.dev)
        self.actor_scan = torch.zeros((n, V3_HEIGHT_SCAN_DIM), dtype=torch.float32, device=self.dev)

        self.prev_com = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        self.init_com_z = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.prev_floor_z = torch.full((n,), FLOOR_Z_BASE, dtype=torch.float32, device=self.dev)
        self.com_vel_world = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        self.filtered_vel = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        self.com_xy_hist = torch.zeros((n, DISP_WINDOW_TICKS, 2), dtype=torch.float32, device=self.dev)
        self.stop_anchor_xy = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)

        # Gait & safety tracking (stately 0.95 Hz big-stride + anti-chatter buffers)
        self.prev_foot_contact = torch.ones((n, 2), dtype=torch.bool, device=self.dev)
        self.stance_ticks = torch.zeros((n, 2), dtype=torch.long, device=self.dev)
        self.last_stance_ticks = torch.full((n, 2), 16, dtype=torch.long, device=self.dev)
        self.air_ticks = torch.zeros((n, 2), dtype=torch.long, device=self.dev)
        self.cur_clean_air_ticks = torch.zeros((n, 2), dtype=torch.long, device=self.dev)
        self.peak_clean_air_ticks = torch.zeros((n, 2), dtype=torch.long, device=self.dev)
        self.peak_swing_clear = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)
        self.last_td_side = torch.full((n,), -1, dtype=torch.long, device=self.dev)
        self.step_ema = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.stately_step_ema = torch.full((n,), 0.55, dtype=torch.float32, device=self.dev)
        self.phase_lock_ema = torch.full((n,), 0.55, dtype=torch.float32, device=self.dev)
        self.hip_opp_ema = torch.full((n,), 0.22, dtype=torch.float32, device=self.dev)
        self.hip_vel_opp_ema = torch.full((n,), 0.80, dtype=torch.float32, device=self.dev)
        self.ep_surv_ema: float = 1.0
        self.ep_dur_s_ema: float = float(self.episode_ticks) * V3_POLICY_DT
        self.ep_done_count: int = 0
        self.prev_foot_xy = torch.zeros((n, 2, 2), dtype=torch.float32, device=self.dev)
        self.prev_foot_z = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)

        # BeamDojo Stage 1 (flat physics + virtual stone/gap/beam heightmaps) & swing-foot stumble impulse DR buffers
        self.virtual_beamdojo_active = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.virtual_pattern = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.virtual_phase_x = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.virtual_lat_off = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.stumble_ticks_left = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.stumble_foot_side = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.stumble_force_xyz = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)

        self.hb_streak = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.ep_rom_clean = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.ep_sp_clean = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.ep_hb_clean = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.lvl_ema = torch.zeros(4, dtype=torch.float32, device=self.dev)
        self.cat_ema = torch.full((len(self.active_categories),), 0.5, dtype=torch.float32, device=self.dev)
        hard_floors = {
            "flat_micro": 0.13,
            "open_rough_flat": 0.0,
            "friction_compliance": 0.06,
            "sensor_actuator_dr": 0.04,
            "rough_cobbles": 0.07,
            "dynamic_perturb": 0.09,
            "standup_clutter": 0.03,
            "slopes_multi": 0.08,
            "stairs_varied": 0.11,
            "stepping_stones_beams": 0.09,
            "gaps_trenches": 0.10,
            "curbs_dropoffs": 0.08,
            "overhangs": 0.08,
        }
        self.hard_cat_floor = torch.tensor(
            [float(hard_floors.get(c, 0.0)) for c in self.active_categories],
            dtype=torch.float32,
            device=self.dev,
        )

        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev), stagger_phase=True)

    def set_progress(self, frac: float) -> None:
        self.progress = min(1.0, max(0.0, float(frac)))

    def _current_blind_mask(self) -> Tensor:
        if hasattr(self.world, "worlds"):
            return torch.cat([sub.sensor_dr.env_blind for sub in self.world.worlds], dim=0)
        return self.world.sensor_dr.env_blind

    def _apply_shallow_gap_dr(self, scan: Tensor, extero_valid: Tensor) -> Tensor:
        """Clamp deep void rays (<-0.85 m) to sampled shallow-trench depth U[-0.65, -0.40] for perceptive gap envs."""
        active = (self.shallow_gap_depth > -0.85) & (extero_valid[:, 0] > 0.5)
        if not bool(active.any()):
            return scan
        d_col = self.shallow_gap_depth[:, None].expand_as(scan)
        clamped = torch.where(scan < -0.85, d_col, scan)
        return torch.where(active[:, None], clamped, scan)

    def _virtual_solid_mask_local_xy(self, env_idx: Tensor, lx: Tensor, ly: Tensor) -> Tensor:
        """Evaluate BeamDojo Stage 1 virtual stone/gap/beam solid support at tile-local (lx, ly) of shape [M, ...]."""
        pat = self.virtual_pattern[env_idx]
        ph = self.virtual_phase_x[env_idx]
        lat = self.virtual_lat_off[env_idx]
        while pat.ndim < lx.ndim:
            pat = pat.unsqueeze(-1)
            ph = ph.unsqueeze(-1)
            lat = lat.unsqueeze(-1)

        # Safe approach apron lx < 0.15 m is always solid so spawns never land in a virtual void.
        apron = lx < 0.15
        rel_x = (lx - 0.15).clamp_min(0.0)

        # Pattern 0: repeating transverse gaps (0.50 m solid pad + 0.25 m virtual void every 0.75 m).
        gap_mod = torch.remainder(rel_x + ph, 0.75)
        solid_gaps = gap_mod < 0.50

        # Pattern 1: staggered rectangular stepping stones (0.38 x 0.34 m, lateral +-0.14 m, X pitch 0.48 m).
        k_stone = torch.floor(rel_x / 0.48)
        cx_stone = (k_stone + 0.5) * 0.48
        cy_stone = lat + torch.where(torch.remainder(k_stone, 2.0) < 0.5, 0.14, -0.14)
        solid_stones = ((rel_x - cx_stone).abs() <= 0.19) & ((ly - cy_stone).abs() <= 0.17)

        # Pattern 2: narrow 0.28 m balance beam along y = lat.
        solid_beam = (ly - lat).abs() <= 0.14

        solid = torch.where(pat == 0, solid_gaps, torch.where(pat == 1, solid_stones, solid_beam))
        return apron | solid

    def _apply_beamdojo_to_scan(self, raw_scan: Tensor) -> Tensor:
        """Overlay virtual -1.0 m voids onto height scan for BeamDojo Stage 1 flat-physics envs."""
        if not bool(self.virtual_beamdojo_active.any()):
            return raw_scan
        idx = self.virtual_beamdojo_active.nonzero().flatten()
        w = self.world
        fwd = w.torso_rot[idx, :2, 0]
        fwd = fwd / torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
        cy = fwd[:, 0:1]
        sy = fwd[:, 1:2]
        slx = self.scan_local_xy[:, 0].unsqueeze(0)
        sly = self.scan_local_xy[:, 1].unsqueeze(0)
        wx = w.qpos[idx, 0:1] + cy * slx - sy * sly
        wy = w.qpos[idx, 1:2] + sy * slx + cy * sly
        center = self.cat_center_xy[self.env_cat_id[idx]]
        lx = wx - center[:, 0:1]
        ly = wy - center[:, 1:2]
        solid = self._virtual_solid_mask_local_xy(idx, lx, ly)
        out = raw_scan.clone()
        out[idx] = torch.where(solid, raw_scan[idx], torch.full_like(raw_scan[idx], -1.0))
        return out

    def _apply_stumble_impulse_to_world(self) -> None:
        """Write active swing-foot stumble impulse DR forces (or strictly zero when inactive) to world xfrc_applied."""
        w = self.world
        active = self.stumble_ticks_left > 0
        if hasattr(w, "worlds"):
            offset = 0
            for sub in w.worlds:
                m = int(sub.num_envs)
                if hasattr(sub, "xfrc_applied") and hasattr(sub, "feet_ids"):
                    sub_act = active[offset : offset + m]
                    sub_side = self.stumble_foot_side[offset : offset + m]
                    sub_f = self.stumble_force_xyz[offset : offset + m]
                    for s_idx, fbid in enumerate(sub.feet_ids):
                        mask_s = sub_act & (sub_side == s_idx)
                        sub.xfrc_applied[:, fbid, :3] = torch.where(
                            mask_s[:, None],
                            sub_f,
                            torch.zeros_like(sub_f),
                        )
                offset += m
        elif hasattr(w, "xfrc_applied") and hasattr(w, "feet_ids"):
            for s_idx, fbid in enumerate(w.feet_ids):
                mask_s = active & (self.stumble_foot_side == s_idx)
                w.xfrc_applied[:, fbid, :3] = torch.where(
                    mask_s[:, None],
                    self.stumble_force_xyz,
                    torch.zeros_like(self.stumble_force_xyz),
                )

    def _terrain_and_sole_state(self) -> dict[str, Tensor]:
        """Compute clean/virtual scan, floor Z, exact toe/heel sole clearance, steep slope dz/dx, and SOLE affordance."""
        w = self.world
        clean_scan = self._apply_beamdojo_to_scan(w.raw_height_scan)
        grid = clean_scan.view(self.num_envs, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)

        patch3 = grid[:, 3:6, 4:7].reshape(self.num_envs, 9)
        v3 = patch3 > -0.95
        n3 = v3.float().sum(dim=1)
        rel3 = torch.where(v3, patch3, torch.zeros_like(patch3)).sum(dim=1) / n3.clamp_min(1.0)

        patch5 = grid[:, 2:7, 3:8].reshape(self.num_envs, 25)
        v5 = patch5 > -0.95
        n5 = v5.float().sum(dim=1)
        rel5 = torch.where(v5, patch5, torch.zeros_like(patch5)).sum(dim=1) / n5.clamp_min(1.0)

        fallback_rel = w.foot_pos[:, :, 2].amin(dim=1) - 0.020 - w.qpos[:, 2]
        rel_ground = torch.where(n3 > 0.5, rel3, torch.where(n5 > 0.5, rel5, fallback_rel))
        floor_z = w.qpos[:, 2] + rel_ground

        # Longitudinal slope dz/dx along center strip y in [-0.20, +0.20] (j=3..7) for steep-slope adaptive fallback.
        p_back = grid[:, 2:5, 3:8].reshape(self.num_envs, 15)
        p_front = grid[:, 5:8, 3:8].reshape(self.num_envs, 15)
        p_far = grid[:, 7:10, 3:8].reshape(self.num_envs, 15)
        vb, vf, vr = p_back > -0.90, p_front > -0.90, p_far > -0.90
        nb, nf, nr = vb.float().sum(dim=1), vf.float().sum(dim=1), vr.float().sum(dim=1)
        zb = torch.where(vb, p_back, torch.zeros_like(p_back)).sum(dim=1) / nb.clamp_min(1.0)
        zf = torch.where(vf, p_front, torch.zeros_like(p_front)).sum(dim=1) / nf.clamp_min(1.0)
        zr = torch.where(vr, p_far, torch.zeros_like(p_far)).sum(dim=1) / nr.clamp_min(1.0)
        dz_local = torch.where((nb >= 3.0) & (nf >= 3.0), (zf - zb) / 0.30, torch.zeros_like(floor_z))
        dz_ahead = torch.where((nf >= 3.0) & (nr >= 3.0), (zr - zf) / 0.20, torch.zeros_like(floor_z))
        dz_dx = torch.where(dz_local.abs() >= dz_ahead.abs(), dz_local, dz_ahead).clamp(-0.8, 0.8)

        fwd = w.torso_rot[:, :2, 0]
        fwd = fwd / torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
        env_idx = torch.arange(self.num_envs, device=self.dev)

        # Exact toe/heel sole clearance + sole_pitch_rad via terrain_arena.compute_sole_toe_heel_clearance
        if hasattr(w, "compute_sole_clearance"):
            sole = w.compute_sole_clearance(use_height_scan=False)
            toe_c = torch.where(sole["toe_valid"], sole["toe_clear"], sole["toe_pos"][..., 2] - floor_z[:, None])
            heel_c = torch.where(sole["heel_valid"], sole["heel_clear"], sole["heel_pos"][..., 2] - floor_z[:, None])
            foot_clear = torch.minimum(toe_c, heel_c).clamp(-0.04, 0.35)
            sole_pitch_rad = sole["sole_pitch_rad"]
            foot_void_ray = (~sole["toe_valid"]) & (~sole["heel_valid"])
            has_body_frame = hasattr(w, "foot_body_pos") and hasattr(w, "foot_rot")
        elif hasattr(w, "foot_body_pos") and hasattr(w, "foot_rot"):
            sole = compute_sole_toe_heel_clearance(
                w.foot_body_pos,
                w.foot_rot,
                raw_height_scan=clean_scan,
                root_pos=w.qpos[:, :3],
                root_quat=w.qpos[:, 3:7],
                fallback_floor_z=floor_z,
            )
            toe_c = torch.where(sole["toe_valid"], sole["toe_clear"], sole["toe_pos"][..., 2] - floor_z[:, None])
            heel_c = torch.where(sole["heel_valid"], sole["heel_clear"], sole["heel_pos"][..., 2] - floor_z[:, None])
            foot_clear = torch.minimum(toe_c, heel_c).clamp(-0.04, 0.35)
            sole_pitch_rad = sole["sole_pitch_rad"]
            foot_void_ray = (~sole["toe_valid"]) & (~sole["heel_valid"])
            has_body_frame = True
        else:
            diff_xy = w.foot_pos[:, :, :2] - w.qpos[:, None, :2]
            fx = diff_xy[:, :, 0] * fwd[:, None, 0] + diff_xy[:, :, 1] * fwd[:, None, 1]
            fy = -diff_xy[:, :, 0] * fwd[:, None, 1] + diff_xy[:, :, 1] * fwd[:, None, 0]
            ix = torch.round((fx - V3_HEIGHT_SCAN_X_MIN) / V3_HEIGHT_SCAN_STEP_M).long().clamp(0, V3_HEIGHT_SCAN_NX - 1)
            iy = torch.round((fy - V3_HEIGHT_SCAN_Y_MIN) / V3_HEIGHT_SCAN_STEP_M).long().clamp(0, V3_HEIGHT_SCAN_NY - 1)
            foot_scan_rel = grid[env_idx[:, None].expand(-1, 2), ix, iy]
            foot_void_ray = foot_scan_rel <= -0.95
            foot_ground_z = torch.where(~foot_void_ray, w.qpos[:, 2:3] + foot_scan_rel, floor_z[:, None])
            foot_clear = ((w.foot_pos[:, :, 2] - 0.020) - foot_ground_z).clamp(-0.04, 0.35)
            sole_pitch_rad = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.dev)
            has_body_frame = False

        # SOLE 6-point sole-footprint affordance ([-5.5, +12.5] cm x +-4.5 cm) against clean/virtual scan
        if has_body_frame:
            pts_world = w.foot_body_pos[:, :, None, :] + torch.einsum("nfij,kj->nfki", w.foot_rot, self.sole_local_pts)
        else:
            # Approximate footprint around foot_pos aligned with torso yaw for lightweight fake test worlds
            lx_p = self.sole_local_pts[:, 0]
            ly_p = self.sole_local_pts[:, 1]
            wx_off = fwd[:, None, None, 0] * lx_p[None, None, :] - fwd[:, None, None, 1] * ly_p[None, None, :]
            wy_off = fwd[:, None, None, 1] * lx_p[None, None, :] + fwd[:, None, None, 0] * ly_p[None, None, :]
            wz_off = torch.zeros_like(wx_off)
            pts_world = w.foot_pos[:, :, None, :] + torch.stack((wx_off, wy_off, wz_off), dim=-1)

        d_xy = pts_world[..., :2] - w.qpos[:, None, None, :2]
        pfx = d_xy[..., 0] * fwd[:, None, None, 0] + d_xy[..., 1] * fwd[:, None, None, 1]
        pfy = -d_xy[..., 0] * fwd[:, None, None, 1] + d_xy[..., 1] * fwd[:, None, None, 0]
        pix = torch.round((pfx - V3_HEIGHT_SCAN_X_MIN) / V3_HEIGHT_SCAN_STEP_M).long().clamp(0, V3_HEIGHT_SCAN_NX - 1)
        piy = torch.round((pfy - V3_HEIGHT_SCAN_Y_MIN) / V3_HEIGHT_SCAN_STEP_M).long().clamp(0, V3_HEIGHT_SCAN_NY - 1)
        pt_scan = grid[env_idx[:, None, None].expand(-1, 2, 6), pix, piy]
        pt_valid = pt_scan > -0.90

        if bool(self.virtual_beamdojo_active.any()):
            bd_idx = self.virtual_beamdojo_active.nonzero().flatten()
            center = self.cat_center_xy[self.env_cat_id[bd_idx]]
            bd_lx = pts_world[bd_idx, :, :, 0] - center[:, None, None, 0]
            bd_ly = pts_world[bd_idx, :, :, 1] - center[:, None, None, 1]
            bd_solid = self._virtual_solid_mask_local_xy(bd_idx, bd_lx, bd_ly)
            pt_valid[bd_idx] = pt_valid[bd_idx] & bd_solid

        valid_frac = pt_valid.float().mean(dim=-1)
        sole_overhang = (1.0 - valid_frac).clamp(0.0, 1.0)
        pt_hi = torch.where(pt_valid, pt_scan, torch.full_like(pt_scan, -1e3)).amax(dim=-1)
        pt_lo = torch.where(pt_valid, pt_scan, torch.full_like(pt_scan, 1e3)).amin(dim=-1)
        sole_flat_span = torch.where(
            pt_valid.any(dim=-1),
            (pt_hi - pt_lo).clamp(0.0, 0.50),
            torch.full_like(valid_frac, 0.50),
        )
        sole_affordance = (valid_frac * torch.exp(-(sole_flat_span / 0.045) ** 2)).clamp(0.0, 1.0)
        foot_void = foot_void_ray | (valid_frac <= 0.05)

        # Upcoming obstacle step-up & gap detection in forward cone (x in [0.10, 0.60], y in [-0.30, +0.30])
        ahead = grid[:, 5:11, 2:9]
        ahead_max_rel = ahead.amax(dim=(1, 2))
        ahead_max_z = w.qpos[:, 2] + ahead_max_rel
        ahead_step = (ahead_max_rel - rel_ground).clamp(0.0, 0.35)
        ahead_gap_depth = (rel_ground - ahead.amin(dim=(1, 2))).clamp(0.0, 1.0)
        return {
            "clean_scan": clean_scan,
            "floor_z": floor_z,
            "ahead_max_z": ahead_max_z,
            "foot_clear": foot_clear,
            "ahead_step": ahead_step,
            "ahead_gap": ahead_gap_depth,
            "foot_void": foot_void,
            "dz_dx": dz_dx,
            "sole_pitch_rad": sole_pitch_rad,
            "sole_affordance": sole_affordance,
            "sole_overhang": sole_overhang,
            "sole_flat_span": sole_flat_span,
        }

    def _local_ground_and_foot_state(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute torso ground Z, per-foot clearance (voids clamped to floor_z), ahead step/gap, and foot void mask."""
        st = self._terrain_and_sole_state()
        return st["floor_z"], st["foot_clear"], st["ahead_step"], st["ahead_gap"], st["foot_void"]

    def _local_ground_and_foot_clear(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute torso ground Z, per-foot clearance, ahead obstacle height, and ahead gap depth from clean scan."""
        return self._local_ground_and_foot_state()[:4]

    def _compute_overhang_crouch(self, idx_mask: Tensor | None = None) -> Tensor:
        """Dynamic overhang crouch target: lowers target_com_height smoothly under beams at x=0.55/1.15/1.75."""
        w = self.world
        local_xy = w.torso_com[:, :2] - self.cat_center_xy[self.env_cat_id]
        on_overhang = self.env_cat_id == self.overhangs_cat_idx
        lx = local_xy[:, 0]
        h_ovr = self.cmd_height_base.clone()
        # beam_high_78 at x=0.55 (+-0.35), beam_mid_62 at x=1.15 (+-0.35), beam_low_50 at x=1.75 (+-0.38)
        near_high = (lx - 0.55).abs() < 0.42
        near_mid = (lx - 1.15).abs() < 0.42
        near_low = (lx - 1.75).abs() < 0.46
        h_ovr = torch.where(on_overhang & near_high, torch.minimum(h_ovr, torch.full_like(h_ovr, 0.30)), h_ovr)
        h_ovr = torch.where(on_overhang & near_mid, torch.minimum(h_ovr, torch.full_like(h_ovr, 0.255)), h_ovr)
        h_ovr = torch.where(on_overhang & near_low, torch.minimum(h_ovr, torch.full_like(h_ovr, 0.22)), h_ovr)
        if idx_mask is not None:
            return torch.where(idx_mask, h_ovr, self.cmd_height)
        return h_ovr

    def _sample_command_segments(self, mask: Tensor) -> None:
        if not bool(mask.any()):
            return
        idx = mask.nonzero().flatten()
        m = int(idx.numel())
        lv = float(self.curr_level)
        cat_sel = self.env_cat_id[idx]
        lane_mask = self.is_lane_cat[cat_sel]
        discrete_mask = self.is_discrete_cat[cat_sel]

        self.seg_steps[idx] = 0
        base_seg_len = torch.randint(120, 240, (m,), device=self.dev, generator=self.rng)
        # On dynamic_perturb, randomize segment delay across 0.5..4.5 s (25..225 ticks) to cover full +-10 deg tilt phases
        perturb_seg_len = torch.randint(25, 226, (m,), device=self.dev, generator=self.rng)
        is_dynamic_perturb_seg = cat_sel == self.dynamic_perturb_cat_idx
        self.seg_len[idx] = torch.where(is_dynamic_perturb_seg, perturb_seg_len, base_seg_len)

        # Pure V2-aligned stately walk + full omnidirectional command envelope
        max_vx_fwd = 0.45 + 0.15 * min(1.0, lv / 0.60)
        max_vy = 0.30
        max_vyaw = 0.75 + 0.35 * min(1.0, lv / 0.65)

        roll = torch.rand(m, device=self.dev, generator=self.rng)
        vx = torch.zeros(m, device=self.dev)
        vy = torch.zeros(m, device=self.dev)
        vyaw = torch.zeros(m, device=self.dev)
        h_base = torch.full((m,), LOCO_NOMINAL_COM_H, device=self.dev)

        is_rough_cobbles = cat_sel == self.rough_cobbles_cat_idx
        is_slopes_multi = (cat_sel == self.slopes_multi_cat_idx) | (cat_sel == self.slopes_graded_cat_idx)
        is_overhangs = cat_sel == self.overhangs_cat_idx
        is_dynamic_perturb = cat_sel == self.dynamic_perturb_cat_idx
        is_beamdojo_seg = self.virtual_beamdojo_active[idx]

        # Wave 10 omnidirectional distribution on open tiles:
        # stand(9%; 50% on dynamic_perturb), nominal fwd 0.38-0.48(11%), range fwd 0.20-0.60(8%),
        # reverse S -0.38..-0.12(18% >= 12%), strafe Q/E +-0.10..0.30(20% >= 16%, 50/50 L/R),
        # pure turn A/D(15% >= 14%), fwd+turn arc(19% >= 18%). Total forward = 38%.
        if self.jolt_polish:
            # Raise Lane 0 STAND coverage (30% initial, 45% on 2nd+ segments age>=80) so WALK->STAND braking is practiced repeatedly
            base_stand_p = torch.where(
                (~lane_mask) & (self.age[idx] >= 80),
                torch.full_like(roll, 0.45),
                torch.where(~lane_mask, torch.full_like(roll, 0.30), torch.full_like(roll, 0.09)),
            )
            stand_prob = torch.where(is_dynamic_perturb, torch.full_like(roll, 0.50), base_stand_p)
        else:
            stand_prob = torch.where(is_dynamic_perturb, torch.full_like(roll, 0.50), torch.full_like(roll, 0.09))
        is_stand_b = roll < stand_prob
        move_roll = ((roll - stand_prob) / (1.0 - stand_prob).clamp_min(1e-6)).clamp(0.0, 1.0)
        is_nom_walk_b = (~is_stand_b) & (move_roll < (0.11 / 0.91))
        is_range_walk_b = (~is_stand_b) & (move_roll >= (0.11 / 0.91)) & (move_roll < (0.19 / 0.91))
        is_bwd_b = (~is_stand_b) & (move_roll >= (0.19 / 0.91)) & (move_roll < (0.37 / 0.91))
        is_strafe_b = (~is_stand_b) & (move_roll >= (0.37 / 0.91)) & (move_roll < (0.57 / 0.91))
        is_turn_b = (~is_stand_b) & (move_roll >= (0.57 / 0.91)) & (move_roll < (0.72 / 0.91))
        is_arc_b = (~is_stand_b) & (move_roll >= (0.72 / 0.91))

        u1 = torch.rand(m, device=self.dev, generator=self.rng)
        u2 = torch.rand(m, device=self.dev, generator=self.rng)
        u3 = torch.rand(m, device=self.dev, generator=self.rng)
        sign_y = torch.where(torch.rand(m, device=self.dev, generator=self.rng) < 0.5, -1.0, 1.0)
        sign_w = torch.where(torch.rand(m, device=self.dev, generator=self.rng) < 0.5, -1.0, 1.0)

        nom_walk_vx = 0.38 + 0.10 * u1
        open_range_vx = 0.20 + (max_vx_fwd - 0.20) * u1
        cobble_range_vx = 0.22 + (min(0.55, max_vx_fwd) - 0.22) * u1
        range_walk_vx = torch.where(is_rough_cobbles, cobble_range_vx, open_range_vx)
        vx = torch.where(is_nom_walk_b, nom_walk_vx, vx)
        vx = torch.where(is_range_walk_b, range_walk_vx, vx)
        vx = torch.where(is_bwd_b, -(0.12 + 0.26 * u1), vx)
        vy = torch.where(is_strafe_b, sign_y * (0.10 + (max_vy - 0.10) * u2), vy)
        vyaw = torch.where(is_turn_b, sign_w * (0.25 + (max_vyaw - 0.25) * u3), vyaw)
        vx = torch.where(is_arc_b, 0.22 + (min(0.55, max_vx_fwd) - 0.22) * u1, vx)
        vyaw = torch.where(is_arc_b, sign_w * (0.25 + (0.75 * max_vyaw - 0.25) * u3), vyaw)

        # Crouch / height modulation: 50% of stand (h in [0.20, 0.26] m) & 30% of non-discrete walk
        stand_crouch_elig = is_stand_b & (~is_dynamic_perturb) & (~discrete_mask) & (~is_beamdojo_seg) & (~is_overhangs)
        walk_crouch_elig = (~is_stand_b) & (~discrete_mask) & (~is_beamdojo_seg) & (~is_overhangs)
        crouch_prob = torch.where(stand_crouch_elig, torch.full_like(roll, 0.50), torch.full_like(roll, 0.30))
        crouch_roll = torch.rand(m, device=self.dev, generator=self.rng) < crouch_prob
        deep_roll = torch.rand(m, device=self.dev, generator=self.rng) < 0.78
        u_h = torch.rand(m, device=self.dev, generator=self.rng)
        stand_crouch_h = LOCO_CROUCH_MIN_H + (0.26 - LOCO_CROUCH_MIN_H) * u_h
        walk_crouch_h = torch.where(
            deep_roll,
            LOCO_CROUCH_MIN_H + (0.28 - LOCO_CROUCH_MIN_H) * u_h,
            0.28 + (LOCO_CROUCH_MAX_H - 0.28) * u_h,
        )
        crouch_h = torch.where(stand_crouch_elig, stand_crouch_h, walk_crouch_h)
        h_base = torch.where(crouch_roll & (stand_crouch_elig | walk_crouch_elig), crouch_h, h_base)
        vx = torch.where(h_base < 0.28, vx.clamp(-0.30, 0.42), vx)

        # Directional lane tiles & BeamDojo Stage 1 virtual foothold envs force forward traversal (15% / 10% stand)
        lane_or_bd = lane_mask | is_beamdojo_seg
        lane_roll = torch.rand(m, device=self.dev, generator=self.rng)
        lane_stand_p = torch.where(is_beamdojo_seg, torch.full_like(lane_roll, 0.10), torch.full_like(lane_roll, 0.15))
        if self.parallel_lanes:
            # On obstacle Lanes 1/2/3, never spawn standing on the flat entry apron (age < 5); force forward entry!
            init_obs_lane = (self.env_lane_id[idx] != 0) & (self.age[idx] < 5)
            lane_stand_p = torch.where(init_obs_lane, torch.zeros_like(lane_stand_p), lane_stand_p)
        is_slope_ss = self.slope_static_stand[idx]
        lane_stand = (lane_roll < lane_stand_p) | is_slope_ss
        h_base = torch.where(is_slope_ss, torch.full_like(h_base, LOCO_NOMINAL_COM_H), h_base)
        if self.parallel_lanes:
            lv1 = float(self.lane_level[1].item())
            lv2 = float(self.lane_level[2].item())
            lv3 = float(self.lane_level[3].item())
            disc_lv = torch.where(self.env_lane_id[idx] == 2, torch.full_like(u1, lv2), torch.full_like(u1, lv3))
            disc_vx = 0.24 + (0.14 + 0.16 * disc_lv) * u1
            if self.stair_focus:
                disc_vx = torch.where(self.env_lane_id[idx] == 2, 0.32 + 0.16 * u1, disc_vx)
            # Keep nominal slope speed crisp around ~0.45 m/s so 9.2 m ramps finish cleanly inside 20 s
            slope_vx = 0.36 + (0.10 + 0.10 * lv1) * u1
        else:
            disc_vx = 0.28 + 0.24 * u1
            slope_vx = 0.32 + min(0.26, 0.18 + 0.14 * lv) * u1
        ovr_vx = 0.30 + 0.20 * u1
        bd_vx = 0.28 + 0.22 * u1
        lane_vx = torch.where(
            is_beamdojo_seg,
            bd_vx,
            torch.where(
                discrete_mask,
                disc_vx,
                torch.where(is_slopes_multi, slope_vx, torch.where(is_overhangs, ovr_vx, slope_vx)),
            ),
        )
        vx = torch.where(lane_or_bd, torch.where(lane_stand, torch.zeros_like(vx), lane_vx), vx)
        vy = torch.where(lane_or_bd, torch.zeros_like(vy), vy)
        vyaw = torch.where(lane_or_bd, torch.zeros_like(vyaw), vyaw)
        is_stand_b = torch.where(lane_or_bd, lane_stand, is_stand_b)

        # Small anchor record when entering stand
        self.stop_anchor_xy[idx] = torch.where(
            is_stand_b[:, None],
            self.world.torso_com[idx, :2],
            self.stop_anchor_xy[idx],
        )

        # Upper 6-DOF look/beak probes
        up_on = (torch.rand(m, device=self.dev, generator=self.rng) < 0.35) & (~(cat_sel == self.overhangs_cat_idx))
        self.upper_active[idx] = up_on
        self.beak_probe[idx] = up_on & (torch.rand(m, device=self.dev, generator=self.rng) < 0.35)
        self.upper_freq[idx] = 0.20 + 0.25 * torch.rand((m, 6), device=self.dev, generator=self.rng)
        self.upper_phase[idx] = 2.0 * math.pi * torch.rand((m, 6), device=self.dev, generator=self.rng)

        self.in_stand[idx] = is_stand_b
        fwd_seg = self.world.torso_rot[idx, :2, 0]
        self.target_yaw[idx] = torch.atan2(fwd_seg[:, 1], fwd_seg[:, 0])
        self.cmd_vel[idx, 0] = vx
        self.cmd_vel[idx, 1] = vy
        self.cmd_vel[idx, 2] = vyaw
        self.cmd_height_base[idx] = h_base
        self._refresh_command(mask)

    def _refresh_command(self, mask: Tensor | None = None) -> None:
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.dev)
        if not bool(mask.any()):
            return
        idx = mask.nonzero().flatten()

        # Gentle lane centering yaw command on directional obstacle lanes (keeps walking Goose on lane center)
        w = self.world
        local_xy = w.torso_com[:, :2] - self.cat_center_xy[self.env_cat_id]
        fwd = w.torso_rot[:, :2, 0]
        cur_yaw = torch.atan2(fwd[:, 1], fwd[:, 0])
        is_lane = self.is_lane_cat[self.env_cat_id] | self.virtual_beamdojo_active
        y_err = local_xy[:, 1] - self.lane_side_offset
        desired_yaw = self.lane_target_yaw - (1.2 * y_err).clamp(-0.35, 0.35) * torch.cos(self.lane_target_yaw)
        yaw_diff = torch.atan2(torch.sin(desired_yaw - cur_yaw), torch.cos(desired_yaw - cur_yaw))
        lane_vyaw = (1.6 * yaw_diff).clamp(-0.65, 0.65)
        eff_vyaw = torch.where(is_lane & (~self.in_stand), lane_vyaw, self.cmd_vel[:, 2])

        # Height target (lowered under overhang beams)
        eff_h = self._compute_overhang_crouch()
        self.cmd_height[idx] = eff_h[idx]

        # Upper 6-DOF waveform (beak strictly 0.0 unless beak_probe is enabled)
        t_s = (self.seg_steps.float() * V3_POLICY_DT).unsqueeze(-1)
        wave = torch.sin(2.0 * math.pi * self.upper_freq * t_s + self.upper_phase)
        upper_val = wave * self.upper_amp[None, :]
        # Overhang beam tuck: pitch neck/head down gently when height target < 0.27
        ovr_crouch = (self.env_cat_id == self.overhangs_cat_idx) & (eff_h < 0.27)
        crouch_pose = upper_val.new_tensor((0.0, 0.55, -0.25, -0.35, 0.0, 0.0)).unsqueeze(0).expand(self.num_envs, -1)
        raw_upper = torch.where(ovr_crouch[:, None], crouch_pose, torch.where(self.upper_active[:, None], upper_val, torch.zeros_like(upper_val)))
        beak_val = torch.where(
            self.beak_probe & (~ovr_crouch),
            (-0.30 + 0.22 * wave[:, 5]).clamp(-0.55, 0.0),
            torch.zeros(self.num_envs, device=self.dev),
        )
        raw_upper[:, 5] = beak_val
        self.cmd_upper[idx] = raw_upper[idx]

        cmd = torch.zeros((len(idx), V3_COMMAND_DIM), dtype=torch.float32, device=self.dev)
        eff_vx = torch.where(ovr_crouch, self.cmd_vel[:, 0].clamp_max(0.45), self.cmd_vel[:, 0])
        cmd[:, 0] = eff_vx[idx]
        cmd[:, 1] = self.cmd_vel[idx, 1]
        cmd[:, 2] = eff_vyaw[idx]
        cmd[:, 3] = eff_h[idx]
        cmd[:, 4:10] = raw_upper[idx]
        cmd[:, 10] = 0.0
        stand_f = self.in_stand[idx].float()
        cmd[:, STAND_MODE_CMD_IDX] = stand_f
        cmd[:, LOCO_MODE_CMD_IDX] = 1.0 - stand_f
        self.command[idx] = cmd

        # Clock: cyclic [sin(phi), cos(phi)] matching CerebellumController (abi.py:1231) vs static (0, 1)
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
        st = self._terrain_and_sole_state()
        floor_z = st["floor_z"]
        foot_clear = st["foot_clear"]
        clean_scan = st["clean_scan"]
        sole_affordance = st["sole_affordance"]
        sole_overhang = st["sole_overhang"]
        sole_flat_span = st["sole_flat_span"]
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
            wrench_xy = torch.cat([sub.xfrc_applied[:, sub.torso_id, :2] for sub in w.worlds], dim=0) / 50.0
        elif hasattr(w, "xfrc_applied") and hasattr(w, "torso_id"):
            wrench_xy = w.xfrc_applied[:, w.torso_id, :2] / 50.0
        else:
            wrench_xy = torch.zeros((self.num_envs, 2), device=self.dev, dtype=torch.float32)

        ovr_flag = ((self.env_cat_id == self.overhangs_cat_idx) & (self.cmd_height < 0.27)).float()[:, None]
        lvl_col = (
            self.lane_level[self.env_lane_id].unsqueeze(-1)
            if self.parallel_lanes
            else torch.full((self.num_envs, 1), self.curr_level, device=self.dev)
        )
        tile_oh = torch.nn.functional.one_hot(
            self.cat_to_oh_idx[self.env_cat_id].clamp(0, len(V3_TERRAIN_CATEGORIES) - 1),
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
        bd_flag = self.virtual_beamdojo_active.float()[:, None]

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
                wrench_xy,
                lvl_col,
                ovr_flag,
                tile_oh,
                clean_scan,
                desired_swing,
                sole_affordance,
                sole_overhang,
                sole_flat_span,
                bd_flag,
            ),
            dim=-1,
        ).nan_to_num()
        td_data: dict[str, Tensor] = {"actor": self.actor_obs(), "privileged": priv}
        if self.include_teacher_obs:
            # Clean un-corrupted teacher observation (extero_valid=1.0, noise-free clean_scan) for DAgger distillation
            td_data["teacher_actor"] = make_v3_observation(
                self.history,
                self.command,
                extero_valid=torch.ones_like(self.extero_valid),
                height_scan=clean_scan,
            ).nan_to_num()
            # Route STAND or Lane 0 -> teacher 0, obstacle Lanes 1/2/3 -> specialist teachers 1/2/3
            teacher_lane = (
                torch.where(
                    self.in_stand | (self.env_lane_id == 0),
                    torch.zeros_like(self.env_lane_id),
                    self.env_lane_id,
                )
                .to(dtype=torch.long)
                .unsqueeze(-1)
            )
            td_data["teacher_lane"] = teacher_lane
        return TensorDict(td_data, batch_size=[self.num_envs])

    def _category_sampling_probs(self) -> Tensor:
        """Category sampling probabilities: 4-lane parallel curriculum (Track B.2/R3) or legacy 4-stage curriculum."""
        if self.parallel_lanes:
            probs = torch.zeros(len(self.active_categories), dtype=torch.float32, device=self.dev)
            for li, lane_w in enumerate(self.lane_probs):
                ids = self.lane_cat_indices[li]
                if li == 1 and self.slopes_graded_cat_idx >= 0 and self.slopes_graded_cat_idx in ids:
                    lv1 = float(self.lane_level[1].item())
                    canon_ids = [cid for cid in ids if cid != self.slopes_graded_cat_idx]
                    if lv1 < 0.50 or not canon_ids:
                        probs[self.slopes_graded_cat_idx] += float(lane_w)
                    else:
                        w_canon = 0.15 + 0.45 * ((lv1 - 0.50) / 0.50)
                        probs[self.slopes_graded_cat_idx] += float(lane_w) * (1.0 - w_canon)
                        for cid in canon_ids:
                            probs[cid] += float(lane_w) * (w_canon / len(canon_ids))
                elif li == 2 and self.stairs_graded_cat_idx >= 0 and self.stairs_graded_cat_idx in ids:
                    lv2 = float(self.lane_level[2].item())
                    canon_ids = [cid for cid in ids if cid != self.stairs_graded_cat_idx]
                    if lv2 < 0.50 or not canon_ids:
                        probs[self.stairs_graded_cat_idx] += float(lane_w)
                    else:
                        w_canon = 0.20 if self.stair_focus else (0.15 + 0.45 * ((lv2 - 0.50) / 0.50))
                        probs[self.stairs_graded_cat_idx] += float(lane_w) * (1.0 - w_canon)
                        raw_w = [
                            (0.65 - 0.15 * lv2) if self.active_categories[cid] == "stairs_varied" else (0.35 + 0.15 * lv2)
                            for cid in canon_ids
                        ]
                        s_w = sum(raw_w)
                        for cid, rw in zip(canon_ids, raw_w, strict=True):
                            probs[cid] += float(lane_w) * w_canon * (rw / s_w)
                elif li == 3 and self.gaps_graded_cat_idx >= 0 and self.gaps_graded_cat_idx in ids:
                    lv3 = float(self.lane_level[3].item())
                    canon_ids = [cid for cid in ids if cid != self.gaps_graded_cat_idx]
                    if lv3 < 0.50 or not canon_ids:
                        probs[self.gaps_graded_cat_idx] += float(lane_w)
                    else:
                        w_canon = 0.15 + 0.45 * ((lv3 - 0.50) / 0.50)
                        probs[self.gaps_graded_cat_idx] += float(lane_w) * (1.0 - w_canon)
                        raw_w = []
                        for cid in canon_ids:
                            cname = self.active_categories[cid]
                            if cname == "rough_cobbles":
                                raw_w.append(0.50 - 0.20 * lv3)
                            elif cname == "gaps_trenches":
                                raw_w.append(0.35 + 0.05 * lv3)
                            else:  # stepping_stones_beams
                                raw_w.append(0.15 + 0.15 * lv3)
                        s_w = sum(raw_w)
                        for cid, rw in zip(canon_ids, raw_w, strict=True):
                            probs[cid] += float(lane_w) * w_canon * (rw / s_w)
                elif li == 3:
                    # Legacy canonical-only Lane 3 progressive mix
                    lv3 = float(self.lane_level[3].item())
                    raw_w = []
                    for cid in ids:
                        cname = self.active_categories[cid]
                        if cname == "rough_cobbles":
                            raw_w.append(0.50 - 0.20 * lv3)
                        elif cname == "gaps_trenches":
                            raw_w.append(0.35 + 0.05 * lv3)
                        else:  # stepping_stones_beams
                            raw_w.append(0.15 + 0.15 * lv3)
                    s_w = sum(raw_w)
                    for cid, rw in zip(ids, raw_w, strict=True):
                        probs[cid] += float(lane_w) * (rw / s_w)
                elif li == 2 and len(ids) == 2:
                    # Legacy canonical-only Lane 2 progressive mix
                    lv2 = float(self.lane_level[2].item())
                    for cid in ids:
                        cname = self.active_categories[cid]
                        w_sub = (0.65 - 0.15 * lv2) if cname == "stairs_varied" else (0.35 + 0.15 * lv2)
                        probs[cid] += float(lane_w) * w_sub
                else:
                    per_c = float(lane_w) / max(1, len(ids))
                    for cid in ids:
                        probs[cid] += per_c
            return probs / probs.sum().clamp_min(1e-6)

        base_w = torch.tensor(
            _curriculum_cat_weights(self.curr_level, self.active_categories),
            dtype=torch.float32,
            device=self.dev,
        )
        if self.curr_level < 0.45:
            return base_w
        hard_boost = (1.0 / (self.cat_ema + 0.18)).clamp(0.65, 2.60)
        adapt = (base_w * hard_boost) / (base_w * hard_boost).sum().clamp_min(1e-6)
        probs = 0.50 * base_w + 0.50 * adapt
        if self.curr_level >= 0.80:
            probs = torch.maximum(probs, self.hard_cat_floor)
        probs = probs / probs.sum().clamp_min(1e-6)
        open_sum = probs[self.is_open_cat].sum()
        if float(open_sum.item()) < 0.42:
            obs_mask = ~self.is_open_cat
            probs = probs.clone()
            probs[self.is_open_cat] = probs[self.is_open_cat] * (0.42 / open_sum.clamp_min(1e-6))
            probs[obs_mask] = probs[obs_mask] * (0.58 / probs[obs_mask].sum().clamp_min(1e-6))
        return probs / probs.sum().clamp_min(1e-6)

    @torch.no_grad()
    def reset(self, mask: Tensor, *, stagger_phase: bool = False) -> None:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.dev)
        if not bool(mask.any()):
            return
        idx = mask.nonzero().flatten()
        m = int(idx.numel())

        # Sample terrain category using curriculum weights + bounded adaptive boost/floors on hard terrains
        cat_probs = self._category_sampling_probs()
        cat_sel = torch.multinomial(cat_probs, m, replacement=True, generator=self.rng)
        lane_sel = self.cat_to_lane[cat_sel]

        poses = self.world.qpos.clone()
        vels = self.world.qvel.clone()
        masses_sel = self.env_mass_id[idx]

        q_new = self.base_qpos_by_mass[masses_sel].clone()
        v_new = torch.zeros((m, self.world.qvel.shape[1]), dtype=torch.float32, device=self.dev)
        yaws = torch.zeros(m, dtype=torch.float32, device=self.dev)
        side_off = torch.zeros(m, dtype=torch.float32, device=self.dev)
        bd_active_new = torch.zeros(m, dtype=torch.bool, device=self.dev)
        bd_pat_new = torch.zeros(m, dtype=torch.long, device=self.dev)
        bd_ph_new = torch.zeros(m, dtype=torch.float32, device=self.dev)
        bd_lat_new = torch.zeros(m, dtype=torch.float32, device=self.dev)
        self.slope_static_stand[idx] = False
        bd_prob = (
            0.45 * min(1.0, max(0.0, (0.65 - float(self.curr_level)) / 0.25))
            if (self.beamdojo_enabled and (not self.parallel_lanes) and float(self.curr_level) < 0.65)
            else 0.0
        )

        # Lane-3 BeamDojo bootstrap (parallel_lanes=True): while lane_level[3] < 0.35, route 30% of
        # gaps_graded / gaps_trenches / stepping_stones_beams resets onto safe flat_micro physics with virtual -1.0 m voids,
        # while keeping env_lane_id == 3 so Lane 3 bootstraps smoothly before scaling up real void traversals.
        if self.parallel_lanes and self.beamdojo_enabled and float(self.lane_level[3].item()) < 0.35:
            l3_void_mask = (
                (cat_sel == self.gaps_graded_cat_idx)
                | (cat_sel == self.gaps_trenches_cat_idx)
                | (cat_sel == self.stepping_stones_cat_idx)
            )
            if bool(l3_void_mask.any()):
                use_l3_bd = l3_void_mask & (torch.rand(m, device=self.dev, generator=self.rng) < 0.30)
                if bool(use_l3_bd.any()):
                    bd_active_new[use_l3_bd] = True
                    is_gap_bd = (cat_sel == self.gaps_trenches_cat_idx) | (cat_sel == self.gaps_graded_cat_idx)
                    stone_or_beam = torch.randint(1, 3, (m,), device=self.dev, generator=self.rng)
                    bd_pat_new = torch.where(
                        use_l3_bd,
                        torch.where(is_gap_bd, torch.zeros_like(stone_or_beam), stone_or_beam),
                        bd_pat_new,
                    )
                    bd_ph_new = torch.where(use_l3_bd, 0.45 * torch.rand(m, device=self.dev, generator=self.rng), bd_ph_new)
                    bd_lat_new = torch.where(
                        use_l3_bd, (2.0 * torch.rand(m, device=self.dev, generator=self.rng) - 1.0) * 0.15, bd_lat_new
                    )
                    cat_sel = torch.where(use_l3_bd, torch.full_like(cat_sel, self.flat_micro_cat_idx), cat_sel)

        for ci in range(len(self.active_categories)):
            cm = cat_sel == ci
            k = int(cm.sum().item())
            if k == 0:
                continue
            sp = self.cat_spawns[ci]  # (S, 6): lx, ly, top_z, yaw, yaw_jit, xy_jit
            msp = self.cat_mid_spawns[ci]
            is_graded_ci = ci in (self.slopes_graded_cat_idx, self.stairs_graded_cat_idx, self.gaps_graded_cat_idx)
            if self.parallel_lanes:
                lane_id_ci = int(self.cat_to_lane[ci].item())
                lv_lane = float(self.lane_level[lane_id_ci].item())
                # Progressive mid-obstacle spawn probability: strictly 0.0 when lv_lane < 0.20, ramping 0.15 -> 0.45
                mid_prob = 0.0 if lv_lane < 0.20 else (0.15 + 0.30 * ((lv_lane - 0.20) / 0.80))
                # Scale entry vs mid-obstacle difficulty per lane using lane_level[0..3]
                if is_graded_ci:
                    sub_p = torch.tensor(_graded_sublane_probs(lv_lane), dtype=torch.float32, device=self.dev)
                    pick = torch.multinomial(sub_p, k, replacement=True, generator=self.rng)
                    rows = sp[pick]
                    if ci == self.gaps_graded_cat_idx:
                        rows = rows.clone()
                        u_app = torch.rand(k, device=self.dev, generator=self.rng)
                        u_lx = torch.rand(k, device=self.dev, generator=self.rng)
                        if self.jolt_polish:
                            # 65% long-approach U[-1.00, -0.45] + 35% close U[-0.35, -0.16] on extended [-1.50, 0.00] apron
                            rows[:, 0] = torch.where(u_app < 0.65, -1.00 + 0.55 * u_lx, -0.35 + 0.19 * u_lx)
                        else:
                            # 50% long-approach U[-0.95, -0.45] + 50% close U[-0.35, -0.16] on extended [-1.50, 0.00] apron
                            rows[:, 0] = torch.where(u_app < 0.50, -0.95 + 0.50 * u_lx, -0.35 + 0.19 * u_lx)
                        rows[:, 5] = 0.03
                    elif ci == self.slopes_graded_cat_idx and (self.jolt_polish or self.stair_focus):
                        # 15% random-yaw mid-ramp static stand on 6-17 deg slopes (teaches native locomotion slope balance)
                        rows = rows.clone()
                        u_ss = torch.rand(k, device=self.dev, generator=self.rng)
                        is_ss = u_ss < 0.15
                        if bool(is_ss.any()):
                            lx_ss = 0.35 + 0.70 * torch.rand(k, device=self.dev, generator=self.rng)
                            tan_th = torch.tan(torch.deg2rad(self.slopes_graded_degs_t[pick]))
                            yaw_ss = 2.0 * math.pi * torch.rand(k, device=self.dev, generator=self.rng) - math.pi
                            rows[:, 0] = torch.where(is_ss, lx_ss, rows[:, 0])
                            rows[:, 2] = torch.where(is_ss, FLOOR_Z_BASE + lx_ss * tan_th, rows[:, 2])
                            rows[:, 3] = torch.where(is_ss, yaw_ss, rows[:, 3])
                            rows[:, 5] = torch.where(is_ss, torch.full_like(rows[:, 5], 0.03), rows[:, 5])
                            self.slope_static_stand[idx[cm]] = is_ss
                    elif ci == self.stairs_graded_cat_idx and self.stair_focus:
                        # 42% long-approach U[-1.02, -0.45] + 28% close U[-0.35, -0.15] + 30% top-landing descent U[1.95, 2.55]
                        rows = rows.clone()
                        u_app = torch.rand(k, device=self.dev, generator=self.rng)
                        u_lx = torch.rand(k, device=self.dev, generator=self.rng)
                        is_long = u_app < 0.42
                        is_close = (~is_long) & (u_app < 0.70)
                        is_top = u_app >= 0.70
                        lx_long = -1.02 + 0.57 * u_lx
                        lx_close = -0.35 + 0.20 * u_lx
                        lx_top = 1.95 + 0.60 * u_lx
                        rows[:, 0] = torch.where(is_long, lx_long, torch.where(is_close, lx_close, lx_top))
                        top_z_sel = FLOOR_Z_BASE + 5.0 * self.stairs_graded_risers_t[pick]
                        rows[:, 2] = torch.where(is_top, top_z_sel, rows[:, 2])
                        rows[:, 3] = torch.where(is_top, torch.zeros_like(rows[:, 3]), rows[:, 3])
                        rows[:, 5] = 0.03
                    elif ci == self.stairs_graded_cat_idx and self.jolt_polish:
                        # 40% long-approach U[-0.95, -0.45] + 60% close U[-0.30, -0.15] on extended [-1.50, 0.00] apron
                        rows = rows.clone()
                        u_app = torch.rand(k, device=self.dev, generator=self.rng)
                        u_lx = torch.rand(k, device=self.dev, generator=self.rng)
                        rows[:, 0] = torch.where(u_app < 0.40, -0.95 + 0.50 * u_lx, -0.30 + 0.15 * u_lx)
                        rows[:, 5] = 0.03
                elif ci == self.gaps_trenches_cat_idx:
                    # Pad 0 (12 cm gap) -> Pad 1 (22 cm gap) -> Pad 2 (28 cm + 8 cm step);
                    # 50% long-approach U[-0.65, -0.40] (inside pad0 [-0.94,+0.14]) + 50% close U[-0.35, -0.16] on entry0.
                    max_sp = 1 if lv_lane < 0.35 else (2 if lv_lane < 0.70 else sp.shape[0])
                    pick = torch.randint(0, min(max_sp, sp.shape[0]), (k,), device=self.dev, generator=self.rng)
                    rows = sp[pick].clone()
                    entry0 = pick == 0
                    u_app = torch.rand(k, device=self.dev, generator=self.rng)
                    u_lx = torch.rand(k, device=self.dev, generator=self.rng)
                    entry0_lx = torch.where(u_app < 0.50, -0.65 + 0.25 * u_lx, -0.35 + 0.19 * u_lx)
                    rows[:, 0] = torch.where(entry0, entry0_lx, rows[:, 0])
                    rows[:, 5] = torch.where(entry0, torch.full_like(rows[:, 5], 0.03), rows[:, 5])
                    if msp is not None and mid_prob > 0.0:
                        max_msp = 1 if lv_lane < 0.35 else (3 if lv_lane < 0.70 else msp.shape[0])
                        use_mid = torch.rand(k, device=self.dev, generator=self.rng) < mid_prob
                        mpick = torch.randint(0, min(max_msp, msp.shape[0]), (k,), device=self.dev, generator=self.rng)
                        rows = torch.where(use_mid[:, None], msp[mpick], rows)
                elif ci == self.stairs_varied_cat_idx:
                    # Progressive 6/9 cm lower steps -> full 12 cm stairs + top descent; close entry spawn at lx=-0.12
                    max_sp = 1 if lv_lane < 0.45 else sp.shape[0]
                    pick = torch.randint(0, min(max_sp, sp.shape[0]), (k,), device=self.dev, generator=self.rng)
                    rows = sp[pick].clone()
                    entry0 = pick == 0
                    rows[:, 0] = torch.where(entry0, torch.full_like(rows[:, 0], -0.12), rows[:, 0])
                    rows[:, 5] = torch.where(entry0, torch.full_like(rows[:, 5], 0.04), rows[:, 5])
                    if msp is not None and mid_prob > 0.0:
                        max_msp = 2 if lv_lane < 0.35 else (4 if lv_lane < 0.70 else msp.shape[0])
                        use_mid = torch.rand(k, device=self.dev, generator=self.rng) < mid_prob
                        mpick = torch.randint(0, min(max_msp, msp.shape[0]), (k,), device=self.dev, generator=self.rng)
                        rows = torch.where(use_mid[:, None], msp[mpick], rows)
                elif ci == self.curbs_dropoffs_cat_idx:
                    max_sp = 1 if lv_lane < 0.45 else sp.shape[0]
                    pick = torch.randint(0, min(max_sp, sp.shape[0]), (k,), device=self.dev, generator=self.rng)
                    rows = sp[pick].clone()
                    entry0 = pick == 0
                    rows[:, 0] = torch.where(entry0, torch.full_like(rows[:, 0], -0.10), rows[:, 0])
                    rows[:, 5] = torch.where(entry0, torch.full_like(rows[:, 5], 0.04), rows[:, 5])
                    if msp is not None and mid_prob > 0.0:
                        max_msp = 2 if lv_lane < 0.45 else msp.shape[0]
                        use_mid = torch.rand(k, device=self.dev, generator=self.rng) < mid_prob
                        mpick = torch.randint(0, min(max_msp, msp.shape[0]), (k,), device=self.dev, generator=self.rng)
                        rows = torch.where(use_mid[:, None], msp[mpick], rows)
                elif ci == self.stepping_stones_cat_idx:
                    max_sp = 1 if lv_lane < 0.55 else sp.shape[0]
                    pick = torch.randint(0, min(max_sp, sp.shape[0]), (k,), device=self.dev, generator=self.rng)
                    rows = sp[pick].clone()
                    entry0 = pick == 0
                    rows[:, 0] = torch.where(entry0, torch.full_like(rows[:, 0], -0.10), rows[:, 0])
                    rows[:, 5] = torch.where(entry0, torch.full_like(rows[:, 5], 0.03), rows[:, 5])
                    if msp is not None and mid_prob > 0.0:
                        max_msp = 2 if lv_lane < 0.40 else msp.shape[0]
                        use_mid = torch.rand(k, device=self.dev, generator=self.rng) < mid_prob
                        mpick = torch.randint(0, min(max_msp, msp.shape[0]), (k,), device=self.dev, generator=self.rng)
                        rows = torch.where(use_mid[:, None], msp[mpick], rows)
                elif ci == self.slopes_multi_cat_idx:
                    pick = torch.randint(0, sp.shape[0], (k,), device=self.dev, generator=self.rng)
                    rows = sp[pick].clone()
                    entry0 = pick == 0
                    rows[:, 0] = torch.where(entry0, torch.full_like(rows[:, 0], -0.12), rows[:, 0])
                    rows[:, 5] = torch.where(entry0, torch.full_like(rows[:, 5], 0.04), rows[:, 5])
                    if msp is not None and mid_prob > 0.0:
                        max_msp = 2 if lv_lane < 0.35 else msp.shape[0]
                        use_mid = torch.rand(k, device=self.dev, generator=self.rng) < mid_prob
                        mpick = torch.randint(0, min(max_msp, msp.shape[0]), (k,), device=self.dev, generator=self.rng)
                        rows = torch.where(use_mid[:, None], msp[mpick], rows)
                else:
                    pick = torch.randint(0, sp.shape[0], (k,), device=self.dev, generator=self.rng)
                    rows = sp[pick]
                    if ci == self.flat_micro_cat_idx and bool(bd_active_new[cm].any()):
                        bd_cm = bd_active_new[cm]
                        lat_cm = bd_lat_new[cm]
                        bd_rows = torch.stack(
                            (
                                torch.full((k,), -0.35, device=self.dev),
                                lat_cm,
                                torch.full((k,), FLOOR_Z_BASE, device=self.dev),
                                torch.zeros(k, device=self.dev),
                                torch.full((k,), 0.10, device=self.dev),
                                torch.full((k,), 0.03, device=self.dev),
                            ),
                            dim=-1,
                        )
                        rows = torch.where(bd_cm[:, None], bd_rows, rows)
                    elif msp is not None and mid_prob > 0.0:
                        use_mid = torch.rand(k, device=self.dev, generator=self.rng) < mid_prob
                        mpick = torch.randint(0, msp.shape[0], (k,), device=self.dev, generator=self.rng)
                        rows = torch.where(use_mid[:, None], msp[mpick], rows)
            else:
                pick = torch.randint(0, sp.shape[0], (k,), device=self.dev, generator=self.rng)
                rows = sp[pick]
                if msp is not None and self.curr_level >= 0.45:
                    use_mid = torch.rand(k, device=self.dev, generator=self.rng) < 0.50
                    mpick = torch.randint(0, msp.shape[0], (k,), device=self.dev, generator=self.rng)
                    rows = torch.where(use_mid[:, None], msp[mpick], rows)
                elif ci == self.flat_micro_cat_idx and bd_prob > 0.0:
                    # BeamDojo Stage 1: flat physics + virtual stone/gap/beam heightmaps before Stage 2 real voids
                    use_bd = torch.rand(k, device=self.dev, generator=self.rng) < bd_prob
                    lat_k = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * 0.15
                    bd_rows = torch.stack(
                        (
                            torch.full((k,), -0.35, device=self.dev),
                            lat_k,
                            torch.full((k,), FLOOR_Z_BASE, device=self.dev),
                            torch.zeros(k, device=self.dev),
                            torch.full((k,), 0.10, device=self.dev),
                            torch.full((k,), 0.03, device=self.dev),
                        ),
                        dim=-1,
                    )
                    rows = torch.where(use_bd[:, None], bd_rows, rows)
                    bd_active_new[cm] = use_bd
                    bd_pat_new[cm] = torch.randint(0, 3, (k,), device=self.dev, generator=self.rng)
                    bd_ph_new[cm] = 0.45 * torch.rand(k, device=self.dev, generator=self.rng)
                    bd_lat_new[cm] = lat_k
                elif ci == self.dynamic_perturb_cat_idx:
                    # 50% pitch-aligned (yaw=0/pi) centered spawns to master both +10 deg downhill and -10 deg uphill tilts
                    use_align = torch.rand(k, device=self.dev, generator=self.rng) < 0.50
                    apick = torch.randint(0, self.perturb_pitch_spawns.shape[0], (k,), device=self.dev, generator=self.rng)
                    rows = torch.where(use_align[:, None], self.perturb_pitch_spawns[apick], rows)
            jx = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * rows[:, 5]
            jy_scale = 0.5 * rows[:, 5] if is_graded_ci else rows[:, 5]
            jy = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * jy_scale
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
        self.env_lane_id[idx] = lane_sel
        self.lane_target_yaw[idx] = yaws
        self.lane_side_offset[idx] = side_off
        self.virtual_beamdojo_active[idx] = bd_active_new
        self.virtual_pattern[idx] = bd_pat_new
        self.virtual_phase_x[idx] = bd_ph_new
        self.virtual_lat_off[idx] = bd_lat_new
        self.stumble_ticks_left[idx] = 0
        self.stumble_foot_side[idx] = 0
        self.stumble_force_xyz[idx] = 0.0
        self._apply_stumble_impulse_to_world()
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
        self.init_com_z[idx] = self.world.torso_com[idx, 2]
        self.prev_floor_z[idx] = q_new[:, 2] - self.base_qpos_by_mass[masses_sel, 2]
        self.com_vel_world[idx] = 0.0
        self.filtered_vel[idx] = 0.0
        self.com_xy_hist[idx] = self.world.torso_com[idx, None, :2].expand(m, DISP_WINDOW_TICKS, 2)
        self.prev_foot_xy[idx] = self.world.foot_pos[idx, :, :2]
        self.prev_foot_z[idx] = self.world.foot_pos[idx, :, 2]
        self.prev_foot_contact[idx] = True
        self.stance_ticks[idx] = 2
        self.last_stance_ticks[idx] = 16
        self.air_ticks[idx] = 0
        self.cur_clean_air_ticks[idx] = 0
        self.peak_clean_air_ticks[idx] = 0
        self.peak_swing_clear[idx] = 0.0
        self.last_td_side[idx] = -1
        self.step_ema[idx] = 0.0
        self.stately_step_ema[idx] = 0.55
        self.phase_lock_ema[idx] = 0.55
        self.hip_opp_ema[idx] = 0.22
        self.hip_vel_opp_ema[idx] = 0.80
        self.hb_streak[idx] = 0
        self.ep_rom_clean[idx] = True
        self.ep_sp_clean[idx] = True
        self.ep_hb_clean[idx] = True

        # 30% shallow-trench depth DR on gap-lane actor scans (parallel_lanes only; zero RNG impact on legacy mode):
        # clamp <-0.85 void rays to U[-0.65, -0.40] matching Suite D's -0.45 m drop-off alongside -1.00 m deep voids.
        if self.parallel_lanes:
            is_gap_env = (
                (cat_sel == self.gaps_graded_cat_idx)
                | (cat_sel == self.gaps_trenches_cat_idx)
                | (cat_sel == self.stepping_stones_cat_idx)
                | bd_active_new
            )
            shallow_p = 0.50 if self.jolt_polish else 0.30
            use_shallow = is_gap_env & (torch.rand(m, device=self.dev, generator=self.rng) < shallow_p)
            if self.jolt_polish:
                shallow_d = -0.60 + 0.20 * torch.rand(m, device=self.dev, generator=self.rng)
            else:
                shallow_d = -0.65 + 0.25 * torch.rand(m, device=self.dev, generator=self.rng)
            self.shallow_gap_depth[idx] = torch.where(use_shallow, shallow_d, torch.full_like(shallow_d, -1.0))
        else:
            self.shallow_gap_depth[idx] = -1.0

        blind = self._current_blind_mask()
        valid_now = (~blind).float().unsqueeze(-1)
        clean_scan_now = self._apply_beamdojo_to_scan(self.world.raw_height_scan)
        scan_now = torch.where(valid_now > 0.5, clean_scan_now, torch.zeros_like(clean_scan_now))
        scan_now = self._apply_shallow_gap_dr(scan_now, valid_now)
        self.extero_valid[idx] = valid_now[idx]
        self.actor_scan[idx] = scan_now[idx]

        self._sample_command_segments(mask)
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

        self._apply_stumble_impulse_to_world()
        extero_valid, actor_scan = w.step(target, apply_sensor_dr=True, apply_dynamic_perturb=True, clear_wrench=False)
        self.extero_valid.copy_(extero_valid)

        com_delta_xy = (w.torso_com[:, :2] - self.prev_com[:, :2]).nan_to_num()
        self.com_vel_world.copy_(((w.torso_com - self.prev_com) / V3_POLICY_DT).nan_to_num())
        self.prev_com.copy_(w.torso_com)

        # Contact, exact sole clearance, BeamDojo virtual overlay, steep slope dz/dx, and SOLE affordance
        st = self._terrain_and_sole_state()
        floor_z = st["floor_z"]
        delta_floor_z = (floor_z - self.prev_floor_z).nan_to_num()
        self.prev_floor_z.copy_(floor_z)
        ahead_max_z = st["ahead_max_z"]
        foot_clear = st["foot_clear"]
        ahead_step = st["ahead_step"]
        ahead_gap = st["ahead_gap"]
        foot_void = st["foot_void"]
        dz_dx = st["dz_dx"]
        sole_pitch_rad = st["sole_pitch_rad"]
        sole_affordance = st["sole_affordance"]
        sole_overhang = st["sole_overhang"]

        # Overlay BeamDojo virtual voids + 30% shallow-trench depth DR onto actor_scan while preserving strict blind zeroing
        if bool(self.virtual_beamdojo_active.any()):
            eff_actor_scan = torch.where(
                self.virtual_beamdojo_active[:, None],
                torch.where(extero_valid > 0.5, st["clean_scan"], torch.zeros_like(actor_scan)),
                actor_scan,
            )
        else:
            eff_actor_scan = actor_scan
        eff_actor_scan = self._apply_shallow_gap_dr(eff_actor_scan, extero_valid)
        self.actor_scan.copy_(eff_actor_scan)
        self.previous.copy_(self.actions.encode(target))
        com_h = w.torso_com[:, 2] - floor_z
        up = w.torso_rot[:, 2, 2]
        sin_tilt = (w.torso_rot[:, 2, 0].square() + w.torso_rot[:, 2, 1].square()).clamp_min(0.0).sqrt()
        # Direct qvel body-frame XY velocity matching eval.py:479 (zero 0.5 dilution of torso roll-lever sway)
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
        foot_vz = ((w.foot_pos[:, :, 2] - self.prev_foot_z) / V3_POLICY_DT).nan_to_num()
        self.prev_foot_z.copy_(w.foot_pos[:, :, 2])
        slip = torch.where(foot_contact, foot_vel_xy, torch.zeros_like(foot_vel_xy)).mean(dim=-1)

        # Active command & terrain frame signals (needed for stately 0.95 Hz gait & obstacle foothold shaping)
        cmd_xy = self.command[:, 0:2]
        cmd_wz = self.command[:, 2]
        cmd_h = self.command[:, 3]
        cmd_xy_norm = torch.linalg.norm(cmd_xy, dim=-1)
        dir_xy = cmd_xy / cmd_xy_norm.clamp_min(1e-3).unsqueeze(-1)
        xy_on = (cmd_xy_norm > 0.02) & (~self.in_stand)
        yaw_on = (cmd_wz.abs() > 0.05) & (~self.in_stand)
        move_cmd_on = xy_on | yaw_on

        fwd_raw = w.torso_rot[:, :2, 0]
        fwd_norm = torch.linalg.norm(fwd_raw, dim=-1, keepdim=True).clamp_min(1e-6)
        fwd_xy = fwd_raw / fwd_norm
        left_xy = torch.stack((-fwd_xy[:, 1], fwd_xy[:, 0]), dim=-1)
        dir_world_xy = dir_xy[:, 0:1] * fwd_xy + dir_xy[:, 1:2] * left_xy

        is_lane_now = self.is_lane_cat[self.env_cat_id] | self.virtual_beamdojo_active
        is_discrete_now = self.is_discrete_cat[self.env_cat_id]
        is_rough_now = self.env_cat_id == self.rough_cobbles_cat_idx
        is_perturb_now = self.env_cat_id == self.dynamic_perturb_cat_idx
        is_obs_focus = (
            is_discrete_now
            | (self.env_cat_id == self.overhangs_cat_idx)
            | (ahead_step > 0.025)
            | (ahead_gap > 0.08)
        )
        lane_dir_x = torch.cos(self.lane_target_yaw)

        # Terrain-Gated Adaptive Phase Release (Track B.2):
        # Strictly lock stately 0.95 Hz big-stride walls to flat forward walk (~obstacle_active);
        # release phase-half & strict air/stance walls when stepping over risers, gaps, slopes, or discrete parkour!
        obstacle_active = (ahead_step > 0.03) | (ahead_gap > 0.08) | (dz_dx.abs() > 0.10) | is_discrete_now
        steep_slope_mask = dz_dx.abs() > 0.14
        uphill_steep_mask = (dz_dx > 0.14) & (cmd_xy[:, 0] > 0.05) & (~self.in_stand)
        fwd_walk_mask = (cmd_xy[:, 0] >= 0.15) & (cmd_xy[:, 1].abs() < 0.08) & (~self.in_stand)
        big_stride_mask = (~obstacle_active) & fwd_walk_mask

        # Stately 0.95 Hz big-stride touchdown on flat forward walk; adaptive stutter/step-up cadence on obstacles
        clock_sin = torch.sin(self.phase)
        clock_cos = torch.cos(self.phase)
        touchdown = foot_contact & (~self.prev_foot_contact)
        liftoff = (~foot_contact) & self.prev_foot_contact
        self.last_stance_ticks = torch.where(liftoff, self.stance_ticks, self.last_stance_ticks)

        td_l = touchdown[:, 0] & (~touchdown[:, 1])
        td_r = touchdown[:, 1] & (~touchdown[:, 0])
        cos_tol = torch.where(
            is_discrete_now | (~big_stride_mask),
            torch.full_like(clock_cos, 0.50),
            torch.full_like(clock_cos, 0.30),
        )
        cos_ok_l = (clock_cos < cos_tol) | obstacle_active
        cos_ok_r = (clock_cos > -cos_tol) | obstacle_active
        alt_td_l = td_l & (self.last_td_side != 0) & move_cmd_on & cos_ok_l
        alt_td_r = td_r & (self.last_td_side != 1) & move_cmd_on & cos_ok_r

        min_air_req = torch.where(big_stride_mask, 10, 4).unsqueeze(1)
        min_clean_req = torch.where(big_stride_mask, 6, 2).unsqueeze(1)
        min_clr_req = torch.where(big_stride_mask, 0.035, 0.020).unsqueeze(1)
        min_stance_req = torch.where(big_stride_mask, 8, 4).unsqueeze(1)
        bounce_max_air = torch.where(big_stride_mask, 6, 3).unsqueeze(1)

        air_ok = (self.air_ticks >= min_air_req) & (self.peak_clean_air_ticks >= min_clean_req)
        clear_ok = self.peak_swing_clear >= min_clr_req
        stance_ok = self.last_stance_ticks >= min_stance_req
        air_base = torch.where(big_stride_mask, 7.0, 2.0).unsqueeze(1)
        air_span = torch.where(big_stride_mask, 9.0, 6.0).unsqueeze(1)
        air_q = (
            ((self.air_ticks.float() - air_base) / air_span).clamp(0.0, 1.0)
            * (1.0 - ((self.air_ticks.float() - 28.0) / 10.0).clamp(0.0, 1.0))
        )
        clean_base = torch.where(big_stride_mask, 4.0, 1.0).unsqueeze(1)
        clean_span = torch.where(big_stride_mask, 8.0, 5.0).unsqueeze(1)
        clean_air_q = ((self.peak_clean_air_ticks.float() - clean_base) / clean_span).clamp(0.0, 1.0)
        clr_denom = torch.where(big_stride_mask, 0.055, 0.035).unsqueeze(1)
        clr_q = (self.peak_swing_clear / clr_denom).clamp(0.0, 1.0)
        stance_base = torch.where(big_stride_mask, 6.0, 2.0).unsqueeze(1)
        stance_q = ((self.last_stance_ticks.float() - stance_base) / 12.0).clamp(0.0, 1.0)
        step_q_pair = air_q * clean_air_q * clr_q * stance_q * (air_ok & clear_ok & stance_ok).float()
        l_phase_mult = torch.where(obstacle_active, torch.ones_like(clock_cos), 0.35 + 0.65 * (-clock_cos).clamp(0.0, 1.0))
        r_phase_mult = torch.where(obstacle_active, torch.ones_like(clock_cos), 0.35 + 0.65 * clock_cos.clamp(0.0, 1.0))
        step_q_l = torch.where(
            alt_td_l,
            step_q_pair[:, 0] * l_phase_mult,
            torch.zeros_like(clock_sin),
        )
        step_q_r = torch.where(
            alt_td_r,
            step_q_pair[:, 1] * r_phase_mult,
            torch.zeros_like(clock_sin),
        )
        step_q = torch.maximum(step_q_l, step_q_r)
        valid_step_l = alt_td_l & air_ok[:, 0] & clear_ok[:, 0] & stance_ok[:, 0]
        valid_step_r = alt_td_r & air_ok[:, 1] & clear_ok[:, 1] & stance_ok[:, 1]
        valid_alt_td = valid_step_l | valid_step_r

        same_td = (
            ((touchdown[:, 0] & (self.last_td_side == 0)) | (touchdown[:, 1] & (self.last_td_side == 1)))
            & move_cmd_on
            & (self.seg_steps >= 10)
            & (~obstacle_active)
        )
        wrong_half_td = (
            ((td_l & (~cos_ok_l)) | (td_r & (~cos_ok_r)))
            & move_cmd_on
            & (self.seg_steps >= 10)
            & (~obstacle_active)
        )
        short_l = touchdown[:, 0] & (~(air_ok[:, 0] & clear_ok[:, 0]))
        short_r = touchdown[:, 1] & (~(air_ok[:, 1] & clear_ok[:, 1]))
        bounce_td = (
            ((touchdown[:, 0] & (self.air_ticks[:, 0] <= bounce_max_air[:, 0]))
             | (touchdown[:, 1] & (self.air_ticks[:, 1] <= bounce_max_air[:, 0])))
            & move_cmd_on
            & (self.seg_steps >= 10)
        )
        chatter_td = (short_l | short_r | same_td | wrong_half_td) & move_cmd_on & (self.seg_steps >= 10)
        short_hi = (min_air_req[:, 0].float() + 1.0).clamp_min(5.0)
        clr_hi = min_clr_req[:, 0] + 0.003
        short_sev_l = torch.where(
            short_l,
            torch.maximum(
                ((short_hi - self.air_ticks[:, 0].float()) / (short_hi - 1.0)).clamp(0.35, 1.0),
                ((clr_hi - self.peak_swing_clear[:, 0]) / clr_hi).clamp(0.0, 1.0),
            ),
            torch.zeros_like(clock_sin),
        )
        short_sev_r = torch.where(
            short_r,
            torch.maximum(
                ((short_hi - self.air_ticks[:, 1].float()) / (short_hi - 1.0)).clamp(0.35, 1.0),
                ((clr_hi - self.peak_swing_clear[:, 1]) / clr_hi).clamp(0.0, 1.0),
            ),
            torch.zeros_like(clock_sin),
        )
        chatter_sev = torch.where(
            chatter_td,
            torch.maximum(
                torch.maximum(short_sev_l, short_sev_r),
                torch.where(same_td | wrong_half_td, torch.full_like(clock_sin, 1.5), torch.zeros_like(clock_sin)),
            ),
            torch.zeros_like(clock_sin),
        )

        # Valid solid foothold advancement ahead of step risers/edges on discrete obstacles + overhangs
        valid_solid_l = valid_step_l & (~foot_void[:, 0])
        valid_solid_r = valid_step_r & (~foot_void[:, 1])
        adv_l = ((w.foot_pos[:, 0, 0] - w.foot_pos[:, 1, 0]) * lane_dir_x).clamp(0.0, 0.32)
        adv_r = ((w.foot_pos[:, 1, 0] - w.foot_pos[:, 0, 0]) * lane_dir_x).clamp(0.0, 0.32)
        elev_l = (w.foot_pos[:, 0, 2] - w.foot_pos[:, 1, 2]).clamp(0.0, 0.22)
        elev_r = (w.foot_pos[:, 1, 2] - w.foot_pos[:, 0, 2]).clamp(0.0, 0.22)
        high_obs_mask = (ahead_step > 0.025) | (ahead_gap > 0.08)
        riser_boost = 1.0 + 0.65 * ((ahead_step > 0.03) | (ahead_gap > 0.08)).float()
        elev_w = torch.where(high_obs_mask, torch.full_like(elev_l, 8.0), torch.full_like(elev_l, 5.0))
        foothold_l = torch.where(
            valid_solid_l,
            (1.60 * (adv_l / 0.20).clamp(0.0, 1.25) + elev_w * elev_l) * riser_boost,
            torch.zeros_like(adv_l),
        )
        foothold_r = torch.where(
            valid_solid_r,
            (1.60 * (adv_r / 0.20).clamp(0.0, 1.25) + elev_w * elev_r) * riser_boost,
            torch.zeros_like(adv_r),
        )
        r_obstacle_foothold = torch.where(
            is_obs_focus & (~self.in_stand),
            torch.maximum(foothold_l, foothold_r),
            torch.zeros_like(adv_l),
        )

        self.step_ema.mul_(0.975).add_(0.025 * valid_alt_td.float())
        self.last_td_side = torch.where(
            td_l & move_cmd_on,
            torch.zeros_like(self.last_td_side),
            torch.where(td_r & move_cmd_on, torch.ones_like(self.last_td_side), self.last_td_side),
        )
        stance_timeout = move_cmd_on & (self.seg_steps >= 36) & (self.stance_ticks.amin(dim=1) > 34)
        self.stately_step_ema = torch.where(
            valid_alt_td,
            0.72 * self.stately_step_ema + 0.28 * step_q,
            torch.where(
                chatter_td,
                0.72 * self.stately_step_ema,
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

        # Safety checks (V3 hardware gates)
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

        self.ep_rom_clean &= rom_excess <= 0.001
        self.ep_sp_clean &= sp_min >= -1e-6
        self.ep_hb_clean &= ~hb_fault

        # Completion vs Fall vs Safety terminations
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
        foot_safe_com_h = w.torso_com[:, 2] - torch.minimum(floor_z, w.foot_pos[:, :, 2].mean(dim=1) - 0.020)
        eff_com_h = torch.where(obstacle_active, foot_safe_com_h, com_h)
        void_thresh = torch.where(obstacle_active, torch.full_like(eff_com_h, 0.10), torch.full_like(eff_com_h, 0.13))
        void_fall = (w.qpos[:, 2] < -0.45) | (eff_com_h < void_thresh)
        posture_fall = (up < 0.68) | ((self.age >= 15) & (w.other_force_sub.amax(dim=1) > 25.0) & (eff_com_h < 0.20))
        hb_term = hb_fault & (self.age >= 15) & (self.progress >= 0.25)

        course_completed = out_of_tile & (~void_fall) & (~posture_fall) & (~nonfinite)
        failed = nonfinite | void_fall | posture_fall | hb_term | (out_of_tile & (~course_completed))
        healthy = ~failed

        # --- Positive-dominant, stately 0.95 Hz big-stride, anti-chatter, terrain-adaptive rewards ---
        lin_err_sq = (vel_track - cmd_xy).square().sum(dim=-1)
        yaw_err_sq = (wz_b - cmd_wz).square()
        along_filt = (vel_b * dir_xy).sum(dim=-1)
        along_disp = (disp_vel_b * dir_xy).sum(dim=-1)
        along_eff = torch.where(self.seg_steps >= DISP_WINDOW_TICKS, torch.minimum(along_filt, along_disp), along_filt)

        # Normal-vs-rough balance-recovery distinction: strict anti-shuffle on smooth/flat & Shift+W run;
        # softened balance-recovery allowance on genuinely rough/unbalanced terrain ONLY when not stalled.
        disp_stall_thresh = torch.minimum(torch.full_like(cmd_xy_norm, 0.08), 0.35 * cmd_xy_norm)
        disp_stalled = xy_on & (self.seg_steps >= 35) & (along_disp < disp_stall_thresh)
        obs_stalled = is_obs_focus & xy_on & (self.seg_steps >= 25) & (along_disp < disp_stall_thresh)
        any_stalled = disp_stalled | obs_stalled
        rough_balance_mask = (
            is_discrete_now
            | is_rough_now
            | (ahead_step > 0.03)
            | (ahead_gap > 0.12)
            | (up < 0.94)
            | (w.torso_rot[:, 2, 0].abs() > 0.15)
            | is_perturb_now
        )
        rough_active_balance = rough_balance_mask & (~any_stalled)

        # Phase-lock & stately cadence gate (ported from V2 Walk: gates velocity reward so 7 Hz shuffling cannot win)
        target_clear = compute_target_clear(ahead_step, ahead_gap)
        target_clear = torch.where(
            is_discrete_now | is_rough_now,
            torch.maximum(target_clear, torch.full_like(target_clear, 0.085)),
            target_clear,
        )
        w_l_swing = ((clock_sin - 0.25) / 0.25).clamp(0.0, 1.0)
        w_r_swing = ((-clock_sin - 0.25) / 0.25).clamp(0.0, 1.0)
        w_ds = (1.0 - w_l_swing - w_r_swing).clamp(0.0, 1.0)
        l_stance_q = (foot_supp[:, 0] / 38.0).clamp(0.0, 1.0)
        r_stance_q = (foot_supp[:, 1] / 38.0).clamp(0.0, 1.0)
        l_unload_q = (1.0 - foot_supp[:, 0] / 12.0).clamp(0.0, 1.0)
        r_unload_q = (1.0 - foot_supp[:, 1] / 12.0).clamp(0.0, 1.0)
        l_clr_q = (foot_clear[:, 0] / target_clear).clamp(0.0, 1.0)
        r_clr_q = (foot_clear[:, 1] / target_clear).clamp(0.0, 1.0)

        bad_l_swing = torch.maximum(
            (1.0 - foot_supp[:, 1] / 35.0).clamp(0.0, 1.0),
            ((foot_supp[:, 0] - 8.0) / 28.0).clamp(0.0, 1.0),
        )
        bad_r_swing = torch.maximum(
            (1.0 - foot_supp[:, 0] / 35.0).clamp(0.0, 1.0),
            ((foot_supp[:, 1] - 8.0) / 28.0).clamp(0.0, 1.0),
        )
        seg_ramp = (self.seg_steps.float() / 10.0).clamp(0.0, 1.0)
        wrong_phase_scale = torch.where(
            obstacle_active,
            torch.zeros_like(clock_sin),
            torch.where(rough_active_balance, torch.full_like(clock_sin, 0.45), torch.ones_like(clock_sin)),
        )
        wrong_phase_err = (w_l_swing * bad_l_swing + w_r_swing * bad_r_swing) * seg_ramp * move_cmd_on.float() * wrong_phase_scale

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
        swing_unload_q = (
            w_l_swing * r_stance_q * l_unload_q * (0.40 + 0.60 * l_clr_q)
            + w_r_swing * l_stance_q * r_unload_q * (0.40 + 0.60 * r_clr_q)
        )
        swing_or_ds_q = (
            w_l_swing * r_stance_q * l_unload_q
            + w_r_swing * l_stance_q * r_unload_q
            + w_ds * (min_both_supp / 35.0).clamp(0.0, 1.0)
        )
        ds_bridge = w_ds * (min_both_supp / 35.0).clamp(0.0, 1.0) * motion_active
        cadence_gate = (0.45 * self.stately_step_ema + 0.55 * self.phase_lock_ema).clamp(0.0, 1.0)
        vel_cadence_mult = torch.where(
            obstacle_active,
            0.70 + 0.30 * cadence_gate,
            torch.where(
                rough_active_balance,
                0.50 + 0.50 * cadence_gate,
                0.28 + 0.72 * cadence_gate,
            ),
        )

        # Zero-baseline velocity kernels: standing still earns strictly ZERO velocity reward
        r_lin_wide = (
            torch.exp(-lin_err_sq / (0.30 ** 2)) - torch.exp(-cmd_xy_norm.square() / (0.30 ** 2))
        ).clamp_min(0.0) * xy_on.float()
        r_lin_sharp = (
            torch.exp(-lin_err_sq / (0.11 ** 2)) - torch.exp(-cmd_xy_norm.square() / (0.11 ** 2))
        ).clamp_min(0.0) * xy_on.float()
        r_yaw_wide = (
            torch.exp(-yaw_err_sq / (0.55 ** 2)) - torch.exp(-cmd_wz.square() / (0.55 ** 2))
        ).clamp_min(0.0) * yaw_on.float()
        r_yaw_sharp = (
            torch.exp(-yaw_err_sq / (0.18 ** 2)) - torch.exp(-cmd_wz.square() / (0.18 ** 2))
        ).clamp_min(0.0) * yaw_on.float()
        r_vel_wide = r_lin_wide + 0.55 * r_yaw_wide
        r_vel_sharp = 0.85 * r_lin_sharp + 0.45 * r_yaw_sharp

        r_prog = torch.where(
            xy_on,
            0.80 * (along_filt / cmd_xy_norm.clamp_min(0.15)).clamp(-0.5, 1.15)
            + 1.05 * (along_disp / cmd_xy_norm.clamp_min(0.15)).clamp(-0.5, 1.15),
            torch.zeros_like(along_filt),
        )
        r_yaw_prog = torch.where(
            yaw_on & (~xy_on),
            0.65 * ((wz_b * cmd_wz.sign()) / cmd_wz.abs().clamp_min(0.15)).clamp(-0.5, 1.15),
            torch.zeros_like(wz_b),
        )
        move_fit = torch.where(
            xy_on,
            (along_eff / cmd_xy_norm.clamp_min(0.10)).clamp(0.0, 1.0),
            torch.where(
                yaw_on,
                ((wz_b * cmd_wz.sign()) / cmd_wz.abs().clamp_min(0.10)).clamp(0.0, 1.0),
                torch.ones_like(along_eff),
            ),
        )
        cur_yaw = torch.atan2(fwd_xy[:, 1], fwd_xy[:, 0])
        yaw_step = torch.where(self.in_stand, torch.zeros_like(cmd_wz), cmd_wz * V3_POLICY_DT)
        self.target_yaw = torch.atan2(torch.sin(self.target_yaw + yaw_step), torch.cos(self.target_yaw + yaw_step))
        ref_yaw = torch.where(is_lane_now & (~self.in_stand), self.lane_target_yaw, self.target_yaw)
        heading_drift = torch.atan2(torch.sin(cur_yaw - ref_yaw), torch.cos(cur_yaw - ref_yaw)).abs()
        yaw_err_inst = (wz_inst - cmd_wz).abs()
        eff_straight_yaw = (~self.in_stand) & ((self.cmd_vel[:, 2].abs() <= 0.05) | is_lane_now)
        lane_drift_deadband = 0.12 if self.jolt_polish else 0.35
        drift_excess = torch.where(is_lane_now, (heading_drift - lane_drift_deadband).clamp_min(0.0), heading_drift)
        yaw_gate_rate = torch.exp(-(yaw_err_inst / 0.65) ** 2)
        yaw_gate_head = torch.exp(-(drift_excess / 0.45) ** 2)
        yaw_gate = torch.where(
            (~yaw_on) & (~self.in_stand),
            yaw_gate_rate * yaw_gate_head,
            torch.where(eff_straight_yaw, yaw_gate_head, torch.ones_like(yaw_err_inst)),
        )
        heading_bonus = 0.25 * torch.exp(-yaw_err_sq / (0.18 ** 2)) * move_fit * (xy_on & (~yaw_on)).float()
        stately_vel_bonus = 1.65 * r_vel_sharp * (0.10 + 0.90 * cadence_gate) * (0.25 + 0.75 * swing_or_ds_q)
        r_move = (
            vel_cadence_mult * (1.35 * r_vel_wide + 1.35 * r_vel_sharp + 1.10 * r_prog + r_yaw_prog + heading_bonus)
            + stately_vel_bonus
        ) * yaw_gate

        v_norm = torch.maximum(torch.linalg.norm(vel_b, dim=-1), torch.linalg.norm(vel_b_inst, dim=-1))
        anchor_err = torch.linalg.norm(w.torso_com[:, :2] - self.stop_anchor_xy, dim=-1)
        up_gate_stand = ((up - 0.72) / 0.27).clamp(0.0, 1.0)
        r_stand_flat = (
            1.40 * bilateral.float() * torch.exp(-(v_norm / 0.05) ** 2)
            + 0.70 * torch.exp(-(wz_b / 0.12) ** 2)
            + 0.80 * bilateral.float() * torch.exp(-(anchor_err / 0.04) ** 2)
        )
        if self.jolt_polish:
            r_stand_flat = (
                r_stand_flat
                + 0.80 * torch.exp(-(v_norm / 0.25) ** 2)
                - 3.00 * v_norm.clamp_max(1.0)
                - 1.50 * anchor_err.clamp_max(0.5)
                - 0.60 * (~bilateral).float()
            )
        # On dynamic_perturb (±10 deg tilt exceeds 9.06 deg static heel margin), allow recovery steps & counter-lean!
        r_stand_perturb = (
            1.00 * torch.exp(-(v_norm / 0.16) ** 2) * up_gate_stand
            + 0.70 * torch.exp(-(wz_b / 0.20) ** 2) * up_gate_stand
            + 0.60 * torch.exp(-(anchor_err / 0.18) ** 2) * up_gate_stand
            + 0.50 * bilateral.float() * up_gate_stand
        )
        r_stand = torch.where(is_perturb_now, r_stand_perturb, r_stand_flat)
        r_track = torch.where(self.in_stand, r_stand, r_move)

        # Gate locomotion alive + height sharply down when stalled under motion command
        motion_progress = torch.where(
            xy_on,
            (along_eff / cmd_xy_norm.clamp_min(1e-3)).clamp(0.0, 1.0),
            torch.where(
                yaw_on,
                ((wz_b * cmd_wz.sign()) / cmd_wz.abs().clamp_min(1e-3)).clamp(0.0, 1.0),
                torch.ones_like(along_eff),
            ),
        )
        loco_alive_scale = torch.where(
            move_cmd_on,
            0.12 + 0.88 * (motion_progress / 0.25).clamp(0.0, 1.0),
            torch.ones_like(motion_progress),
        )
        loco_alive_scale = torch.where(
            move_cmd_on & (self.seg_steps < DISP_WINDOW_TICKS),
            torch.maximum(loco_alive_scale, torch.full_like(loco_alive_scale, 0.45)),
            loco_alive_scale,
        )

        # Strengthened CoM height tracking (supports C crouch [0.20, 0.34] m in BOTH stand & walk, overhangs, & uphill drop)
        eff_cmd_h = torch.where(
            uphill_steep_mask,
            (cmd_h - 0.025).clamp_min(LOCO_CROUCH_MIN_H),
            cmd_h,
        )
        h_err = (eff_com_h - eff_cmd_h).abs()
        ovr_crouch_cmd = cmd_h < 0.28
        r_height_std_pos = (
            1.45 * torch.exp(-(h_err / 0.032) ** 2)
            + 1.00 * torch.exp(-(h_err / 0.10) ** 2)
        )
        r_height_std_pen = 1.50 * (h_err - 0.040).clamp_min(0.0).clamp_max(0.25)
        r_height_ovr_pos = (
            3.40 * torch.exp(-(h_err / 0.038) ** 2)
            + 1.60 * torch.exp(-(h_err / 0.12) ** 2)
        )
        r_height_ovr_pen = 6.00 * (h_err - 0.025).clamp_min(0.0).clamp_max(0.25)
        r_height_pos = torch.where(ovr_crouch_cmd, r_height_ovr_pos, r_height_std_pos)
        r_height_pen = torch.where(ovr_crouch_cmd, r_height_ovr_pen, r_height_std_pen)
        r_height = (
            r_height_pos * loco_alive_scale
            - r_height_pen
            - 4.00 * (ovr_crouch_cmd & hb_fault).float()
        )

        # Explicit forward lane progress + positive vertical climb reward on slopes/stairs/curbs
        delta_lane_x = com_delta_xy[:, 0] * lane_dir_x
        r_lane_prog = torch.where(
            is_lane_now & (~self.in_stand),
            12.0 * delta_lane_x.clamp(-0.05, 0.08),
            torch.zeros_like(delta_lane_x),
        )
        is_climb_env = (
            (self.env_lane_id == 1)
            | (self.env_lane_id == 2)
            | (self.env_cat_id == self.slopes_multi_cat_idx)
            | (self.env_cat_id == self.stairs_varied_cat_idx)
            | (self.env_cat_id == self.curbs_dropoffs_cat_idx)
            | (self.env_cat_id == self.slopes_graded_cat_idx)
            | (self.env_cat_id == self.stairs_graded_cat_idx)
        )
        climb_w = (
            torch.where(self.env_lane_id == 2, torch.full_like(delta_floor_z, 35.0), torch.full_like(delta_floor_z, 25.0))
            if self.stair_focus
            else torch.full_like(delta_floor_z, 25.0)
        )
        r_climb_z = torch.where(
            is_climb_env & (~self.in_stand) & (vel_b_inst[:, 0] > 0.05),
            climb_w * delta_floor_z.clamp(0.0, 0.06),
            torch.zeros_like(delta_floor_z),
        )

        # Upper 6-DOF tracking (stronger overhang tuck + quadratic pull so neck/head stay away from stops & beams)
        upper_err_vec = (q_j[:, :5] - self.command[:, 4:9]) / self.upper_amp[:5]
        upper_mse = upper_err_vec.square().mean(dim=-1)
        r_upper = (
            0.85 * torch.exp(-upper_mse / 0.12)
            + 0.20 * torch.exp(-upper_mse / 0.45)
            - 0.22 * upper_mse.clamp_max(2.5)
        )

        # Terrain-adaptive stately big-stride gait: swing clearance, sagittal foot-lead target, knee lift, & touchdown bonus
        phase_swing_left = clock_sin > 0.0
        swing_side_clear = torch.where(phase_swing_left, foot_clear[:, 0], foot_clear[:, 1])
        stance_firm = torch.where(phase_swing_left, firm_loaded[:, 1], firm_loaded[:, 0])
        swing_clear_phase = target_clear * ((clock_sin.abs() - 0.25) / 0.75).clamp(0.0, 1.0)
        swing_clear_q = (
            (swing_side_clear / swing_clear_phase.clamp_min(0.025)).clamp(0.0, 1.0)
            * stance_firm.float()
            * (clock_sin.abs() > 0.28).float()
        )
        unload_l = r_stance_q * l_unload_q
        unload_r = l_stance_q * r_unload_q
        swing_clear_any = torch.maximum(
            unload_l * (foot_clear[:, 0] / target_clear).clamp(0.0, 1.1),
            unload_r * (foot_clear[:, 1] / target_clear).clamp(0.0, 1.1),
        )
        l_knee_flex = (((-q_j[:, 15]) - 0.24) / 0.40).clamp(0.0, 1.0)
        r_knee_flex = ((q_j[:, 9] - 0.24) / 0.40).clamp(0.0, 1.0)
        swing_knee_q = torch.maximum(unload_l * l_knee_flex, unload_r * r_knee_flex)

        # Sagittal foot-lead target = cmd_xy_norm / (2 * phase_hz) during late swing & touchdown (237 mm @ 0.45 m/s, 0.95 Hz)
        target_lead = (cmd_xy_norm / (2.0 * max(self.phase_hz, 0.2))).clamp(0.10, 0.30)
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
        lead_window = (
            (clock_sin * clock_cos < 0.0)
            & (clock_sin.abs() > 0.20)
            & (clock_sin.abs() < 0.85)
            & big_stride_mask
        )
        lead_bonus = torch.where(
            lead_window,
            torch.exp(-((lead - target_lead) / 0.075) ** 2),
            torch.zeros_like(lead),
        )
        td_neutral_world = torch.where(valid_step_l.unsqueeze(-1), 0.28 * left_xy, -0.28 * left_xy)
        td_delta_world = (
            torch.where(
                valid_step_l.unsqueeze(-1),
                w.foot_pos[:, 0, :2] - w.foot_pos[:, 1, :2],
                w.foot_pos[:, 1, :2] - w.foot_pos[:, 0, :2],
            )
            - td_neutral_world
        )
        td_lead = (td_delta_world * dir_world_xy).sum(dim=-1)
        td_lead_factor = torch.where(
            big_stride_mask,
            0.45 + 0.55 * torch.exp(-((td_lead - target_lead) / 0.085) ** 2),
            torch.ones_like(td_lead),
        )
        step_event_bonus = 3.20 * step_q * td_lead_factor

        # Leading-edge swing clearance over upcoming risers/curbs/gaps: reward swing foot sole z >= local_ahead_max_h + 0.04 m (+0.055 on stair_focus)
        is_stair_lane = self.env_lane_id == 2
        lead_margin = (
            torch.where(is_stair_lane, torch.full_like(ahead_max_z, 0.055), torch.full_like(ahead_max_z, 0.04))
            if self.stair_focus
            else torch.full_like(ahead_max_z, 0.04)
        )
        lead_req_z = ahead_max_z + lead_margin
        lead_sole_z = w.foot_pos[:, :, 2] - 0.020
        lead_rise_denom = (lead_req_z - (floor_z + 0.02)).clamp_min(0.05)
        lead_clr_l = ((lead_sole_z[:, 0] - (floor_z + 0.02)) / lead_rise_denom).clamp(0.0, 1.0)
        lead_clr_r = ((lead_sole_z[:, 1] - (floor_z + 0.02)) / lead_rise_denom).clamp(0.0, 1.0)
        lead_clear_w = (
            torch.where(is_stair_lane, torch.full_like(ahead_max_z, 3.20), torch.full_like(ahead_max_z, 2.40))
            if self.stair_focus
            else torch.full_like(ahead_max_z, 2.40)
        )
        r_leading_clear = torch.where(
            ((ahead_step > 0.025) | (ahead_gap > 0.08) | is_discrete_now) & move_cmd_on,
            lead_clear_w * torch.maximum(unload_l * lead_clr_l, unload_r * lead_clr_r),
            torch.zeros_like(swing_clear_any),
        )

        # SOLE (arXiv:2612.01397v1) 6-point flat foothold landing bonus on treads, far gap lips & rough terrain
        sole_active = is_obs_focus | is_rough_now | self.virtual_beamdojo_active | obstacle_active
        td_foothold_l = (valid_step_l | (obstacle_active & td_l & (~foot_void[:, 0]))).float()
        td_foothold_r = (valid_step_r | (obstacle_active & td_r & (~foot_void[:, 1]))).float()
        sole_td_gain = torch.where(obstacle_active, torch.full_like(step_q, 2.20), torch.full_like(step_q, 1.40))
        r_sole_foothold = torch.where(
            sole_active & (~self.in_stand),
            sole_td_gain * (td_foothold_l * sole_affordance[:, 0] + td_foothold_r * sole_affordance[:, 1]),
            torch.zeros_like(step_q),
        )

        # Early-to-mid swing dorsiflexion (+6..+14 deg toe-up sole_pitch_rad, peak +10 deg) & toe-down guard
        l_early_swing = (clock_sin > 0.15) & (clock_cos > -0.35) & (~foot_contact[:, 0]) & move_cmd_on
        r_early_swing = (clock_sin < -0.15) & (clock_cos < 0.35) & (~foot_contact[:, 1]) & move_cmd_on
        l_dorsi_q = ((w.foot_up[:, 0] - 0.85) / 0.14).clamp(0.0, 1.0) * (foot_clear[:, 0] / 0.045).clamp(0.0, 1.0)
        r_dorsi_q = ((w.foot_up[:, 1] - 0.85) / 0.14).clamp(0.0, 1.0) * (foot_clear[:, 1] / 0.045).clamp(0.0, 1.0)
        dorsi_pitch_q = torch.exp(-((sole_pitch_rad - math.radians(10.0)) / math.radians(5.5)) ** 2)
        r_early_swing_dorsi = 0.55 * (
            l_early_swing.float() * l_dorsi_q * (0.35 + 0.65 * dorsi_pitch_q[:, 0])
            + r_early_swing.float() * r_dorsi_q * (0.35 + 0.65 * dorsi_pitch_q[:, 1])
        )
        toe_down_pen = 0.80 * (
            l_early_swing.float() * (-sole_pitch_rad[:, 0] - math.radians(3.0)).clamp(0.0, 0.40)
            + r_early_swing.float() * (-sole_pitch_rad[:, 1] - math.radians(3.0)).clamp(0.0, 0.40)
        )

        # Exact MJCF alternating hip/knee phase alignment & anti-bilateral-lockout shaping:
        # right_hip_pitch (j8) & right_knee_pitch (j9) have axis [0,-1,0]; left (j14, j15) have axis [0,+1,0].
        # Thus physical opposition is hip_opp = q14 + q8 (0 in bilateral lockstep), knee_opp = -q15 - q9 (>0 in L swing).
        hip_opp_raw = q_j[:, 14] + q_j[:, 8]
        hip_vel_opp_raw = qd[:, 14] + qd[:, 8]
        hip_opp_abs = hip_opp_raw.abs()
        hip_vel_opp_abs = hip_vel_opp_raw.abs()
        knee_opp_raw = (-q_j[:, 15]) - q_j[:, 9]
        self.hip_opp_ema = torch.where(move_cmd_on, 0.94 * self.hip_opp_ema + 0.06 * hip_opp_abs, self.hip_opp_ema)
        self.hip_vel_opp_ema = torch.where(
            move_cmd_on, 0.94 * self.hip_vel_opp_ema + 0.06 * hip_vel_opp_abs, self.hip_vel_opp_ema
        )
        dir_sign = torch.where(cmd_xy[:, 0] < -0.05, -torch.ones_like(clock_cos), torch.ones_like(clock_cos))
        alt_hip_vel = (-hip_vel_opp_raw * clock_cos * dir_sign).clamp(-0.5, 2.0)
        alt_knee_pos = (knee_opp_raw * clock_sin).clamp(-0.3, 0.8)
        r_alt_phase = (
            0.40 * (alt_hip_vel / 0.80).clamp(0.0, 1.0) * big_stride_mask.float()
            + 0.30 * (alt_knee_pos / 0.35).clamp(0.0, 1.0)
        )

        gait_move_gate = 0.35 + 0.65 * move_fit
        r_gait = torch.where(
            move_cmd_on,
            (
                1.05 * swing_unload_q
                + 0.85 * swing_clear_q
                + 0.55 * swing_clear_any
                + r_leading_clear
                + 0.35 * swing_knee_q
                + 1.15 * lead_bonus
                + 0.30 * ds_bridge
                + r_early_swing_dorsi
                + r_alt_phase
                + step_event_bonus
                + r_obstacle_foothold
                + r_sole_foothold
            )
            * gait_move_gate
            * (~any_stalled).float(),
            torch.zeros_like(swing_unload_q),
        )

        # Upright posture + flat foot stance + steep-uphill (+10.5 deg) / flat+step (+4.0 deg) / omni pitch shaping
        torso_pitch = torch.atan2(
            -w.torso_rot[:, 2, 0],
            torch.hypot(w.torso_rot[:, 2, 1], w.torso_rot[:, 2, 2]).clamp_min(1e-6),
        )  # >0 = forward lean, <0 = backward lean
        is_slope_cat_now = (self.env_cat_id == self.slopes_multi_cat_idx) | (self.env_cat_id == self.slopes_graded_cat_idx)
        is_uphill_or_step = (ahead_step > 0.02) | (is_slope_cat_now & (ahead_step > 0.01))
        target_pitch = torch.where(
            uphill_steep_mask,
            torch.full_like(torso_pitch, math.radians(10.5)),
            torch.where(
                fwd_walk_mask,
                torch.full_like(torso_pitch, math.radians(4.0)),
                torch.zeros_like(torso_pitch),
            ),
        )
        pitch_err = torso_pitch - target_pitch
        sym_pitch_mode = (~fwd_walk_mask) | uphill_steep_mask | (is_perturb_now & self.in_stand)
        # Forward walk & step-up: tightened backward-pitch guard (< 0.0 deg 3x harder than forward excess)
        back_excess_fwd = (0.0 - torso_pitch).clamp_min(0.0)
        fwd_allow = torch.where(
            obstacle_active,
            torch.full_like(torso_pitch, math.radians(8.0)),
            torch.full_like(torso_pitch, math.radians(5.5)),
        )
        fwd_excess_fwd = (torso_pitch - (target_pitch + fwd_allow)).clamp_min(0.0)
        pitch_pen_fwd = (
            12.0 * back_excess_fwd.square().clamp_max(0.50)
            + 4.0 * fwd_excess_fwd.square().clamp_max(0.50)
            + 1.50 * (pitch_err.square().clamp_max(0.25) * is_uphill_or_step.float())
        )
        # Reverse / strafe / pure turn / steep slopes (+10.5 deg window) / dynamic_perturb stand: symmetric around target
        sym_tol = torch.where(
            is_perturb_now & self.in_stand,
            torch.full_like(torso_pitch, math.radians(8.0)),
            torch.where(uphill_steep_mask, torch.full_like(torso_pitch, math.radians(4.5)), torch.full_like(torso_pitch, math.radians(6.0))),
        )
        sym_excess = (pitch_err.abs() - sym_tol).clamp_min(0.0)
        pitch_pen_sym = 4.0 * sym_excess.square().clamp_max(0.50)
        pitch_asym_pen = torch.where(sym_pitch_mode, pitch_pen_sym, pitch_pen_fwd)

        r_uphill_lean = torch.where(
            uphill_steep_mask,
            0.70 * torch.exp(-((torso_pitch - math.radians(10.5)) / math.radians(4.0)) ** 2),
            0.40
            * torch.exp(-((torso_pitch - math.radians(4.0)) / math.radians(4.0)) ** 2)
            * fwd_walk_mask.float(),
        )

        up_gate = ((up - 0.72) / 0.27).clamp(0.0, 1.0)
        flat_feet = ((foot_up_min - 0.75) / 0.24).clamp(0.0, 1.0)
        r_alive = (0.45 + 0.35 * flat_feet) * up_gate * loco_alive_scale + r_uphill_lean

        # Anti-tripping horizontal foot-contact stumble penalty: foot_horiz_force > 2.5 * max(fz, 1.0)
        if hasattr(w, "foot_horiz_force"):
            foot_horiz = w.foot_horiz_force
        else:
            foot_horiz = torch.zeros_like(foot_supp)
        foot_fz_max = w.foot_load_sub.amax(dim=1)
        stumble_excess = (foot_horiz - 2.5 * foot_fz_max.clamp_min(1.0)).clamp_min(0.0)
        stumble_hit = stumble_excess > 0.0
        pen_stumble = (1.20 * stumble_hit.float() + 0.04 * stumble_excess.clamp_max(80.0)).sum(dim=1)
        if self.stair_focus:
            pen_stumble = torch.where(is_stair_lane, 1.5 * pen_stumble, pen_stumble)

        # SOLE foothold overhang / riser-straddle penalty (0.18 deadband spares 5/6 stance feet on 10cm scan borders)
        # + BeamDojo Stage 1 virtual-void contact penalty
        sole_overhang_pen = torch.where(
            sole_active,
            2.20 * (foot_contact.float() * (1.0 - sole_affordance - 0.18).clamp_min(0.0)).sum(dim=1),
            torch.zeros_like(up),
        )
        virtual_void_pen = torch.where(
            self.virtual_beamdojo_active,
            2.50 * (foot_contact.float() * sole_overhang).sum(dim=1),
            torch.zeros_like(up),
        )

        # Never discount short-air (<=6 ticks) liftoff/bounce re-contact chatter on forward big-stride rough terrain,
        # while sparing short protective omni steps on S reverse / Q-E strafe / A-D turn (~big_stride_mask)!
        chatter_scale = torch.where(
            ~big_stride_mask,
            torch.full_like(chatter_sev, 0.25),
            torch.where(
                rough_active_balance & (~bounce_td),
                torch.full_like(chatter_sev, 0.45),
                torch.ones_like(chatter_sev),
            ),
        )
        chatter_mult = torch.where(
            bounce_td & big_stride_mask,
            torch.full_like(chatter_sev, 3.5),
            torch.ones_like(chatter_sev),
        )
        chatter_cost = 1.80 * chatter_scale * chatter_mult * chatter_sev
        # Toe-off plantarflexed / elevated scuff contact penalty during active swing/liftoff phase (sin > 0.15 / < -0.15)
        swing_liftoff_mask = torch.stack((clock_sin > 0.15, clock_sin < -0.15), dim=-1) & move_cmd_on[:, None]
        scuff_foot = foot_contact & ((foot_clear > 0.012) | (w.foot_up < 0.94)) & swing_liftoff_mask
        scuff_sev = torch.maximum(
            ((foot_clear - 0.012) / 0.025).clamp(0.0, 1.5),
            ((0.94 - w.foot_up) / 0.12).clamp(0.0, 1.5),
        )
        toe_scuff_pen = (1.80 * scuff_foot.float() * (0.50 + scuff_sev)).sum(dim=1)
        down_impact_v = (-foot_vz - 0.30).clamp_min(0.0).clamp_max(1.20)
        impact_vel_pen = 1.00 * (touchdown.float() * down_impact_v.square()).sum(dim=1)
        wrong_phase_cost = 1.50 * wrong_phase_err
        double_flight = (~foot_contact.any(dim=1)) & (~self.in_stand) & (ahead_gap <= 0.08)
        both_stalled = (self.seg_steps >= 22) & (self.stance_ticks > 22).all(dim=1) & move_cmd_on & (~self.in_stand)
        void_step = foot_void & (~foot_contact) & (w.foot_pos[:, :, 2] < floor_z[:, None] + 0.03)
        void_depth = (floor_z[:, None] + 0.03 - w.foot_pos[:, :, 2]).clamp(0.0, 0.20)
        void_step_pen = (1.50 * void_step.float() + 10.0 * torch.where(void_step, void_depth, torch.zeros_like(void_depth))).sum(dim=1)
        ankle_qd_sq = qd[:, self.ankle_idx].square().mean(dim=1).clamp_max(25.0)
        leg_qd_sq = qd[:, 6:18].square().mean(dim=1).clamp_max(30.0)
        tau_leg_norm_sq = (tau[:, 6:18] / self.leg_cont[None, :]).square().mean(dim=1).clamp_max(9.0)
        tau_ankle_norm_sq = (tau[:, self.ankle_idx] / self.ankle_cont[None, :]).square().mean(dim=1).clamp_max(9.0)
        yaw_osc_pen = (
            0.45 * (yaw_err_inst / 0.30).square().clamp_max(6.0)
            + 0.80 * (yaw_err_inst - 0.35).clamp_min(0.0)
        ).clamp_max(4.0) * (~self.in_stand).float()
        heading_drift_pen = 0.65 * (drift_excess / 0.35).square().clamp_max(2.5) * eff_straight_yaw.float()
        stand_yaw_pen = 0.20 * (wz_inst / 0.25).square().clamp_max(2.0) * self.in_stand.float()
        inst_vy_err_sq = (vel_b_inst[:, 1] - cmd_xy[:, 1]).square()
        inst_vx_err_sq = (vel_b_inst[:, 0] - cmd_xy[:, 0]).square()
        inst_vel_rmse = torch.sqrt((inst_vx_err_sq + inst_vy_err_sq).clamp_min(0.0))
        roll_pitch_w_sq = w.qvel[:, 3:5].square().sum(dim=1).clamp_max(16.0)
        under_speed_pen = (
            0.55
            * ((cmd_xy_norm - along_eff).clamp_min(0.0) / 0.15).clamp(0.0, 1.0)
            * (xy_on & (self.seg_steps >= 20)).float()
        )
        # Targeted bilateral hip-lockout & double-leg bow penalty (prevents XZ-symmetric lockstep collapse)
        opp_min = torch.where(big_stride_mask, torch.full_like(hip_opp_abs, 0.14), torch.full_like(hip_opp_abs, 0.06))
        vel_opp_min = torch.where(
            big_stride_mask, torch.full_like(hip_vel_opp_abs, 0.45), torch.full_like(hip_vel_opp_abs, 0.22)
        )
        lock_pos = ((opp_min - self.hip_opp_ema) / opp_min).clamp(0.0, 1.0)
        lock_vel = ((vel_opp_min - self.hip_vel_opp_ema) / vel_opp_min).clamp(0.0, 1.0)
        mid_swing_lock = (
            ((0.08 - hip_opp_abs) / 0.08).clamp(0.0, 1.0)
            * ((0.06 - knee_opp_raw.abs()) / 0.06).clamp(0.0, 1.0)
            * (clock_sin.abs() > 0.40).float()
            * bilateral.float()
        )
        hip_common_abs = (0.5 * (q_j[:, 14] - q_j[:, 8])).abs()
        hip_bow_trap = (
            (hip_common_abs - 0.45).clamp(0.0, 0.80)
            * ((0.08 - hip_opp_abs) / 0.08).clamp(0.0, 1.0)
            * (~ovr_crouch_cmd).float()
            * bilateral.float()
        )
        mid_swing_lock_scale = torch.where(
            rough_active_balance,
            torch.full_like(hip_opp_abs, 0.25),
            torch.ones_like(hip_opp_abs),
        )
        # Scope hip-lockout strictly to forward big_stride_mask so S reverse & Q/E strafe protective steps are NEVER penalized!
        pen_hip_lockout = (
            (1.60 * lock_pos * lock_vel + 0.70 * mid_swing_lock_scale * mid_swing_lock + 1.80 * hip_bow_trap)
            * (big_stride_mask & (self.seg_steps >= 18)).float()
        )

        sin_tilt_w = torch.where(
            uphill_steep_mask | (is_perturb_now & self.in_stand),
            torch.full_like(sin_tilt, 0.75),
            torch.full_like(sin_tilt, 3.00),
        )
        pen_motion = (
            sin_tilt_w * sin_tilt.square()
            + pitch_asym_pen
            + pen_stumble
            + toe_down_pen
            + pen_hip_lockout
            + sole_overhang_pen
            + virtual_void_pen
            + 0.30 * slip.clamp_max(1.5)
            + 0.55 * double_flight.float()
            + 1.20 * both_stalled.float()
            + 0.90 * disp_stalled.float()
            + 1.00 * obs_stalled.float()
            + chatter_cost
            + toe_scuff_pen
            + impact_vel_pen
            + wrong_phase_cost
            + void_step_pen
            + yaw_osc_pen
            + heading_drift_pen
            + stand_yaw_pen
            + 2.20 * inst_vy_err_sq.clamp_max(1.5) * (~self.in_stand).float()
            + 0.85 * inst_vx_err_sq.clamp_max(1.5) * xy_on.float()
            + 0.50 * roll_pitch_w_sq
            + under_speed_pen
            + 0.25 * (lin_err_sq / (0.08 ** 2)).clamp_max(1.5) * (yaw_on & (~xy_on)).float()
            + 0.25 * delta.square().mean(dim=1)
            + 0.12 * delta2.square().mean(dim=1)
            + 0.004 * leg_qd_sq
            + 0.015 * ankle_qd_sq
            + 0.05 * tau_leg_norm_sq
            + 0.08 * tau_ankle_norm_sq
        )

        # Safety invariants: ROM (0.068 rad cushion + ankle-roll guard; exempt knee extension near 0.0 on obstacles/uphill),
        # HB, discrete self-pen, smoothness cliff (relaxed on obstacle_active, strict on flat), power, thermal
        q_nb = q_j[:, self.non_beak_idx]
        lo_dist = q_nb - self.hard_lo[None, self.non_beak_idx]
        hi_dist = self.hard_hi[None, self.non_beak_idx] - q_nb
        knee_ext_exempt = obstacle_active | (ahead_step > 0.025) | (dz_dx > 0.08)
        if bool(knee_ext_exempt.any()):
            lo_dist = lo_dist.clone()
            hi_dist = hi_dist.clone()
            lo_dist[:, self.nb_rknee_col] = torch.where(
                knee_ext_exempt,
                lo_dist[:, self.nb_rknee_col].clamp_min(0.068),
                lo_dist[:, self.nb_rknee_col],
            )
            hi_dist[:, self.nb_lknee_col] = torch.where(
                knee_ext_exempt,
                hi_dist[:, self.nb_lknee_col].clamp_min(0.068),
                hi_dist[:, self.nb_lknee_col],
            )
        stop_dist = torch.minimum(lo_dist, hi_dist)
        near_stop = ((0.068 - stop_dist).clamp_min(0.0) / 0.068).sum(dim=1)
        ankle_roll_ex = ((q_j[:, [11, 17]].abs() - 0.25).clamp_min(0.0) / 0.15).sum(dim=-1).clamp_max(2.0)
        q_pred = q_j + 0.05 * qd
        pred_ex = torch.maximum(self.hard_lo[None, :] - q_pred, q_pred - self.hard_hi[None, :]).clamp_min(0.0).sum(dim=1)
        md_t1 = torch.where(obstacle_active, torch.full_like(max_delta, 0.16), torch.full_like(max_delta, 0.105))
        md_t2 = torch.where(obstacle_active, torch.full_like(max_delta, 0.20), torch.full_like(max_delta, 0.125))
        md_t3 = torch.where(obstacle_active, torch.full_like(max_delta, 0.24), torch.full_like(max_delta, 0.145))
        pen_safety = (
            80.0 * rom_excess.clamp_max(0.25)
            + 3.50 * (non_beak_rom_excess > 0.0005).float()
            + 3.00 * near_stop.clamp_max(4.0)
            + 0.60 * ankle_roll_ex
            + 14.0 * pred_ex.clamp_max(0.30)
            + 2.20 * (sp_min < -1e-6).float()
            + 45.0 * (-sp_min - 1e-6).clamp_min(0.0).clamp_max(0.10)
            + 0.55 * (hb_max - 1.0).clamp_min(0.0).clamp_max(10.0)
            + 1.50 * hb_fault.float()
            + 0.20 * (w.other_force_sub.amax(dim=1) - 3.0).clamp_min(0.0).clamp_max(12.0)
            + 14.0 * (max_delta - md_t1).clamp_min(0.0).clamp_max(0.50)
            + 25.0 * (max_delta - md_t2).clamp_min(0.0).clamp_max(0.50)
            + 3.00 * (max_delta > md_t3).float()
            + 0.80 * ((power_max - 580.0).clamp_min(0.0) / 170.0)
            + 1.00 * (thermal_max - 0.62).clamp_min(0.0)
            + 2.50 * (thermal_max - 0.72).clamp_min(0.0)
            + 0.80 * (1.0 - w.leg_guard_gain.float().amin(dim=1)).clamp_min(0.0)
        )

        dense_rew = (
            r_alive + r_track + r_height + r_upper + r_gait + r_lane_prog + r_climb_z - pen_motion - pen_safety
        ).nan_to_num(nan=-4.0, posinf=0.0, neginf=-4.0).clamp_min(-4.0)
        vel_rmse = torch.sqrt(lin_err_sq.clamp_min(0.0))
        lane_fwd_exit = torch.where(lane_dir_x >= 0.0, local_xy[:, 0] > bnds[:, 1], local_xy[:, 0] < bnds[:, 0])
        # Completion bonus ONLY for directional forward lane completion with accurate velocity tracking;
        # open non-lane tile boundary exit is a neutral truncation (0.0 bonus) to prevent exit-rushing hacks!
        valid_lane_completion = is_lane_now & lane_fwd_exit & (vel_rmse < 0.35)
        completion_bonus = torch.where(
            valid_lane_completion,
            torch.full_like(dense_rew, self.course_completed_bonus),
            torch.zeros_like(dense_rew),
        )
        fail_pen_vec = (
            torch.where(
                self.env_lane_id != 0,
                torch.full_like(dense_rew, self.obstacle_fail_penalty),
                torch.full_like(dense_rew, self.fail_penalty),
            )
            if self.parallel_lanes
            else torch.full_like(dense_rew, self.fail_penalty)
        )
        rew_done = torch.where(
            course_completed,
            torch.where(valid_lane_completion, dense_rew.clamp_min(0.0) + completion_bonus, dense_rew),
            torch.where(failed, fail_pen_vec, dense_rew),
        )

        # Advance swing-foot backward stumble impulse DR (10-25 N, 40-60 ms = 2-3 ticks) for next policy step
        self.stumble_ticks_left = (self.stumble_ticks_left - 1).clamp_min(0)
        if self.stumble_dr_enabled and (self.parallel_lanes or float(self.curr_level) >= 0.20):
            swing_l_elig = (~foot_contact[:, 0]) & (self.air_ticks[:, 0] >= 2) & (self.air_ticks[:, 0] <= 10)
            swing_r_elig = (~foot_contact[:, 1]) & (self.air_ticks[:, 1] >= 2) & (self.air_ticks[:, 1] <= 10)
            stumble_elig = (
                (self.stumble_ticks_left == 0)
                & move_cmd_on
                & (~self.in_stand)
                & (~failed)
                & (swing_l_elig ^ swing_r_elig)
            )
            if bool(stumble_elig.any()):
                trig_st = stumble_elig & (torch.rand(self.num_envs, device=self.dev, generator=self.rng) < 0.008)
                if bool(trig_st.any()):
                    st_idx = trig_st.nonzero().flatten()
                    ns = int(st_idx.numel())
                    mag_n = 10.0 + 15.0 * torch.rand(ns, device=self.dev, generator=self.rng)
                    lat_n = (2.0 * torch.rand(ns, device=self.dev, generator=self.rng) - 1.0) * 1.5
                    vz_n = (2.0 * torch.rand(ns, device=self.dev, generator=self.rng) - 1.0) * 1.5
                    fx_w = -mag_n * fwd_xy[st_idx, 0] + lat_n * left_xy[st_idx, 0]
                    fy_w = -mag_n * fwd_xy[st_idx, 1] + lat_n * left_xy[st_idx, 1]
                    self.stumble_ticks_left[st_idx] = torch.randint(2, 4, (ns,), device=self.dev, generator=self.rng)
                    self.stumble_foot_side[st_idx] = torch.where(
                        swing_l_elig[st_idx],
                        torch.zeros(ns, dtype=torch.long, device=self.dev),
                        torch.ones(ns, dtype=torch.long, device=self.dev),
                    )
                    self.stumble_force_xyz[st_idx] = torch.stack((fx_w, fy_w, vz_n), dim=-1)

        # Advance gait clock, segment timer, and episode history BEFORE terminal_obs
        self.phase = torch.where(
            self.in_stand,
            self.phase,
            (self.phase + math.tau * self.phase_hz * V3_POLICY_DT) % math.tau,
        )
        self.age += 1
        self.seg_steps += 1
        need_new_seg = (~failed) & (self.seg_steps >= self.seg_len)
        if bool(need_new_seg.any()):
            # Randomize gait phase on segment switches so Q/E/S/A/D start symmetrically across all gait phases!
            ns_idx = need_new_seg.nonzero().flatten()
            self.phase[ns_idx] = math.tau * torch.rand(int(ns_idx.numel()), device=self.dev, generator=self.rng)
        self._sample_command_segments(need_new_seg)
        self._refresh_command(~failed & (~need_new_seg))
        self.history = torch.cat((self.history[:, 1:], self._frame()[:, None]), dim=1)

        timeout = ((self.age >= self.episode_ticks) | course_completed) & healthy
        done = failed | timeout
        terminal_obs = self.observe()

        # Performance & genuine gated curriculum tracking (requires true filtered velocity + yaw stability + stately stepping)
        yaw_err = torch.maximum((wz_b - cmd_wz).abs(), 0.70 * yaw_err_inst)
        is_rough_or_obs = (
            is_discrete_now
            | is_rough_now
            | (self.env_cat_id == self.slopes_multi_cat_idx)
            | (self.env_cat_id == self.slopes_graded_cat_idx)
            | is_perturb_now
        )
        step_stately_min = torch.where(
            is_rough_or_obs,
            torch.full_like(self.stately_step_ema, 0.20),
            torch.full_like(self.stately_step_ema, 0.25),
        )
        step_phase_min = torch.where(
            is_rough_or_obs,
            torch.full_like(self.phase_lock_ema, 0.30),
            torch.full_like(self.phase_lock_ema, 0.35),
        )
        # Closed (seg_steps < 45) loophole: moving commands MUST earn genuine alternating steps to pass track_ok!
        step_active = (~move_cmd_on) | (
            (self.step_ema > 0.006)
            & (self.stately_step_ema >= step_stately_min)
            & (self.phase_lock_ema >= step_phase_min)
        )
        vel_tol = torch.where(is_rough_or_obs, torch.full_like(vel_rmse, 0.30), torch.full_like(vel_rmse, 0.25))
        if self.parallel_lanes:
            inst_vel_tol = torch.where(
                is_rough_or_obs, torch.full_like(inst_vel_rmse, 0.46), torch.full_like(inst_vel_rmse, 0.40)
            )
            yaw_tol = 0.55
        else:
            inst_vel_tol = torch.where(
                is_rough_or_obs, torch.full_like(inst_vel_rmse, 0.36), torch.full_like(inst_vel_rmse, 0.30)
            )
            yaw_tol = 0.45
        h_tol = torch.where(is_rough_or_obs, torch.full_like(h_err, 0.11), torch.full_like(h_err, 0.065))
        track_ok = (
            healthy
            & (up >= 0.85)
            & (eff_com_h >= 0.17)
            & (vel_rmse < vel_tol)
            & (inst_vel_rmse < inst_vel_tol)
            & (yaw_err < yaw_tol)
            & (h_err < h_tol)
            & (~any_stalled)
            & step_active
        )
        safe_ok = track_ok & (rom_excess <= 0.001) & (sp_min >= -1e-6) & (~hb_fault) & (max_delta <= 0.15)
        upright_ok = healthy & (up >= 0.85) & (eff_com_h >= 0.17)

        # Episode-level duration & survival gating: strictly blocks <3.2s / <18% collapse (e.g. s12 0.86s/8%),
        # while avoiding time-biased ep_surv_ema damping of lvl_ema once ep_dur_s_ema >= 3.2 s!
        if bool(done.any()):
            n_done_now = int(done.sum().item())
            ep_surv_batch = float(healthy[done].float().mean().item())
            ep_age_s = self.age[done].float() * V3_POLICY_DT
            eff_dur_s = torch.where(
                course_completed[done] & valid_lane_completion[done],
                torch.full_like(ep_age_s, float(self.episode_ticks) * V3_POLICY_DT),
                ep_age_s,
            )
            ep_dur_batch = float(eff_dur_s.mean().item())
            alpha_ep = 1.0 if self.ep_done_count == 0 else min(0.25, max(0.02, n_done_now / 128.0))
            self.ep_surv_ema = (1.0 - alpha_ep) * self.ep_surv_ema + alpha_ep * ep_surv_batch
            self.ep_dur_s_ema = (1.0 - alpha_ep) * self.ep_dur_s_ema + alpha_ep * ep_dur_batch
            self.ep_done_count += n_done_now

            # Vectorized per-lane episode duration tracking (independent of global ep_dur_s_ema)
            done_lanes = self.env_lane_id[done]
            lane_done_cnt = torch.bincount(done_lanes, minlength=4)
            lane_dur_sum = torch.zeros(4, dtype=torch.float32, device=self.dev)
            lane_dur_sum.scatter_add_(0, done_lanes, eff_dur_s)
            has_lane_done = lane_done_cnt > 0
            lane_dur_batch = lane_dur_sum / lane_done_cnt.float().clamp_min(1.0)
            alpha_lane = torch.where(
                self.lane_ep_done_count == 0,
                torch.ones(4, dtype=torch.float32, device=self.dev),
                (lane_done_cnt.float() / 64.0).clamp(0.02, 0.25),
            )
            self.lane_ep_dur_ema = torch.where(
                has_lane_done,
                (1.0 - alpha_lane) * self.lane_ep_dur_ema + alpha_lane * lane_dur_batch,
                self.lane_ep_dur_ema,
            )
            self.lane_ep_done_count = self.lane_ep_done_count + lane_done_cnt
        ep_gate_ok = (self.ep_done_count < 8) or (self.ep_dur_s_ema >= 3.2 and self.ep_surv_ema >= 0.18)
        ep_lvl_scale = (
            1.0
            if ((self.ep_done_count < 8) or (self.ep_dur_s_ema >= 3.2))
            else max(0.0, min(1.0, self.ep_dur_s_ema / 3.2))
        )

        # Level-gate EMA updates across the 4 difficulty tiers:
        # Tier 0: base omnidirectional walk (flat_micro, friction_compliance, sensor_actuator_dr)
        # Tier 1: continuous/crouch/perturb terrain (slopes, curbs, cobbles, overhangs, perturb, clutter)
        # Tier 2: varied stairs (stairs_varied)
        # Tier 3: discrete void/foothold parkour (stepping_stones_beams, gaps_trenches)
        lv_masks = (
            (self.env_cat_id == 0) | (self.env_cat_id == 8) | (self.env_cat_id == 11),
            (self.env_cat_id == 1)
            | (self.env_cat_id == 5)
            | (self.env_cat_id == 6)
            | (self.env_cat_id == 7)
            | (self.env_cat_id == 9)
            | (self.env_cat_id == 10),
            self.env_cat_id == 2,
            (self.env_cat_id == 3) | (self.env_cat_id == 4),
        )
        for li, lm in enumerate(lv_masks):
            if int(lm.sum().item()) >= 8:
                self.lvl_ema[li] = 0.99 * self.lvl_ema[li] + 0.01 * (track_ok[lm].float().mean() * ep_lvl_scale)
        # Vectorized per-category & 4-lane independent EMA/level updates (zero per-lane GPU->CPU syncs)
        n_active_cats = len(self.active_categories)
        track_ok_f = track_ok.float()
        cat_counts = torch.bincount(self.env_cat_id, minlength=n_active_cats).float()
        cat_ok_sum = torch.zeros(n_active_cats, dtype=torch.float32, device=self.dev)
        cat_ok_sum.scatter_add_(0, self.env_cat_id, track_ok_f)
        cat_valid = cat_counts >= 4.0
        cat_mean = cat_ok_sum / cat_counts.clamp_min(1.0)
        self.cat_ema = torch.where(cat_valid, 0.99 * self.cat_ema + 0.01 * (cat_mean * ep_lvl_scale), self.cat_ema)

        # Close flat-apron farming on obstacle Lanes 1/2/3: award lane_ema credit ONLY once Goose actually
        # crosses onto the obstacle (lx >= +0.18, or com_z - init_com_z >= 0.035 on slope/stair lanes).
        obs_lane_engaged = (
            (self.env_lane_id == 0)
            | (local_xy[:, 0] >= 0.18)
            | (((self.env_lane_id == 1) | (self.env_lane_id == 2)) & ((w.torso_com[:, 2] - self.init_com_z) >= 0.035))
            | ((self.env_cat_id == self.rough_cobbles_cat_idx) & (torch.linalg.norm(local_xy, dim=-1) >= 0.18))
        )
        lane_track_ok_f = (track_ok & obs_lane_engaged).float() if self.parallel_lanes else track_ok_f
        lane_counts = torch.bincount(self.env_lane_id, minlength=4).float()
        lane_ok_sum = torch.zeros(4, dtype=torch.float32, device=self.dev)
        lane_ok_sum.scatter_add_(0, self.env_lane_id, lane_track_ok_f)
        lane_valid = lane_counts >= 4.0
        lane_mean = lane_ok_sum / lane_counts.clamp_min(1.0)
        if self.parallel_lanes:
            # Independent 4-lane tracking & survival gating: never halve lane_ema by global ep_lvl_scale
            # and never block healthy lanes with global ep_gate_ok!
            self.lane_ema = torch.where(lane_valid, 0.99 * self.lane_ema + 0.01 * lane_mean, self.lane_ema)
            lane_dur_gate = (self.lane_ep_done_count < 8) | (self.lane_ep_dur_ema >= 2.5)
            target_l = ((self.lane_ema - 0.16) / 0.34).clamp(0.0, 1.0)
            up_l = torch.minimum(target_l, self.lane_level + 0.003)
            dn_l = (self.lane_level - 0.001).clamp_min(0.0)
            next_l = torch.where(
                (target_l > self.lane_level) & lane_dur_gate,
                up_l,
                torch.where((self.lane_ema < 0.10) & (self.lane_level > 0.05), dn_l, self.lane_level),
            )
            self.lane_level = torch.where(lane_valid, next_l, self.lane_level)
            if self.jolt_polish or self.stair_focus:
                l1_f = 0.80 if self.jolt_polish else 0.0
                l2_f = 0.95 if self.stair_focus else 0.75
                l3_f = 0.85 if self.jolt_polish else 0.0
                jp_floor = self.lane_level.new_tensor((0.0, l1_f, l2_f, l3_f))
                self.lane_level = torch.maximum(self.lane_level, jp_floor)
        else:
            self.lane_ema = torch.where(lane_valid, 0.99 * self.lane_ema + 0.01 * (lane_mean * ep_lvl_scale), self.lane_ema)

        if self.parallel_lanes:
            self.curr_level = float(self.lane_level.mean().item())
        else:
            e0, e1, e2, e3 = [float(self.lvl_ema[i].item()) for i in range(4)]
            gate_target = 0.25 * min(1.0, max(0.0, (e0 - 0.25) / 0.13))
            if e0 >= 0.38:
                gate_target = max(gate_target, 0.25 + 0.30 * min(1.0, max(0.0, (e1 - 0.22) / 0.14)))
            if e0 >= 0.38 and e1 >= 0.36:
                gate_target = max(gate_target, 0.55 + 0.25 * min(1.0, max(0.0, (e2 - 0.20) / 0.14)))
            if e0 >= 0.38 and e1 >= 0.36 and e2 >= 0.34:
                gate_target = max(gate_target, 0.80 + 0.20 * min(1.0, max(0.0, (e3 - 0.16) / 0.18)))
            target_level = gate_target
            if ep_gate_ok and target_level > self.curr_level:
                self.curr_level = min(target_level, self.curr_level + 0.0025)
            self.lane_level.fill_(self.curr_level)

        blind_m = self.extero_valid[:, 0] < 0.5
        perc_m = ~blind_m
        primary_metric = (
            0.15 * upright_ok.float()
            + 0.35 * track_ok.float()
            + 0.25 * safe_ok.float()
            + 0.25 * self.curr_level
        )

        stats: dict[str, Tensor] = {
            "primary_metric_mean": primary_metric,
            "up85_rate_mean": upright_ok.float(),
            "curr_stand_rate_mean": track_ok.float(),
            "stand_rate_mean": safe_ok.float(),
            "vel_err_mean": vel_rmse,
            "inst_vel_rmse_mean": inst_vel_rmse,
            "inst_vy_abs_mean": vel_b_inst[:, 1].abs(),
            "yaw_err_mean": yaw_err,
            "height_err_mean": h_err,
            "upper_err_mean": torch.sqrt(upper_mse.clamp_min(0.0)),
            "cadence_gate_mean": cadence_gate,
            "stately_step_ema_mean": self.stately_step_ema,
            "phase_lock_ema_mean": self.phase_lock_ema,
            "hip_opp_ema_mean": self.hip_opp_ema,
            "ep_surv_ema_mean": torch.full_like(vel_rmse, self.ep_surv_ema),
            "ep_dur_s_ema_mean": torch.full_like(vel_rmse, self.ep_dur_s_ema),
            "chatter_events": chatter_td.sum(),
            "stumble_events": stumble_hit.any(dim=1).sum(),
            "sole_affordance_mean": sole_affordance.mean(dim=1),
            "beamdojo_active_frac_mean": self.virtual_beamdojo_active.float(),
            "stumble_dr_active_mean": (self.stumble_ticks_left > 0).float(),
            "curriculum_level_mean": torch.full_like(vel_rmse, self.curr_level),
            "lane0_flat_mean": self.lane_ema[0].expand(self.num_envs),
            "lane1_slope_mean": self.lane_ema[1].expand(self.num_envs),
            "lane2_stair_mean": self.lane_ema[2].expand(self.num_envs),
            "lane3_gap_mean": self.lane_ema[3].expand(self.num_envs),
            "lane_lvl0_mean": self.lane_level[0].expand(self.num_envs),
            "lane_lvl1_mean": self.lane_level[1].expand(self.num_envs),
            "lane_lvl2_mean": self.lane_level[2].expand(self.num_envs),
            "lane_lvl3_mean": self.lane_level[3].expand(self.num_envs),
            "lane_dur0_mean": self.lane_ep_dur_ema[0].expand(self.num_envs),
            "lane_dur1_mean": self.lane_ep_dur_ema[1].expand(self.num_envs),
            "lane_dur2_mean": self.lane_ep_dur_ema[2].expand(self.num_envs),
            "lane_dur3_mean": self.lane_ep_dur_ema[3].expand(self.num_envs),
            "tier0_stand_rate_mean": self.lvl_ema[0].expand(self.num_envs),
            "tier3_stand_rate_mean": self.lvl_ema[3].expand(self.num_envs),
            "pull_force_n_mean": torch.zeros_like(vel_rmse),
            "perceptive_track_mean": (track_ok & perc_m).float().sum() / perc_m.float().sum().clamp_min(1.0) * self.num_envs if bool(perc_m.any()) else torch.zeros_like(vel_rmse),
            "blind_track_mean": (track_ok & blind_m).float().sum() / blind_m.float().sum().clamp_min(1.0) * self.num_envs if bool(blind_m.any()) else torch.zeros_like(vel_rmse),
            "hb_faults": hb_fault.sum(),
            "rom_faults": (rom_excess > 0.001).sum(),
            "sp_faults": (sp_min < -1e-6).sum(),
            "overflow_faults": (w.overflow != 0).sum(),
            "course_completions": course_completed.sum(),
            "timeouts": timeout.sum(),
        }
        for ci, cat in enumerate(self.active_categories):
            cm = self.env_cat_id == ci
            if bool(cm.any()):
                stats[f"tile_{cat}_ok_mean"] = (track_ok & cm).float().sum() / cm.float().sum().clamp_min(1.0) * self.num_envs

        self.reset(done)
        return self.observe(), terminal_obs, rew_done, done, timeout, stats

    def snapshot(self) -> dict[str, Any]:
        fields = (
            "age",
            "env_cat_id",
            "env_lane_id",
            "lane_ema",
            "lane_level",
            "shallow_gap_depth",
            "lane_ep_dur_ema",
            "lane_ep_done_count",
            "lane_target_yaw",
            "lane_side_offset",
            "seg_steps",
            "seg_len",
            "in_stand",
            "cmd_vel",
            "target_yaw",
            "cmd_height_base",
            "cmd_height",
            "cmd_upper",
            "upper_active",
            "upper_freq",
            "upper_phase",
            "beak_probe",
            "phase",
            "clock",
            "history",
            "command",
            "previous",
            "last_target",
            "prev_target_delta",
            "extero_valid",
            "actor_scan",
            "prev_com",
            "init_com_z",
            "prev_floor_z",
            "com_vel_world",
            "filtered_vel",
            "com_xy_hist",
            "stop_anchor_xy",
            "prev_foot_contact",
            "stance_ticks",
            "last_stance_ticks",
            "air_ticks",
            "cur_clean_air_ticks",
            "peak_clean_air_ticks",
            "peak_swing_clear",
            "last_td_side",
            "step_ema",
            "stately_step_ema",
            "phase_lock_ema",
            "hip_opp_ema",
            "hip_vel_opp_ema",
            "prev_foot_xy",
            "prev_foot_z",
            "virtual_beamdojo_active",
            "virtual_pattern",
            "virtual_phase_x",
            "virtual_lat_off",
            "stumble_ticks_left",
            "stumble_foot_side",
            "stumble_force_xyz",
            "hb_streak",
            "ep_rom_clean",
            "ep_sp_clean",
            "ep_hb_clean",
            "lvl_ema",
            "cat_ema",
        )
        return {
            "world": self.world.snapshot(),
            "progress": self.progress,
            "curr_level": self.curr_level,
            "ep_surv_ema": self.ep_surv_ema,
            "ep_dur_s_ema": self.ep_dur_s_ema,
            "ep_done_count": self.ep_done_count,
            "rng": self.rng.get_state(),
            **{k: getattr(self, k).clone() for k in fields},
        }

    @torch.no_grad()
    def restore(self, state: dict[str, Any]) -> None:
        self.world.restore(state["world"])
        self.progress = float(state["progress"])
        self.curr_level = float(state.get("curr_level", 0.0))
        self.ep_surv_ema = float(state.get("ep_surv_ema", 1.0))
        self.ep_dur_s_ema = float(state.get("ep_dur_s_ema", float(self.episode_ticks) * V3_POLICY_DT))
        self.ep_done_count = int(state.get("ep_done_count", 0))
        self.rng.set_state(state["rng"].cpu())
        for k, val in state.items():
            if k in ("world", "progress", "curr_level", "ep_surv_ema", "ep_dur_s_ema", "ep_done_count", "rng"):
                continue
            if hasattr(self, k):
                dst = getattr(self, k)
                if isinstance(dst, Tensor) and isinstance(val, Tensor) and dst.shape != val.shape:
                    continue
                dst.copy_(val)
