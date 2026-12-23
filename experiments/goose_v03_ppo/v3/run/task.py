"""Goose V3 100 Hz Multi-Terrain Perceptive Dynamic Bird-Leg SLIP Running Task (458-D -> 18-D).

Ports V2 RunTask's certified dynamic bird-leg SLIP aerial running mechanics (`v2/run/task.py`:
1.85 Hz cyclic clock, action_gain=0.60, knee_bend=0.30, >=20 ms bilateral aerial flight with
>=5 mm sole clearance, mid-stance CoM compression-then-extension anti-vaulting, controlled
STOP_BRAKE back to bilateral stand) onto V3's frozen 458-D -> 18-D perceptive multi-terrain ABI.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
from tensordict import TensorDict
from torch import Tensor

from ...direct_locomotion import preserve_footprint, resting_center
from ...plant import contract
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
    V3_N_JOINTS,
    V3_NON_CYCLIC_CLOCK,
    V3_PHYSICS_DT,
    V3_POLICY_DT,
    V3_SUBSTEPS,
    V3_UNIFIED_SCALE,
    V3UnifiedTargets,
    body_vector,
    make_v3_observation,
    mirror_v3_actions,
    mirror_v3_actor_obs,
    v3_proprio_frame,
)
from ..locomotion.task import (
    DISCRETE_OBSTACLE_CATS,
    DIRECTIONAL_LANE_CATS,
    LOCO_CAT_TO_LANE as RUN_CAT_TO_LANE,
    MID_OBSTACLE_SPAWN_SPECS as LOCO_MID_OBSTACLE_SPAWN_SPECS,
    SOLE_FOOTPRINT_LOCAL_XYZ,
    TILE_SAFE_BOUNDS as LOCO_TILE_SAFE_BOUNDS,
    TILE_SPAWN_SPECS as LOCO_TILE_SPAWN_SPECS,
    _graded_sublane_probs,
)
from ..terrain_arena import (
    FLOOR_Z_BASE,
    V3_GRADED_TRAINING_TILES,
    V3_TERRAIN_CATEGORIES,
    compute_sole_toe_heel_clearance,
)

# 4-Lane Parallel Independent Curriculum tuned for 1.85 Hz dynamic running (with R3 graded progressive tiles)
RUN_LANE_PROBS: tuple[float, float, float, float] = (0.35, 0.25, 0.20, 0.20)
RUN_BRAKE_POLISH_LANE_PROBS: tuple[float, float, float, float] = (0.45, 0.18, 0.19, 0.18)
RUN_LANE_CATEGORIES: tuple[tuple[str, ...], ...] = (
    ("flat_micro", "open_rough_flat", "friction_compliance", "sensor_actuator_dr"),
    ("slopes_graded", "slopes_multi"),
    ("stairs_graded", "curbs_dropoffs", "stairs_varied"),
    ("gaps_graded", "gaps_trenches", "rough_cobbles"),
)

RUN_PHASE_HZ: float = 1.85
RUN_ACTION_GAIN: float = 0.60
RUN_KNEE_BEND: float = 0.30
RUN_NOMINAL_COM_H: float = 0.326
RUN_STAND_COM_ABOVE_FOOT_M: float = 0.3215
RUN_SPEED_LEVELS: tuple[float, ...] = (0.0, 0.40, 0.55, 0.70, 0.80, 0.90, 1.00)

RUN_MIN_FLIGHT_SUBSTEPS: int = 2  # 2 * 10 ms = 20 ms at V3 100 Hz physics
RUN_MAX_CLEAN_FLIGHT_SUBSTEPS: int = 5  # 50 ms upper cap against pogo hopping
RUN_MIN_FLIGHT_CLEARANCE_M: float = 0.005
RUN_FLIGHT_FORCE_THRESHOLD_N: float = 0.5
RUN_STANCE_FORCE_THRESHOLD_N: float = 5.0
RUN_PRIVILEGED_DIM: int = 229
RUN_CURR_FLIGHT_EMA_GATE: float = 0.005
RUN_CURR_SUBSTEP_FLIGHT_GATE: float = 0.015
RUN_CURR_STEP_INC: float = 0.00018
RUN_VAULT_BAD_PENALTY: float = 5.50
RUN_SLIP_DIP_WEIGHT: float = 2.00
RUN_GAIT_EVENT_PEN_MAX: float = 7.50
RUN_FAIL_PENALTY: float = -45.0
RUN_PARALLEL_FAIL_PENALTY: float = -18.0
RUN_COURSE_COMPLETED_BONUS: float = 30.0
RUN_KINETIC_BRAKE_FRAC: float = 0.30
RUN_DECEL_SPEED_THRESH_MPS: float = 0.15
RUN_DECEL_MIN_TICKS: int = 35
RUN_CAPTURE_POINT_OMEGA: float = 5.54  # sqrt(9.81 / 0.32 m)
RUN_MID_OBSTACLE_SPAWN_PROB: float = 0.50
RUN_SMOOTH_HINGE_RAD: float = 0.132
RUN_SMOOTH_HINGE_WEIGHT: float = 10.0
RUN_SMOOTH_CLIFF_RAD: float = 0.145
RUN_SMOOTH_CLIFF_PENALTY: float = 0.90
RUN_STOP_DECEL_SMOOTH_TICKS: int = 35
RUN_STOP_DECEL_SMOOTH_SCALE: float = 0.50
RUN_STUMBLE_DR_FORCE_RANGE_N: tuple[float, float] = (10.0, 25.0)
RUN_STUMBLE_DR_TICKS_RANGE: tuple[int, int] = (2, 3)  # 40-60 ms at 50 Hz policy rate

GRAVITY_MPS2: float = 9.81
RUN_EMA_ALPHA: float = -math.expm1(-V3_POLICY_DT / 0.20)
RUN_STAND_MODE_CMD_IDX: int = 11 + V3_MODES.index("stand")
RUN_LOCO_MODE_CMD_IDX: int = 11 + V3_MODES.index("locomotion")

RUN_MULTI_TERRAIN_CATS: tuple[str, ...] = (
    "flat_micro",
    "slopes_multi",
    "rough_cobbles",
    "friction_compliance",
    "curbs_dropoffs",
    "stairs_varied",
    "gaps_trenches",
    "dynamic_perturb",
    "sensor_actuator_dr",
)

RUN_TILE_SPAWN_SPECS: dict[str, tuple[tuple[float, float, float, float, float, float], ...]] = {
    **LOCO_TILE_SPAWN_SPECS,
    "flat": (
        (-2.00, 0.00, FLOOR_Z_BASE, 0.0, 0.15, 0.15),
        (0.00, 0.00, FLOOR_Z_BASE, 0.0, math.pi, 0.25),
    ),
    "open_rough_flat": (
        (-6.00, 0.00, FLOOR_Z_BASE, 0.0, 0.20, 0.25),
        (0.00, 0.00, FLOOR_Z_BASE, 0.0, math.pi, 0.40),
        (0.00, -5.00, FLOOR_Z_BASE, 0.5 * math.pi, 0.20, 0.25),
    ),
}

RUN_TILE_SAFE_BOUNDS: dict[str, tuple[float, float, float, float]] = {
    **LOCO_TILE_SAFE_BOUNDS,
    "flat": (-2.80, 2.80, -2.80, 2.80),
    "open_rough_flat": (-11.00, 11.00, -11.00, 11.00),
}

# Pre-lip & mid-obstacle training spawns (sampled 50% on resets; RUN_TILE_SPAWN_SPECS[tile][0] stays 100% invariant!)
# Every row is real-MuJoCo verified (0 initial interpenetration, 0 void drops across light/heavy, flex/stand, jitter corners).
RUN_MID_OBSTACLE_SPAWN_SPECS: dict[str, tuple[tuple[float, float, float, float, float, float], ...]] = {
    "slopes_multi": (
        (0.05, 0.00, FLOOR_Z_BASE + 0.002, 0.0, 0.15, 0.04),
        (0.65, 0.00, FLOOR_Z_BASE + 0.185, 0.0, 0.12, 0.03),
        (1.05, 0.00, FLOOR_Z_BASE + 0.315, 0.0, 0.12, 0.03),
        (1.78, 0.00, FLOOR_Z_BASE + 0.392, 0.0, 0.15, 0.03),
        (2.30, 0.00, FLOOR_Z_BASE + 0.275, 0.0, 0.12, 0.03),
    ),
    "curbs_dropoffs": (
        (-0.08, 0.00, FLOOR_Z_BASE + 0.002, 0.0, 0.15, 0.04),
        (0.85, 0.00, FLOOR_Z_BASE + 0.122, 0.0, 0.15, 0.04),
        (1.78, 0.00, FLOOR_Z_BASE + 0.182, 0.0, 0.15, 0.04),
        (0.52, 0.00, FLOOR_Z_BASE + 0.122, math.pi, 0.15, 0.04),
    ),
    "gaps_trenches": (
        (-0.10, 0.00, FLOOR_Z_BASE + 0.002, 0.0, 0.15, 0.03),
        (0.68, 0.00, FLOOR_Z_BASE + 0.002, 0.0, 0.15, 0.03),
        (1.58, 0.00, FLOOR_Z_BASE + 0.002, 0.0, 0.15, 0.03),
        (1.48, 0.00, FLOOR_Z_BASE + 0.002, math.pi, 0.15, 0.03),
    ),
    "rough_cobbles": (
        (0.24, 0.00, FLOOR_Z_BASE + 0.095, 0.0, 0.35, 0.03),
        (0.55, 0.00, FLOOR_Z_BASE + 0.095, 0.0, 0.60, 0.04),
        (0.96, 0.00, FLOOR_Z_BASE + 0.095, 0.0, 0.60, 0.04),
        (0.48, 0.46, FLOOR_Z_BASE + 0.095, 0.0, 0.60, 0.04),
        (0.48, -0.46, FLOOR_Z_BASE + 0.095, 0.0, 0.60, 0.04),
    ),
    "stairs_varied": LOCO_MID_OBSTACLE_SPAWN_SPECS["stairs_varied"],
    "stepping_stones_beams": LOCO_MID_OBSTACLE_SPAWN_SPECS["stepping_stones_beams"],
}


def _finite(x: Tensor) -> Tensor:
    return x.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)


def _smoothstep(x: Tensor) -> Tensor:
    x = x.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


def _quat_yaw(quat: Tensor) -> Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))


def _euler_yaw_quat_wxyz(yaw: Tensor) -> Tensor:
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack((torch.cos(half), zeros, zeros, torch.sin(half)), dim=-1)


def _rotate_xy(vec: Tensor, angle: Tensor) -> Tensor:
    c, s = angle.cos(), angle.sin()
    x, y = vec.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y), dim=-1)


def _run_curriculum_cat_weights(level: float, categories: Sequence[str]) -> list[float]:
    """Smooth 4-stage multi-terrain run curriculum across V3's 12 canonical categories."""
    lv = min(1.0, max(0.0, float(level)))
    stage0 = {
        "flat_micro": 0.50,
        "friction_compliance": 0.28,
        "sensor_actuator_dr": 0.22,
    }
    stage1 = {
        "flat_micro": 0.30,
        "slopes_multi": 0.18,
        "rough_cobbles": 0.18,
        "friction_compliance": 0.14,
        "dynamic_perturb": 0.10,
        "sensor_actuator_dr": 0.10,
    }
    stage2 = {
        "flat_micro": 0.24,
        "slopes_multi": 0.13,
        "rough_cobbles": 0.13,
        "curbs_dropoffs": 0.13,
        "gaps_trenches": 0.09,
        "stairs_varied": 0.05,
        "friction_compliance": 0.10,
        "dynamic_perturb": 0.05,
        "sensor_actuator_dr": 0.08,
    }
    stage3 = {
        # Keep >= 40% smooth/Tier-0 allocation even at curr_level=1.0 so STOP_BRAKE & aerial SLIP stay sharp
        "flat_micro": 0.22,
        "slopes_multi": 0.13,
        "rough_cobbles": 0.13,
        "curbs_dropoffs": 0.12,
        "gaps_trenches": 0.11,
        "stairs_varied": 0.06,
        "friction_compliance": 0.10,
        "dynamic_perturb": 0.05,
        "sensor_actuator_dr": 0.08,
    }
    if lv < 0.25:
        t = lv / 0.25
        a, b = stage0, stage1
    elif lv < 0.60:
        t = (lv - 0.25) / 0.35
        a, b = stage1, stage2
    else:
        t = (lv - 0.60) / 0.40
        a, b = stage2, stage3
    raw = [(1.0 - t) * a.get(cat, 0.0) + t * b.get(cat, 0.0) for cat in categories]
    total = sum(raw)
    if total <= 0.0:
        return [1.0 / len(categories)] * len(categories)
    return [w / total for w in raw]


def mirror_run_actor_obs(obs: Tensor) -> Tensor:
    """Mirror (..., 458) V3 Run actor obs across XZ plane, flipping cyclic gait clock (loco & DECEL_CATCH)."""
    mirrored_static = mirror_v3_actor_obs(obs, flip_gait_clock=False)
    is_loco = obs[..., V3_COMMAND_SLICE.start + 12] > 0.5
    # Exact mathematical involution: |-sin| == |sin|, so DECEL_CATCH (cyclic clock in stand mode) flips while static (0,1) stays fixed
    has_cyclic_sin = obs[..., 60].abs() > 1e-4
    use_cyclic = is_loco | has_cyclic_sin
    if not bool(use_cyclic.any()):
        return mirrored_static
    mirrored_cyclic = mirror_v3_actor_obs(obs, flip_gait_clock=True)
    return torch.where(use_cyclic.unsqueeze(-1), mirrored_cyclic, mirrored_static)


def mirror_run_privileged_obs(priv: Tensor) -> Tensor:
    """Mirror (..., 229) V3 Run privileged obs across the XZ symmetry plane."""
    if priv.shape[-1] != RUN_PRIVILEGED_DIM:
        raise ValueError(f"Expected {RUN_PRIVILEGED_DIM}-D Run privileged obs, got {priv.shape[-1]}")
    prefix = priv.shape[:-1]
    vel_xyz_m = priv[..., 0:3] * priv.new_tensor((1.0, -1.0, 1.0))
    ema_vc_m = priv[..., 3:5] * priv.new_tensor((1.0, -1.0))
    heights = priv[..., 5:7]
    clear_m = torch.stack((priv[..., 8], priv[..., 7]), dim=-1)
    load_m = torch.stack((priv[..., 10], priv[..., 9]), dim=-1)
    slip_m = torch.stack((priv[..., 12], priv[..., 11]), dim=-1)
    yaw_sc_m = priv[..., 13:15] * priv.new_tensor((-1.0, 1.0))
    corner_dr = priv[..., 15:22]
    wrench_m = priv[..., 22:24] * priv.new_tensor((1.0, -1.0))
    flags_tiles = priv[..., 24:38]
    clean_scan_m = (
        priv[..., 38:225]
        .reshape(*prefix, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        .flip(-1)
        .reshape(*prefix, V3_HEIGHT_SCAN_DIM)
    )
    swing_m = torch.stack((priv[..., 226], priv[..., 225]), dim=-1)
    air_ema_m = torch.stack((priv[..., 228], priv[..., 227]), dim=-1)
    return torch.cat(
        (
            vel_xyz_m,
            ema_vc_m,
            heights,
            clear_m,
            load_m,
            slip_m,
            yaw_sc_m,
            corner_dr,
            wrench_m,
            flags_tiles,
            clean_scan_m,
            swing_m,
            air_ema_m,
        ),
        dim=-1,
    )


def run_symmetry_augment(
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
            data: dict[str, Tensor] = {"actor": mirror_run_actor_obs(obs["actor"])}
            if "teacher_actor" in obs.keys():
                data["teacher_actor"] = mirror_run_actor_obs(obs["teacher_actor"])
            if "privileged" in obs.keys():
                data["privileged"] = mirror_run_privileged_obs(obs["privileged"])
            mirror_td = TensorDict(data, batch_size=obs.batch_size, device=obs.device)
            out_obs = torch.cat([obs, mirror_td], dim=0)
        else:
            out_obs = torch.cat([obs, mirror_run_actor_obs(obs)], dim=0)
    if actions is not None:
        out_act = torch.cat([actions, mirror_v3_actions(actions)], dim=0)
    return out_obs, out_act


@dataclass(frozen=True)
class V3RunTaskConfig:
    """Configuration for V3 100 Hz multi-terrain dynamic bird-leg SLIP running."""

    phase_hz: float = RUN_PHASE_HZ
    action_gain: float = RUN_ACTION_GAIN
    knee_bend: float = RUN_KNEE_BEND
    episode_s: float = 12.0
    init_curr_level: float = 0.0
    override_curr_level: bool = False
    seed: int = 17

    # Episode structure: direct run->STOP_BRAKE, walk->run->STOP_BRAKE, sustained run, and 30% kinetic braking
    direct_stand_frac: float = 0.28
    walk_ramp_frac: float = 0.18
    sustained_run_frac: float = 0.24
    kinetic_brake_frac: float = RUN_KINETIC_BRAKE_FRAC
    acc_ramp_s: float = 1.2
    kb_acc_ramp_s: float = 0.65
    stop_hold_s: float = 3.5
    max_speed_m_s: float = 1.00

    # Swing-foot backward stumble impulse DR (10-25 N for 40-60 ms = 2-3 policy ticks)
    stumble_dr_enabled: bool = True
    stumble_dr_prob_per_tick: float = 0.012
    stumble_dr_force_range_n: tuple[float, float] = RUN_STUMBLE_DR_FORCE_RANGE_N
    stumble_dr_ticks_range: tuple[int, int] = RUN_STUMBLE_DR_TICKS_RANGE

    # Strict anti-race-walk & SLIP aerial flight thresholds (100 Hz = 10 ms substeps)
    min_run_gate_speed: float = 0.18
    min_flight_substeps: int = RUN_MIN_FLIGHT_SUBSTEPS  # 2 * 10 ms = 20 ms
    max_clean_flight_substeps: int = RUN_MAX_CLEAN_FLIGHT_SUBSTEPS
    min_flight_clearance_m: float = RUN_MIN_FLIGHT_CLEARANCE_M
    flight_force_threshold_n: float = RUN_FLIGHT_FORCE_THRESHOLD_N
    stance_force_threshold_n: float = RUN_STANCE_FORCE_THRESHOLD_N
    fail_penalty: float = RUN_FAIL_PENALTY
    course_completed_bonus: float = RUN_COURSE_COMPLETED_BONUS
    mid_obstacle_spawn_prob: float = RUN_MID_OBSTACLE_SPAWN_PROB

    # Normal-vs-rough softening factor (applied ONLY on genuinely rough non-stalled ground)
    rough_balance_soft_scale: float = 0.40
    # Track B.3: 4-lane parallel independent curriculum from Update 0 + clean teacher obs for DAgger
    parallel_lanes: bool = False
    include_teacher_obs: bool = False
    init_lane_levels: tuple[float, float, float, float] | None = None
    brake_polish: bool = False

    def __post_init__(self) -> None:
        if not 1.8 <= float(self.phase_hz) <= 2.2:
            raise ValueError(f"phase_hz={self.phase_hz} must lie in [1.8, 2.2] Hz")
        total = float(
            self.direct_stand_frac + self.walk_ramp_frac + self.sustained_run_frac + self.kinetic_brake_frac
        )
        if not math.isclose(total, 1.0, abs_tol=1e-5):
            raise ValueError(f"Episode mode fractions must sum to 1.0, got {total}")
        if int(self.min_flight_substeps) < 2:
            raise ValueError(f"min_flight_substeps must be >= 2 (20 ms at 100 Hz), got {self.min_flight_substeps}")
        if self.init_lane_levels is not None and len(self.init_lane_levels) != 4:
            raise ValueError(f"init_lane_levels must have length 4, got {len(self.init_lane_levels)}")


class V3RunTask:
    """Vectorized V3 100 Hz multi-terrain dynamic SLIP running task (458-D actor, 229-D privileged)."""

    def __init__(
        self,
        world: Any,
        cfg: V3RunTaskConfig | None = None,
        *,
        categories: Sequence[str] | None = None,
    ) -> None:
        self.world = world
        self.cfg = cfg or V3RunTaskConfig()
        self.dev = torch.device(world.device)
        self.num_envs = int(world.num_envs)
        self.episode_ticks = max(50, round(float(self.cfg.episode_s) / V3_POLICY_DT))
        self.phase_hz = float(self.cfg.phase_hz)
        self.curr_level = min(1.0, max(0.0, float(self.cfg.init_curr_level)))
        self.progress = 0.0
        self.fail_penalty: float = (
            float(self.cfg.fail_penalty)
            if ((not bool(self.cfg.parallel_lanes)) or float(self.cfg.fail_penalty) != RUN_FAIL_PENALTY)
            else RUN_PARALLEL_FAIL_PENALTY
        )
        self.obstacle_fail_penalty: float = (
            -35.0
            if (bool(self.cfg.parallel_lanes) and float(self.cfg.fail_penalty) == RUN_FAIL_PENALTY)
            else self.fail_penalty
        )
        self.course_completed_bonus: float = (
            60.0
            if (bool(self.cfg.parallel_lanes) and float(self.cfg.course_completed_bonus) == RUN_COURSE_COMPLETED_BONUS)
            else float(self.cfg.course_completed_bonus)
        )
        self.rng = torch.Generator(device=self.dev).manual_seed(int(self.cfg.seed))

        spec = world.spec
        self.spec = spec
        self.actions = V3UnifiedTargets(
            spec,
            action_gain=float(self.cfg.action_gain),
            knee_bend=float(self.cfg.knee_bend),
            scale=V3_UNIFIED_SCALE,
        ).to(self.dev)
        self.neutral = self.actions.neutral
        self.center = self.actions.center
        self.encoded_center = self.actions.encode(self.center)
        self.hard_lo = self.actions.hard_lo
        self.hard_hi = self.actions.hard_hi
        self.qadr = torch.as_tensor(spec.qpos_adr, dtype=torch.long, device=self.dev)
        self.vadr = torch.as_tensor(spec.qvel_adr, dtype=torch.long, device=self.dev)
        self.spec_kp = torch.as_tensor(spec.kp, dtype=torch.float32, device=self.dev)
        self.spec_kd = torch.as_tensor(spec.kd, dtype=torch.float32, device=self.dev)
        self.knee_idx = torch.tensor([9, 15], dtype=torch.long, device=self.dev)
        self.ar_idx = torch.tensor([11, 17], dtype=torch.long, device=self.dev)
        self.leg_idx = torch.arange(6, V3_N_JOINTS, dtype=torch.long, device=self.dev)

        flex_c = resting_center(spec, float(self.cfg.knee_bend))
        light_q = torch.tensor(preserve_footprint(spec, "light", flex_c), dtype=torch.float32, device=self.dev)
        heavy_q = torch.tensor(preserve_footprint(spec, "heavy", flex_c), dtype=torch.float32, device=self.dev)
        self.flex_qpos_by_mass = torch.stack((light_q, heavy_q), dim=0)
        stand_q = torch.as_tensor(spec.stand, dtype=torch.float32, device=self.dev)
        self.stand_qpos = stand_q

        light_mass = float(contract("light")["mass_budget"]["total_mass_kg"])
        heavy_mass = float(contract("heavy")["mass_budget"]["total_mass_kg"])
        self.env_mass_id = world.env_mass_id.to(self.dev).long()
        self.env_corner_id = world.env_corner_id.to(self.dev).long()
        masses_t = torch.where(
            self.env_mass_id == 1,
            torch.full((self.num_envs,), heavy_mass, dtype=torch.float32, device=self.dev),
            torch.full((self.num_envs,), light_mass, dtype=torch.float32, device=self.dev),
        )
        self.weight = masses_t * GRAVITY_MPS2

        # Active arena tiles mapped cleanly to V3_TERRAIN_CATEGORIES (+ optional open_rough_flat & R3 graded tiles)
        tile_names = [t.tile_id for t in world.layout.tiles]
        if categories is not None:
            self.active_categories: tuple[str, ...] = tuple(categories)
        elif all(c in tile_names for c in V3_TERRAIN_CATEGORIES):
            extra_cats: list[str] = []
            if "open_rough_flat" in tile_names:
                extra_cats.append("open_rough_flat")
            if bool(self.cfg.parallel_lanes):
                for gc in V3_GRADED_TRAINING_TILES:
                    if gc in tile_names:
                        extra_cats.append(gc)
            self.active_categories = tuple(V3_TERRAIN_CATEGORIES) + tuple(extra_cats)
        else:
            self.active_categories = tuple(tile_names)

        n_cats = len(self.active_categories)
        self.sole_local_pts = torch.tensor(SOLE_FOOTPRINT_LOCAL_XYZ, dtype=torch.float32, device=self.dev)
        self.cat_to_world_tile = torch.tensor(
            [tile_names.index(c) if c in tile_names else 0 for c in self.active_categories],
            dtype=torch.long,
            device=self.dev,
        )
        self.cat_to_lane = torch.tensor(
            [int(RUN_CAT_TO_LANE.get(c, 0)) for c in self.active_categories],
            dtype=torch.long,
            device=self.dev,
        )
        self.lane_cat_indices: list[list[int]] = []
        for lane_cats in RUN_LANE_CATEGORIES:
            ids = [self.active_categories.index(c) for c in lane_cats if c in self.active_categories]
            if not ids:
                ids = [0]
            self.lane_cat_indices.append(ids)
        self.cat_center_xy = torch.tensor(
            [
                world.layout.tile_by_id[c].center_xy if c in world.layout.tile_by_id else (0.0, 0.0)
                for c in self.active_categories
            ],
            dtype=torch.float32,
            device=self.dev,
        )
        self.cat_bounds = torch.tensor(
            [RUN_TILE_SAFE_BOUNDS.get(c, (-2.6, 2.6, -2.6, 2.6)) for c in self.active_categories],
            dtype=torch.float32,
            device=self.dev,
        )
        self.cat_spawns: list[Tensor] = [
            torch.tensor(
                RUN_TILE_SPAWN_SPECS.get(c, ((0.0, 0.0, FLOOR_Z_BASE, 0.0, 0.25, 0.10),)),
                dtype=torch.float32,
                device=self.dev,
            )
            for c in self.active_categories
        ]
        self.cat_mid_spawns: list[Tensor | None] = [
            torch.tensor(RUN_MID_OBSTACLE_SPAWN_SPECS[c], dtype=torch.float32, device=self.dev)
            if c in RUN_MID_OBSTACLE_SPAWN_SPECS
            else None
            for c in self.active_categories
        ]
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
        self.is_rough_cat = torch.tensor(
            [c in ("rough_cobbles", "slopes_multi", "slopes_graded") for c in self.active_categories],
            dtype=torch.bool,
            device=self.dev,
        )
        self.slopes_multi_cat_idx = self.active_categories.index("slopes_multi") if "slopes_multi" in self.active_categories else -1
        self.slopes_graded_cat_idx = self.active_categories.index("slopes_graded") if "slopes_graded" in self.active_categories else -1
        self.stairs_varied_cat_idx = self.active_categories.index("stairs_varied") if "stairs_varied" in self.active_categories else -1
        self.stairs_graded_cat_idx = self.active_categories.index("stairs_graded") if "stairs_graded" in self.active_categories else -1
        self.curbs_dropoffs_cat_idx = self.active_categories.index("curbs_dropoffs") if "curbs_dropoffs" in self.active_categories else -1
        self.gaps_graded_cat_idx = self.active_categories.index("gaps_graded") if "gaps_graded" in self.active_categories else -1
        self.gaps_trenches_cat_idx = self.active_categories.index("gaps_trenches") if "gaps_trenches" in self.active_categories else -1
        self.rough_cobbles_cat_idx = self.active_categories.index("rough_cobbles") if "rough_cobbles" in self.active_categories else -1
        self.is_perturb_cat = torch.tensor(
            [c == "dynamic_perturb" for c in self.active_categories],
            dtype=torch.bool,
            device=self.dev,
        )
        self.is_tier0_cat = torch.tensor(
            [
                c in ("flat_micro", "friction_compliance", "sensor_actuator_dr", "flat", "open_rough_flat")
                for c in self.active_categories
            ],
            dtype=torch.bool,
            device=self.dev,
        )
        self.tier0_vx_ema: float = 0.0
        self.tier0_up85_ema: float = 0.0
        self.tier0_flight_ema: float = 0.0
        self.tier0_substep_flight_ema: float = 0.0
        self.rough_surv_ema: float = 0.0
        self.rough_comp_ema: float = 0.0
        self.rough_done_seen: bool = False
        _canon_fallback = {
            "open_rough_flat": "flat_micro",
            "slopes_graded": "slopes_multi",
            "stairs_graded": "stairs_varied",
            "gaps_graded": "gaps_trenches",
        }
        self.cat_to_canonical_idx = torch.tensor(
            [
                V3_TERRAIN_CATEGORIES.index(c)
                if c in V3_TERRAIN_CATEGORIES
                else V3_TERRAIN_CATEGORIES.index(_canon_fallback.get(c, "flat_micro"))
                for c in self.active_categories
            ],
            dtype=torch.long,
            device=self.dev,
        )
        self.cat_ema = torch.full((n_cats,), 0.5, dtype=torch.float32, device=self.dev)

        n = self.num_envs
        self.age = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.env_cat_id = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.env_lane_id = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.lane_ema = torch.zeros(4, dtype=torch.float32, device=self.dev)
        if self.cfg.init_lane_levels is not None:
            self.lane_level = torch.tensor(
                [min(1.0, max(0.0, float(x))) for x in self.cfg.init_lane_levels],
                dtype=torch.float32,
                device=self.dev,
            )
            if bool(self.cfg.parallel_lanes):
                self.curr_level = float(self.lane_level.mean().item())
        else:
            self.lane_level = torch.full((4,), float(self.curr_level), dtype=torch.float32, device=self.dev)
        self.shallow_gap_depth = torch.full((n,), -1.0, dtype=torch.float32, device=self.dev)
        self.lane_ep_dur_ema = torch.full(
            (4,), float(self.episode_ticks) * V3_POLICY_DT, dtype=torch.float32, device=self.dev
        )
        self.lane_ep_done_count = torch.zeros(4, dtype=torch.long, device=self.dev)
        self.last_dz_dx = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.last_ahead_max_z = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.last_sole_affordance = torch.ones((n, 2), dtype=torch.float32, device=self.dev)
        self.episode_mode = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.seg_stage = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.seg_elapsed = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.seg_ticks_left = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.bucket = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.seg_from_rest = torch.zeros(n, dtype=torch.bool, device=self.dev)

        self.request = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        self.command = torch.zeros((n, V3_COMMAND_DIM), dtype=torch.float32, device=self.dev)
        self.clock = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)
        self.phase = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.desired_yaw = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.lane_target_yaw = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.lane_side_offset = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.yaw_pulse_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)

        self.history = torch.zeros((n, V3_HISTORY, V3_FRAME_DIM), dtype=torch.float32, device=self.dev)
        self.extero_valid = torch.ones((n, 1), dtype=torch.float32, device=self.dev)
        self.actor_scan = torch.zeros((n, V3_HEIGHT_SCAN_DIM), dtype=torch.float32, device=self.dev)

        self.previous = self.encoded_center.expand(n, -1).clone()
        self.last_target = self.center.expand(n, -1).clone()
        self.prev_target = self.center.expand(n, -1).clone()

        self.prev_com = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        self.init_com_z = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.prev_floor_z = torch.full((n,), FLOOR_Z_BASE, dtype=torch.float32, device=self.dev)
        self.inst_vel_course = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)
        self.ema_vel_course = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)
        self.inst_vel_body = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        self.ema_ang_body = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        self.prev_foot_xy = torch.zeros((n, 2, 2), dtype=torch.float32, device=self.dev)
        self.stop_anchor_xy = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)
        self.spawn_xy = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)
        self.spawn_dir = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)
        self.spawn_dir[:, 0] = 1.0

        # Bilateral aerial flight + opposite-foot landing state machine (100 Hz)
        self.air_substeps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.peak_air_substeps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.both_off_substeps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.both_off_had_clr = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.double_gap_substeps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.in_transfer = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.transfer_fragmented = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.last_stance_side = torch.full((n,), -1, dtype=torch.long, device=self.dev)
        self.single_substeps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.single_side = torch.full((n,), -1, dtype=torch.long, device=self.dev)
        self.single_peak_fz = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.stance_seconds = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)
        self.clean_streak = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.flight_ema = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.air_l_ema = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.air_r_ema = torch.zeros(n, dtype=torch.float32, device=self.dev)

        # SLIP mid-stance compression-then-extension anti-vaulting state
        self.stance_active_side = torch.full((n,), -1, dtype=torch.long, device=self.dev)
        self.stance_tick_count = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.stance_trough_tick = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.stance_peak_tick = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.stance_z_start = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.stance_z_min = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.stance_z_max = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.stance_z_last = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.stance_comz_start = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.stance_knee_start = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.stance_comp_done = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.slip_l_ema = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.slip_r_ema = torch.zeros(n, dtype=torch.float32, device=self.dev)

        self.stop_settled_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.stop_settled_anchored = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.peak_run_vx = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.hb_streak = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.last_rough_balance_mask = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.last_sole_pitch = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)
        self.last_foot_void = torch.zeros((n, 2), dtype=torch.bool, device=self.dev)
        self.stumble_ticks_left = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.stumble_foot_side = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.stumble_force_xy = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)

        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev), stagger_phase=True)

    def set_progress(self, frac: float) -> None:
        self.progress = min(1.0, max(0.0, float(frac)))

    def _current_blind_mask(self) -> Tensor:
        if hasattr(self.world, "worlds"):
            return torch.cat([sub.sensor_dr.env_blind for sub in self.world.worlds], dim=0)
        if hasattr(self.world, "sensor_dr"):
            return self.world.sensor_dr.env_blind
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)

    def _apply_shallow_gap_dr(self, scan: Tensor, extero_valid: Tensor) -> Tensor:
        """Clamp deep void rays (<-0.85 m) to sampled shallow-trench depth U[-0.65, -0.40] for perceptive gap envs."""
        active = (self.shallow_gap_depth > -0.85) & (extero_valid[:, 0] > 0.5)
        if not bool(active.any()):
            return scan
        d_col = self.shallow_gap_depth[:, None].expand_as(scan)
        clamped = torch.where(scan < -0.85, d_col, scan)
        return torch.where(active[:, None], clamped, scan)

    def _local_ground_and_foot_state(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute torso ground Z, exact toe/heel sole clearance above local floor, and ahead step/gap."""
        w = self.world
        grid = w.raw_height_scan.view(self.num_envs, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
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

        if hasattr(w, "compute_sole_clearance"):
            sole = w.compute_sole_clearance(use_height_scan=False)
            foot_clear = sole["min_clear"].to(device=self.dev, dtype=torch.float32).clamp(-0.04, 0.35)
            self.last_sole_pitch.copy_(sole["sole_pitch_rad"].to(device=self.dev, dtype=torch.float32))
            self.last_foot_void.copy_(~(sole["toe_valid"].to(self.dev) | sole["heel_valid"].to(self.dev)))
        elif hasattr(w, "foot_body_pos") and hasattr(w, "foot_rot"):
            sole = compute_sole_toe_heel_clearance(
                w.foot_body_pos,
                w.foot_rot,
                raw_height_scan=w.raw_height_scan,
                root_pos=w.qpos[:, :3],
                root_quat=w.qpos[:, 3:7],
                fallback_floor_z=floor_z,
            )
            foot_clear = sole["min_clear"].to(device=self.dev, dtype=torch.float32).clamp(-0.04, 0.35)
            self.last_sole_pitch.copy_(sole["sole_pitch_rad"].to(device=self.dev, dtype=torch.float32))
            self.last_foot_void.copy_(~(sole["toe_valid"].to(self.dev) | sole["heel_valid"].to(self.dev)))
        else:
            fwd = w.torso_rot[:, :2, 0]
            fwd = fwd / torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
            diff_xy = w.foot_pos[:, :, :2] - w.qpos[:, None, :2]
            fx = diff_xy[:, :, 0] * fwd[:, None, 0] + diff_xy[:, :, 1] * fwd[:, None, 1]
            fy = -diff_xy[:, :, 0] * fwd[:, None, 1] + diff_xy[:, :, 1] * fwd[:, None, 0]
            ix = torch.round((fx - V3_HEIGHT_SCAN_X_MIN) / V3_HEIGHT_SCAN_STEP_M).long().clamp(0, V3_HEIGHT_SCAN_NX - 1)
            iy = torch.round((fy - V3_HEIGHT_SCAN_Y_MIN) / V3_HEIGHT_SCAN_STEP_M).long().clamp(0, V3_HEIGHT_SCAN_NY - 1)
            env_idx = torch.arange(self.num_envs, device=self.dev).unsqueeze(1).expand(-1, 2)
            foot_scan_rel = grid[env_idx, ix, iy]
            foot_void = foot_scan_rel <= -0.95
            foot_ground_z = torch.where(~foot_void, w.qpos[:, 2:3] + foot_scan_rel, floor_z[:, None])
            foot_clear = ((w.foot_pos[:, :, 2] - 0.020) - foot_ground_z).clamp(-0.04, 0.35)
            self.last_sole_pitch.zero_()
            self.last_foot_void.copy_(foot_void)

        ahead = grid[:, 5:11, 2:9]
        ahead_max_rel = ahead.amax(dim=(1, 2))
        ahead_step = (ahead_max_rel - rel_ground).clamp(0.0, 0.35)
        ahead_gap = (rel_ground - ahead.amin(dim=(1, 2))).clamp(0.0, 1.0)
        self.last_ahead_max_z.copy_(w.qpos[:, 2] + ahead_max_rel)

        # Longitudinal slope dz/dx along center strip y in [-0.20, +0.20] (j=3..7)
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
        self.last_dz_dx.copy_(torch.where(dz_local.abs() >= dz_ahead.abs(), dz_local, dz_ahead).clamp(-0.8, 0.8))

        # SOLE 6-point flat foothold affordance for tread / far-gap-lip landings
        fwd_s = w.torso_rot[:, :2, 0]
        fwd_s = fwd_s / torch.linalg.norm(fwd_s, dim=-1, keepdim=True).clamp_min(1e-6)
        if hasattr(w, "foot_body_pos") and hasattr(w, "foot_rot"):
            pts_w = w.foot_body_pos[:, :, None, :] + torch.einsum("nfij,kj->nfki", w.foot_rot, self.sole_local_pts)
        else:
            lx_p = self.sole_local_pts[:, 0]
            ly_p = self.sole_local_pts[:, 1]
            wx_off = fwd_s[:, None, None, 0] * lx_p[None, None, :] - fwd_s[:, None, None, 1] * ly_p[None, None, :]
            wy_off = fwd_s[:, None, None, 1] * lx_p[None, None, :] + fwd_s[:, None, None, 0] * ly_p[None, None, :]
            pts_w = w.foot_pos[:, :, None, :] + torch.stack((wx_off, wy_off, torch.zeros_like(wx_off)), dim=-1)
        d_xy = pts_w[..., :2] - w.qpos[:, None, None, :2]
        pfx = d_xy[..., 0] * fwd_s[:, None, None, 0] + d_xy[..., 1] * fwd_s[:, None, None, 1]
        pfy = -d_xy[..., 0] * fwd_s[:, None, None, 1] + d_xy[..., 1] * fwd_s[:, None, None, 0]
        pix = torch.round((pfx - V3_HEIGHT_SCAN_X_MIN) / V3_HEIGHT_SCAN_STEP_M).long().clamp(0, V3_HEIGHT_SCAN_NX - 1)
        piy = torch.round((pfy - V3_HEIGHT_SCAN_Y_MIN) / V3_HEIGHT_SCAN_STEP_M).long().clamp(0, V3_HEIGHT_SCAN_NY - 1)
        e_idx = torch.arange(self.num_envs, device=self.dev)[:, None, None].expand(-1, 2, 6)
        pt_scan = grid[e_idx, pix, piy]
        pt_valid = pt_scan > -0.90
        valid_frac = pt_valid.float().mean(dim=-1)
        pt_hi = torch.where(pt_valid, pt_scan, torch.full_like(pt_scan, -1e3)).amax(dim=-1)
        pt_lo = torch.where(pt_valid, pt_scan, torch.full_like(pt_scan, 1e3)).amin(dim=-1)
        flat_span = torch.where(pt_valid.any(dim=-1), (pt_hi - pt_lo).clamp(0.0, 0.50), torch.full_like(valid_frac, 0.50))
        self.last_sole_affordance.copy_((valid_frac * torch.exp(-(flat_span / 0.045) ** 2)).clamp(0.0, 1.0))

        return floor_z, foot_clear, ahead_step, ahead_gap

    def _write_foot_stumble_wrenches(self, force_lr_xy: Tensor) -> None:
        """Apply (or zero) per-foot world-frame horizontal stumble impulse [N, 2, 2] without disturbing torso wrench."""
        w = self.world
        if hasattr(w, "worlds"):
            offset = 0
            for sub in w.worlds:
                n_sub = int(sub.num_envs)
                sl = slice(offset, offset + n_sub)
                offset += n_sub
                if hasattr(sub, "xfrc_applied") and hasattr(sub, "left_foot_body") and hasattr(sub, "right_foot_body"):
                    lb, rb = int(sub.left_foot_body), int(sub.right_foot_body)
                    f_sub = force_lr_xy[sl].to(sub.device, dtype=torch.float32)
                    if sub.device.type == "cuda" and hasattr(sub, "compute_stream"):
                        caller = torch.cuda.current_stream(sub.device)
                        sub.compute_stream.wait_stream(caller)
                        with torch.cuda.stream(sub.compute_stream):
                            sub.xfrc_applied[:, lb, :2] = f_sub[:, 0]
                            sub.xfrc_applied[:, lb, 2] = 0.0
                            sub.xfrc_applied[:, rb, :2] = f_sub[:, 1]
                            sub.xfrc_applied[:, rb, 2] = 0.0
                        caller.wait_stream(sub.compute_stream)
                    else:
                        sub.xfrc_applied[:, lb, :2] = f_sub[:, 0]
                        sub.xfrc_applied[:, lb, 2] = 0.0
                        sub.xfrc_applied[:, rb, :2] = f_sub[:, 1]
                        sub.xfrc_applied[:, rb, 2] = 0.0
        elif hasattr(w, "xfrc_applied") and hasattr(w, "left_foot_body") and hasattr(w, "right_foot_body"):
            lb, rb = int(w.left_foot_body), int(w.right_foot_body)
            if w.xfrc_applied.shape[1] > max(lb, rb):
                f_t = force_lr_xy.to(w.xfrc_applied.device, dtype=torch.float32)
                w.xfrc_applied[:, lb, :2] = f_t[:, 0]
                w.xfrc_applied[:, lb, 2] = 0.0
                w.xfrc_applied[:, rb, :2] = f_t[:, 1]
                w.xfrc_applied[:, rb, 2] = 0.0

    def _apply_swing_stumble_dr(self) -> None:
        """Randomly inject 10-25 N backward impulse for 40-60 ms (2-3 ticks) onto the swing foot during running."""
        if not bool(self.cfg.stumble_dr_enabled):
            return
        w = self.world
        is_run = self.bucket >= 2
        fz_last = torch.maximum(_finite(w.foot_load_sub[:, -1]), _finite(w.foot_normal_sub[:, -1]))
        f_thr = float(self.cfg.flight_force_threshold_n)
        l_swing = fz_last[:, 0] <= f_thr
        r_swing = fz_last[:, 1] <= f_thr
        single_swing = l_swing ^ r_swing

        eligible = is_run & (self.age >= 25) & (self.stumble_ticks_left == 0) & single_swing
        if bool(eligible.any()):
            u = torch.rand((self.num_envs, 3), dtype=torch.float32, device=self.dev, generator=self.rng)
            trig = eligible & (u[:, 0] < float(self.cfg.stumble_dr_prob_per_tick))
            if bool(trig.any()):
                f_lo, f_hi = float(self.cfg.stumble_dr_force_range_n[0]), float(self.cfg.stumble_dr_force_range_n[1])
                t_lo, t_hi = int(self.cfg.stumble_dr_ticks_range[0]), int(self.cfg.stumble_dr_ticks_range[1])
                mag = f_lo + (f_hi - f_lo) * u[:, 1]
                dur = torch.randint(t_lo, t_hi + 1, (self.num_envs,), device=self.dev, generator=self.rng)
                fwd = w.torso_rot[:, :2, 0]
                fwd = fwd / torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
                bwd_xy = -fwd * mag[:, None]
                side = torch.where(r_swing, 1, 0)
                self.stumble_ticks_left = torch.where(trig, dur, self.stumble_ticks_left)
                self.stumble_foot_side = torch.where(trig, side, self.stumble_foot_side)
                self.stumble_force_xy = torch.where(trig[:, None], bwd_xy, self.stumble_force_xy)

        active = self.stumble_ticks_left > 0
        force_lr = torch.zeros((self.num_envs, 2, 2), dtype=torch.float32, device=self.dev)
        if bool(active.any()):
            l_act = active & (self.stumble_foot_side == 0)
            r_act = active & (self.stumble_foot_side == 1)
            force_lr[:, 0] = torch.where(l_act[:, None], self.stumble_force_xy, force_lr[:, 0])
            force_lr[:, 1] = torch.where(r_act[:, None], self.stumble_force_xy, force_lr[:, 1])
            self.stumble_ticks_left = (self.stumble_ticks_left - 1).clamp_min(0)
        self._write_foot_stumble_wrenches(force_lr)

    def _sample_run_speed(self, count: int) -> tuple[Tensor, Tensor]:
        """Curriculum over V2 RUN_SPEED_LEVELS [0.55, 0.70, 0.80, 0.90, 1.00] m/s."""
        p = self.progress
        if p < 0.20:
            probs = [0.35, 0.45, 0.20, 0.0, 0.0]
        elif p < 0.45:
            probs = [0.15, 0.40, 0.35, 0.10, 0.0]
        elif p < 0.75:
            probs = [0.08, 0.32, 0.34, 0.18, 0.08]
        else:
            probs = [0.05, 0.28, 0.30, 0.21, 0.16]
        if self.cfg.max_speed_m_s < 0.99:
            for i, spd in enumerate(RUN_SPEED_LEVELS[2:]):
                if spd > self.cfg.max_speed_m_s + 1e-6:
                    probs[min(i - 1, 2)] += probs[i]
                    probs[i] = 0.0
        probs_t = torch.tensor(probs, dtype=torch.float32, device=self.dev)
        rel_idx = torch.multinomial(probs_t, count, replacement=True, generator=self.rng)
        bucket = 2 + rel_idx
        speeds_t = torch.tensor(RUN_SPEED_LEVELS, dtype=torch.float32, device=self.dev)
        return speeds_t[bucket], bucket

    def _configure_segment(self, indices: Tensor, *, stage: int) -> None:
        m = int(indices.numel())
        if m == 0:
            return
        draw = torch.rand((m, 5), dtype=torch.float32, device=self.dev, generator=self.rng)
        modes = self.episode_mode[indices]
        self.seg_stage[indices] = int(stage)
        self.seg_elapsed[indices] = 0
        self.stop_settled_ticks[indices] = 0
        if int(stage) == 0:
            self.peak_run_vx[indices] = 0.0

        is_m0 = modes == 0
        is_m1 = modes == 1
        is_m2 = modes == 2
        is_m3 = modes == 3  # Kinetic braking (30%): 1.40-2.10 s across 0.35-0.95 m/s + turning arcs -> two-phase STOP_BRAKE
        is_stop = (is_m0 & (stage == 1)) | (is_m1 & (stage == 2)) | (is_m3 & (stage == 1))
        is_walk = is_m1 & (stage == 0)

        run_spd, run_bucket = self._sample_run_speed(m)
        kb_spd = (0.55 + 0.45 * draw[:, 4]) if bool(self.cfg.brake_polish) else (0.35 + 0.60 * draw[:, 4])
        kb_bucket = torch.where(
            kb_spd >= 0.85,
            5,
            torch.where(kb_spd >= 0.65, 4, torch.where(kb_spd >= 0.50, 3, 2)),
        )
        run_spd = torch.where(is_m3, kb_spd, run_spd)
        run_bucket = torch.where(is_m3, kb_bucket, run_bucket)
        cat_sel = self.env_cat_id[indices]
        is_disc = self.is_discrete_cat[cat_sel]
        if bool(self.cfg.parallel_lanes):
            lane_sel = self.env_lane_id[indices]
            lane_lv = self.lane_level[lane_sel]
            # Per-lane top speed scaling: full max on Lane 0; Lane 2 (stairs) starts at 0.72 m/s (-> 0.92 m/s)
            # so real sprint/jog stairs (0.60-0.85 m/s) are never OOD; Lanes 1/3 scale 0.40 -> 0.85 m/s.
            lane_cap = torch.where(
                lane_sel == 0,
                torch.full_like(run_spd, float(self.cfg.max_speed_m_s)),
                torch.where(
                    lane_sel == 2,
                    0.72 + 0.20 * lane_lv,
                    0.40 + 0.45 * lane_lv,
                ),
            )
            run_spd = torch.minimum(run_spd, lane_cap)
        else:
            # Slightly moderate top speed on stairs/gaps/curbs so dynamic aerial/brisk traversal stays safe
            run_spd = torch.where(is_disc, run_spd.clamp_max(0.80), run_spd)
        vx = torch.where(is_stop, 0.0, torch.where(is_walk, 0.40, run_spd))
        bucket = torch.where(is_stop, 0, torch.where(is_walk, 1, run_bucket))

        yaw_sign = torch.where(draw[:, 0] < 0.5, -1.0, 1.0)
        yaw_on_m2 = is_m2 & (draw[:, 1] < 0.25) & (~self.is_lane_cat[cat_sel])
        yaw_on_m3 = is_m3 & (stage == 0) & (draw[:, 1] < 0.35) & (~self.is_lane_cat[cat_sel])
        wz = torch.where(
            yaw_on_m3,
            yaw_sign * (0.12 + 0.28 * draw[:, 2]),
            torch.where(yaw_on_m2, yaw_sign * (0.10 + 0.15 * draw[:, 2]), 0.0),
        )
        self.yaw_pulse_ticks[indices] = ((0.8 + 0.6 * draw[:, 2]) / V3_POLICY_DT).round().long()

        walk_dur = 1.2 + 0.8 * draw[:, 3]
        if bool(self.cfg.brake_polish):
            kb_dur = 1.20 + 0.90 * draw[:, 3]
            m0_dur = 1.20 + 1.00 * draw[:, 3]
        else:
            kb_dur = 1.40 + 0.70 * draw[:, 3]
            m0_dur = 2.5 + 2.5 * draw[:, 3]
        run_dur = torch.where(is_m3, kb_dur, torch.where(is_m2, 8.0 + 4.0 * draw[:, 3], m0_dur))
        dur_s = torch.where(is_stop, float(self.cfg.stop_hold_s), torch.where(is_walk, walk_dur, run_dur))
        self.seg_ticks_left[indices] = (dur_s / V3_POLICY_DT).round().long()

        self.bucket[indices] = bucket
        self.request[indices] = torch.stack((vx, torch.zeros_like(vx), wz), dim=1)
        self.seg_from_rest[indices] = (is_m0 & (stage == 0)) | is_walk | (is_m3 & (stage == 0))
        self.desired_yaw[indices] = _finite(_quat_yaw(self.world.qpos[indices, 3:7]))
        self.stop_anchor_xy[indices] = _finite(self.world.torso_com[indices, :2])
        self.stop_settled_anchored[indices] = False

    def _refresh_command(self, mask: Tensor | None = None) -> None:
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.dev)
        if not bool(mask.any()):
            return
        idx = mask.nonzero().flatten()

        w = self.world
        local_xy = w.torso_com[:, :2] - self.cat_center_xy[self.env_cat_id]
        cur_yaw = _finite(_quat_yaw(w.qpos[:, 3:7]))
        is_lane = self.is_lane_cat[self.env_cat_id]
        y_err = local_xy[:, 1] - self.lane_side_offset
        desired_lane_yaw = self.lane_target_yaw - (1.0 * y_err).clamp(-0.25, 0.25) * torch.cos(self.lane_target_yaw)
        yaw_diff = torch.atan2(torch.sin(desired_lane_yaw - cur_yaw), torch.cos(desired_lane_yaw - cur_yaw))
        lane_vyaw = (1.4 * yaw_diff).clamp(-0.25, 0.25)

        tick = self.seg_elapsed - round(1.5 / V3_POLICY_DT)
        pulse = torch.where(tick < self.yaw_pulse_ticks, 1.0, -1.0)
        use_pulse = (self.episode_mode == 2) & (tick >= 0) & (tick < 2 * self.yaw_pulse_ticks)
        use_kb_arc = (self.episode_mode == 3) & (self.bucket >= 2)
        req_wz = torch.where(use_kb_arc, self.request[:, 2], torch.where(use_pulse, self.request[:, 2] * pulse, 0.0))

        is_stop = self.bucket == 0
        eff_wz = torch.where(is_stop, torch.zeros_like(req_wz), torch.where(is_lane, lane_vyaw, req_wz))

        cmd = torch.zeros((int(idx.numel()), V3_COMMAND_DIM), dtype=torch.float32, device=self.dev)
        cmd[:, 0] = self.request[idx, 0]
        cmd[:, 1] = 0.0
        cmd[:, 2] = eff_wz[idx]
        cmd[:, 3] = RUN_NOMINAL_COM_H
        # Quiet upper body + strictly quiet beak (cmd[4:10] == 0.0, cmd[10] == 0.0)
        stand_f = is_stop[idx].float()
        cmd[:, RUN_STAND_MODE_CMD_IDX] = stand_f
        cmd[:, RUN_LOCO_MODE_CMD_IDX] = 1.0 - stand_f
        self.command[idx] = cmd

        # Two-phase braking clock: keep cyclic 1.85 Hz during running & DECEL_CATCH (speed > 0.15 m/s OR seg_elapsed < 35);
        # switch to static V3_NON_CYCLIC_CLOCK (0, 1) ONLY once settled in STAND_SETTLE.
        speed_xy_now = torch.linalg.norm(_finite(w.qvel[:, :2]), dim=1)
        in_stand_settle = is_stop & (speed_xy_now <= RUN_DECEL_SPEED_THRESH_MPS) & (self.seg_elapsed >= RUN_DECEL_MIN_TICKS)
        loco_clk = torch.stack((torch.sin(self.phase[idx]), torch.cos(self.phase[idx])), dim=-1)
        stat_clk = self.clock.new_tensor(V3_NON_CYCLIC_CLOCK).expand(int(idx.numel()), 2)
        self.clock[idx] = torch.where(in_stand_settle[idx, None], stat_clk, loco_clk)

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
        return _finite(
            make_v3_observation(
                self.history,
                self.command,
                extero_valid=self.extero_valid,
                height_scan=self.actor_scan,
            )
        )

    def observe(self) -> TensorDict:
        w = self.world
        floor_z, foot_clear, _, _ = self._local_ground_and_foot_state()
        rel_com_z = (w.torso_com[:, 2] - floor_z)[:, None]
        foot_supp = torch.maximum(w.foot_load_sub.mean(dim=1), w.foot_normal_sub.mean(dim=1))
        foot_load_norm = (foot_supp / self.weight[:, None].clamp_min(1.0)).clamp(0.0, 3.0)
        foot_vel_xy = torch.linalg.norm(w.foot_pos[:, :, :2] - self.prev_foot_xy, dim=-1) / V3_POLICY_DT
        foot_slip = torch.where(foot_supp > 5.0, foot_vel_xy, torch.zeros_like(foot_vel_xy)).clamp(0.0, 2.5)

        yaw_err = _finite(_quat_yaw(w.qpos[:, 3:7]) - self.desired_yaw)
        yaw_sc = torch.stack((yaw_err.sin(), yaw_err.cos()), dim=-1)
        corner_oh = torch.nn.functional.one_hot(self.env_corner_id.clamp(0, 3), num_classes=4).float()
        kp_mean = (
            w.env_kp_scale.mean(dim=-1, keepdim=True)
            if hasattr(w, "env_kp_scale")
            else torch.ones((self.num_envs, 1), dtype=torch.float32, device=self.dev)
        )
        dr_scales = torch.cat((kp_mean, w.env_friction_scale[:, None], w.env_damping_scale[:, None]), dim=-1)
        if hasattr(w, "worlds"):
            wrench_xy = torch.cat([sub.xfrc_applied[:, sub.torso_id, :2] for sub in w.worlds], dim=0) / 50.0
        elif hasattr(w, "xfrc_applied") and hasattr(w, "torso_id"):
            wrench_xy = w.xfrc_applied[:, w.torso_id, :2] / 50.0
        else:
            wrench_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.dev)

        lvl_col = (
            self.lane_level[self.env_lane_id].unsqueeze(-1)
            if bool(self.cfg.parallel_lanes)
            else torch.full((self.num_envs, 1), self.curr_level, dtype=torch.float32, device=self.dev)
        )
        rough_col = self.last_rough_balance_mask.float()[:, None]
        tile_oh = torch.nn.functional.one_hot(
            self.cat_to_canonical_idx[self.env_cat_id].clamp(0, len(V3_TERRAIN_CATEGORIES) - 1),
            num_classes=len(V3_TERRAIN_CATEGORIES),
        ).float()

        sin_ph = torch.sin(self.phase)
        w_r = ((sin_ph - 0.15) / 0.25).clamp(0.0, 1.0)
        w_l = ((-sin_ph - 0.15) / 0.25).clamp(0.0, 1.0)
        desired_swing = torch.where(
            (self.bucket == 0)[:, None],
            torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.dev),
            torch.stack((w_l, w_r), dim=-1),
        )
        air_ema_lr = torch.stack((self.air_l_ema, self.air_r_ema), dim=-1)

        priv = _finite(
            torch.cat(
                (
                    self.inst_vel_body,
                    self.ema_vel_course,
                    floor_z[:, None],
                    rel_com_z,
                    foot_clear,
                    foot_load_norm,
                    foot_slip,
                    yaw_sc,
                    corner_oh,
                    dr_scales,
                    wrench_xy,
                    lvl_col,
                    rough_col,
                    tile_oh,
                    w.raw_height_scan,
                    desired_swing,
                    air_ema_lr,
                ),
                dim=-1,
            )
        )
        td_data: dict[str, Tensor] = {"actor": self.actor_obs(), "privileged": priv}
        if bool(self.cfg.include_teacher_obs):
            td_data["teacher_actor"] = _finite(
                make_v3_observation(
                    self.history,
                    self.command,
                    extero_valid=torch.ones_like(self.extero_valid),
                    height_scan=w.raw_height_scan,
                )
            )
        return TensorDict(td_data, batch_size=[self.num_envs])

    def _run_category_sampling_probs(self) -> Tensor:
        if bool(self.cfg.parallel_lanes):
            probs = torch.zeros(len(self.active_categories), dtype=torch.float32, device=self.dev)
            lane_probs = RUN_BRAKE_POLISH_LANE_PROBS if bool(self.cfg.brake_polish) else RUN_LANE_PROBS
            for li, lane_w in enumerate(lane_probs):
                ids = self.lane_cat_indices[li]
                if li == 0 and bool(self.cfg.brake_polish):
                    # Prioritize long-runway open_rough_flat + flat_micro so sprint->STOP_BRAKE episodes never clip tile bounds
                    l0_map = {
                        "open_rough_flat": 0.60,
                        "flat_micro": 0.20,
                        "friction_compliance": 0.10,
                        "sensor_actuator_dr": 0.10,
                    }
                    raw_w = [float(l0_map.get(self.active_categories[cid], 0.10)) for cid in ids]
                    s_w = sum(raw_w)
                    for cid, rw in zip(ids, raw_w, strict=True):
                        probs[cid] += float(lane_w) * (rw / max(1e-6, s_w))
                elif li == 1 and self.slopes_graded_cat_idx >= 0 and self.slopes_graded_cat_idx in ids:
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
                        w_canon = 0.15 + 0.45 * ((lv2 - 0.50) / 0.50)
                        probs[self.stairs_graded_cat_idx] += float(lane_w) * (1.0 - w_canon)
                        raw_w = [
                            (0.55 - 0.10 * lv2) if self.active_categories[cid] == "curbs_dropoffs" else (0.45 + 0.10 * lv2)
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
                                raw_w.append(0.60 - 0.15 * lv3)
                            elif cname == "gaps_trenches":
                                raw_w.append(0.40 + 0.15 * lv3)
                            else:
                                raw_w.append(0.05)
                        s_w = sum(raw_w)
                        for cid, rw in zip(canon_ids, raw_w, strict=True):
                            probs[cid] += float(lane_w) * w_canon * (rw / s_w)
                elif li == 3:
                    lv3 = float(self.lane_level[3].item())
                    raw_w = []
                    for cid in ids:
                        cname = self.active_categories[cid]
                        if cname == "rough_cobbles":
                            raw_w.append(0.60 - 0.15 * lv3)
                        elif cname == "gaps_trenches":
                            raw_w.append(0.40 + 0.15 * lv3)
                        else:
                            raw_w.append(0.05)
                    s_w = sum(raw_w)
                    for cid, rw in zip(ids, raw_w, strict=True):
                        probs[cid] += float(lane_w) * (rw / s_w)
                elif li == 2 and len(ids) == 2:
                    lv2 = float(self.lane_level[2].item())
                    for cid in ids:
                        cname = self.active_categories[cid]
                        w_sub = (0.55 - 0.10 * lv2) if cname == "curbs_dropoffs" else (0.45 + 0.10 * lv2)
                        probs[cid] += float(lane_w) * w_sub
                else:
                    per_c = float(lane_w) / max(1, len(ids))
                    for cid in ids:
                        probs[cid] += per_c
            return probs / probs.sum().clamp_min(1e-6)
        return torch.tensor(
            _run_curriculum_cat_weights(self.curr_level, self.active_categories),
            dtype=torch.float32,
            device=self.dev,
        )

    @torch.no_grad()
    def reset(self, mask: Tensor, *, stagger_phase: bool = False) -> None:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.dev)
        if not bool(mask.any()):
            return
        idx = mask.nonzero().flatten()
        m = int(idx.numel())
        draw = torch.rand((m, 8), dtype=torch.float32, device=self.dev, generator=self.rng)

        cat_probs = self._run_category_sampling_probs()
        cat_sel = torch.multinomial(cat_probs, m, replacement=True, generator=self.rng)

        m0 = self.cfg.direct_stand_frac
        m1 = m0 + self.cfg.walk_ramp_frac
        m2 = m1 + self.cfg.sustained_run_frac
        ep_mode = torch.where(
            draw[:, 0] < m0,
            0,
            torch.where(draw[:, 0] < m1, 1, torch.where(draw[:, 0] < m2, 2, 3)),
        )
        if bool(self.cfg.brake_polish):
            # 75% of Lane 0 episodes run sprint -> mode="stand" STOP_BRAKE (45% kinetic_brake + 30% direct_stand)
            is_lane0_rst = self.cat_to_lane[cat_sel] == 0
            u_bp = draw[:, 6]
            bp_mode = torch.where(
                u_bp < 0.45,
                3,
                torch.where(u_bp < 0.75, 0, torch.where(u_bp < 0.90, 1, 2)),
            )
            ep_mode = torch.where(is_lane0_rst, bp_mode, ep_mode)
        self.episode_mode[idx] = ep_mode
        # Eliminate start_stop stand-farming: 0% of episodes start in STOP_BRAKE (earned ONLY after running!)
        start_stop = torch.zeros_like(ep_mode, dtype=torch.bool)

        masses_sel = self.env_mass_id[idx]
        use_flex = (draw[:, 2] < 0.65) | start_stop
        q_new = torch.where(use_flex[:, None], self.flex_qpos_by_mass[masses_sel], self.stand_qpos.expand(m, -1)).clone()
        base_z_sel = q_new[:, 2].clone()
        v_new = torch.zeros((m, self.world.qvel.shape[1]), dtype=torch.float32, device=self.dev)
        yaws = torch.zeros(m, dtype=torch.float32, device=self.dev)
        side_off = torch.zeros(m, dtype=torch.float32, device=self.dev)

        for ci in range(len(self.active_categories)):
            cm = cat_sel == ci
            k = int(cm.sum().item())
            if k == 0:
                continue
            sp = self.cat_spawns[ci]
            mid_sp = self.cat_mid_spawns[ci]
            cname = self.active_categories[ci]
            is_graded_ci = cname in V3_GRADED_TRAINING_TILES
            if bool(self.cfg.parallel_lanes):
                lv_lane = float(self.lane_level[int(self.cat_to_lane[ci].item())].item())
                # Strictly zero mid-obstacle spawns when lv_lane < 0.25, ramping 0.15 -> 0.45 above 0.25
                mid_prob = 0.0 if lv_lane < 0.25 else (0.15 + 0.30 * ((lv_lane - 0.25) / 0.75))
                if is_graded_ci:
                    sub_p = torch.tensor(_graded_sublane_probs(lv_lane), dtype=torch.float32, device=self.dev)
                    pick = torch.multinomial(sub_p, k, replacement=True, generator=self.rng)
                    rows = sp[pick]
                    if cname == "gaps_graded":
                        # 50% long-approach U[-0.95, -0.45] + 50% close U[-0.35, -0.16] on extended [-1.50, 0.00] apron
                        rows = rows.clone()
                        u_app = torch.rand(k, device=self.dev, generator=self.rng)
                        u_lx = torch.rand(k, device=self.dev, generator=self.rng)
                        rows[:, 0] = torch.where(u_app < 0.50, -0.95 + 0.50 * u_lx, -0.35 + 0.19 * u_lx)
                        rows[:, 5] = 0.03
                elif cname == "gaps_trenches":
                    max_sp = 1 if lv_lane < 0.35 else (2 if lv_lane < 0.70 else sp.shape[0])
                    pick = torch.randint(0, min(max_sp, sp.shape[0]), (k,), device=self.dev, generator=self.rng)
                    rows = sp[pick].clone()
                    entry0 = pick == 0
                    u_app = torch.rand(k, device=self.dev, generator=self.rng)
                    u_lx = torch.rand(k, device=self.dev, generator=self.rng)
                    entry0_lx = torch.where(u_app < 0.50, -0.65 + 0.25 * u_lx, -0.35 + 0.19 * u_lx)
                    rows[:, 0] = torch.where(entry0, entry0_lx, rows[:, 0])
                    rows[:, 5] = torch.where(entry0, torch.full_like(rows[:, 5], 0.03), rows[:, 5])
                    if mid_sp is not None and mid_prob > 0.0:
                        max_msp = 1 if lv_lane < 0.35 else (2 if lv_lane < 0.70 else mid_sp.shape[0])
                        use_mid = torch.rand(k, device=self.dev, generator=self.rng) < mid_prob
                        mid_pick = torch.randint(0, min(max_msp, mid_sp.shape[0]), (k,), device=self.dev, generator=self.rng)
                        rows = torch.where(use_mid[:, None], mid_sp[mid_pick], rows)
                elif cname in ("stairs_varied", "curbs_dropoffs"):
                    max_sp = 1 if lv_lane < 0.45 else sp.shape[0]
                    pick = torch.randint(0, min(max_sp, sp.shape[0]), (k,), device=self.dev, generator=self.rng)
                    rows = sp[pick].clone()
                    entry0 = pick == 0
                    lx_close = -0.12 if cname == "stairs_varied" else -0.10
                    rows[:, 0] = torch.where(entry0, torch.full_like(rows[:, 0], lx_close), rows[:, 0])
                    rows[:, 5] = torch.where(entry0, torch.full_like(rows[:, 5], 0.04), rows[:, 5])
                    if mid_sp is not None and mid_prob > 0.0:
                        max_msp = 2 if lv_lane < 0.40 else mid_sp.shape[0]
                        use_mid = torch.rand(k, device=self.dev, generator=self.rng) < mid_prob
                        mid_pick = torch.randint(0, min(max_msp, mid_sp.shape[0]), (k,), device=self.dev, generator=self.rng)
                        rows = torch.where(use_mid[:, None], mid_sp[mid_pick], rows)
                elif cname == "slopes_multi":
                    pick = torch.randint(0, sp.shape[0], (k,), device=self.dev, generator=self.rng)
                    rows = sp[pick].clone()
                    entry0 = pick == 0
                    rows[:, 0] = torch.where(entry0, torch.full_like(rows[:, 0], -0.12), rows[:, 0])
                    rows[:, 5] = torch.where(entry0, torch.full_like(rows[:, 5], 0.04), rows[:, 5])
                    if mid_sp is not None and mid_prob > 0.0:
                        max_msp = 2 if lv_lane < 0.35 else mid_sp.shape[0]
                        use_mid = torch.rand(k, device=self.dev, generator=self.rng) < mid_prob
                        mid_pick = torch.randint(0, min(max_msp, mid_sp.shape[0]), (k,), device=self.dev, generator=self.rng)
                        rows = torch.where(use_mid[:, None], mid_sp[mid_pick], rows)
                else:
                    pick = torch.randint(0, sp.shape[0], (k,), device=self.dev, generator=self.rng)
                    rows = sp[pick]
                    if cname == "flat_micro" and bool(self.cfg.brake_polish):
                        # Align flat_micro spawns along +X from -0.55 m (2.70 m straight runway) for full STOP_BRAKE settle
                        rows = rows.clone()
                        rows[:, 0] = -0.55
                        rows[:, 1] = 0.0
                        rows[:, 3] = 0.0
                        rows[:, 4] = 0.15
                        rows[:, 5] = 0.08
                    if mid_sp is not None and float(self.cfg.mid_obstacle_spawn_prob) > 0.0 and mid_prob > 0.0:
                        use_mid = torch.rand(k, device=self.dev, generator=self.rng) < mid_prob
                        mid_pick = torch.randint(0, mid_sp.shape[0], (k,), device=self.dev, generator=self.rng)
                        rows = torch.where(use_mid[:, None], mid_sp[mid_pick], rows)
            else:
                pick = torch.randint(0, sp.shape[0], (k,), device=self.dev, generator=self.rng)
                rows = sp[pick]
                if mid_sp is not None and float(self.cfg.mid_obstacle_spawn_prob) > 0.0:
                    use_mid = torch.rand(k, device=self.dev, generator=self.rng) < float(self.cfg.mid_obstacle_spawn_prob)
                    mid_pick = torch.randint(0, mid_sp.shape[0], (k,), device=self.dev, generator=self.rng)
                    rows = torch.where(use_mid[:, None], mid_sp[mid_pick], rows)
            jx = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * rows[:, 5]
            jy_scale = 0.5 * rows[:, 5] if is_graded_ci else rows[:, 5]
            jy = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * jy_scale
            jyaw = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * rows[:, 4]
            cx, cy = self.cat_center_xy[ci, 0], self.cat_center_xy[ci, 1]
            q_new[cm, 0] = cx + rows[:, 0] + jx
            q_new[cm, 1] = cy + rows[:, 1] + jy
            q_new[cm, 2] = rows[:, 2] + q_new[cm, 2]
            yaw_k = rows[:, 3] + jyaw
            q_new[cm, 3:7] = _euler_yaw_quat_wxyz(yaw_k)
            yaws[cm] = rows[:, 3]
            side_off[cm] = rows[:, 1]

        # Gentle forward launch on smooth-tile kinetic braking episodes so they reach 0.75-0.90 m/s before ~1.2 s STOP_BRAKE
        yaw_actual = _quat_yaw(q_new[:, 3:7])
        kb_smooth_launch = (ep_mode == 3) & self.is_tier0_cat[cat_sel]
        v_kick = torch.where(kb_smooth_launch, 0.25 + 0.20 * draw[:, 3], 0.0)
        v_new[:, 0] = v_kick * yaw_actual.cos()
        v_new[:, 1] = v_kick * yaw_actual.sin()

        poses = self.world.qpos.clone()
        vels = self.world.qvel.clone()
        poses[idx] = q_new
        vels[idx] = v_new
        tile_ids_all = torch.zeros(self.num_envs, dtype=torch.int32, device=self.dev)
        tile_ids_all[idx] = self.cat_to_world_tile[cat_sel].to(torch.int32)
        self.world.reset(mask, poses, vels, tile_ids=tile_ids_all)

        self.age[idx] = 0
        self.env_cat_id[idx] = cat_sel
        self.env_lane_id[idx] = self.cat_to_lane[cat_sel]
        self.lane_target_yaw[idx] = yaws
        self.lane_side_offset[idx] = side_off
        self.spawn_xy[idx] = _finite(self.world.torso_com[idx, :2])
        self.spawn_dir[idx] = torch.stack((yaws.cos(), yaws.sin()), dim=-1)
        if stagger_phase:
            self.phase[idx] = math.tau * draw[:, 4]
        else:
            self.phase[idx] = torch.where(
                draw[:, 4] < 0.35,
                torch.zeros(m, device=self.dev),
                torch.where(draw[:, 4] < 0.70, torch.full((m,), math.pi, device=self.dev), math.tau * draw[:, 5]),
            )

        init_tgt = torch.where(use_flex[:, None], self.center.expand(m, -1), self.neutral.expand(m, -1))
        self.last_target[idx] = init_tgt
        self.prev_target[idx] = init_tgt
        self.previous[idx] = self.actions.encode(init_tgt)

        self.prev_com[idx] = _finite(self.world.torso_com[idx])
        self.init_com_z[idx] = _finite(self.world.torso_com[idx, 2])
        self.prev_floor_z[idx] = q_new[:, 2] - base_z_sel
        init_vc = torch.stack((v_kick, torch.zeros_like(v_kick)), dim=1)
        self.inst_vel_course[idx] = init_vc
        self.ema_vel_course[idx] = init_vc
        self.inst_vel_body[idx] = 0.0
        self.inst_vel_body[idx, 0] = v_kick
        self.ema_ang_body[idx] = 0.0
        self.prev_foot_xy[idx] = self.world.foot_pos[idx, :, :2]

        self.air_substeps[idx] = 0
        self.peak_air_substeps[idx] = 0
        self.both_off_substeps[idx] = 0
        self.both_off_had_clr[idx] = False
        self.double_gap_substeps[idx] = 0
        self.in_transfer[idx] = False
        self.transfer_fragmented[idx] = False
        self.last_stance_side[idx] = -1
        self.single_substeps[idx] = 0
        self.single_side[idx] = -1
        self.single_peak_fz[idx] = 0.0
        self.stance_seconds[idx] = 0.0
        self.clean_streak[idx] = 0
        self.flight_ema[idx] = 0.0
        self.air_l_ema[idx] = 0.0
        self.air_r_ema[idx] = 0.0

        self.stance_active_side[idx] = -1
        self.stance_tick_count[idx] = 0
        self.stance_trough_tick[idx] = 0
        self.stance_peak_tick[idx] = 0
        self.stance_z_start[idx] = 0.0
        self.stance_z_min[idx] = 0.0
        self.stance_z_max[idx] = 0.0
        self.stance_z_last[idx] = 0.0
        self.stance_comz_start[idx] = 0.0
        self.stance_knee_start[idx] = 0.0
        self.stance_comp_done[idx] = False
        self.slip_l_ema[idx] = 0.0
        self.slip_r_ema[idx] = 0.0
        self.stop_settled_ticks[idx] = 0
        self.stop_settled_anchored[idx] = False
        self.peak_run_vx[idx] = 0.0
        self.hb_streak[idx] = 0
        self.last_rough_balance_mask[idx] = False
        self.stumble_ticks_left[idx] = 0
        self.stumble_force_xy[idx] = 0.0

        if bool(self.cfg.parallel_lanes):
            is_gap_env = (cat_sel == self.gaps_graded_cat_idx) | (cat_sel == self.gaps_trenches_cat_idx)
            use_shallow = is_gap_env & (torch.rand(m, device=self.dev, generator=self.rng) < 0.30)
            shallow_d = -0.65 + 0.25 * torch.rand(m, device=self.dev, generator=self.rng)
            self.shallow_gap_depth[idx] = torch.where(use_shallow, shallow_d, torch.full_like(shallow_d, -1.0))
        else:
            self.shallow_gap_depth[idx] = -1.0

        blind = self._current_blind_mask()
        valid_now = (~blind).float().unsqueeze(-1)
        scan_now = torch.where(valid_now > 0.5, self.world.raw_height_scan, torch.zeros_like(self.world.raw_height_scan))
        scan_now = self._apply_shallow_gap_dr(scan_now, valid_now)
        self.extero_valid[idx] = valid_now[idx]
        self.actor_scan[idx] = scan_now[idx]

        stop_idx = idx[start_stop]
        run_idx = idx[~start_stop]
        if len(run_idx):
            self._configure_segment(run_idx, stage=0)
        if len(stop_idx):
            self._configure_segment(stop_idx, stage=1)
        self._refresh_command(mask)
        frames = self._frame()
        self.history[idx] = frames[idx, None]

    @torch.no_grad()
    def step(self, raw: Tensor):
        w = self.world
        invalid_action = ~raw.isfinite().all(dim=1)
        target = self.actions(_finite(raw), self.actor_obs()).detach()
        target_delta = target - self.last_target
        target_acc = target - 2.0 * self.last_target + self.prev_target
        self.prev_target.copy_(self.last_target)
        self.last_target.copy_(target)

        self._apply_swing_stumble_dr()
        extero_valid, actor_scan = w.step(target, apply_sensor_dr=True, apply_dynamic_perturb=True, clear_wrench=False)
        self.extero_valid.copy_(extero_valid)
        self.actor_scan.copy_(self._apply_shallow_gap_dr(actor_scan, extero_valid))
        self.previous.copy_(self.actions.encode(target))

        # Ground, clearance, velocity & heading state
        floor_z, foot_clear, ahead_step, ahead_gap = self._local_ground_and_foot_state()
        delta_floor_z = (floor_z - self.prev_floor_z).nan_to_num()
        self.prev_floor_z.copy_(floor_z)
        com_now = _finite(w.torso_com)
        com_h = com_now[:, 2] - floor_z
        vel_world = (com_now - self.prev_com) / V3_POLICY_DT
        com_vz = vel_world[:, 2]
        self.prev_com.copy_(com_now)

        vel_course = _rotate_xy(vel_world[:, :2], -self.desired_yaw)
        self.inst_vel_course.copy_(_finite(vel_course))
        self.ema_vel_course.lerp_(self.inst_vel_course, RUN_EMA_ALPHA)
        vel_body = body_vector(w.qpos[:, 3:7], vel_world)
        self.inst_vel_body.copy_(_finite(vel_body))
        ang_body = _finite(w.qvel[:, 3:6])
        self.ema_ang_body.lerp_(ang_body, RUN_EMA_ALPHA)

        is_stop = self.bucket == 0
        is_walk = self.bucket == 1
        is_run = self.bucket >= 2
        is_moving = ~is_stop
        speed_xy_now = torch.linalg.norm(_finite(w.qvel[:, :2]), dim=1)
        in_decel_catch = is_stop & ((speed_xy_now > RUN_DECEL_SPEED_THRESH_MPS) | (self.seg_elapsed < RUN_DECEL_MIN_TICKS))
        in_stand_settle = is_stop & (~in_decel_catch)

        cmd_wz = self.command[:, 2]
        self.desired_yaw.add_(V3_POLICY_DT * cmd_wz)
        # Keep cyclic gait clock advancing during running AND DECEL_CATCH; freeze ONLY in STAND_SETTLE
        self.phase = torch.where(
            in_stand_settle,
            self.phase,
            (self.phase + math.tau * self.phase_hz * V3_POLICY_DT).remainder(math.tau),
        )

        # Safety & termination checks
        up_cos = _finite(w.torso_rot[:, 2, 2])
        sin_tilt = (w.torso_rot[:, 2, 0].square() + w.torso_rot[:, 2, 1].square()).clamp_min(0.0).sqrt()
        hb_fault = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        for s in range(w.head_bill_force_sub.shape[1]):
            hb_bad = w.head_bill_force_sub[:, s] >= 5.0
            self.hb_streak = torch.where(hb_bad, self.hb_streak + 1, 0)
            hb_fault |= self.hb_streak >= 5

        q_j = _finite(w.qpos[:, self.qadr])
        qd = _finite(w.qvel[:, self.vadr])
        ex_j = torch.maximum(self.hard_lo[None, :] - q_j, q_j - self.hard_hi[None, :])
        rom = torch.maximum(ex_j.amax(dim=1), _finite(w.rom_excess_sub.amax(dim=1))).clamp_min(0.0)
        self_pen = _finite(w.self_pen_sub.amin(dim=1))
        other_f = _finite(w.other_force_sub.amax(dim=1))

        local_xy = com_now[:, :2] - self.cat_center_xy[self.env_cat_id]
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
            | invalid_action
            | (~w.qpos.isfinite().all(dim=1))
            | (~w.qvel.isfinite().all(dim=1))
        )
        # Normal-vs-rough balance distinction + Terrain-Gated Adaptive Phase Release (Track B.3/R3)
        # Flat/smooth ground (~obstacle_active & ~rough_balance_mask) keeps 100% strict 1.85 Hz aerial SLIP + RUN_DECEL!
        is_disc_now = self.is_discrete_cat[self.env_cat_id]
        is_rough_now = self.is_rough_cat[self.env_cat_id]
        is_pert_now = self.is_perturb_cat[self.env_cat_id]
        dz_dx = self.last_dz_dx
        obstacle_active = (ahead_step > 0.03) | (ahead_gap > 0.08) | (dz_dx.abs() > 0.10) | is_disc_now
        rough_balance_mask = (
            is_disc_now
            | is_rough_now
            | is_pert_now
            | (ahead_step > 0.03)
            | (ahead_gap > 0.12)
            | (up_cos < 0.92)
            | (w.torso_rot[:, 2, 0].abs() > 0.15)
        )
        self.last_rough_balance_mask.copy_(rough_balance_mask)

        foot_safe_com_h = com_now[:, 2] - torch.minimum(floor_z, w.foot_pos[:, :, 2].mean(dim=1) - 0.020)
        eff_com_h = torch.where(obstacle_active, foot_safe_com_h, com_h)
        com_h_min = torch.where(
            obstacle_active,
            torch.full_like(eff_com_h, 0.10),
            torch.where(
                self.env_lane_id != 0,
                torch.full_like(eff_com_h, 0.16),
                torch.full_like(eff_com_h, 0.20),
            ),
        )
        fallen = (up_cos < 0.70) | (eff_com_h < com_h_min) | (w.qpos[:, 2] < -0.45)
        course_completed = out_of_tile & (~fallen) & (~nonfinite)
        forward_disp = ((com_now[:, :2] - self.spawn_xy) * self.spawn_dir).sum(dim=-1)
        forward_course_completed = course_completed & (forward_disp >= 0.45)
        failed = nonfinite | fallen | (hb_fault & (self.age >= 15))
        healthy = ~failed

        # ------------------------------------------------------------------
        # Substep bilateral flight (>= 2 x 10ms = 20ms, >= 5mm clearance) state machine
        # ------------------------------------------------------------------
        fz_all = torch.maximum(_finite(w.foot_load_sub), _finite(w.foot_normal_sub))
        f_thr = float(self.cfg.flight_force_threshold_n)
        c_thr = float(self.cfg.min_flight_clearance_m)
        min_flt = int(self.cfg.min_flight_substeps)
        max_flt = int(self.cfg.max_clean_flight_substeps)
        flight_posture_ok = (eff_com_h >= 0.255) & (up_cos >= 0.86)

        flight_sub_reward = torch.zeros(self.num_envs, device=self.dev)
        flight_td_pos = torch.zeros(self.num_envs, device=self.dev)
        flight_td_pen = torch.zeros(self.num_envs, device=self.dev)
        clean_20ms_events = torch.zeros(self.num_envs, device=self.dev)
        opp_td_events = torch.zeros(self.num_envs, device=self.dev)
        same_td_events = torch.zeros(self.num_envs, device=self.dev)
        bilat_air_substeps = torch.zeros(self.num_envs, device=self.dev)
        double_supp_substeps = torch.zeros(self.num_envs, device=self.dev)
        stance_firm_substeps = torch.zeros(self.num_envs, device=self.dev)
        micro_drop_events = torch.zeros(self.num_envs, device=self.dev)

        n_sub = int(fz_all.shape[1])
        for s in range(n_sub):
            fz = fz_all[:, s]
            left_on = fz[:, 0] > f_thr
            right_on = fz[:, 1] > f_thr
            both_off = (~left_on) & (~right_on)
            clr_both_above = (foot_clear[:, 0] > c_thr) & (foot_clear[:, 1] > c_thr)
            # On s=0, if the robot ended the previous tick >5mm airborne (air_substeps>=1) and both feet remain
            # unloaded before landing on s=1, s=0 is genuinely airborne even though post-s1 clearance is now <= 5mm.
            bilat_air = both_off & (clr_both_above | (self.air_substeps >= 1)) if s == 0 else (both_off & clr_both_above)
            left_only = left_on & (~right_on)
            right_only = right_on & (~left_on)
            both_on = left_on & right_on
            bilat_air_substeps += bilat_air.float()
            double_supp_substeps += both_on.float()

            prev_both_off = self.both_off_substeps
            prev_both_off_clr = self.both_off_had_clr
            # Gate micro_drop strictly to genuine clearance blips (foot_clear > c_thr), ignoring 1-substep ground rocker blips
            micro_drop_s = (
                is_run
                & (self.last_stance_side >= 0)
                & (~both_off)
                & prev_both_off_clr
                & (prev_both_off >= 1)
                & (prev_both_off < min_flt)
            )
            micro_drop_events += micro_drop_s.float()
            if bool(micro_drop_s.any()):
                self.clean_streak.masked_fill_(micro_drop_s, 0)
            self.both_off_substeps = torch.where(both_off, prev_both_off + 1, 0)
            self.both_off_had_clr = torch.where(both_off, prev_both_off_clr | clr_both_above, False)

            zero_air_opp_switch = (
                (self.last_stance_side >= 0)
                & (self.peak_air_substeps == 0)
                & (self.in_transfer | ((self.single_side >= 0) & (self.last_stance_side == self.single_side)))
                & (((self.last_stance_side == 0) & right_only) | ((self.last_stance_side == 1) & left_only))
            )
            td_now = (self.in_transfer & (left_on | right_on)) | zero_air_opp_switch
            if bool(td_now.any()):
                landed_opp = ((self.last_stance_side == 0) & right_only) | (
                    (self.last_stance_side == 1) & left_only
                )
                opp_ok = td_now & landed_opp
                # Only penalize same-foot bad_td on genuine airborne / multi-substep unloaded hops (NOT 1-substep rocker blips)
                genuine_hop_or_unloaded = (self.peak_air_substeps >= 1) | (prev_both_off >= 2)
                bad_td = td_now & (~landed_opp) & genuine_hop_or_unloaded
                clean_20ms = (
                    opp_ok
                    & (~self.transfer_fragmented)
                    & (self.peak_air_substeps >= min_flt)
                    & (self.peak_air_substeps <= max_flt)
                    & flight_posture_ok
                )
                clean_20ms_events += clean_20ms.float()
                opp_td_events += opp_ok.float()
                same_td_events += bad_td.float()

                self.clean_streak = torch.where(
                    opp_ok | bad_td,
                    torch.where(clean_20ms, (self.clean_streak + 1).clamp_max(16), 0),
                    self.clean_streak,
                )
                from_l = (opp_ok | bad_td) & (self.last_stance_side == 0)
                from_r = (opp_ok | bad_td) & (self.last_stance_side == 1)
                self.air_l_ema = torch.where(from_l, self.air_l_ema + 0.20 * (clean_20ms.float() - self.air_l_ema), self.air_l_ema)
                self.air_r_ema = torch.where(from_r, self.air_r_ema + 0.20 * (clean_20ms.float() - self.air_r_ema), self.air_r_ema)

                streak_bon = 0.45 * ((self.clean_streak - 2).clamp(0, 6).float() / 6.0)
                td_clean_rew = torch.where(self.clean_streak >= 2, 2.05 + streak_bon, 0.45)
                flight_td_pos += torch.where(
                    clean_20ms,
                    td_clean_rew * (self.peak_air_substeps.float() / float(min_flt)).clamp(0.95, 1.15),
                    0.0,
                )
                short_air_pen = torch.where(
                    self.transfer_fragmented | (self.peak_air_substeps == 0),
                    1.40,
                    torch.where(self.peak_air_substeps < min_flt, 0.65, 0.85),
                )
                flight_td_pen += torch.where(opp_ok & (~clean_20ms), short_air_pen, 0.0)
                flight_td_pen += torch.where(bad_td, 3.60, 0.0)

                self.in_transfer.masked_fill_(td_now, False)
                self.peak_air_substeps.masked_fill_(td_now, 0)
                self.double_gap_substeps.masked_fill_(td_now, 0)
                self.transfer_fragmented.masked_fill_(td_now, False)

            cur_side = torch.where(left_only, 0, torch.where(right_only, 1, -1))
            # 1-substep non-airborne heel-to-toe rocker contact blip stays in the current stance without entering transfer
            rocker_grace = both_off & (~bilat_air) & (self.both_off_substeps == 1) & (self.single_side >= 0)
            same_single = ((cur_side >= 0) & (cur_side == self.single_side)) | rocker_grace
            new_single = (cur_side >= 0) & (~same_single)
            cur_fz = torch.where(cur_side == 0, fz[:, 0], fz[:, 1])

            exited_confirmed = (
                (self.single_side >= 0)
                & (~same_single)
                & (self.last_stance_side == self.single_side)
                & (~zero_air_opp_switch)
            )
            if bool(exited_confirmed.any()):
                self.in_transfer = torch.where(exited_confirmed, True, self.in_transfer)
                self.peak_air_substeps = torch.where(exited_confirmed, 0, self.peak_air_substeps)
                self.double_gap_substeps = torch.where(exited_confirmed, 0, self.double_gap_substeps)
                self.transfer_fragmented = torch.where(exited_confirmed, False, self.transfer_fragmented)

            self.single_substeps = torch.where(
                rocker_grace,
                self.single_substeps,
                torch.where(same_single, self.single_substeps + 1, torch.where(new_single, 1, 0)),
            )
            self.single_peak_fz = torch.where(
                rocker_grace,
                self.single_peak_fz,
                torch.where(
                    same_single,
                    torch.maximum(self.single_peak_fz, cur_fz),
                    torch.where(new_single, cur_fz, 0.0),
                ),
            )
            self.single_side = torch.where(
                rocker_grace,
                self.single_side,
                torch.where(cur_side >= 0, cur_side, -1),
            )
            confirmed = (self.single_substeps >= 2) & (self.single_peak_fz > 0.35 * self.weight)
            self.last_stance_side = torch.where(confirmed, self.single_side, self.last_stance_side)

            gap_both = both_on & self.in_transfer & (self.peak_air_substeps == 0)
            self.double_gap_substeps = torch.where(gap_both, self.double_gap_substeps + 1, self.double_gap_substeps)
            self.transfer_fragmented |= gap_both & (self.double_gap_substeps >= 2)
            frag_restart = bilat_air & self.in_transfer & (self.peak_air_substeps > 0) & (self.air_substeps == 0)
            self.transfer_fragmented |= frag_restart
            self.air_substeps = torch.where(bilat_air, self.air_substeps + 1, 0)
            self.peak_air_substeps = torch.maximum(self.peak_air_substeps, self.air_substeps * bilat_air.long())

            bilat_air_sym_now = (self.air_l_ema * self.air_r_ema).sqrt().clamp(0.0, 1.0)
            sym_scale = 0.25 + 0.75 * (bilat_air_sym_now / 0.45).clamp(0.0, 1.0)
            alt_in_flight = self.in_transfer & (self.last_stance_side >= 0) & (~self.transfer_fragmented) & flight_posture_ok
            both_unloaded = (~left_on) & (~right_on) & alt_in_flight
            flight_sub_reward += torch.where(
                both_unloaded,
                0.14 * (foot_clear.amin(dim=1) / 0.008).clamp(0.0, 1.0),
                0.0,
            )
            clr_margin = ((foot_clear.amin(dim=1) - c_thr) / 0.025).clamp(0.0, 1.0)
            valid_air = bilat_air & alt_in_flight & (self.air_substeps >= min_flt) & (self.air_substeps <= max_flt)
            flight_sub_reward += torch.where(valid_air, sym_scale * (0.42 + 0.16 * clr_margin), 0.0)
            too_long_air = bilat_air & (self.air_substeps > max_flt)
            flight_sub_reward -= torch.where(too_long_air, 0.20, 0.0)

            firm_st = (left_only & (fz[:, 0] >= 0.25 * self.weight)) | (
                right_only & (fz[:, 1] >= 0.25 * self.weight)
            )
            stance_firm_substeps += firm_st.float()
            loaded_st = fz > float(self.cfg.stance_force_threshold_n)
            self.stance_seconds = torch.where(loaded_st, self.stance_seconds + V3_PHYSICS_DT, 0.0)

        flight_td_pen += 1.40 * micro_drop_events

        # ------------------------------------------------------------------
        # SLIP Mid-Stance COM Compression-Then-Extension (Anti-Vaulting)
        # ------------------------------------------------------------------
        smooth_high_speed = (~rough_balance_mask) & (self.request[:, 0] >= 0.65)
        slip_boost = torch.where(smooth_high_speed, 1.35, 1.0)
        knee_abs = q_j[:, self.knee_idx].abs()
        fz_mean = fz_all.mean(dim=1)
        left_st = (fz_mean[:, 0] > 0.12 * self.weight) & (fz_mean[:, 1] <= 1.5)
        right_st = (fz_mean[:, 1] > 0.12 * self.weight) & (fz_mean[:, 0] <= 1.5)
        st_side = torch.where(left_st, 0, torch.where(right_st, 1, -1))
        com_above_l = com_now[:, 2] - w.foot_pos[:, 0, 2]
        com_above_r = com_now[:, 2] - w.foot_pos[:, 1, 2]
        cur_z_rel = torch.where(st_side == 0, com_above_l, com_above_r)
        cur_st_knee = torch.where(st_side == 0, knee_abs[:, 1], knee_abs[:, 0])

        pitch_t = torch.atan2(-w.torso_rot[:, 2, 0], w.torso_rot[:, 2, 2])
        foot_pitch_l = pitch_t + q_j[:, 14] + q_j[:, 15] + q_j[:, 16]
        foot_pitch_r = pitch_t - q_j[:, 8] - q_j[:, 9] - q_j[:, 10]

        slip_spring_pos = torch.zeros(self.num_envs, device=self.dev)
        slip_spring_pen = torch.zeros(self.num_envs, device=self.dev)
        slip_spring_pass = torch.zeros(self.num_envs, device=self.dev)
        slip_vault_fail = torch.zeros(self.num_envs, device=self.dev)

        continuing_st = (st_side >= 0) & (st_side == self.stance_active_side)
        new_st = (st_side >= 0) & (~continuing_st)
        exited_st = (self.stance_active_side >= 0) & (~continuing_st)
        # Require >= 3 ticks so interior trough/peak indices (1 .. count-2) are mathematically feasible (matches eval.py)
        completed_long = exited_st & (self.stance_tick_count >= 3)
        if bool(completed_long.any()):
            comp = self.stance_z_start - self.stance_z_min
            ext = self.stance_z_last - self.stance_z_min
            frac = self.stance_trough_tick.float() / (self.stance_tick_count - 1).clamp_min(1).float()
            interior = (
                (self.stance_trough_tick >= 1)
                & (self.stance_trough_tick <= self.stance_tick_count - 2)
                & (frac >= 0.10)
                & (frac <= 0.90)
            )
            spring_ok = completed_long & interior & (comp >= 0.0020) & (ext >= 0.0020) & flight_posture_ok
            # Match eval.py strict convex-only stiff-legged vaulting check
            peak_interior = (self.stance_peak_tick >= 1) & (self.stance_peak_tick <= self.stance_tick_count - 2)
            vault_bad = (
                completed_long
                & peak_interior
                & ((self.stance_z_max - self.stance_z_start) >= 0.0040)
                & ((self.stance_z_max - self.stance_z_last) >= 0.0040)
                & (comp < 0.0010)
            )
            slip_spring_pass = spring_ok.float()
            slip_vault_fail = vault_bad.float()
            st_l = completed_long & (self.stance_active_side == 0)
            st_r = completed_long & (self.stance_active_side == 1)
            self.slip_l_ema = torch.where(st_l, self.slip_l_ema + 0.20 * (spring_ok.float() - self.slip_l_ema), self.slip_l_ema)
            self.slip_r_ema = torch.where(st_r, self.slip_r_ema + 0.20 * (spring_ok.float() - self.slip_r_ema), self.slip_r_ema)
            bilat_slip_sym = (self.slip_l_ema * self.slip_r_ema).sqrt().clamp(0.0, 1.0)
            slip_spring_pos += torch.where(
                spring_ok,
                slip_boost
                * (2.80 + 1.00 * bilat_slip_sym)
                * (comp / 0.006).clamp(0.0, 1.0)
                * (ext / 0.006).clamp(0.0, 1.0),
                0.0,
            )
            slip_spring_pen += torch.where(
                completed_long,
                1.25 * ((0.0040 - comp).clamp(0.0, 0.025) / 0.025)
                + 1.25 * ((0.0045 - ext).clamp(0.0, 0.020) / 0.020),
                0.0,
            )
            slip_spring_pen += torch.where(vault_bad, float(RUN_VAULT_BAD_PENALTY), 0.0)

        self.stance_tick_count = torch.where(continuing_st, self.stance_tick_count + 1, torch.where(new_st, 1, 0))
        new_trough = continuing_st & (cur_z_rel < self.stance_z_min)
        self.stance_trough_tick = torch.where(
            new_trough, self.stance_tick_count - 1, torch.where(continuing_st, self.stance_trough_tick, 0)
        )
        new_peak = continuing_st & (cur_z_rel > self.stance_z_max)
        self.stance_peak_tick = torch.where(
            new_peak, self.stance_tick_count - 1, torch.where(continuing_st, self.stance_peak_tick, 0)
        )
        self.stance_z_min = torch.where(
            continuing_st, torch.minimum(self.stance_z_min, cur_z_rel), torch.where(new_st, cur_z_rel, 0.0)
        )
        self.stance_z_max = torch.where(
            continuing_st, torch.maximum(self.stance_z_max, cur_z_rel), torch.where(new_st, cur_z_rel, 0.0)
        )
        self.stance_z_start = torch.where(continuing_st, self.stance_z_start, torch.where(new_st, cur_z_rel, 0.0))
        self.stance_comz_start = torch.where(
            continuing_st, self.stance_comz_start, torch.where(new_st, com_now[:, 2], 0.0)
        )
        self.stance_knee_start = torch.where(
            continuing_st, self.stance_knee_start, torch.where(new_st, cur_st_knee, 0.0)
        )
        self.stance_comp_done = torch.where(
            continuing_st, self.stance_comp_done | ((self.stance_z_start - self.stance_z_min) >= 0.0020), False
        )
        self.stance_z_last = torch.where(st_side >= 0, cur_z_rel, 0.0)
        self.stance_active_side = st_side

        # Level midfoot landing & early-stance dip shaping
        l_land_win = ((st_side == 0) & (self.stance_tick_count <= 3)) | (
            self.in_transfer & (self.last_stance_side == 1) & (foot_clear[:, 0] < 0.085)
        )
        r_land_win = ((st_side == 1) & (self.stance_tick_count <= 3)) | (
            self.in_transfer & (self.last_stance_side == 0) & (foot_clear[:, 1] < 0.085)
        )
        slip_spring_pen += torch.where(l_land_win, 1.15 * ((foot_pitch_l.abs() - 0.045) / 0.18).clamp(0.0, 1.0), 0.0)
        slip_spring_pen += torch.where(r_land_win, 1.15 * ((foot_pitch_r.abs() - 0.045) / 0.18).clamp(0.0, 1.0), 0.0)
        early_dip = continuing_st & (self.stance_tick_count >= 2) & (self.stance_tick_count <= 5)
        com_dip_depth = ((self.stance_comz_start - com_now[:, 2]) / 0.006).clamp(0.0, 1.0)
        knee_flex_gain = ((cur_st_knee - self.stance_knee_start) / 0.14).clamp(0.0, 1.0)
        slip_spring_pos += torch.where(
            early_dip & (com_now[:, 2] < self.stance_comz_start - 0.0008),
            slip_boost * RUN_SLIP_DIP_WEIGHT * com_dip_depth,
            0.0,
        )
        slip_spring_pos += torch.where(early_dip, slip_boost * 1.10 * knee_flex_gain, 0.0)
        slip_spring_pos += torch.where(
            flight_posture_ok & self.stance_comp_done & (com_vz > 0.04),
            slip_boost * 0.45 * ((com_vz - 0.04) / 0.22).clamp(0.0, 1.0),
            0.0,
        )

        # ------------------------------------------------------------------
        # Velocity Tracking, Anti-Stall, & Normal-vs-Rough Gait Rewards
        # ------------------------------------------------------------------
        vx = self.ema_vel_course[:, 0]
        vy = self.ema_vel_course[:, 1]
        vx_inst = self.inst_vel_course[:, 0]
        vx_cmd = self.request[:, 0]
        self.peak_run_vx = torch.where(is_run, torch.maximum(self.peak_run_vx, vx), self.peak_run_vx)

        acc_ticks = max(1, round(self.cfg.acc_ramp_s / V3_POLICY_DT))
        kb_acc_ticks = max(1, round(float(self.cfg.kb_acc_ramp_s) / V3_POLICY_DT))
        env_acc_ticks = torch.where(
            self.episode_mode == 3,
            torch.full((self.num_envs,), float(kb_acc_ticks), dtype=torch.float32, device=self.dev),
            torch.full((self.num_envs,), float(acc_ticks), dtype=torch.float32, device=self.dev),
        )
        ramp = _smoothstep(self.seg_elapsed.float() / env_acc_ticks)
        v_ref = torch.where(self.seg_from_rest, (0.12 + (vx_cmd - 0.12) * ramp).clamp_max(vx_cmd), vx_cmd)
        v_tgt = v_ref + torch.where(is_run, 0.03, 0.0)

        sigma_v = 0.40 - 0.20 * self.progress
        err_sq = (vx - v_tgt).square() + vy.square()
        zero_err_sq = v_tgt.square()
        broad_track_w = torch.where(is_run, 0.85, 0.48)
        vel_track = (
            broad_track_w * (torch.exp(-err_sq / (sigma_v**2)) - torch.exp(-zero_err_sq / (sigma_v**2)))
            + 0.52 * torch.exp(-err_sq / (0.12**2))
            - 0.70 * torch.where(is_run & (self.seg_elapsed >= 35), ((v_tgt - vx).clamp_min(0.0) / 0.16).clamp(0.0, 1.0), 0.0)
            - 0.35 * torch.where(is_run & (self.seg_elapsed >= 20), (vy.abs() / 0.10).clamp(0.0, 1.5), 0.0)
        )
        vel_prog_w = torch.where(is_run, 0.55, 0.30)
        vel_progress = vel_prog_w * (vx / v_tgt.clamp_min(0.15)).clamp(-0.5, 1.0)

        yaw_err = _finite(_quat_yaw(w.qpos[:, 3:7]) - self.desired_yaw)
        yaw_err = torch.atan2(yaw_err.sin(), yaw_err.cos())
        ang_yaw_abs = (self.ema_ang_body[:, 2] - cmd_wz).abs()
        heading_rew = (
            0.22 * torch.exp(-yaw_err.square() / (0.09**2)) * (vx >= 0.20).float()
            - 0.45 * (yaw_err / 0.16).square().clamp_max(2.0)
            - 0.40 * ang_yaw_abs.clamp_max(1.5)
        )

        # Anti-stall check (mandatory on both smooth and rough ground!)
        double_stall = (self.stance_seconds > 0.32).all(dim=1)
        too_slow = torch.where(is_run, vx < 0.30, vx < 0.15)
        stalled = is_moving & (self.seg_elapsed >= 40) & (double_stall | too_slow)
        stall_pen = torch.where(stalled, -0.45, 0.0)

        # Normal-vs-rough + terrain-gated phase release:
        # 1.0 on flat/smooth ground or when stalled; released on active obstacles so stutter-step / step-up works freely!
        rough_active = rough_balance_mask & (~stalled)
        obstacle_release = obstacle_active & (~stalled)
        gait_pen_scale = torch.where(
            obstacle_release,
            torch.full_like(vx, 0.15),
            torch.where(
                rough_active,
                torch.full_like(vx, float(self.cfg.rough_balance_soft_scale)),
                torch.ones_like(vx),
            ),
        )
        phase_neg_scale = torch.where(obstacle_release, torch.zeros_like(vx), gait_pen_scale)

        posture_gate = ((up_cos - 0.84) / 0.12).clamp(0.0, 1.0) * ((eff_com_h - 0.245) / 0.045).clamp(0.0, 1.0)
        gate_min_vx = float(self.cfg.min_run_gate_speed)
        speed_frac = ((vx - gate_min_vx) / (v_tgt - gate_min_vx).clamp_min(0.25)).clamp(0.0, 1.0)
        forward_gate = (
            speed_frac
            * posture_gate
            * (vx >= gate_min_vx).float()
            * (vx_inst >= 0.14).float()
            * is_run.float()
            * (~stalled).float()
        )
        run_pen_gate = ((vx - 0.30) / 0.25).clamp(0.0, 1.0) * is_run.float()
        walk_gate = (vx / 0.40).clamp(0.0, 1.0) * (vx >= 0.18).float() * is_walk.float()

        fz_last = fz_all[:, -1]
        l_grnd = fz_last[:, 0] > float(self.cfg.stance_force_threshold_n)
        r_grnd = fz_last[:, 1] > float(self.cfg.stance_force_threshold_n)
        left_on_last = fz_last[:, 0] > f_thr
        right_on_last = fz_last[:, 1] > f_thr
        both_grnd = l_grnd & r_grnd
        both_free = (~left_on_last) & (~right_on_last)
        sin_ph = self.phase.sin()
        r_swing_rew = (
            (l_grnd & (~right_on_last)).float() * (0.18 + 0.24 * (foot_clear[:, 1] / 0.042).clamp(0.0, 1.0))
            + both_free.float() * 0.08
            - (both_grnd | (r_grnd & (~l_grnd))).float() * 0.20
        )
        l_swing_rew = (
            (r_grnd & (~left_on_last)).float() * (0.18 + 0.24 * (foot_clear[:, 0] / 0.042).clamp(0.0, 1.0))
            + both_free.float() * 0.08
            - (both_grnd | (l_grnd & (~r_grnd))).float() * 0.20
        )
        crossing_air = 0.15 * bilat_air_substeps - 0.14 * double_supp_substeps
        w_r = ((sin_ph - 0.15) / 0.25).clamp(0.0, 1.0)
        w_l = ((-sin_ph - 0.15) / 0.25).clamp(0.0, 1.0)
        w_air = (1.0 - w_r - w_l).clamp(0.0, 1.0)
        phase_sync = w_r * r_swing_rew + w_l * l_swing_rew + w_air * crossing_air

        swing_knee_bonus = 0.18 * (
            (~r_grnd).float() * ((knee_abs[:, 0] - 0.55) / 0.70).clamp(0.0, 1.0)
            + (~l_grnd).float() * ((knee_abs[:, 1] - 0.55) / 0.70).clamp(0.0, 1.0)
        )
        double_supp_pen = -0.70 * (double_supp_substeps / max(1, n_sub)) * run_pen_gate * gait_pen_scale

        self.flight_ema.lerp_((clean_20ms_events > 0).float(), 0.05)
        bilat_air_sym = (self.air_l_ema * self.air_r_ema).sqrt().clamp(0.0, 1.0)
        flight_vel_bonus = (
            1.00
            * (torch.exp(-err_sq / (sigma_v**2)) - torch.exp(-zero_err_sq / (sigma_v**2))).clamp_min(0.0)
            * ((vx - 0.45) / 0.20).clamp(0.0, 1.0)
            * (bilat_air_sym / 0.45).clamp(0.0, 1.0)
        )

        gait_event_pen = (flight_td_pen + slip_spring_pen).clamp_max(RUN_GAIT_EVENT_PEN_MAX)
        run_gait_total = (
            forward_gate
            * (
                flight_sub_reward.clamp_min(0.0)
                + flight_td_pos
                + slip_spring_pos
                + phase_sync.clamp_min(0.0)
                + swing_knee_bonus
                + flight_vel_bonus
                + 0.14 * (stance_firm_substeps / max(1, n_sub))
            )
            + is_run.float() * (gait_pen_scale * flight_sub_reward.clamp_max(0.0) + phase_neg_scale * phase_sync.clamp_max(0.0))
            - run_pen_gate * gait_pen_scale * gait_event_pen
            + double_supp_pen
        )
        walk_gait_total = walk_gate * (phase_sync + 0.08 * (bilat_air_substeps == 0).float())

        # Height-scan-coupled swing-foot & leading-edge clearance boost (z >= local_ahead_max_h + 0.04 m) over risers/curbs/gaps
        obstacle_ahead = (ahead_step > 0.03) | (ahead_gap > 0.08)
        step_target_clr = (0.045 + 0.95 * ahead_step + 0.045 * (ahead_gap > 0.08).float()).clamp(0.045, 0.21)
        l_swing_clr_frac = (foot_clear[:, 0] / step_target_clr).clamp(0.0, 1.0)
        r_swing_clr_frac = (foot_clear[:, 1] / step_target_clr).clamp(0.0, 1.0)
        step_clear_scale = torch.where(ahead_step >= 0.06, 1.40, 0.85)
        step_clear_rew = torch.where(
            obstacle_ahead & is_run & (~stalled) & (vx >= 0.20),
            step_clear_scale * ((~left_on_last).float() * l_swing_clr_frac + (~right_on_last).float() * r_swing_clr_frac),
            0.0,
        )
        lead_req_z = self.last_ahead_max_z + 0.04
        lead_sole_z = w.foot_pos[:, :, 2] - 0.020
        lead_denom = (lead_req_z - (floor_z + 0.02)).clamp_min(0.05)
        lead_clr_l = ((lead_sole_z[:, 0] - (floor_z + 0.02)) / lead_denom).clamp(0.0, 1.0)
        lead_clr_r = ((lead_sole_z[:, 1] - (floor_z + 0.02)) / lead_denom).clamp(0.0, 1.0)
        leading_clear_rew = torch.where(
            ((ahead_step > 0.025) | (ahead_gap > 0.08) | is_disc_now) & is_moving & (~stalled) & (vx >= 0.20),
            2.40 * ((~left_on_last).float() * lead_clr_l + (~right_on_last).float() * lead_clr_r),
            0.0,
        )
        # Stair swing-knee lift reward + forward-pitch cap (> +14 deg) to stop Step-1 forward dives
        stair_knee_lift_rew = torch.where(
            ((ahead_step > 0.025) | is_disc_now) & is_moving & (~stalled) & (vx >= 0.20),
            0.85 * (
                (~right_on_last).float() * ((knee_abs[:, 0] - 0.45) / 0.65).clamp(0.0, 1.0)
                + (~left_on_last).float() * ((knee_abs[:, 1] - 0.45) / 0.65).clamp(0.0, 1.0)
            ),
            0.0,
        )
        stair_fwd_pitch_pen = torch.where(
            (ahead_step > 0.03) & is_moving & (pitch_t > math.radians(14.0)),
            -3.50 * (pitch_t - math.radians(14.0)).clamp(0.0, 0.60),
            0.0,
        )
        # Positive vertical climb reward on ramps, stairs, and curbs
        is_climb_run = (
            (self.env_lane_id == 1)
            | (self.env_lane_id == 2)
            | (self.env_cat_id == self.slopes_multi_cat_idx)
            | (self.env_cat_id == self.slopes_graded_cat_idx)
            | (self.env_cat_id == self.stairs_varied_cat_idx)
            | (self.env_cat_id == self.stairs_graded_cat_idx)
            | (self.env_cat_id == self.curbs_dropoffs_cat_idx)
        )
        r_climb_z = torch.where(
            is_climb_run & is_moving & (vx_inst > 0.05),
            25.0 * delta_floor_z.clamp(0.0, 0.06),
            0.0,
        )
        # SOLE 6-point flat foothold landing bonus on treads & far gap lips
        sole_td_rew = torch.where(
            obstacle_active & is_moving & (~stalled) & (opp_td_events > 0.0),
            1.80 * (l_grnd.float() * self.last_sole_affordance[:, 0] + r_grnd.float() * self.last_sole_affordance[:, 1]),
            0.0,
        )

        # Swing dorsiflexion (+6..+14 deg toe-up) to prevent toe-stubbing on micro-lips, curbs & slopes
        sole_pitch = self.last_sole_pitch  # > 0 means toe higher than heel (dorsiflexed)
        dorsi_target_rad = 0.175  # ~10 deg toe-up center of [6, 14] deg band
        l_dorsi = torch.exp(-((sole_pitch[:, 0] - dorsi_target_rad) / 0.11).square()) - 0.80 * (-sole_pitch[:, 0] - 0.02).clamp(0.0, 0.40)
        r_dorsi = torch.exp(-((sole_pitch[:, 1] - dorsi_target_rad) / 0.11).square()) - 0.80 * (-sole_pitch[:, 1] - 0.02).clamp(0.0, 0.40)
        swing_dorsi_rew = torch.where(
            is_run & (~stalled) & (vx >= 0.20),
            0.22 * ((~left_on_last).float() * l_dorsi + (~right_on_last).float() * r_dorsi),
            0.0,
        )

        # Asymmetric backward-pitch guard (< 0.0 deg) + forward-lean shaping (+4.0 deg flat/step, +10.5 deg >10 deg uphill)
        uphill_steep_run = (dz_dx > 0.14) & is_moving & (~stalled)
        uphill_pitch_tgt = torch.where(
            uphill_steep_run,
            torch.full_like(pitch_t, math.radians(10.5)),
            torch.full_like(pitch_t, math.radians(4.0)),
        )
        uphill_lean_w = torch.where(uphill_steep_run, torch.full_like(pitch_t, 0.65), torch.full_like(pitch_t, 0.40))
        uphill_lean_rew = torch.where(
            is_moving & (~stalled),
            uphill_lean_w * torch.exp(-((pitch_t - uphill_pitch_tgt) / math.radians(4.5)).square()),
            0.0,
        )
        bwd_pitch_pen = torch.where(
            is_moving & (pitch_t < 0.0),
            -2.40 * (-pitch_t).clamp(0.0, 0.50),
            0.0,
        )
        void_land_pen = -0.75 * (self.last_foot_void & (foot_clear < 0.04)).float().sum(dim=1) * is_run.float()

        upright_gate = ((up_cos - 0.78) / 0.22).clamp(0.0, 1.0) * ((eff_com_h - 0.225) / 0.065).clamp(0.0, 1.0)
        upright_rew = 0.80 * upright_gate + 0.55 * upright_gate * (is_moving & (~stalled) & (vx >= 0.25)).float()
        move_reward = (
            vel_track
            + vel_progress
            + heading_rew
            + run_gait_total
            + walk_gait_total
            + step_clear_rew
            + leading_clear_rew
            + stair_knee_lift_rew
            + stair_fwd_pitch_pen
            + r_climb_z
            + sole_td_rew
            + swing_dorsi_rew
            + uphill_lean_rew
            + bwd_pitch_pen
            + void_land_pen
            + stall_pen
            + upright_rew
        )

        # ------------------------------------------------------------------
        # Two-Phase Capture-Point Braking (DECEL_CATCH -> STAND_SETTLE, 1.0x scale)
        # ------------------------------------------------------------------
        bilateral_st = (fz_last > float(self.cfg.stance_force_threshold_n)).all(dim=1)
        speed_xy_norm = torch.maximum(vel_world[:, :2].norm(dim=1), speed_xy_now)
        ang_norm = ang_body.norm(dim=1)
        qd_legs = qd[:, 6:]
        com_above_feet = com_now[:, 2] - w.foot_pos[:, :, 2].mean(dim=1)
        z_err_stand = (com_above_feet - RUN_STAND_COM_ABOVE_FOOT_M).abs()
        com_over_feet_xy = (com_now[:, :2] - w.foot_pos[:, :, :2].mean(dim=1)).norm(dim=1)
        com_in_support = com_over_feet_xy <= 0.08
        settle_strict = in_stand_settle & com_in_support

        # Anchor stop position ONLY when env first enters STAND_SETTLE (zero drift penalty during DECEL_CATCH!)
        first_settle = settle_strict & (~self.stop_settled_anchored)
        self.stop_anchor_xy = torch.where(first_settle[:, None], com_now[:, :2], self.stop_anchor_xy)
        self.stop_settled_anchored = self.stop_settled_anchored | first_settle
        stop_drift = (com_now[:, :2] - self.stop_anchor_xy).norm(dim=1)
        drift_pen = torch.where(
            settle_strict & self.stop_settled_anchored,
            20.0 * (stop_drift - 0.006).clamp(0.0, 0.25),
            0.0,
        )

        # Phase 1: DECEL_CATCH — reward Capture-Point catch-step (foot_front_x catching com_x + vx / 5.54) + 2-3 cm CoM drop
        fwd_xy = w.torso_rot[:, :2, 0]
        fwd_xy = fwd_xy / torch.linalg.norm(fwd_xy, dim=-1, keepdim=True).clamp_min(1e-6)
        foot_fwd_rel = ((w.foot_pos[:, :, :2] - com_now[:, None, :2]) * fwd_xy[:, None, :]).sum(dim=-1)
        foot_front_fwd = foot_fwd_rel.amax(dim=1)
        vx_fwd_now = (vel_world[:, :2] * fwd_xy).sum(dim=-1)
        cp_fwd_offset = (vx_fwd_now / RUN_CAPTURE_POINT_OMEGA).clamp(0.0, 0.25)
        cp_err = (foot_front_fwd - cp_fwd_offset).abs()
        r_cp_catch = torch.where(
            speed_xy_norm > RUN_DECEL_SPEED_THRESH_MPS,
            0.95 * torch.exp(-(cp_err / 0.065).square()),
            0.35 * torch.exp(-(com_over_feet_xy / 0.06).square()),
        )
        z_err_decel = (com_above_feet - (RUN_STAND_COM_ABOVE_FOOT_M - 0.025)).abs()
        r_decel_drop = 0.50 * torch.exp(-(z_err_decel / 0.025).square())
        v_stop_ref = 0.75 * (1.0 - self.seg_elapsed.float() / 36.0).clamp(0.0, 1.0)
        decel_catch_reward = (
            r_cp_catch
            + r_decel_drop
            + 0.55 * torch.exp(-speed_xy_norm.square() / (0.35**2))
            + 0.45 * torch.exp(-(speed_xy_norm - v_stop_ref).square() / (0.16**2))
            + 0.30 * torch.exp(-ang_norm.square() / (0.25**2))
            + 0.55 * torch.exp(-sin_tilt.square() / (0.08**2))
            + 0.35 * ((up_cos - 0.90) / 0.10).clamp(0.0, 1.0)
            - 6.00 * sin_tilt.clamp_max(0.50)
            - 0.25 * ang_norm.clamp_max(2.0)
            - 0.04 * qd_legs.square().mean(dim=1).clamp_max(4.0)
        )

        # Phase 2: STAND_SETTLE — bilateral-stance, centering, and zero-drift penalties activate ONLY once settled!
        stand_settle_reward = (
            0.70 * bilateral_st.float()
            + 0.45 * torch.exp(-speed_xy_norm.square() / (0.35**2))
            + 0.75 * torch.exp(-speed_xy_norm.square() / (0.05**2))
            + 0.95 * torch.exp(-speed_xy_norm.square() / (0.022**2))
            + 0.25 * torch.exp(-ang_norm.square() / (0.18**2))
            + 0.55 * torch.exp(-sin_tilt.square() / (0.05**2))
            + 0.35 * ((up_cos - 0.94) / 0.06).clamp(0.0, 1.0)
            - 5.00 * sin_tilt.clamp_max(0.50)
            - 1.00 * z_err_stand.clamp_max(0.10)
            - 3.50 * (com_over_feet_xy - 0.025).clamp(0.0, 0.20)
            - 0.45 * ang_norm.clamp_max(2.0)
            - 1.00 * (~bilateral_st).float()
            - 0.08 * qd_legs.square().mean(dim=1).clamp_max(4.0)
            - drift_pen
        )
        # Gate STOP_BRAKE reward by peak_run_vx: genuine runs (>=0.50 m/s) earn full 1.0x braking while 0.25 m/s idling gets 0.15x
        run_earned = ((self.peak_run_vx - 0.25) / 0.25).clamp(0.15, 1.0)
        stop_reward = run_earned * torch.where(settle_strict, stand_settle_reward, decel_catch_reward)
        if bool(self.cfg.brake_polish):
            brake_settle_bonus = (
                8.0
                * settle_strict.float()
                * bilateral_st.float()
                * torch.exp(-speed_xy_norm.square() / (0.06**2))
                * ((up_cos - 0.88) / 0.10).clamp(0.0, 1.0)
            )
            stop_reward = stop_reward + run_earned * brake_settle_bonus
        stop_ok_tick = is_stop & healthy & bilateral_st & (speed_xy_norm <= 0.04) & (ang_norm <= 0.12)
        self.stop_settled_ticks = torch.where(stop_ok_tick, self.stop_settled_ticks + 1, 0)

        # ------------------------------------------------------------------
        # V3 Hardware Safety, Anti-Stumble, All-18 Smoothness & Upper-Body Regularization
        # ------------------------------------------------------------------
        hw_w = 0.20 + 0.80 * self.progress
        foot_vel_xy = torch.linalg.norm(w.foot_pos[:, :, :2] - self.prev_foot_xy, dim=-1) / V3_POLICY_DT
        self.prev_foot_xy.copy_(w.foot_pos[:, :, :2])
        slip = torch.where(fz_last > 5.0, foot_vel_xy, torch.zeros_like(foot_vel_xy)).mean(dim=-1)

        foot_hf = (
            _finite(w.foot_horiz_force).to(self.dev)
            if hasattr(w, "foot_horiz_force")
            else torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.dev)
        )
        stumble_excess = (foot_hf - 2.5 * fz_all.amax(dim=1).clamp_min(1.0)).clamp_min(0.0)
        pen_stumble = 0.65 * (stumble_excess / 40.0).clamp_max(2.0).sum(dim=1)

        lo_dist = q_j - self.hard_lo[None, :]
        hi_dist = self.hard_hi[None, :] - q_j
        knee_ext_exempt = obstacle_active | (ahead_step > 0.025) | (dz_dx > 0.08)
        if bool(knee_ext_exempt.any()):
            lo_dist = lo_dist.clone()
            hi_dist = hi_dist.clone()
            lo_dist[:, 9] = torch.where(knee_ext_exempt, lo_dist[:, 9].clamp_min(0.040), lo_dist[:, 9])
            hi_dist[:, 15] = torch.where(knee_ext_exempt, hi_dist[:, 15].clamp_min(0.040), hi_dist[:, 15])
        near_stop = (0.040 - torch.minimum(lo_dist, hi_dist)).clamp_min(0.0).amax(dim=1)
        pen_rom = (
            0.35 * (near_stop / 0.040)
            + 1.20 * ((rom - 0.0002).clamp_min(0.0) / 0.0008).clamp(0.0, 1.0)
            + 2.50 * ((rom - 0.0008).clamp_min(0.0) / 0.003).clamp(0.0, 1.0)
        )
        pen_spen = 1.60 * ((-self_pen - 1e-6).clamp_min(0.0) / 0.0005).clamp(0.0, 1.0)
        pen_hb = 2.00 * hb_fault.float() + 0.35 * (other_f / 25.0).clamp(0.0, 1.0)
        pen_therm = 1.20 * (_finite(w.thermal) - 0.62).clamp_min(0.0).square().sum(dim=1)
        pen_slip = hw_w * 0.45 * (slip - 0.025).clamp(0.0, 1.0)
        leg_max_delta = target_delta[:, self.leg_idx].abs().amax(dim=1)
        all_max_delta = target_delta.abs().amax(dim=1)
        delta_leg = (target_delta[:, self.leg_idx] / 0.13).square()
        acc_leg = (target_acc[:, self.leg_idx] / 0.09).square()
        stop_decel = is_stop & (self.seg_elapsed < RUN_STOP_DECEL_SMOOTH_TICKS)
        smooth_hinge_scale = torch.where(stop_decel, RUN_STOP_DECEL_SMOOTH_SCALE, 1.0)
        run_hinge_rad = torch.where(
            obstacle_active,
            torch.full_like(all_max_delta, 0.16),
            torch.full_like(all_max_delta, RUN_SMOOTH_HINGE_RAD),
        )
        run_cliff_rad = torch.where(
            obstacle_active,
            torch.full_like(all_max_delta, 0.24),
            torch.full_like(all_max_delta, RUN_SMOOTH_CLIFF_RAD),
        )
        pen_smooth = (
            smooth_hinge_scale
            * (
                0.12 * (delta_leg.amax(dim=1).clamp_max(9.0) + 0.35 * delta_leg.mean(dim=1))
                + 0.06 * acc_leg.mean(dim=1).clamp_max(6.0)
                + RUN_SMOOTH_HINGE_WEIGHT * (all_max_delta - run_hinge_rad).clamp_min(0.0).clamp_max(0.50)
            )
            + RUN_SMOOTH_CLIFF_PENALTY * (all_max_delta > run_cliff_rad).float()
        )
        upper_q = q_j[:, :6] - self.neutral[:6]
        pen_upper = (0.30 + 0.70 * self.progress) * (0.35 * upper_q.square().sum(dim=1) + 0.02 * qd[:, :6].square().sum(dim=1))
        total_pen = pen_rom + pen_spen + pen_hb + pen_therm + pen_slip + pen_stumble + pen_smooth + pen_upper

        course_bonus = torch.where(forward_course_completed, float(self.course_completed_bonus), 0.0)
        healthy_reward = torch.where(is_stop, stop_reward, move_reward) - total_pen + course_bonus
        fail_pen_vec = (
            torch.where(
                self.env_lane_id != 0,
                torch.full_like(healthy_reward, self.obstacle_fail_penalty),
                torch.full_like(healthy_reward, self.fail_penalty),
            )
            if bool(self.cfg.parallel_lanes)
            else torch.full_like(healthy_reward, self.fail_penalty)
        )
        if bool(self.cfg.brake_polish):
            fail_pen_vec = torch.where(is_stop, torch.full_like(fail_pen_vec, -30.0), fail_pen_vec)
        reward = torch.where(healthy, _finite(healthy_reward), fail_pen_vec)

        self.age.add_(1)
        self.seg_elapsed.add_(1)
        self.seg_ticks_left.sub_(1)
        self._refresh_command()
        self.history = torch.cat((self.history[:, 1:], self._frame()[:, None]), dim=1)

        seg_ended = healthy & (self.seg_ticks_left <= 0)
        last_stage = torch.where(
            self.episode_mode == 1,
            2,
            torch.where((self.episode_mode == 0) | (self.episode_mode == 3), 1, 0),
        )
        timeout = (seg_ended & (self.seg_stage >= last_stage)) | (self.age >= self.episode_ticks) | course_completed
        done = failed | timeout

        active_run = healthy & is_run
        vx_mean_val = vx_inst[active_run].mean() if bool(active_run.any()) else torch.zeros((), device=self.dev)

        # Honest rough-tile episode survival & forward course completion EMAs (never confuse env fraction with survival!)
        is_rough_tile = is_disc_now | is_rough_now | is_pert_now
        rough_done = done & is_rough_tile
        if bool(rough_done.any()):
            batch_surv = float(healthy[rough_done].float().mean().item())
            batch_comp = float(forward_course_completed[rough_done].float().mean().item())
            alpha = 1.0 if not self.rough_done_seen else 0.08
            self.rough_surv_ema = (1.0 - alpha) * self.rough_surv_ema + alpha * batch_surv
            self.rough_comp_ema = (1.0 - alpha) * self.rough_comp_ema + alpha * batch_comp
            self.rough_done_seen = True

        # Per-lane episode duration tracking (prevents short dying episodes from inflating lane_level)
        if bool(done.any()):
            done_lanes = self.env_lane_id[done]
            ep_age_s = self.age[done].float() * V3_POLICY_DT
            eff_dur_s = torch.where(
                forward_course_completed[done],
                torch.full_like(ep_age_s, float(self.episode_ticks) * V3_POLICY_DT),
                ep_age_s,
            )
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

        # Vectorized 4-Lane independent EMA & difficulty level tracking (zero per-lane GPU->CPU syncs)
        # Gate by age >= 25 (0.50 s) so kb_smooth_launch v_kick ticks 0..24 can NEVER award phantom lane0_flat credit,
        # AND close flat-apron farming on obstacle Lanes 1/2/3 (require lx >= +0.18 or com_z - init_com_z >= 0.035).
        obs_lane_engaged = (
            (self.env_lane_id == 0)
            | (local_xy[:, 0] >= 0.18)
            | (((self.env_lane_id == 1) | (self.env_lane_id == 2)) & ((com_now[:, 2] - self.init_com_z) >= 0.035))
            | ((self.env_cat_id == self.rough_cobbles_cat_idx) & (torch.linalg.norm(local_xy, dim=-1) >= 0.18))
        )
        lane_track_ok = (
            healthy
            & (self.age >= 25)
            & (up_cos >= 0.85)
            & (~stalled)
            & (
                (is_stop & (speed_xy_norm <= 0.15))
                | ((~is_stop) & (vx >= 0.55 * v_tgt.clamp_min(0.20)))
            )
            & (obs_lane_engaged if bool(self.cfg.parallel_lanes) else torch.ones_like(healthy))
        )
        lane_counts = torch.bincount(self.env_lane_id, minlength=4).float()
        lane_ok_sum = torch.zeros(4, dtype=torch.float32, device=self.dev)
        lane_ok_sum.scatter_add_(0, self.env_lane_id, lane_track_ok.float())
        lane_valid = lane_counts >= 4.0
        lane_mean = lane_ok_sum / lane_counts.clamp_min(1.0)
        self.lane_ema = torch.where(lane_valid, 0.99 * self.lane_ema + 0.01 * lane_mean, self.lane_ema)
        if bool(self.cfg.parallel_lanes):
            lane_dur_gate = (self.lane_ep_done_count < 8) | (self.lane_ep_dur_ema >= 2.0)
            target_l = ((self.lane_ema - 0.16) / 0.34).clamp(0.0, 1.0)
            up_l = torch.minimum(target_l, self.lane_level + 0.003)
            dn_l = (self.lane_level - 0.001).clamp_min(0.0)
            next_l = torch.where(
                (target_l > self.lane_level) & lane_dur_gate,
                up_l,
                torch.where((self.lane_ema < 0.10) & (self.lane_level > 0.05), dn_l, self.lane_level),
            )
            self.lane_level = torch.where(lane_valid, next_l, self.lane_level)

        # Performance-gated monotonic curriculum: 4-lane parallel OR legacy Tier-0 aerial gate
        tier0_cruise = self.is_tier0_cat[self.env_cat_id] & is_run & (v_tgt >= 0.72) & (self.seg_elapsed >= 35)
        if bool(tier0_cruise.any()):
            t0_vx = float(vx_inst[tier0_cruise].mean().item())
            t0_up85 = float((up_cos[tier0_cruise] >= 0.85).float().mean().item())
            t0_flt = float(self.flight_ema[tier0_cruise].mean().item())
            t0_sub_flt = float((bilat_air_substeps[tier0_cruise] / float(max(1, n_sub))).mean().item())
            self.tier0_vx_ema = 0.95 * self.tier0_vx_ema + 0.05 * t0_vx
            self.tier0_up85_ema = 0.95 * self.tier0_up85_ema + 0.05 * t0_up85
            self.tier0_flight_ema = 0.95 * self.tier0_flight_ema + 0.05 * t0_flt
            self.tier0_substep_flight_ema = 0.95 * self.tier0_substep_flight_ema + 0.05 * t0_sub_flt
            if (
                (not bool(self.cfg.parallel_lanes))
                and self.tier0_vx_ema >= 0.65
                and self.tier0_up85_ema >= 0.90
                and (
                    self.tier0_flight_ema > RUN_CURR_FLIGHT_EMA_GATE
                    or self.tier0_substep_flight_ema > RUN_CURR_SUBSTEP_FLIGHT_GATE
                )
            ):
                self.curr_level = min(1.0, self.curr_level + RUN_CURR_STEP_INC)

        if bool(self.cfg.parallel_lanes):
            self.curr_level = float(self.lane_level.mean().item())
        else:
            self.lane_level.fill_(self.curr_level)

        speed_score = (
            (vx / v_tgt.clamp_min(0.25)).clamp(0.0, 1.0) * is_run.float()
            + is_stop.float() * (speed_xy_norm <= 0.08).float()
        )
        smooth_ok_f = (all_max_delta <= RUN_SMOOTH_CLIFF_RAD).float()
        up85_f = (up_cos >= 0.85).float()
        smooth_metric = (
            0.30 * speed_score
            + 0.30 * bilat_air_sym
            + 0.20 * (self.slip_l_ema * self.slip_r_ema).sqrt().clamp(0.0, 1.0)
            + 0.10 * up85_f
            + 0.10 * smooth_ok_f
        ) * healthy.float()
        rough_progress = (vx / v_tgt.clamp_min(0.25)).clamp(0.0, 1.0) * up85_f
        rough_metric = (
            (0.45 * rough_progress + 0.25 * smooth_ok_f + 0.30 * up85_f)
            * healthy.float()
            * (0.5 + 0.5 * float(self.curr_level))
        )
        primary_metric = torch.where(rough_balance_mask, rough_metric, smooth_metric)

        stats = {
            "primary_metric_mean": primary_metric,
            "vx_mean": vx_mean_val.expand(self.num_envs),
            "up85_rate_mean": up85_f,
            "stand_rate_mean": (is_stop & (speed_xy_norm <= 0.06) & bilateral_st).float(),
            "flight_ema_mean": self.flight_ema,
            "bilat_air_sym_mean": bilat_air_sym,
            "rough_balance_rate_mean": rough_balance_mask.float(),
            "rough_surv_rate_mean": torch.full((self.num_envs,), self.rough_surv_ema, device=self.dev),
            "rough_comp_rate_mean": torch.full((self.num_envs,), self.rough_comp_ema, device=self.dev),
            "curriculum_level_mean": torch.full((self.num_envs,), self.curr_level, device=self.dev),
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
            "tier0_vx_ema_mean": torch.full((self.num_envs,), self.tier0_vx_ema, device=self.dev),
            "tier0_up85_ema_mean": torch.full((self.num_envs,), self.tier0_up85_ema, device=self.dev),
            "tier0_flight_ema_mean": torch.full((self.num_envs,), self.tier0_flight_ema, device=self.dev),
            "tier0_substep_flight_ema_mean": torch.full((self.num_envs,), self.tier0_substep_flight_ema, device=self.dev),
            "leg_max_delta_mean": leg_max_delta,
            "all_max_delta_mean": all_max_delta,
            "stumble_events": (stumble_excess > 5.0).any(dim=1).sum(),
            "flight_substeps": bilat_air_substeps.sum(),
            "clean_20ms_flights": clean_20ms_events.sum(),
            "opp_td_events": opp_td_events.sum(),
            "same_td_events": same_td_events.sum(),
            "slip_spring_pass": slip_spring_pass.sum(),
            "slip_vault_fail": slip_vault_fail.sum(),
            "hb_faults": hb_fault.sum(),
            "rom_faults": (rom > 0.001).sum(),
            "sp_faults": (self_pen < -1e-6).sum(),
            "overflow_faults": (w.overflow != 0).sum(),
        }

        terminal_obs = self.observe()
        advance_seg = seg_ended & (~done)
        if bool(advance_seg.any()):
            adv_idx = advance_seg.nonzero().flatten()
            for st_val in (1, 2):
                sub = adv_idx[(self.seg_stage[adv_idx] + 1) == st_val]
                if len(sub):
                    self._configure_segment(sub, stage=st_val)
            self._refresh_command(advance_seg)

        self.reset(done)
        next_obs = self.observe()
        return next_obs, terminal_obs, reward, done, timeout, stats

    def snapshot(self) -> dict[str, Any]:
        return {
            "progress": float(self.progress),
            "curr_level": float(self.curr_level),
            "lane_ema": self.lane_ema.detach().cpu().clone(),
            "lane_level": self.lane_level.detach().cpu().clone(),
            "shallow_gap_depth": self.shallow_gap_depth.detach().cpu().clone(),
            "lane_ep_dur_ema": self.lane_ep_dur_ema.detach().cpu().clone(),
            "lane_ep_done_count": self.lane_ep_done_count.detach().cpu().clone(),
            "tier0_vx_ema": float(self.tier0_vx_ema),
            "tier0_up85_ema": float(self.tier0_up85_ema),
            "tier0_flight_ema": float(self.tier0_flight_ema),
            "tier0_substep_flight_ema": float(self.tier0_substep_flight_ema),
            "rough_surv_ema": float(self.rough_surv_ema),
            "rough_comp_ema": float(self.rough_comp_ema),
            "rough_done_seen": bool(self.rough_done_seen),
            "rng": self.rng.get_state().cpu(),
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.progress = float(state.get("progress", 0.0))
        saved_level = float(state.get("curr_level", self.cfg.init_curr_level))
        if bool(self.cfg.override_curr_level):
            self.curr_level = min(1.0, max(0.0, float(self.cfg.init_curr_level)))
        else:
            self.curr_level = min(1.0, max(saved_level, float(self.cfg.init_curr_level)))
        if "lane_ema" in state and state["lane_ema"] is not None:
            self.lane_ema.copy_(torch.as_tensor(state["lane_ema"], dtype=torch.float32, device=self.dev))
        if "lane_level" in state and state["lane_level"] is not None:
            self.lane_level.copy_(torch.as_tensor(state["lane_level"], dtype=torch.float32, device=self.dev))
        else:
            self.lane_level.fill_(self.curr_level)
        if "shallow_gap_depth" in state and state["shallow_gap_depth"] is not None:
            s_t = torch.as_tensor(state["shallow_gap_depth"], dtype=torch.float32, device=self.dev)
            if s_t.shape == self.shallow_gap_depth.shape:
                self.shallow_gap_depth.copy_(s_t)
        if "lane_ep_dur_ema" in state and state["lane_ep_dur_ema"] is not None:
            self.lane_ep_dur_ema.copy_(torch.as_tensor(state["lane_ep_dur_ema"], dtype=torch.float32, device=self.dev))
        if "lane_ep_done_count" in state and state["lane_ep_done_count"] is not None:
            self.lane_ep_done_count.copy_(torch.as_tensor(state["lane_ep_done_count"], dtype=torch.long, device=self.dev))
        self.tier0_vx_ema = float(state.get("tier0_vx_ema", 0.0))
        self.tier0_up85_ema = float(state.get("tier0_up85_ema", 0.0))
        self.tier0_flight_ema = float(state.get("tier0_flight_ema", 0.0))
        self.tier0_substep_flight_ema = float(state.get("tier0_substep_flight_ema", 0.0))
        self.rough_surv_ema = float(state.get("rough_surv_ema", 0.0))
        self.rough_comp_ema = float(state.get("rough_comp_ema", 0.0))
        self.rough_done_seen = bool(state.get("rough_done_seen", False))
        if "rng" in state and state["rng"] is not None:
            rng_state = state["rng"].cpu()
            if rng_state.numel() == self.rng.get_state().numel():
                self.rng.set_state(rng_state)
