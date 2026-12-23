"""Multi-terrain settled StandUp fixture generator across all 12 V3 terrain categories & light/heavy."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np

from ...direct_locomotion import preserve_footprint, resting_center
from ...plant import write_json, write_npz
from ..abi import V3_BEAK_AXIS, V3_N_JOINTS, V3_TERRAIN_FLOOR_GROUP, v3_artifacts_root
from ..terrain_arena import V3_TERRAIN_CATEGORIES, V3CPUTerrainWorld, query_height_scan_cpu

POSE_FAMILIES: tuple[str, ...] = (
    "prone",
    "supine",
    "left",
    "right",
    "arbitrary_3d",
    "crouch_bridge",
)
EVAL_POSE_FAMILIES: tuple[str, ...] = ("prone", "supine", "left", "right", "arbitrary_3d")
TIER_NAMES: tuple[str, ...] = (
    "tier0_upright_crouch",
    "tier1_mid_recovery",
    "tier2_arbitrary_3d_gentle",
    "tier3_arbitrary_3d_complex",
)
FIXTURE_VARIANTS: tuple[str, ...] = ("v1", "r2", "r3e")
R3E_CATEGORY_NAMES: tuple[str, ...] = V3_TERRAIN_CATEGORIES + ("slope_15deg_wide",)
DEFAULT_FIXTURES_PATH = v3_artifacts_root() / "standup" / "standup_fixtures_v3.npz"
DEFAULT_EVAL_FIXTURES_PATH = v3_artifacts_root() / "standup" / "standup_eval_fixtures_v3.npz"

# R2 focused drop zones: step/curb edges, steep 15-20 deg slopes, and trench/cobble/clutter lips
R2_STEP_EDGE_ZONES: dict[str, tuple[tuple[float, float], ...]] = {
    "curbs_dropoffs": ((0.28, 0.0), (0.36, 0.25), (1.14, 0.0), (1.22, -0.25), (2.08, 0.0)),
    "stairs_varied": ((0.22, 0.0), (0.52, 0.15), (0.82, -0.15), (1.12, 0.0), (1.42, 0.0)),
}
R2_STEEP_SLOPE_ZONES: tuple[tuple[float, float], ...] = (
    (0.70, 0.0),
    (1.05, 0.0),
    (1.05, 0.35),
    (2.15, 0.0),
    (2.40, -0.25),
    (0.95, 1.38),
)
R2_TRENCH_COBBLE_CLUTTER_CATS: tuple[str, ...] = ("gaps_trenches", "rough_cobbles", "standup_clutter")
R2_DEEP_FOLDED_CATS: tuple[str, ...] = (
    "flat_micro",
    "slopes_multi",
    "stairs_varied",
    "curbs_dropoffs",
    "rough_cobbles",
    "standup_clutter",
)

# Safe local drop coordinates (lx, ly) inside each terrain tile's walkable/collidable surface
TILE_DROP_ZONES: dict[str, tuple[tuple[float, float], ...]] = {
    "flat_micro": ((-0.35, 0.0), (0.0, 0.25), (0.75, -0.35), (1.35, 0.35), (-1.20, 0.0)),
    "slopes_multi": ((-0.25, 0.0), (0.85, 0.0), (0.85, 0.45), (2.40, 0.0), (0.95, 1.38), (0.95, -1.35)),
    "slope_15deg_wide": ((0.0, 0.0), (0.6, 0.0), (-0.6, 0.0), (0.0, 0.6), (0.0, -0.6)),
    "stairs_varied": ((-0.35, 0.0), (0.30, 0.0), (0.60, 0.0), (0.95, 0.0), (1.30, 0.0), (1.80, 0.0)),
    "stepping_stones_beams": ((-0.25, 0.0), (-0.25, 0.35), (0.46, -0.14), (0.90, 0.14), (1.36, -0.12)),
    "gaps_trenches": ((-0.45, 0.0), (-0.45, 0.45), (0.61, 0.0), (1.53, 0.0), (2.56, 0.0)),
    "curbs_dropoffs": ((-0.35, 0.0), (0.70, 0.0), (0.70, 0.45), (1.65, 0.0), (2.55, 0.0)),
    "rough_cobbles": ((0.0, 0.0), (0.48, 0.46), (0.48, -0.46), (-0.48, 0.46), (0.96, 0.0), (-0.48, -0.46)),
    "overhangs": ((-0.65, 0.0), (-0.30, 0.35), (0.05, -0.35), (-0.80, -0.30)),
    "friction_compliance": ((-0.35, 0.0), (0.85, 0.55), (0.85, -0.55), (2.15, 0.0)),
    "dynamic_perturb": ((0.0, 0.0), (0.35, 0.30), (-0.35, -0.30), (1.80, 0.0)),
    "standup_clutter": ((0.0, 0.0), (-0.50, -0.50), (0.85, -0.75), (-0.85, 0.75), (0.75, 0.75), (1.10, 0.10)),
    "sensor_actuator_dr": ((0.0, 0.0), (-0.40, 0.45), (0.55, -0.45), (1.50, 0.0)),
}

TIER0_CATEGORIES: tuple[str, ...] = (
    "flat_micro",
    "slopes_multi",
    "stairs_varied",
    "rough_cobbles",
    "friction_compliance",
    "standup_clutter",
)
TIER1_CATEGORIES: tuple[str, ...] = (
    "flat_micro",
    "slopes_multi",
    "stairs_varied",
    "rough_cobbles",
    "curbs_dropoffs",
    "standup_clutter",
    "friction_compliance",
    "sensor_actuator_dr",
)
TIER2_CATEGORIES: tuple[str, ...] = (
    "flat_micro",
    "friction_compliance",
    "overhangs",
    "sensor_actuator_dr",
    "dynamic_perturb",
)
TIER3_CATEGORIES: tuple[str, ...] = tuple(V3_TERRAIN_CATEGORIES)
HARD_CLIFF_CATEGORIES: tuple[str, ...] = (
    "stepping_stones_beams",
    "slopes_multi",
    "gaps_trenches",
    "rough_cobbles",
    "stairs_varied",
)


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _ray_floor_height(model: mujoco.MjModel, data: mujoco.MjData, wx: float, wy: float) -> float:
    pnt = np.array([float(wx), float(wy), 3.0], dtype=np.float64)
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomgroup = np.zeros(6, dtype=np.uint8)
    geomgroup[V3_TERRAIN_FLOOR_GROUP] = 1
    geomid = np.empty(1, dtype=np.int32)
    dist = float(mujoco.mj_ray(model, data, pnt, ray_dir, geomgroup, True, -1, geomid))
    return (3.0 - dist) if dist >= 0.0 else -10.0


def _drop_clearance_z(
    world: V3CPUTerrainWorld,
    q: np.ndarray,
    tile_id: str,
    clearance_m: float = 0.025,
) -> tuple[float, float] | None:
    """Compute root Z so lowest colliding robot geom starts `clearance_m` above local tile floor."""
    m = world.model
    d = world.data
    mujoco.mj_kinematics(m, d)
    floor_gids = world.layout.floor_geom_ids_by_tile[tile_id]
    center_z = _ray_floor_height(m, d, q[0], q[1])
    if center_z < -1.0:
        return None

    local_max_z = center_z
    for dx in (-0.30, 0.0, 0.30):
        for dy in (-0.30, 0.0, 0.30):
            hz = _ray_floor_height(m, d, q[0] + dx, q[1] + dy)
            if hz > -1.0:
                local_max_z = max(local_max_z, hz)

    probe_q = q.copy()
    probe_q[2] = local_max_z + 0.55
    tmp = mujoco.MjData(m)
    tmp.qpos[:] = probe_q
    mujoco.mj_forward(m, tmp)

    robot_geoms = [
        g
        for g in range(m.ngeom)
        if not world.env_geom_mask[g] and ((m.geom_contype[g] & 2) or (m.geom_conaffinity[g] & 1))
    ]
    min_gap = 10.0
    for fg in floor_gids:
        for rg in robot_geoms:
            dist = float(mujoco.mj_geomDistance(m, tmp, fg, rg, 3.0, None))
            min_gap = min(min_gap, dist)
    if min_gap > 2.5:
        return None
    z_out = float(probe_q[2] + (clearance_m - min_gap))
    return z_out, center_z


def _measure_fixture(world: V3CPUTerrainWorld, *, tile_id: str, tier: int, family_id: int) -> dict[str, Any]:
    m, d = world.model, world.data
    lo, hi = np.asarray(world.spec.hard_ranges, dtype=np.float64).T
    q_j = d.qpos[world.drive.qadr].copy()
    init_excess = np.maximum(0.0, np.maximum(lo - q_j, q_j - hi)).astype(np.float32)

    q_snap = d.qpos.copy()
    v_snap = d.qvel.copy()
    cmd_lo, cmd_hi = world.drive.ranges.T
    hold_tgt = np.clip(q_j, cmd_lo, cmd_hi)
    hold_tgt[V3_BEAK_AXIS] = 0.0
    out = world.step(hold_tgt)
    world.reset(tile_id=tile_id, qpos=q_snap, qvel=v_snap)

    tile_idx = R3E_CATEGORY_NAMES.index(tile_id) if tile_id in R3E_CATEGORY_NAMES else V3_TERRAIN_CATEGORIES.index(tile_id)
    return {
        "qpos": q_snap.astype(np.float32),
        "qvel": v_snap.astype(np.float32),
        "tile_idx": np.int32(tile_idx),
        "mass_id": np.int32(0 if world.mass == "light" else 1),
        "tier": np.int32(tier),
        "family_id": np.int32(family_id),
        "local_floor_z": np.float32(_ray_floor_height(m, d, q_snap[0], q_snap[1])),
        "init_xipos_z": np.float32(d.xipos[world.torso_id, 2]),
        "init_hb": np.float32(out["head_beak_force_n"]),
        "init_excess": init_excess,
        "init_self_pen": np.float32(out["self_penetration_min_m"]),
    }


def _orientation_for_family(family: str, rng: np.random.Generator) -> np.ndarray:
    yaw = float(rng.uniform(-math.pi, math.pi))
    if family == "prone":
        roll = float(rng.uniform(-0.35, 0.35))
        pitch = math.radians(float(rng.uniform(75.0, 108.0)))
    elif family == "supine":
        roll = float(rng.uniform(-0.35, 0.35))
        pitch = math.radians(-float(rng.uniform(75.0, 108.0)))
    elif family == "left":
        roll = math.radians(-float(rng.uniform(75.0, 108.0)))
        pitch = float(rng.uniform(-0.35, 0.35))
    elif family == "right":
        roll = math.radians(float(rng.uniform(75.0, 108.0)))
        pitch = float(rng.uniform(-0.35, 0.35))
    elif family == "arbitrary_3d":
        # Full 3D orientations including diagonal rolls and upside-down turtle angles
        u = rng.uniform(0.0, 1.0, 3)
        q_rand = np.array(
            [
                math.sqrt(u[0]) * math.cos(2.0 * math.pi * u[2]),
                math.sqrt(1.0 - u[0]) * math.sin(2.0 * math.pi * u[1]),
                math.sqrt(1.0 - u[0]) * math.cos(2.0 * math.pi * u[1]),
                math.sqrt(u[0]) * math.sin(2.0 * math.pi * u[2]),
            ],
            dtype=np.float64,
        )
        # Ensure orientation represents an actual fall / non-upright pose (up_z <= 0.55)
        up_z = 1.0 - 2.0 * (q_rand[1] ** 2 + q_rand[2] ** 2)
        if up_z > 0.55:
            q_flip = _quat_from_euler(float(rng.choice([-1.0, 1.0])) * math.radians(rng.uniform(75.0, 155.0)), 0.0, 0.0)
            q_rand = _quat_mul_wxyz(q_rand, q_flip)
        return q_rand
    else:
        raise ValueError(f"Unsupported fall orientation family: {family!r}")
    return _quat_from_euler(roll, pitch, yaw)


def _sample_joint_pose(world: V3CPUTerrainWorld, rng: np.random.Generator, *, style: str = "random") -> np.ndarray:
    cmd_lo, cmd_hi = world.drive.ranges.T
    neutral = np.asarray(world.spec.neutral, dtype=np.float64)
    if style == "deep_folded":
        # Deep folded-leg fall matching Jolt hard-fall captures:
        # right_hip_pitch (idx 8) in [-2.80, -2.00], left_hip_pitch (idx 14) in [+2.00, +2.80],
        # right_knee_pitch (idx 9) in [+1.30, +2.00], left_knee_pitch (idx 15) in [-2.00, -1.30].
        base = neutral + rng.uniform(-0.35, 0.35, V3_N_JOINTS)
        base[8] = float(rng.uniform(-2.80, -2.00))
        base[14] = float(rng.uniform(2.00, 2.80))
        base[9] = float(rng.uniform(1.30, 2.00))
        base[15] = -float(rng.uniform(1.30, 2.00))
        base[10] = float(rng.uniform(-0.65, 0.45))
        base[16] = float(rng.uniform(-0.45, 0.65))
        pose = np.clip(base, cmd_lo + 0.02, cmd_hi - 0.02)
        pose[V3_BEAK_AXIS] = 0.0
        return pose
    if style == "tucked":
        base = np.asarray(resting_center(world.spec, float(rng.uniform(1.15, 1.75))), dtype=np.float64)
        base += rng.uniform(-0.35, 0.35, V3_N_JOINTS)
    elif style == "sprawled":
        base = neutral + rng.uniform(-0.85, 0.85, V3_N_JOINTS)
    else:
        base = neutral + rng.uniform(-0.65, 0.65, V3_N_JOINTS)
    pose = np.clip(base, cmd_lo + 0.03, cmd_hi - 0.03)
    pose[V3_BEAK_AXIS] = 0.0
    return pose


def settle_fall_on_tile(
    world: V3CPUTerrainWorld,
    tile_id: str,
    family: str,
    rng: np.random.Generator,
    *,
    local_xy: tuple[float, float] | None = None,
    pose_style: str | None = None,
    max_ticks: int = 250,
) -> dict[str, Any] | None:
    """Drop and passively settle Goose onto a terrain tile in 100 Hz MuJoCo and return fixture dict."""
    drop_choices = TILE_DROP_ZONES[tile_id]
    lx, ly = drop_choices[int(rng.integers(0, len(drop_choices)))] if local_xy is None else local_xy
    jitter_xy = 0.60 if tile_id == "slope_15deg_wide" else 0.10
    lx += float(rng.uniform(-jitter_xy, jitter_xy))
    ly += float(rng.uniform(-jitter_xy, jitter_xy))

    tile = world.layout.tile_by_id[tile_id]
    cx, cy = tile.center_xy
    world.reset(tile_id=tile_id)
    q = world.data.qpos.copy()
    q[0] = cx + lx
    q[1] = cy + ly
    q[3:7] = _orientation_for_family(family, rng)
    style = pose_style if pose_style is not None else str(rng.choice(["tucked", "sprawled", "random"]))
    jpose = _sample_joint_pose(world, rng, style=style)
    q[world.drive.qadr] = jpose

    cleared = _drop_clearance_z(world, q, tile_id, clearance_m=0.028)
    if cleared is None:
        return None
    z_start, floor_z0 = cleared
    q[2] = z_start
    world.reset(tile_id=tile_id, qpos=q, qvel=np.zeros(world.model.nv))

    cmd_lo, cmd_hi = world.drive.ranges.T
    hold_tgt = np.clip(jpose, cmd_lo, cmd_hi)
    hold_tgt[V3_BEAK_AXIS] = 0.0

    for tick in range(max_ticks):
        out = world.step(hold_tgt)
        # Check settled after at least 0.7 s (35 policy ticks)
        if tick >= 35:
            qv = world.data.qvel
            v_lin = float(np.linalg.norm(qv[:3]))
            v_ang = float(np.linalg.norm(qv[3:6]))
            v_jnt = float(np.linalg.norm(qv[6:]))
            cur_flz = _ray_floor_height(world.model, world.data, world.data.qpos[0], world.data.qpos[1])
            if (
                v_lin < 0.12
                and v_ang < 0.35
                and v_jnt < 0.55
                and out["ncon"] >= 2
                and cur_flz > -1.0
                and out["torso_xipos_z_m"] > cur_flz - 0.06
                and out["self_penetration_min_m"] >= -2.5e-3
                and float(np.abs(world.data.qpos[world.drive.qadr[V3_BEAK_AXIS]])) <= 0.015
            ):
                # Snap exact quiet beak for clean passive start if tiny residual
                return {
                    "qpos": world.data.qpos.copy(),
                    "qvel": world.data.qvel.copy(),
                    "floor_z": cur_flz,
                }
    # Final fallback check at max_ticks
    cur_flz = _ray_floor_height(world.model, world.data, world.data.qpos[0], world.data.qpos[1])
    v_lin_cap = 0.35 if tile_id == "slope_15deg_wide" else 0.25
    v_ang_cap = 0.85 if tile_id == "slope_15deg_wide" else 0.65
    if (
        cur_flz > -1.0
        and world.data.ncon >= 2
        and float(world.data.xipos[world.torso_id, 2]) > cur_flz - 0.06
        and float(np.linalg.norm(world.data.qvel[:3])) < v_lin_cap
        and float(np.linalg.norm(world.data.qvel[3:6])) < v_ang_cap
    ):
        return {
            "qpos": world.data.qpos.copy(),
            "qvel": world.data.qvel.copy(),
            "floor_z": cur_flz,
        }
    return None


def _build_mass_fixtures(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    mass, arena_seed, pose_seed, t0_cnt, t1_cnt, t2_cnt, t3_cnt = args[:7]
    hard_t3_per_cat: int | None = args[7] if len(args) > 7 else None
    variant: str = str(args[8]) if len(args) > 8 else "v1"
    cats_for_world = R3E_CATEGORY_NAMES if variant == "r3e" else V3_TERRAIN_CATEGORIES
    world = V3CPUTerrainWorld(mass=mass, tile_id=V3_TERRAIN_CATEGORIES[0], categories=cats_for_world, arena=True, seed=arena_seed)
    cmd_lo, cmd_hi = world.drive.ranges.T
    records: list[dict[str, Any]] = []
    rng = np.random.default_rng(np.random.SeedSequence([pose_seed, 0 if mass == "light" else 1]))

    # Tier 0: upright perturbations & planted crouches on varied terrain
    for k in range(t0_cnt):
        cat = TIER0_CATEGORIES[k % len(TIER0_CATEGORIES)]
        tile = world.layout.tile_by_id[cat]
        lx, ly = TILE_DROP_ZONES[cat][0]
        world.reset(tile_id=cat)
        kb = float(rng.uniform(0.30, 1.45)) if (k % 2 == 1) else 0.0
        c = np.asarray(resting_center(world.spec, kb), dtype=np.float64) if kb > 0.0 else world.spec.neutral.copy()
        q = np.asarray(preserve_footprint(world.spec, mass, c), dtype=np.float64)
        q[0] = tile.center_xy[0] + lx + float(rng.uniform(-0.08, 0.08))
        q[1] = tile.center_xy[1] + ly + float(rng.uniform(-0.08, 0.08))
        roll = float(rng.uniform(-0.14, 0.14))
        pitch = float(rng.uniform(-0.14, 0.14))
        yaw = float(rng.uniform(-math.pi, math.pi))
        q[3:7] = _quat_from_euler(roll, pitch, yaw)
        q[world.drive.qadr] = np.clip(q[world.drive.qadr] + rng.uniform(-0.05, 0.05, V3_N_JOINTS), cmd_lo, cmd_hi)
        q[world.drive.qadr[V3_BEAK_AXIS]] = 0.0
        cleared = _drop_clearance_z(world, q, cat, clearance_m=0.008)
        if cleared is None:
            continue
        q[2] = cleared[0]
        world.reset(tile_id=cat, qpos=q)
        hold = np.clip(c, cmd_lo, cmd_hi)
        hold[V3_BEAK_AXIS] = 0.0
        for _ in range(16):
            world.step(hold)
        records.append(_measure_fixture(world, tile_id=cat, tier=0, family_id=POSE_FAMILIES.index("crouch_bridge")))

    # Tier 1: tilted/semi-fallen recoveries (50-75 deg) & deep crouch bridges across complex terrain
    for k in range(t1_cnt):
        cat = TIER1_CATEGORIES[k % len(TIER1_CATEGORIES)]
        tile = world.layout.tile_by_id[cat]
        lx, ly = TILE_DROP_ZONES[cat][k % len(TILE_DROP_ZONES[cat])]
        world.reset(tile_id=cat)
        q = world.data.qpos.copy()
        q[0] = tile.center_xy[0] + lx + float(rng.uniform(-0.08, 0.08))
        q[1] = tile.center_xy[1] + ly + float(rng.uniform(-0.08, 0.08))
        tilt = math.radians(float(rng.uniform(42.0, 68.0)))
        az = float(rng.uniform(-math.pi, math.pi))
        q[3:7] = _quat_from_euler(tilt * math.sin(az), tilt * math.cos(az), float(rng.uniform(-math.pi, math.pi)))
        kb = float(rng.uniform(0.95, 1.65))
        c = np.clip(resting_center(world.spec, kb) + rng.uniform(-0.18, 0.18, V3_N_JOINTS), cmd_lo + 0.02, cmd_hi - 0.02)
        c[V3_BEAK_AXIS] = 0.0
        q[world.drive.qadr] = c
        cleared = _drop_clearance_z(world, q, cat, clearance_m=0.015)
        if cleared is None:
            continue
        q[2] = cleared[0]
        world.reset(tile_id=cat, qpos=q)
        for _ in range(22):
            out = world.step(c)
        if float(out["torso_rot"][2, 2]) > 0.15 and float(out["head_beak_force_n"]) < 8.0 and float(out["self_penetration_min_m"]) >= -2.5e-3:
            records.append(_measure_fixture(world, tile_id=cat, tier=1, family_id=POSE_FAMILIES.index("crouch_bridge")))

    fams_fall = EVAL_POSE_FAMILIES
    if variant in ("r2", "r3e"):
        # StandUp R2 / R3e hard-fall distributions:
        #   r2:  30% deep folded / 20% step-edge / 25% slopes_multi / 15% trench-cobble-clutter / 10% flat
        #   r3e: 45% continuous 9m x 9m slope_15deg_wide (all 5 families incl. prone) / 15% deep folded /
        #        15% step-edge / 15% trench-cobble-clutter / 10% flat
        n_falls = max(10, int(t2_cnt) + int(t3_cnt))
        if variant == "r3e":
            n_slope = max(1, round(0.45 * n_falls))
            n_folded = max(1, round(0.15 * n_falls))
            n_step = max(1, round(0.15 * n_falls))
            n_trench = max(1, round(0.15 * n_falls))
        else:
            n_folded = max(1, round(0.30 * n_falls))
            n_step = max(1, round(0.20 * n_falls))
            n_slope = max(1, round(0.25 * n_falls))
            n_trench = max(1, round(0.15 * n_falls))
        n_flat = max(1, n_falls - n_folded - n_step - n_slope - n_trench)

        def _try_add_r2(
            target_n: int,
            *,
            bucket_name: str,
            cats: Sequence[str],
            fams: Sequence[str],
            styles: Sequence[str],
            tier_fn: Any,
            zones_map: dict[str, tuple[tuple[float, float], ...]] | None = None,
            max_ticks: int = 230,
        ) -> None:
            added = 0
            for attempt in range(max(12, target_n * 8)):
                if added >= target_n:
                    break
                cat = cats[(added + attempt) % len(cats)]
                fam = fams[(added + attempt) % len(fams)]
                style = styles[(added + attempt) % len(styles)]
                if zones_map is not None and cat in zones_map and attempt < max(6, target_n * 5):
                    zlist = zones_map[cat]
                    lxy: tuple[float, float] | None = zlist[(added + attempt) % len(zlist)]
                elif attempt >= max(6, target_n * 5):
                    lxy = TILE_DROP_ZONES[cat][0]
                else:
                    lxy = None
                settled = settle_fall_on_tile(world, cat, fam, rng, local_xy=lxy, pose_style=style, max_ticks=max_ticks)
                if settled is None:
                    continue
                if not (np.isfinite(settled["qpos"]).all() and np.isfinite(settled["qvel"]).all()):
                    continue
                world.reset(tile_id=cat, qpos=settled["qpos"], qvel=settled["qvel"])
                m = _measure_fixture(world, tile_id=cat, tier=int(tier_fn(cat)), family_id=POSE_FAMILIES.index(fam))
                if (
                    float(m["init_excess"][V3_BEAK_AXIS]) <= 0.002
                    and float(m["init_self_pen"]) >= -3.5e-3
                    and float(m["init_xipos_z"]) > float(m["local_floor_z"]) - 0.06
                    and float(m["qpos"][2]) > -0.55
                    and float(m["local_floor_z"]) > -0.50
                ):
                    m["r2_bucket"] = np.int32(bucket_name)
                    records.append(m)
                    added += 1

        # Bucket codes: 0=anchor(t0/t1), 1=deep_folded, 2=step_edge, 3=steep_slope, 4=trench_cobble_clutter, 5=flat_baseline
        for r in records:
            r["r2_bucket"] = np.int32(0)

        _try_add_r2(
            n_folded,
            bucket_name=1,
            cats=R2_DEEP_FOLDED_CATS,
            fams=fams_fall,
            styles=("deep_folded",),
            tier_fn=lambda c: 2 if c == "flat_micro" else 3,
        )
        _try_add_r2(
            n_step,
            bucket_name=2,
            cats=("curbs_dropoffs", "stairs_varied"),
            fams=fams_fall,
            styles=("deep_folded", "tucked", "sprawled"),
            tier_fn=lambda _c: 3,
            zones_map=R2_STEP_EDGE_ZONES,
        )
        if variant == "r3e":
            _try_add_r2(
                n_slope,
                bucket_name=3,
                cats=("slope_15deg_wide",),
                fams=("supine", "prone", "left", "right", "arbitrary_3d"),
                styles=("deep_folded", "deep_folded", "tucked", "sprawled"),
                tier_fn=lambda _c: 3,
                zones_map={"slope_15deg_wide": TILE_DROP_ZONES["slope_15deg_wide"]},
                max_ticks=90,
            )
        else:
            _try_add_r2(
                n_slope,
                bucket_name=3,
                cats=("slopes_multi",),
                fams=("supine", "left", "right", "supine", "arbitrary_3d"),
                styles=("deep_folded", "tucked", "sprawled", "random"),
                tier_fn=lambda _c: 3,
                zones_map={"slopes_multi": R2_STEEP_SLOPE_ZONES},
            )
        _try_add_r2(
            n_trench,
            bucket_name=4,
            cats=R2_TRENCH_COBBLE_CLUTTER_CATS,
            fams=fams_fall,
            styles=("deep_folded", "tucked", "sprawled", "random"),
            tier_fn=lambda _c: 3,
        )
        _try_add_r2(
            n_flat,
            bucket_name=5,
            cats=("flat_micro",),
            fams=fams_fall,
            styles=("tucked", "sprawled", "random", "deep_folded"),
            tier_fn=lambda _c: 2,
        )
        return records

    # Tier 2: settled arbitrary 3D falls on flatter/friction/overhang/DR categories
    t2_added = 0
    for attempt in range(t2_cnt * 3):
        if t2_added >= t2_cnt:
            break
        cat = TIER2_CATEGORIES[attempt % len(TIER2_CATEGORIES)]
        fam = fams_fall[attempt % len(fams_fall)]
        settled = settle_fall_on_tile(world, cat, fam, rng, max_ticks=220)
        if settled is None:
            continue
        world.reset(tile_id=cat, qpos=settled["qpos"], qvel=settled["qvel"])
        m = _measure_fixture(world, tile_id=cat, tier=2, family_id=POSE_FAMILIES.index(fam))
        if float(m["init_excess"][V3_BEAK_AXIS]) <= 0.002 and float(m["init_self_pen"]) >= -2.5e-3:
            records.append(m)
            t2_added += 1

    # Tier 3: balanced per-category settled arbitrary 3D falls across ALL 12 terrain categories
    hard_cats = (
        "slopes_multi",
        "stairs_varied",
        "stepping_stones_beams",
        "gaps_trenches",
        "rough_cobbles",
        "standup_clutter",
    )
    n_cats = len(TIER3_CATEGORIES)
    base_per_cat = max(1, t3_cnt // n_cats)
    rem = max(0, t3_cnt - base_per_cat * n_cats)
    quotas = {cat: base_per_cat for cat in TIER3_CATEGORIES}
    for r_idx in range(rem):
        quotas[hard_cats[r_idx % len(hard_cats)]] += 1
    if hard_t3_per_cat is not None and int(hard_t3_per_cat) > 0:
        for cat in HARD_CLIFF_CATEGORIES:
            quotas[cat] = max(quotas[cat], int(hard_t3_per_cat))

    for cat in TIER3_CATEGORIES:
        q_cat = quotas[cat]
        cat_added = 0
        max_attempts = max(12, q_cat * 8)
        zones = TILE_DROP_ZONES[cat]
        for attempt in range(max_attempts):
            if cat_added >= q_cat:
                break
            fam = fams_fall[(cat_added + attempt) % len(fams_fall)]
            # Fallback to the safest tile anchor zones if narrow stones/pads reject initial attempts
            if attempt >= max(6, q_cat * 6):
                lxy = zones[0]
            elif attempt >= max(3, q_cat * 3):
                lxy = zones[attempt % min(2, len(zones))]
            else:
                lxy = None
            settled = settle_fall_on_tile(world, cat, fam, rng, local_xy=lxy, max_ticks=240)
            if settled is None:
                continue
            if not (np.isfinite(settled["qpos"]).all() and np.isfinite(settled["qvel"]).all()):
                continue
            world.reset(tile_id=cat, qpos=settled["qpos"], qvel=settled["qvel"])
            m = _measure_fixture(world, tile_id=cat, tier=3, family_id=POSE_FAMILIES.index(fam))
            if (
                float(m["init_excess"][V3_BEAK_AXIS]) <= 0.002
                and float(m["init_self_pen"]) >= -2.5e-3
                and float(m["init_xipos_z"]) > float(m["local_floor_z"]) - 0.04
                and float(m["qpos"][2]) > -0.55
                and float(m["local_floor_z"]) > -0.50
            ):
                records.append(m)
                cat_added += 1

    return records


def generate_standup_fixtures(
    out_path: Path | str = DEFAULT_FIXTURES_PATH,
    *,
    seed: int = 17,
    fast_smoke: bool = False,
    workers: int = 2,
    scale: int = 1,
    hard_tier3_per_cat: int | None = None,
    variant: str = "v1",
) -> Path:
    """Generate settled multi-terrain StandUp fixture bank across V3 terrain categories & light+heavy."""
    if variant not in FIXTURE_VARIANTS:
        raise ValueError(f"Unsupported fixture variant {variant!r}; expected one of {FIXTURE_VARIANTS}")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if fast_smoke:
        counts = (2, 2, 6, 16) if variant == "r3e" else ((2, 2, 6, 14) if variant == "r2" else (4, 4, 6, 12))
    elif variant == "r3e":
        counts = (16, 24, 60, 260)  # x2 masses = up to 720 settled R3e fixtures (45% continuous 9x9m 15-deg slope)
    elif variant == "r2":
        counts = (16, 24, 70, 210)  # x2 masses = up to 640 settled R2 fixtures (with 30/20/25/15/10 fall split)
    else:
        counts = (24, 36, 70, 180)  # x2 masses = up to 620 settled fixtures

    hard_q = None if (fast_smoke or hard_tier3_per_cat is None) else int(hard_tier3_per_cat)
    jobs = [
        (m, int(seed), int(seed) + 1009 * k, *counts, hard_q, str(variant))
        for k in range(max(1, int(scale)))
        for m in ("light", "heavy")
    ]
    if int(workers) > 1 and not fast_smoke:
        with ProcessPoolExecutor(max_workers=min(len(jobs), int(workers))) as ex:
            chunks = list(ex.map(_build_mass_fixtures, jobs))
    else:
        chunks = [_build_mass_fixtures(j) for j in jobs]
    all_rows = [row for chunk in chunks for row in chunk]
    if not all_rows:
        raise RuntimeError("No StandUp fixtures survived settlement")

    packed = {
        key: np.stack([row[key] for row in all_rows], axis=0)
        for key in all_rows[0]
    }
    cat_names = R3E_CATEGORY_NAMES if variant == "r3e" else V3_TERRAIN_CATEGORIES
    packed["categories"] = np.asarray(cat_names)
    packed["families"] = np.asarray(POSE_FAMILIES)
    packed["variant"] = np.asarray(str(variant))
    write_npz(dest, **packed)

    summary_schema = (
        "goose-v3-standup-fixtures-r3e"
        if variant == "r3e"
        else ("goose-v3-standup-fixtures-r2" if variant == "r2" else "goose-v3-standup-fixtures-v1")
    )
    summary = {
        "schema": summary_schema,
        "variant": str(variant),
        "seed": int(seed),
        "scale": int(scale),
        "hard_tier3_per_cat": hard_q,
        "total": len(all_rows),
        "by_mass": {
            m: int(np.sum(packed["mass_id"] == idx))
            for idx, m in enumerate(("light", "heavy"))
        },
        "by_tier": {
            TIER_NAMES[t]: int(np.sum(packed["tier"] == t))
            for t in range(4)
        },
        "by_category": {
            cat: int(np.sum(packed["tile_idx"] == idx))
            for idx, cat in enumerate(cat_names)
        },
        "by_family": {
            fam: int(np.sum(packed["family_id"] == idx))
            for idx, fam in enumerate(POSE_FAMILIES)
        },
    }
    if "r2_bucket" in packed:
        bucket_names = (
            "anchor_t0_t1",
            "deep_folded",
            "step_edge_wedged",
            "steep_slope_supine_side",
            "trench_cobble_clutter",
            "flat_baseline",
        )
        summary["by_r2_bucket"] = {
            name: int(np.sum(packed["r2_bucket"] == idx))
            for idx, name in enumerate(bucket_names)
        }
    write_json(dest.with_suffix(".json"), summary)
    return dest


def load_standup_fixtures(path: Path | str = DEFAULT_FIXTURES_PATH) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as src:
        return {k: np.asarray(src[k]) for k in src.files}


def _build_eval_chunk(args: tuple[str, str, int, Sequence[str]]) -> list[dict[str, Any]]:
    mass, tile_id, seed, families = args
    world = V3CPUTerrainWorld(mass=mass, tile_id=tile_id, arena=False, seed=seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0 if mass == "light" else 1, V3_TERRAIN_CATEGORIES.index(tile_id)]))
    cases: list[dict[str, Any]] = []
    zones = TILE_DROP_ZONES[tile_id]
    for f_idx, fam in enumerate(families):
        settled = None
        for attempt in range(12):
            lxy = zones[(f_idx + attempt) % len(zones)]
            settled = settle_fall_on_tile(world, tile_id, fam, rng, local_xy=lxy, max_ticks=220)
            if settled is not None:
                break
        if settled is None:
            # Fallback to default pad drop if random angle hit edge void
            settled = settle_fall_on_tile(world, tile_id, fam, rng, local_xy=zones[0], max_ticks=250)
        if settled is None:
            raise RuntimeError(f"Failed to settle held-out eval pose for {mass}/{tile_id}/{fam}")
        cases.append(
            {
                "mass": mass,
                "tile_id": tile_id,
                "family": fam,
                "seed": int(seed),
                "qpos": settled["qpos"].astype(np.float32),
                "qvel": settled["qvel"].astype(np.float32),
                "floor_z": float(settled["floor_z"]),
            }
        )
    return cases


def generate_eval_standup_cases(
    *,
    seed: int = 9001,
    categories: Sequence[str] = V3_TERRAIN_CATEGORIES,
    masses: Sequence[str] = ("light", "heavy"),
    families: Sequence[str] = EVAL_POSE_FAMILIES,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Generate deterministic held-out fallen start states per (mass, tile_id, pose_family) for single-tile eval."""
    jobs = [(m, cat, int(seed), tuple(families)) for m in masses for cat in categories]
    if int(workers) > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs))) as ex:
            chunks = list(ex.map(_build_eval_chunk, jobs))
    else:
        chunks = [_build_eval_chunk(j) for j in jobs]
    return [case for chunk in chunks for case in chunk]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_FIXTURES_PATH)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--hard-tier3-per-cat", type=int, default=None)
    ap.add_argument("--variant", choices=FIXTURE_VARIANTS, default="v1")
    ap.add_argument("--fast-smoke", action="store_true")
    args = ap.parse_args(argv)
    out = generate_standup_fixtures(
        args.out,
        seed=args.seed,
        fast_smoke=args.fast_smoke,
        workers=args.workers,
        scale=args.scale,
        hard_tier3_per_cat=args.hard_tier3_per_cat,
        variant=args.variant,
    )
    meta = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    print(json.dumps({"fixtures": str(out), **meta}, indent=2))


if __name__ == "__main__":
    main()
