"""Goose V0.3R3 280 V3 12-category procedural terrain arena, 100 Hz MJWarp world, and height-scan."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Sequence

import mujoco
import numpy as np
import torch
from torch import Tensor

from ..direct_locomotion import resting_center
from ..plant import RobotSpec, load_model, source_directory, source_identity, spec_for


@lru_cache(maxsize=2)
def _v3_robot_spec(mass: str) -> RobotSpec:
    return spec_for(mass, load_model(mass))
from .abi import (
    V3_BEAK_AXIS,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_MAX_M,
    V3_HEIGHT_SCAN_MIN_M,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HEIGHT_SCAN_X_MIN,
    V3_HEIGHT_SCAN_X_MAX,
    V3_HEIGHT_SCAN_Y_MIN,
    V3_HEIGHT_SCAN_Y_MAX,
    V3_IMPLICIT_KD,
    V3_JOINT_ORDER,
    V3_N_JOINTS,
    V3_PHYSICS_DT,
    V3_POLICY_DT,
    V3_STAND_ROOT_ABOVE_FLOOR_M,
    V3_SUBSTEPS,
    V3_TERRAIN_FLOOR_GROUP,
    V3_TERRAIN_OVERHANG_GROUP,
    V3ImplicitDrive,
    configure_v3_implicit_model_spec,
    v3_height_scan_points_local,
    v3_height_scan_points_world,
)

V3_TERRAIN_CATEGORIES: tuple[str, ...] = (
    "flat_micro",
    "slopes_multi",
    "stairs_varied",
    "stepping_stones_beams",
    "gaps_trenches",
    "curbs_dropoffs",
    "rough_cobbles",
    "overhangs",
    "friction_compliance",
    "dynamic_perturb",
    "standup_clutter",
    "sensor_actuator_dr",
)
V3_PARITY_TILES: tuple[str, ...] = (
    "flat",
    "slope_15deg",
    "stairs_10cm",
    "gap_20cm",
    "rough_cobbles",
)
V3_PLAYGROUND_TILES: tuple[str, ...] = ("open_rough_flat",)
V3_GRADED_TRAINING_TILES: tuple[str, ...] = ("slopes_graded", "stairs_graded", "gaps_graded")
V3_TRAINING_VARIANT_TILES: tuple[str, ...] = ("micro_lips",) + V3_GRADED_TRAINING_TILES + ("slope_15deg_wide",)
V3_ALL_TILES: tuple[str, ...] = (
    V3_TERRAIN_CATEGORIES
    + tuple(t for t in V3_PARITY_TILES if t not in V3_TERRAIN_CATEGORIES)
    + tuple(
        t
        for t in V3_PLAYGROUND_TILES
        if t not in V3_TERRAIN_CATEGORIES and t not in V3_PARITY_TILES
    )
    + tuple(
        t
        for t in V3_TRAINING_VARIANT_TILES
        if t not in V3_TERRAIN_CATEGORIES
        and t not in V3_PARITY_TILES
        and t not in V3_PLAYGROUND_TILES
    )
)

ARENA_GRID_COLS = 4
ARENA_TILE_SPACING_M = 10.0
ARENA_TILE_HALF_EXTENT_M = 3.2
OPEN_ROUGH_FLAT_ARENA_CENTER_XY: tuple[float, float] = (15.0, 44.0)
MICRO_LIPS_ARENA_CENTER_XY: tuple[float, float] = (-14.0, 0.0)
SLOPES_GRADED_ARENA_CENTER_XY: tuple[float, float] = (-14.0, 10.0)
STAIRS_GRADED_ARENA_CENTER_XY: tuple[float, float] = (-14.0, 20.0)
GAPS_GRADED_ARENA_CENTER_XY: tuple[float, float] = (-14.0, 30.0)
SLOPE_15DEG_WIDE_ARENA_CENTER_XY: tuple[float, float] = (-14.0, 40.0)
GRADED_LANE_YS: tuple[float, float, float, float] = (-1.65, -0.55, 0.55, 1.65)
SLOPES_GRADED_DEGS: tuple[float, float, float, float] = (6.0, 10.0, 14.0, 17.0)
STAIRS_GRADED_RISERS_M: tuple[float, float, float, float] = (0.040, 0.065, 0.090, 0.115)
GAPS_GRADED_WIDTHS_M: tuple[float, float, float, float] = (0.10, 0.14, 0.18, 0.22)
FLOOR_Z_BASE = -0.001
VOID_FLOOR_Z = -2.5
DEFAULT_FRICTION = (0.65, 0.01, 0.002)
DEFAULT_SOLREF = (0.005, 1.0)
DEFAULT_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)

# Exact sole toe/heel contact extrema in ankle_roll body frame (xpos + xmat @ local_xyz)
SOLE_TOE_LOCAL_XYZ: tuple[float, float, float] = (0.124, 0.0, -0.071)
SOLE_HEEL_LOCAL_XYZ: tuple[float, float, float] = (-0.052, 0.0, -0.071)
OBSTACLE_APRON_SPAWN_TILES: tuple[str, ...] = (
    "slopes_multi",
    "stairs_varied",
    "stepping_stones_beams",
    "gaps_trenches",
    "curbs_dropoffs",
)
OBSTACLE_APRON_SPAWN_LX_M = -0.30
OBSTACLE_APRON_SPAWN_KNEE_BEND_RAD = 0.15


@dataclass(frozen=True)
class TerrainTileSpec:
    """Metadata and spawn pose for one procedural terrain tile."""

    tile_id: str
    category: str
    center_xy: tuple[float, float]
    spawn_pos: tuple[float, float, float]
    spawn_quat_wxyz: tuple[float, float, float, float]
    floor_geom_names: tuple[str, ...]
    overhang_geom_names: tuple[str, ...]
    mocap_body_name: str | None = None
    has_trimesh: bool = False


@dataclass(frozen=True)
class ArenaLayout:
    """Layout of a single-tile or 12-category unified procedural terrain arena."""

    tiles: tuple[TerrainTileSpec, ...]
    tile_by_id: dict[str, TerrainTileSpec]
    floor_geom_ids_by_tile: dict[str, tuple[int, ...]]
    overhang_geom_ids: tuple[int, ...]
    mocap_body_id: int | None


@dataclass(frozen=True)
class V3SensorActuatorDRConfig:
    """Category-12 sensor & actuator domain randomization configuration."""

    enabled: bool = True
    height_noise_std_m: float = 0.015
    patch_mask_prob: float = 0.35
    patch_mask_size_xy: tuple[int, int] = (3, 3)
    obs_lag_frames_range: tuple[int, int] = (1, 2)
    blind_dropout_prob: float = 0.50
    physics_dt_range_s: tuple[float, float] = (0.005, 0.010)
    damping_scale_range: tuple[float, float] = (0.80, 1.25)
    kp_scale_range: tuple[float, float] = (0.85, 1.15)
    friction_range: tuple[float, float] = (0.25, 1.60)
    payload_mass_kg_range: tuple[float, float] = (-2.0, 4.0)
    push_prob_per_tick: float = 0.025
    push_fraction_range: tuple[float, float] = (0.03, 0.12)
    tilt_max_deg: float = 10.0
    seed: int = 17


def _euler_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> list[float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def _quat_rotate_vec(q_wxyz: Sequence[float], v: Sequence[float]) -> np.ndarray:
    w, x, y, z = map(float, q_wxyz)
    vx, vy, vz = map(float, v)
    qv = np.array([x, y, z], dtype=np.float64)
    vv = np.array([vx, vy, vz], dtype=np.float64)
    uv = np.cross(qv, vv)
    uuv = np.cross(qv, uv)
    return vv + 2.0 * (w * uv + uuv)


def _add_box_geom(
    body: Any,
    name: str,
    *,
    pos: Sequence[float],
    size: Sequence[float],
    quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    group: int = V3_TERRAIN_FLOOR_GROUP,
    friction: Sequence[float] = DEFAULT_FRICTION,
    solref: Sequence[float] = DEFAULT_SOLREF,
    solimp: Sequence[float] = DEFAULT_SOLIMP,
    rgba: Sequence[float] = (0.45, 0.48, 0.52, 1.0),
) -> None:
    body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[float(v) for v in pos],
        size=[float(v) for v in size],
        quat=[float(v) for v in quat_wxyz],
        contype=1,
        conaffinity=2,
        condim=3,
        friction=[float(v) for v in friction],
        solref=[float(v) for v in solref],
        solimp=[float(v) for v in solimp],
        margin=0.0,
        group=int(group),
        rgba=[float(v) for v in rgba],
    )


def _add_convex_prism_trimesh(
    spec: mujoco.MjSpec,
    body: Any,
    name: str,
    *,
    pos: Sequence[float],
    half_x: float,
    half_y: float,
    base_z: float,
    top_z_front: float,
    top_z_back: float,
    tilt_y_left: float = 0.0,
    quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    group: int = V3_TERRAIN_FLOOR_GROUP,
    friction: Sequence[float] = DEFAULT_FRICTION,
    solref: Sequence[float] = DEFAULT_SOLREF,
) -> None:
    """Add a closed convex 8-vertex hexahedral wedge/cobble TRIMESH (mjGEOM_MESH, margin=0)."""
    hx, hy = float(half_x), float(half_y)
    verts = [
        -hx, -hy, float(base_z),
        hx, -hy, float(base_z),
        hx, hy, float(base_z),
        -hx, hy, float(base_z),
        -hx, -hy, float(top_z_back) - float(tilt_y_left),
        hx, -hy, float(top_z_front) - float(tilt_y_left),
        hx, hy, float(top_z_front) + float(tilt_y_left),
        -hx, hy, float(top_z_back) + float(tilt_y_left),
    ]
    faces = [
        0, 2, 1, 0, 3, 2,  # bottom (-Z)
        4, 5, 6, 4, 6, 7,  # top (+Z)
        0, 1, 5, 0, 5, 4,  # -Y side
        2, 3, 7, 2, 7, 6,  # +Y side
        1, 2, 6, 1, 6, 5,  # +X side
        3, 0, 4, 3, 4, 7,  # -X side
    ]
    mesh_name = f"mesh_{name}"
    spec.add_mesh(name=mesh_name, uservert=verts, userface=faces)
    body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh_name,
        pos=[float(v) for v in pos],
        quat=[float(v) for v in quat_wxyz],
        contype=1,
        conaffinity=2,
        condim=3,
        friction=[float(v) for v in friction],
        solref=[float(v) for v in solref],
        solimp=list(DEFAULT_SOLIMP),
        margin=0.0,
        group=int(group),
        rgba=[0.52, 0.49, 0.44, 1.0],
    )


def _populate_tile(
    spec: mujoco.MjSpec,
    tile_id: str,
    center_xy: tuple[float, float],
    rng: np.random.Generator,
    *,
    include_micro_lips: bool = False,
) -> TerrainTileSpec:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    wb = spec.worldbody
    floor_names: list[str] = []
    overhang_names: list[str] = []
    mocap_name: str | None = None
    has_trimesh = False
    prefix = f"t_{tile_id}_"
    slab_hz = 0.20

    def add_floor_box(
        suffix: str,
        lx: float,
        ly: float,
        top_z: float,
        hx: float,
        hy: float,
        hz: float = slab_hz,
        *,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        friction: Sequence[float] = DEFAULT_FRICTION,
        solref: Sequence[float] = DEFAULT_SOLREF,
        rgba: Sequence[float] = (0.45, 0.48, 0.52, 1.0),
        center_z_override: float | None = None,
    ) -> None:
        gname = prefix + suffix
        q = _euler_to_quat_wxyz(roll, pitch, yaw)
        if center_z_override is not None:
            cz = center_z_override
        elif roll == 0.0 and pitch == 0.0:
            cz = top_z - hz
        else:
            up = _quat_rotate_vec(q, (0.0, 0.0, 1.0))
            cz = top_z - hz * float(up[2])
        _add_box_geom(
            wb,
            gname,
            pos=(cx + lx, cy + ly, cz),
            size=(hx, hy, hz),
            quat_wxyz=q,
            group=V3_TERRAIN_FLOOR_GROUP,
            friction=friction,
            solref=solref,
            rgba=rgba,
        )
        floor_names.append(gname)

    def add_overhang(suffix: str, lx: float, ly: float, bottom_z: float, hx: float, hy: float, hz: float = 0.05) -> None:
        gname = prefix + suffix
        _add_box_geom(
            wb,
            gname,
            pos=(cx + lx, cy + ly, bottom_z + hz),
            size=(hx, hy, hz),
            group=V3_TERRAIN_OVERHANG_GROUP,
            rgba=(0.85, 0.35, 0.15, 0.85),
        )
        overhang_names.append(gname)

    spawn_pos = (cx, cy, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M)
    spawn_quat = (1.0, 0.0, 0.0, 0.0)
    category = tile_id

    if tile_id == "flat":
        category = "flat_micro"
        add_floor_box("base", 0.0, 0.0, FLOOR_Z_BASE, 3.0, 3.0)

    elif tile_id == "flat_micro":
        add_floor_box("apron", -0.25, 0.0, FLOOR_Z_BASE, 0.70, 1.50)
        for idx, (lx, ly, dz) in enumerate(
            [
                (0.75, -0.50, 0.008),
                (0.75, 0.50, -0.006),
                (1.35, -0.45, -0.012),
                (1.35, 0.45, 0.014),
                (2.05, 0.0, 0.010),
                (-1.35, 0.0, -0.009),
            ]
        ):
            add_floor_box(f"micro_{idx}", lx, ly, FLOOR_Z_BASE + dz, 0.42, 0.55)
        if include_micro_lips:
            # Opt-in 15-40 mm low-profile threshold training strips outside central spawn pad
            for lidx, (lx, h_m, hx) in enumerate(
                [(0.50, 0.018, 0.04), (1.02, 0.028, 0.05), (1.68, 0.038, 0.05), (-0.88, 0.022, 0.04)]
            ):
                add_floor_box(
                    f"train_lip_{lidx}",
                    lx,
                    0.0,
                    FLOOR_Z_BASE + h_m,
                    hx,
                    1.35,
                    hz=0.05,
                    rgba=(0.68, 0.56, 0.32, 1.0),
                )

    elif tile_id == "micro_lips":
        category = "flat_micro"
        spawn_pos = (cx + OBSTACLE_APRON_SPAWN_LX_M, cy, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M)
        add_floor_box("base", 0.55, 0.0, FLOOR_Z_BASE, 2.25, 1.50)
        # Deterministic 15-40 mm sharp transverse threshold strips for forward & reverse anti-tripping training
        for lidx, (lx, h_m, hx) in enumerate(
            [
                (0.45, 0.015, 0.04),
                (0.90, 0.022, 0.05),
                (1.35, 0.030, 0.05),
                (1.85, 0.038, 0.06),
                (2.35, 0.025, 0.04),
                (-0.95, 0.020, 0.05),
            ]
        ):
            add_floor_box(
                f"lip_{lidx}",
                lx,
                0.0,
                FLOOR_Z_BASE + h_m,
                hx,
                1.45,
                hz=0.05,
                rgba=(0.68, 0.54, 0.30, 1.0),
            )

    elif tile_id == "slope_15deg":
        category = "slopes_multi"
        # Single rotated ramp directly under (cx, cy) so 1-step & 50-step parity tests sole contact on 15 deg
        pitch = math.radians(-15.0)  # +X ascends at 15 deg
        add_floor_box("ramp15", 0.0, 0.0, FLOOR_Z_BASE, 2.2, 2.0, 0.15, pitch=pitch, center_z_override=-0.15 / math.cos(pitch) + FLOOR_Z_BASE)
        spawn_pos = (cx, cy, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M + 0.0055)
        spawn_quat = (1.0, 0.0, 0.0, 0.0)

    elif tile_id == "slope_15deg_wide":
        category = "slopes_multi"
        pitch = math.radians(-15.0)  # +X ascends at 15 deg; continuous 9 m x 9 m plane matching Jolt Suite A
        add_floor_box(
            "ramp15_wide",
            0.0,
            0.0,
            FLOOR_Z_BASE,
            4.5,
            4.5,
            0.25,
            pitch=pitch,
            friction=(0.78, 0.01, 0.002),
            center_z_override=-0.25 / math.cos(pitch) + FLOOR_Z_BASE,
        )
        spawn_pos = (cx, cy, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M + 0.0055)
        spawn_quat = (1.0, 0.0, 0.0, 0.0)

    elif tile_id == "slopes_multi":
        spawn_pos = (cx + OBSTACLE_APRON_SPAWN_LX_M, cy, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M)
        add_floor_box("apron", -0.30, 0.0, FLOOR_Z_BASE, 0.55, 1.20)
        # +18 deg ascent ramp, -18 deg descent ramp, lateral +15 deg side slope, convex trimesh wave
        p18 = math.radians(-18.0)
        add_floor_box("up18", 0.85, 0.0, FLOOR_Z_BASE + 0.18, 0.70, 0.90, 0.12, pitch=p18, center_z_override=FLOOR_Z_BASE + 0.18 - 0.12)
        add_floor_box("crest", 1.75, 0.0, FLOOR_Z_BASE + 0.38, 0.35, 0.90)
        add_floor_box("down18", 2.45, 0.0, FLOOR_Z_BASE + 0.18, 0.70, 0.90, 0.12, pitch=-p18, center_z_override=FLOOR_Z_BASE + 0.18 - 0.12)
        add_floor_box("side15", 0.95, 1.40, FLOOR_Z_BASE + 0.04, 1.00, 0.65, 0.12, roll=math.radians(15.0), center_z_override=FLOOR_Z_BASE + 0.04 - 0.12)
        _add_convex_prism_trimesh(
            spec,
            wb,
            prefix + "wave_wedge",
            pos=(cx + 0.95, cy - 1.35, FLOOR_Z_BASE),
            half_x=0.65,
            half_y=0.55,
            base_z=-0.20,
            top_z_front=0.14,
            top_z_back=0.0,
        )
        floor_names.append(prefix + "wave_wedge")
        has_trimesh = True

    elif tile_id == "stairs_10cm":
        category = "stairs_varied"
        add_floor_box("landing", -0.35, 0.0, FLOOR_Z_BASE, 0.50, 1.50)
        for k in range(4):
            riser = 0.10 * (k + 1)
            add_floor_box(f"step_{k}", 0.30 + 0.30 * k, 0.0, FLOOR_Z_BASE + riser, 0.15, 1.50)

    elif tile_id == "stairs_varied":
        spawn_pos = (cx + OBSTACLE_APRON_SPAWN_LX_M, cy, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M)
        add_floor_box("landing0", -0.35, 0.0, FLOOR_Z_BASE, 0.50, 1.20)
        cur_x = 0.15
        cur_z = FLOOR_Z_BASE
        for k, (riser, tread) in enumerate([(0.06, 0.28), (0.09, 0.32), (0.12, 0.36), (0.08, 0.40)]):
            cur_z += riser
            add_floor_box(f"step_{k}", cur_x + 0.5 * tread, 0.0, cur_z, 0.5 * tread, 0.90)
            cur_x += tread
        # Flat mid-landing + 45 deg diagonal stair steps
        add_floor_box("mid_landing", cur_x + 0.30, 0.0, cur_z, 0.30, 0.90)
        diag_yaw = math.radians(45.0)
        for k in range(3):
            add_floor_box(
                f"diag_{k}",
                cur_x + 0.78 + 0.22 * k,
                0.78 + 0.22 * k,
                cur_z + 0.08 * (k + 1),
                0.15,
                0.65,
                yaw=diag_yaw,
            )

    elif tile_id == "stepping_stones_beams":
        spawn_pos = (cx + OBSTACLE_APRON_SPAWN_LX_M, cy, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M)
        add_floor_box("start", -0.25, 0.0, FLOOR_Z_BASE, 0.45, 0.90)
        # Discrete stepping stones with gaps + narrow balance beam
        stones = [
            (0.46, -0.14, 0.01, 0.17, 0.16),
            (0.90, 0.14, -0.02, 0.17, 0.16),
            (1.36, -0.12, 0.03, 0.18, 0.16),
            (1.82, 0.12, 0.00, 0.17, 0.16),
        ]
        for k, (lx, ly, dz, hx, hy) in enumerate(stones):
            add_floor_box(f"stone_{k}", lx, ly, FLOOR_Z_BASE + dz, hx, hy)
        add_floor_box("beam", 1.20, 0.75, FLOOR_Z_BASE + 0.02, 0.95, 0.12)

    elif tile_id == "gap_20cm":
        category = "gaps_trenches"
        # Near pad ends at +0.14m, far pad starts at +0.34m -> exact 0.20m gap directly ahead
        add_floor_box("near", -0.46, 0.0, FLOOR_Z_BASE, 0.60, 1.50)
        add_floor_box("far", 0.94, 0.0, FLOOR_Z_BASE, 0.60, 1.50)

    elif tile_id == "gaps_trenches":
        spawn_pos = (cx + OBSTACLE_APRON_SPAWN_LX_M, cy, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M)
        # 12 cm level gap, 22 cm level gap, 28 cm +8 cm height-offset gap
        add_floor_box("pad0", -0.40, 0.0, FLOOR_Z_BASE, 0.54, 1.20)
        add_floor_box("pad1", 0.61, 0.0, FLOOR_Z_BASE, 0.35, 1.20)  # 0.12 m gap [0.14, 0.26]
        add_floor_box("pad2", 1.53, 0.0, FLOOR_Z_BASE, 0.35, 1.20)  # 0.22 m gap [0.96, 1.18]
        add_floor_box("pad3", 2.56, 0.0, FLOOR_Z_BASE + 0.08, 0.40, 1.20)  # 0.28 m +8 cm offset gap [1.88, 2.16]

    elif tile_id == "curbs_dropoffs":
        spawn_pos = (cx + OBSTACLE_APRON_SPAWN_LX_M, cy, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M)
        add_floor_box("base", -0.35, 0.0, FLOOR_Z_BASE, 0.55, 1.30)
        add_floor_box("curb_12", 0.70, 0.0, FLOOR_Z_BASE + 0.12, 0.50, 1.30)
        add_floor_box("curb_18", 1.65, 0.0, FLOOR_Z_BASE + 0.18, 0.45, 1.30)
        add_floor_box("drop_15", 2.55, 0.0, FLOOR_Z_BASE - 0.15, 0.45, 1.30)

    elif tile_id == "rough_cobbles":
        # Continuous mortar subfloor under +-4..6 cm cobbles + flat central support + tilted boxes/trimeshes
        add_floor_box("subfloor", 0.48, 0.0, FLOOR_Z_BASE - 0.055, 1.65, 1.20, rgba=(0.30, 0.31, 0.33, 1.0))
        add_floor_box("center_pad", 0.0, 0.0, FLOOR_Z_BASE, 0.28, 0.35)
        for ix in range(-2, 5):
            for iy in range(-2, 3):
                if ix == 0 and iy == 0:
                    continue
                lx = 0.48 * ix
                ly = 0.46 * iy
                dz = float(rng.uniform(-0.045, 0.055))
                r = float(rng.uniform(-0.14, 0.14))
                p = float(rng.uniform(-0.14, 0.14))
                if (ix + iy) % 2 == 0:
                    add_floor_box(f"cbox_{ix}_{iy}", lx, ly, FLOOR_Z_BASE + dz, 0.22, 0.21, 0.15, roll=r, pitch=p)
                else:
                    _add_convex_prism_trimesh(
                        spec,
                        wb,
                        prefix + f"cmesh_{ix}_{iy}",
                        pos=(cx + lx, cy + ly, FLOOR_Z_BASE),
                        half_x=0.22,
                        half_y=0.21,
                        base_z=-0.20,
                        top_z_front=dz + 0.025,
                        top_z_back=dz - 0.025,
                        tilt_y_left=0.02 * (1 if (ix % 2 == 0) else -1),
                    )
                    floor_names.append(prefix + f"cmesh_{ix}_{iy}")
                    has_trimesh = True

    elif tile_id == "overhangs":
        add_floor_box("floor", 0.40, 0.0, FLOOR_Z_BASE, 2.00, 1.40)
        # Overhead beams at 0.78 m (standing), 0.62 m (moderate crouch), 0.50 m (deep crouch) clearance (group=4, ignored by floor scan)
        add_overhang("beam_high_78", 0.55, 0.0, FLOOR_Z_BASE + 0.78, 0.20, 1.30)
        add_overhang("beam_mid_62", 1.15, 0.0, FLOOR_Z_BASE + 0.62, 0.20, 1.30)
        add_overhang("beam_low_50", 1.75, 0.0, FLOOR_Z_BASE + 0.50, 0.20, 1.30)

    elif tile_id == "friction_compliance":
        # Split left/right low vs high friction + compliant soft pad
        add_floor_box("spawn_pad", -0.35, 0.0, FLOOR_Z_BASE, 0.50, 1.20, friction=(0.65, 0.01, 0.002))
        add_floor_box("low_mu_left", 0.85, 0.55, FLOOR_Z_BASE, 0.70, 0.55, friction=(0.25, 0.01, 0.002), rgba=(0.55, 0.78, 0.90, 1.0))
        add_floor_box("high_mu_right", 0.85, -0.55, FLOOR_Z_BASE, 0.70, 0.55, friction=(1.60, 0.02, 0.004), rgba=(0.35, 0.35, 0.40, 1.0))
        add_floor_box("soft_pad", 2.15, 0.0, FLOOR_Z_BASE, 0.60, 1.10, friction=(0.80, 0.01, 0.002), solref=(0.035, 1.0), rgba=(0.35, 0.65, 0.45, 1.0))
        if include_micro_lips:
            for lidx, (lx, h_m, hx) in enumerate([(0.48, 0.016, 0.04), (1.35, 0.032, 0.05)]):
                add_floor_box(
                    f"train_lip_{lidx}",
                    lx,
                    0.0,
                    FLOOR_Z_BASE + h_m,
                    hx,
                    1.05,
                    hz=0.05,
                    rgba=(0.68, 0.56, 0.32, 1.0),
                )

    elif tile_id == "dynamic_perturb":
        # Tilting mocap platform directly under spawn + surrounding floor apron
        m_name = prefix + "tilting_platform"
        m_body = wb.add_body(name=m_name, mocap=True, pos=[cx, cy, FLOOR_Z_BASE - 0.10])
        gname = prefix + "platform_geom"
        _add_box_geom(
            m_body,
            gname,
            pos=(0.0, 0.0, 0.0),
            size=(1.10, 1.10, 0.10),
            group=V3_TERRAIN_FLOOR_GROUP,
            rgba=(0.62, 0.56, 0.42, 1.0),
        )
        floor_names.append(gname)
        mocap_name = m_name
        add_floor_box("apron", 1.80, 0.0, FLOOR_Z_BASE, 0.70, 1.30)

    elif tile_id == "standup_clutter":
        # +/-20 deg slopes, stair step, tilted cobble, and wall/corner enclosure
        add_floor_box("floor", 0.0, 0.0, FLOOR_Z_BASE, 1.80, 1.80)
        add_floor_box("slope_20", 0.85, -0.75, FLOOR_Z_BASE + 0.06, 0.55, 0.55, 0.10, pitch=math.radians(-20.0))
        add_floor_box("edge_step", -0.85, 0.75, FLOOR_Z_BASE + 0.10, 0.50, 0.50)
        _add_convex_prism_trimesh(
            spec,
            wb,
            prefix + "clutter_cobble",
            pos=(cx + 0.75, cy + 0.75, FLOOR_Z_BASE),
            half_x=0.35,
            half_y=0.35,
            base_z=-0.10,
            top_z_front=0.06,
            top_z_back=0.02,
            tilt_y_left=0.03,
        )
        floor_names.append(prefix + "clutter_cobble")
        has_trimesh = True
        # Corner enclosure walls (height 0.45 m)
        add_floor_box("wall_n", 0.0, 1.75, FLOOR_Z_BASE + 0.45, 1.80, 0.08, 0.25)
        add_floor_box("wall_e", 1.75, 0.0, FLOOR_Z_BASE + 0.45, 0.08, 1.80, 0.25)

    elif tile_id == "sensor_actuator_dr":
        add_floor_box("base", 0.0, 0.0, FLOOR_Z_BASE, 1.20, 1.40)
        add_floor_box("step_dr", 1.50, 0.0, FLOOR_Z_BASE + 0.09, 0.35, 1.40)

    elif tile_id == "open_rough_flat":
        category = "flat_micro"
        spawn_pos = (cx, cy, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M)
        # Continuous 24 m x 24 m sub-base slab at dz = -0.014 m (zero gaps across [-12, +12]^2)
        add_floor_box(
            "base",
            0.0,
            0.0,
            FLOOR_Z_BASE - 0.014,
            12.0,
            12.0,
            rgba=(0.38, 0.41, 0.45, 1.0),
        )
        # Level central spawn apron so initial stand has full multi-point sole contact at FLOOR_Z_BASE
        add_floor_box(
            "spawn_pad",
            0.0,
            0.0,
            FLOOR_Z_BASE,
            1.60,
            1.60,
            rgba=(0.45, 0.49, 0.54, 1.0),
        )
        # Continuous >=20 m East-West runway (y in [-1.8, +1.8]) with subtle undulations (corners strictly in [-0.014, +0.018] m)
        ew_panels = (
            (-2.90, 0.0, 0.002, 1.35, 1.80, 0.00, 0.30),
            (-5.55, 0.0, -0.003, 1.35, 1.80, 0.22, -0.32),
            (-8.20, 0.0, 0.003, 1.35, 1.80, -0.22, 0.28),
            (-10.65, 0.0, 0.000, 1.25, 1.80, 0.00, -0.25),
            (2.90, 0.0, 0.002, 1.35, 1.80, 0.00, -0.30),
            (5.55, 0.0, -0.002, 1.35, 1.80, -0.22, 0.32),
            (8.20, 0.0, 0.003, 1.35, 1.80, 0.22, -0.30),
            (10.65, 0.0, 0.001, 1.25, 1.80, 0.00, 0.25),
        )
        for idx, (lx, ly, dz, hx, hy, r_deg, p_deg) in enumerate(ew_panels):
            shade = 0.44 + 0.025 * (idx % 2)
            add_floor_box(
                f"ew_{idx}",
                lx,
                ly,
                FLOOR_Z_BASE + dz,
                hx,
                hy,
                roll=math.radians(r_deg),
                pitch=math.radians(p_deg),
                rgba=(shade, shade + 0.03, shade + 0.06, 1.0),
            )
        # Continuous >=20 m North-South runway (x in [-1.7, +1.7]) with subtle undulations (corners strictly in [-0.014, +0.018] m)
        ns_panels = (
            (0.0, -2.90, 0.002, 1.70, 1.35, -0.30, 0.00),
            (0.0, -5.55, -0.003, 1.70, 1.35, 0.32, 0.22),
            (0.0, -8.20, 0.003, 1.70, 1.35, -0.28, -0.22),
            (0.0, -10.65, 0.000, 1.70, 1.25, 0.25, 0.00),
            (0.0, 2.90, 0.002, 1.70, 1.35, 0.30, 0.00),
            (0.0, 5.55, -0.002, 1.70, 1.35, -0.32, -0.22),
            (0.0, 8.20, 0.003, 1.70, 1.35, 0.30, 0.22),
            (0.0, 10.65, 0.001, 1.70, 1.25, -0.25, 0.00),
        )
        for idx, (lx, ly, dz, hx, hy, r_deg, p_deg) in enumerate(ns_panels):
            shade = 0.43 + 0.025 * ((idx + 1) % 2)
            add_floor_box(
                f"ns_{idx}",
                lx,
                ly,
                FLOOR_Z_BASE + dz,
                hx,
                hy,
                roll=math.radians(r_deg),
                pitch=math.radians(p_deg),
                rgba=(shade, shade + 0.03, shade + 0.06, 1.0),
            )
        # Deterministic curved-runway & varied-roughness outer quadrant patches (all corners strictly in [-0.014, +0.018], tilt <= 2.4 deg)
        pg_rng = np.random.default_rng(20261218)
        quad_centers = (
            (4.8, 4.8), (8.4, 4.8), (4.8, 8.4), (8.4, 8.4),
            (-4.8, 4.8), (-8.4, 4.8), (-4.8, 8.4), (-8.4, 8.4),
            (4.8, -4.8), (8.4, -4.8), (4.8, -8.4), (8.4, -8.4),
            (-4.8, -4.8), (-8.4, -4.8), (-4.8, -8.4), (-8.4, -8.4),
        )
        for qidx, (qx, qy) in enumerate(quad_centers):
            # Broad curved-runway pad (stays inside [-11.5, +11.5] and outside central spawn apron)
            hx = 1.65
            hy = 1.65
            r_deg = float(pg_rng.uniform(-0.22, 0.22))
            p_deg = float(pg_rng.uniform(-0.22, 0.22))
            max_corner = hx * math.sin(math.radians(abs(p_deg))) + hy * math.sin(math.radians(abs(r_deg)))
            dz_pad = float(pg_rng.uniform(-0.005, 0.004))
            dz_pad = min(dz_pad, 0.016 - max_corner)
            tint = 0.41 + 0.03 * (qidx % 3)
            add_floor_box(
                f"quad_{qidx}",
                qx,
                qy,
                FLOOR_Z_BASE + dz_pad,
                hx,
                hy,
                roll=math.radians(r_deg),
                pitch=math.radians(p_deg),
                rgba=(tint, tint + 0.02, tint + 0.04, 1.0),
            )
            # Smaller superimposed low-profile micro-roughness patch (<= 2.2 deg slope, all corners <= +0.018 m)
            ox = float(pg_rng.uniform(-0.95, 0.95))
            oy = float(pg_rng.uniform(-0.95, 0.95))
            px = float(np.clip(qx + ox, -10.8, 10.8))
            py = float(np.clip(qy + oy, -10.8, 10.8))
            phx = float(pg_rng.uniform(0.55, 0.90))
            phy = float(pg_rng.uniform(0.55, 0.90))
            pr_deg = float(pg_rng.uniform(-1.5, 1.5))
            pp_deg = float(pg_rng.uniform(-1.5, 1.5))
            p_corner = phx * math.sin(math.radians(abs(pp_deg))) + phy * math.sin(math.radians(abs(pr_deg)))
            if p_corner > 0.011:
                scale_t = 0.011 / p_corner
                pr_deg *= scale_t
                pp_deg *= scale_t
                p_corner = 0.011
            dz_hi = 0.0175 - p_corner
            dz_lo = min(dz_hi, max(-0.006, dz_pad + 0.001))
            dz_micro = float(pg_rng.uniform(dz_lo, dz_hi))
            add_floor_box(
                f"rough_{qidx}",
                px,
                py,
                FLOOR_Z_BASE + dz_micro,
                phx,
                phy,
                hz=0.06,
                roll=math.radians(pr_deg),
                pitch=math.radians(pp_deg),
                rgba=(0.48 + 0.03 * (qidx % 2), 0.46, 0.42, 1.0),
            )
        # 8 gentle micro-slope transition ramps bridging outer quadrants and runways (<= 2.0 deg, peak <= +0.016 m)
        bridge_specs = (
            (3.2, 2.5, 0.004, 0.65, 0.55, 1.2, -1.0),
            (-3.2, 2.5, 0.003, 0.65, 0.55, -1.2, 1.0),
            (3.2, -2.5, 0.005, 0.65, 0.55, -1.1, -1.1),
            (-3.2, -2.5, 0.002, 0.65, 0.55, 1.1, 1.1),
            (6.8, 2.6, 0.006, 0.70, 0.55, 0.9, 1.2),
            (-6.8, -2.6, 0.005, 0.70, 0.55, -0.9, -1.2),
            (2.6, 6.8, 0.004, 0.55, 0.70, -1.2, 0.9),
            (-2.6, -6.8, 0.005, 0.55, 0.70, 1.2, -0.9),
        )
        for bidx, (bx, by, bdz, bhx, bhy, br_deg, bp_deg) in enumerate(bridge_specs):
            b_corner = bhx * math.sin(math.radians(abs(bp_deg))) + bhy * math.sin(math.radians(abs(br_deg)))
            if b_corner > 0.011:
                sc = 0.011 / b_corner
                br_deg *= sc
                bp_deg *= sc
                b_corner = 0.011
            bdz_c = min(bdz, 0.0175 - b_corner)
            add_floor_box(
                f"bridge_{bidx}",
                bx,
                by,
                FLOOR_Z_BASE + bdz_c,
                bhx,
                bhy,
                hz=0.06,
                roll=math.radians(br_deg),
                pitch=math.radians(bp_deg),
                rgba=(0.46, 0.47, 0.45, 1.0),
            )

    elif tile_id == "slopes_graded":
        category = "slopes_multi"
        # 4 parallel flush zero-void smooth ramp lanes (spawn centers y = -1.65, -0.55, +0.55, +1.65) at 6, 10, 14, 17 deg:
        # flush Y coverage y in [-2.85,-1.10], [-1.10,0.00], [0.00,+1.10], [+1.10,+2.85] (zero cross-lane cracks & 0/187 void borders),
        # extended flat entry apron [-1.00, 0.00], flush ascending ramp [0.00, 1.40], flat crest [1.40, 2.00],
        # flush descending ramp [2.00, 3.40], extended exit pad [3.40, 4.60].
        spawn_pos = (cx - 0.18, cy + GRADED_LANE_YS[0], FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M)
        graded_y_boxes = ((-1.975, 0.875), (-0.55, 0.55), (0.55, 0.55), (1.975, 0.875))
        ramp_len = 1.40
        ramp_hz = 0.12
        for li, ((by, hy), deg) in enumerate(zip(graded_y_boxes, SLOPES_GRADED_DEGS, strict=True)):
            th = math.radians(deg)
            h_top = ramp_len * math.tan(th)
            ramp_hx = 0.5 * ramp_len / math.cos(th)
            # Entry apron [-1.00, 0.00]
            add_floor_box(f"l{li}_apron", -0.50, by, FLOOR_Z_BASE, 0.50, hy, hz=0.25)
            # Exact flush ascending ramp [0.00, 1.40]: top face passes through (0.00, FLOOR_Z_BASE) and (1.40, FLOOR_Z_BASE + h_top)
            up_cx = 0.5 * ramp_len + ramp_hz * math.sin(th)
            up_cz = FLOOR_Z_BASE + 0.5 * h_top - ramp_hz * math.cos(th)
            add_floor_box(
                f"l{li}_up",
                up_cx,
                by,
                FLOOR_Z_BASE + 0.5 * h_top,
                ramp_hx,
                hy,
                ramp_hz,
                pitch=-th,
                center_z_override=up_cz,
                rgba=(0.44 + 0.03 * li, 0.50, 0.54, 1.0),
            )
            # Flat crest [1.40, 2.00] (solid slab reaching below FLOOR_Z_BASE)
            crest_hz = max(0.25, 0.5 * (h_top + 0.30))
            add_floor_box(f"l{li}_crest", 1.70, by, FLOOR_Z_BASE + h_top, 0.30, hy, hz=crest_hz)
            # Exact flush descending ramp [2.00, 3.40]: top face passes through (2.00, FLOOR_Z_BASE + h_top) and (3.40, FLOOR_Z_BASE)
            dn_cx = 2.00 + 0.5 * ramp_len - ramp_hz * math.sin(th)
            dn_cz = FLOOR_Z_BASE + 0.5 * h_top - ramp_hz * math.cos(th)
            add_floor_box(
                f"l{li}_down",
                dn_cx,
                by,
                FLOOR_Z_BASE + 0.5 * h_top,
                ramp_hx,
                hy,
                ramp_hz,
                pitch=th,
                center_z_override=dn_cz,
                rgba=(0.42 + 0.03 * li, 0.48, 0.54, 1.0),
            )
            # Extended flat exit pad [3.40, 4.60]
            add_floor_box(f"l{li}_exit", 4.00, by, FLOOR_Z_BASE, 0.60, hy, hz=0.25)

    elif tile_id == "stairs_graded":
        category = "stairs_varied"
        # 4 parallel flush zero-void symmetric 5-step ascent + 1.20 m top landing + 5-step descent + 1.20 m exit pad
        # (risers 4.0, 6.5, 9.0, 11.5 cm; 34 cm treads; extended [-1.50, 0.00] entry apron; 0/187 void cells everywhere).
        spawn_pos = (cx - 0.18, cy + GRADED_LANE_YS[0], FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M)
        graded_y_boxes = ((-1.975, 0.875), (-0.55, 0.55), (0.55, 0.55), (1.975, 0.875))
        tread = 0.34
        for li, ((by, hy), riser) in enumerate(zip(graded_y_boxes, STAIRS_GRADED_RISERS_M, strict=True)):
            add_floor_box(f"l{li}_apron", -0.75, by, FLOOR_Z_BASE, 0.75, hy, hz=0.25)
            for k in range(5):
                step_top = FLOOR_Z_BASE + (k + 1) * riser
                step_hz = max(0.20, 0.5 * ((k + 1) * riser + 0.20))
                add_floor_box(
                    f"l{li}_s{k}",
                    tread * (k + 0.5),
                    by,
                    step_top,
                    0.5 * tread,
                    hy,
                    hz=step_hz,
                    rgba=(0.45 + 0.03 * li, 0.47 + 0.02 * (k % 2), 0.52, 1.0),
                )
            top_z = FLOOR_Z_BASE + 5.0 * riser
            land_hz = max(0.25, 0.5 * (5.0 * riser + 0.25))
            add_floor_box(f"l{li}_top", 5.0 * tread + 0.60, by, top_z, 0.60, hy, hz=land_hz)
            # Symmetric 5-step descent back to FLOOR_Z_BASE ([2.90, 4.60]) + 1.20 m exit pad ([4.60, 5.80])
            d_start = 5.0 * tread + 1.20
            for k in range(5):
                d_level = 4 - k
                d_top = FLOOR_Z_BASE + d_level * riser
                d_hz = max(0.20, 0.5 * (d_level * riser + 0.20))
                add_floor_box(
                    f"l{li}_d{k}",
                    d_start + tread * (k + 0.5),
                    by,
                    d_top,
                    0.5 * tread,
                    hy,
                    hz=d_hz,
                    rgba=(0.43 + 0.03 * li, 0.46 + 0.02 * (k % 2), 0.52, 1.0),
                )
            add_floor_box(f"l{li}_exit", d_start + 5.0 * tread + 0.60, by, FLOOR_Z_BASE, 0.60, hy, hz=0.25)

    elif tile_id == "gaps_graded":
        category = "gaps_trenches"
        # 4 parallel flush-Y dual-gap lanes (widths 10, 14, 18, 22 cm):
        # extended entry apron [-1.50, 0.00] (0 rear voids even at lx=-0.95 long-approach),
        # gap 1 [0.00, w], mid pad 0.55 m, gap 2 [0.55+w, 0.55+2w], extended far pad 1.20 m.
        # Zero border/apron voids; voids exist strictly inside the real frontal trenches!
        spawn_pos = (cx - 0.18, cy + GRADED_LANE_YS[0], FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M)
        graded_y_boxes = ((-1.975, 0.875), (-0.55, 0.55), (0.55, 0.55), (1.975, 0.875))
        for li, ((by, hy), gw) in enumerate(zip(graded_y_boxes, GAPS_GRADED_WIDTHS_M, strict=True)):
            add_floor_box(f"l{li}_apron", -0.75, by, FLOOR_Z_BASE, 0.75, hy, hz=0.25)
            add_floor_box(
                f"l{li}_mid",
                gw + 0.275,
                by,
                FLOOR_Z_BASE,
                0.275,
                hy,
                hz=0.25,
                rgba=(0.46 + 0.03 * li, 0.49, 0.50, 1.0),
            )
            add_floor_box(
                f"l{li}_far",
                2.0 * gw + 0.55 + 0.60,
                by,
                FLOOR_Z_BASE,
                0.60,
                hy,
                hz=0.25,
                rgba=(0.44 + 0.03 * li, 0.48, 0.52, 1.0),
            )

    else:
        raise ValueError(f"Unknown V3 terrain tile id {tile_id!r}; expected one of {V3_ALL_TILES}")

    return TerrainTileSpec(
        tile_id=tile_id,
        category=category,
        center_xy=(cx, cy),
        spawn_pos=spawn_pos,
        spawn_quat_wxyz=spawn_quat,
        floor_geom_names=tuple(floor_names),
        overhang_geom_names=tuple(overhang_names),
        mocap_body_name=mocap_name,
        has_trimesh=has_trimesh,
    )


def _prepare_base_spec(
    mass: str,
    *,
    implicit_kd: bool = V3_IMPLICIT_KD,
    physics_dt: float = V3_PHYSICS_DT,
) -> mujoco.MjSpec:
    source_identity(mass)
    spec = mujoco.MjSpec.from_file(str(source_directory(mass) / "robot.xml"))
    configure_v3_implicit_model_spec(
        spec,
        mass,
        physics_dt=physics_dt,
        implicit_kd=implicit_kd,
        enable_multiccd=True,
    )
    # Lower default plane out of gap/dropoff zones and exclude it from physics & height-scan
    ground = spec.geom("ground")
    ground.pos = [0.0, 0.0, VOID_FLOOR_Z]
    ground.group = 5
    ground.contype = 0
    ground.conaffinity = 0
    return spec


def build_v3_tile_spec(
    mass: str = "light",
    tile_id: str = "flat",
    *,
    seed: int = 17,
    implicit_kd: bool = V3_IMPLICIT_KD,
    physics_dt: float = V3_PHYSICS_DT,
    include_micro_lips: bool = False,
) -> tuple[mujoco.MjSpec, TerrainTileSpec]:
    """Build an in-memory MjSpec for a single Goose V3 terrain tile (no hfields)."""
    spec = _prepare_base_spec(mass, implicit_kd=implicit_kd, physics_dt=physics_dt)
    rng = np.random.default_rng(seed)
    tile = _populate_tile(spec, tile_id, (0.0, 0.0), rng, include_micro_lips=include_micro_lips)
    return spec, tile


def build_v3_tile_model(
    mass: str = "light",
    tile_id: str = "flat",
    *,
    seed: int = 17,
    implicit_kd: bool = V3_IMPLICIT_KD,
    physics_dt: float = V3_PHYSICS_DT,
    include_micro_lips: bool = False,
) -> tuple[mujoco.MjModel, ArenaLayout]:
    """Compile a single-tile CPU/MJWarp MuJoCo 3.15.0 model and layout."""
    spec, tile = build_v3_tile_spec(
        mass,
        tile_id,
        seed=seed,
        implicit_kd=implicit_kd,
        physics_dt=physics_dt,
        include_micro_lips=include_micro_lips,
    )
    model = spec.compile()
    if model.nhfield != 0:
        raise RuntimeError(f"V3 terrain forbids MuJoCo hfields, found nhfield={model.nhfield}")
    floor_ids = {tile.tile_id: tuple(int(model.geom(n).id) for n in tile.floor_geom_names)}
    overhang_ids = tuple(int(model.geom(n).id) for n in tile.overhang_geom_names)
    mocap_bid = int(model.body(tile.mocap_body_name).id) if tile.mocap_body_name else None
    layout = ArenaLayout(
        tiles=(tile,),
        tile_by_id={tile.tile_id: tile},
        floor_geom_ids_by_tile=floor_ids,
        overhang_geom_ids=overhang_ids,
        mocap_body_id=mocap_bid,
    )
    return model, layout


def build_v3_arena_model(
    mass: str = "light",
    *,
    categories: Sequence[str] = V3_TERRAIN_CATEGORIES,
    seed: int = 17,
    implicit_kd: bool = V3_IMPLICIT_KD,
    physics_dt: float = V3_PHYSICS_DT,
    include_micro_lips: bool = False,
) -> tuple[mujoco.MjModel, ArenaLayout]:
    """Build and compile the multi-category 12-tile procedural terrain arena (no hfields)."""
    spec = _prepare_base_spec(mass, implicit_kd=implicit_kd, physics_dt=physics_dt)
    rng = np.random.default_rng(seed)
    tiles: list[TerrainTileSpec] = []
    grid_idx = 0
    for tile_id in categories:
        if tile_id == "open_rough_flat":
            cx, cy = OPEN_ROUGH_FLAT_ARENA_CENTER_XY
        elif tile_id == "micro_lips":
            cx, cy = MICRO_LIPS_ARENA_CENTER_XY
        elif tile_id == "slopes_graded":
            cx, cy = SLOPES_GRADED_ARENA_CENTER_XY
        elif tile_id == "stairs_graded":
            cx, cy = STAIRS_GRADED_ARENA_CENTER_XY
        elif tile_id == "gaps_graded":
            cx, cy = GAPS_GRADED_ARENA_CENTER_XY
        elif tile_id == "slope_15deg_wide":
            cx, cy = SLOPE_15DEG_WIDE_ARENA_CENTER_XY
        else:
            col = grid_idx % ARENA_GRID_COLS
            row = grid_idx // ARENA_GRID_COLS
            cx = col * ARENA_TILE_SPACING_M
            cy = row * ARENA_TILE_SPACING_M
            grid_idx += 1
        tiles.append(_populate_tile(spec, tile_id, (cx, cy), rng, include_micro_lips=include_micro_lips))
    model = spec.compile()
    if model.nhfield != 0:
        raise RuntimeError(f"V3 arena forbids MuJoCo hfields, found nhfield={model.nhfield}")

    floor_ids = {t.tile_id: tuple(int(model.geom(n).id) for n in t.floor_geom_names) for t in tiles}
    overhang_ids = tuple(int(model.geom(n).id) for t in tiles for n in t.overhang_geom_names)
    mocap_bids = [int(model.body(t.mocap_body_name).id) for t in tiles if t.mocap_body_name]
    layout = ArenaLayout(
        tiles=tuple(tiles),
        tile_by_id={t.tile_id: t for t in tiles},
        floor_geom_ids_by_tile=floor_ids,
        overhang_geom_ids=overhang_ids,
        mocap_body_id=mocap_bids[0] if mocap_bids else None,
    )
    return model, layout


def spawn_qpos_for_tile(
    model: mujoco.MjModel,
    tile: TerrainTileSpec,
    mass: str = "light",
    *,
    knee_bend: float | None = None,
) -> np.ndarray:
    """Return a clean initial 27-D stand qpos positioned on the tile's spawn surface."""
    c = source_directory(mass)
    import json

    contract = json.loads((c / "contract.json").read_text(encoding="utf-8"))
    q = np.asarray(contract["keyframes"]["stand_neutral"]["qpos"], dtype=np.float64).copy()
    q[:3] = tile.spawn_pos
    q[3:7] = tile.spawn_quat_wxyz
    eff_kb = (
        float(knee_bend)
        if knee_bend is not None
        else (
            OBSTACLE_APRON_SPAWN_KNEE_BEND_RAD
            if tile.tile_id in OBSTACLE_APRON_SPAWN_TILES or tile.tile_id == "micro_lips"
            else 0.0
        )
    )
    if eff_kb > 0.0:
        robot_spec = _v3_robot_spec(mass)
        q_kb = resting_center(robot_spec, eff_kb)
        q_kb[V3_BEAK_AXIS] = 0.0
        q[robot_spec.qpos_adr] = q_kb
        tmp = mujoco.MjData(model)
        tmp.qpos[:] = q
        mujoco.mj_kinematics(model, tmp)
        feet_ids = (int(model.body("left_ankle_roll").id), int(model.body("right_ankle_roll").id))
        toe_local = np.asarray(SOLE_TOE_LOCAL_XYZ, dtype=np.float64)
        heel_local = np.asarray(SOLE_HEEL_LOCAL_XYZ, dtype=np.float64)
        min_sole_z = min(
            float((tmp.xpos[b] + tmp.xmat[b].reshape(3, 3) @ pt)[2])
            for b in feet_ids
            for pt in (toe_local, heel_local)
        )
        q[2] += FLOOR_Z_BASE - min_sole_z
    if tile.tile_id == "slope_15deg":
        slope_rad = math.radians(15.0)
        q[int(model.jnt_qposadr[model.joint("right_ankle_pitch").id])] += slope_rad
        q[int(model.jnt_qposadr[model.joint("left_ankle_pitch").id])] -= slope_rad
    return q


def _sample_height_scan_at_world_xy(
    world_xy: Tensor,
    raw_height_scan: Tensor,
    root_pos: Tensor,
    root_quat: Tensor,
) -> tuple[Tensor, Tensor]:
    """Sample local world terrain Z and validity mask at arbitrary world XY from a 17x11 ego height-scan."""
    # world_xy: [N, M, 2], raw_height_scan: [N, 187], root_pos: [N, 3], root_quat: [N, 4] (w,x,y,z)
    dev = world_xy.device
    dtype = world_xy.dtype
    n, m, _ = world_xy.shape
    qw, qx, qy, qz = root_quat[:, 0], root_quat[:, 1], root_quat[:, 2], root_quat[:, 3]
    yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cy = torch.cos(yaw)[:, None]
    sy = torch.sin(yaw)[:, None]
    dx = world_xy[..., 0] - root_pos[:, 0:1]
    dy = world_xy[..., 1] - root_pos[:, 1:2]
    lx = cy * dx + sy * dy
    ly = -sy * dx + cy * dy

    step_x = (V3_HEIGHT_SCAN_X_MAX - V3_HEIGHT_SCAN_X_MIN) / float(V3_HEIGHT_SCAN_NX - 1)
    step_y = (V3_HEIGHT_SCAN_Y_MAX - V3_HEIGHT_SCAN_Y_MIN) / float(V3_HEIGHT_SCAN_NY - 1)
    u = ((lx - V3_HEIGHT_SCAN_X_MIN) / step_x).clamp(0.0, float(V3_HEIGHT_SCAN_NX - 1))
    v = ((ly - V3_HEIGHT_SCAN_Y_MIN) / step_y).clamp(0.0, float(V3_HEIGHT_SCAN_NY - 1))
    i0 = torch.floor(u).long().clamp(0, V3_HEIGHT_SCAN_NX - 2)
    j0 = torch.floor(v).long().clamp(0, V3_HEIGHT_SCAN_NY - 2)
    i1 = i0 + 1
    j1 = j0 + 1
    fu = (u - i0.to(dtype)).clamp(0.0, 1.0)
    fv = (v - j0.to(dtype)).clamp(0.0, 1.0)

    grid = raw_height_scan.reshape(n, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY).to(device=dev, dtype=dtype)
    bidx = torch.arange(n, device=dev)[:, None].expand(n, m)
    z00 = grid[bidx, i0, j0]
    z01 = grid[bidx, i0, j1]
    z10 = grid[bidx, i1, j0]
    z11 = grid[bidx, i1, j1]
    w00 = (1.0 - fu) * (1.0 - fv) * (z00 > -0.95).to(dtype)
    w01 = (1.0 - fu) * fv * (z01 > -0.95).to(dtype)
    w10 = fu * (1.0 - fv) * (z10 > -0.95).to(dtype)
    w11 = fu * fv * (z11 > -0.95).to(dtype)
    w_sum = w00 + w01 + w10 + w11
    valid = w_sum > 1e-6
    rel_z = torch.where(
        valid,
        (w00 * z00 + w01 * z01 + w10 * z10 + w11 * z11) / w_sum.clamp_min(1e-6),
        torch.full_like(w_sum, V3_HEIGHT_SCAN_MIN_M),
    )
    world_z = torch.where(valid, root_pos[:, 2:3] + rel_z, torch.full_like(rel_z, VOID_FLOOR_Z))
    return world_z, valid


def compute_sole_toe_heel_clearance(
    foot_body_pos: Tensor | np.ndarray,
    foot_rot: Tensor | np.ndarray,
    *,
    toe_terrain_z: Tensor | np.ndarray | None = None,
    heel_terrain_z: Tensor | np.ndarray | None = None,
    raw_height_scan: Tensor | np.ndarray | None = None,
    root_pos: Tensor | np.ndarray | None = None,
    root_quat: Tensor | np.ndarray | None = None,
    fallback_floor_z: Tensor | np.ndarray | float | None = None,
    void_clearance_m: float = 0.50,
) -> dict[str, Tensor]:
    """Compute exact world-space lowest sole clearance of toe & heel in ankle_roll body frame.

    Uses exact local extrema ``toe = (+0.124, 0.0, -0.071)`` and ``heel = (-0.052, 0.0, -0.071)``
    in each ``ankle_roll`` body frame (``xpos + xmat @ local_xyz``) evaluated against the local
    terrain height AT each point's world ``(x, y)`` (from exact raycasts or ego height-scan).
    Fixes the ``+17..51 mm`` ankle-center / xipos proxy overestimation.
    """
    fpos = torch.as_tensor(foot_body_pos, dtype=torch.float32)
    frot = torch.as_tensor(foot_rot, dtype=torch.float32, device=fpos.device)
    squeeze_batch = fpos.ndim == 2
    if squeeze_batch:
        fpos = fpos.unsqueeze(0)
        frot = frot.unsqueeze(0)
    if fpos.shape[-2:] != (2, 3) or frot.shape[-3:] != (2, 3, 3):
        raise ValueError(f"Expected foot_body_pos [...,2,3] & foot_rot [...,2,3,3], got {fpos.shape} & {frot.shape}")

    n = fpos.shape[0]
    toe_loc = fpos.new_tensor(SOLE_TOE_LOCAL_XYZ)
    heel_loc = fpos.new_tensor(SOLE_HEEL_LOCAL_XYZ)
    toe_pos = fpos + torch.einsum("nfij,j->nfi", frot, toe_loc)
    heel_pos = fpos + torch.einsum("nfij,j->nfi", frot, heel_loc)

    delta_th = toe_pos - heel_pos
    horiz_th = torch.sqrt(delta_th[..., 0].square() + delta_th[..., 1].square() + 1e-12)
    sole_pitch_rad = torch.atan2(delta_th[..., 2], horiz_th)

    if toe_terrain_z is not None and heel_terrain_z is not None:
        toe_tz = torch.as_tensor(toe_terrain_z, dtype=torch.float32, device=fpos.device).reshape(n, 2)
        heel_tz = torch.as_tensor(heel_terrain_z, dtype=torch.float32, device=fpos.device).reshape(n, 2)
        toe_valid = toe_tz > (VOID_FLOOR_Z + 0.5)
        heel_valid = heel_tz > (VOID_FLOOR_Z + 0.5)
    elif raw_height_scan is not None and root_pos is not None and root_quat is not None:
        scan_t = torch.as_tensor(raw_height_scan, dtype=torch.float32, device=fpos.device).reshape(n, V3_HEIGHT_SCAN_DIM)
        rp_t = torch.as_tensor(root_pos, dtype=torch.float32, device=fpos.device).reshape(n, 3)
        rq_t = torch.as_tensor(root_quat, dtype=torch.float32, device=fpos.device).reshape(n, 4)
        pts_xy = torch.cat((toe_pos[..., :2], heel_pos[..., :2]), dim=1)  # [N, 4, 2]
        tz_all, val_all = _sample_height_scan_at_world_xy(pts_xy, scan_t, rp_t, rq_t)
        toe_tz, heel_tz = tz_all[:, :2], tz_all[:, 2:]
        toe_valid, heel_valid = val_all[:, :2], val_all[:, 2:]
    elif fallback_floor_z is not None:
        fz = torch.as_tensor(fallback_floor_z, dtype=torch.float32, device=fpos.device)
        if fz.ndim == 0:
            fz = fz.expand(n, 2)
        elif fz.ndim == 1:
            fz = fz.reshape(n, 1).expand(n, 2)
        else:
            fz = fz.reshape(n, 2)
        toe_tz = fz
        heel_tz = fz
        toe_valid = torch.ones((n, 2), dtype=torch.bool, device=fpos.device)
        heel_valid = torch.ones((n, 2), dtype=torch.bool, device=fpos.device)
    else:
        raise ValueError(
            "compute_sole_toe_heel_clearance requires (toe_terrain_z & heel_terrain_z), "
            "(raw_height_scan & root_pos & root_quat), or fallback_floor_z"
        )

    void_val = torch.full((n, 2), float(void_clearance_m), dtype=torch.float32, device=fpos.device)
    toe_clear = torch.where(toe_valid, toe_pos[..., 2] - toe_tz, void_val)
    heel_clear = torch.where(heel_valid, heel_pos[..., 2] - heel_tz, void_val)
    min_clear = torch.minimum(toe_clear, heel_clear)

    out = {
        "min_clear": min_clear,
        "toe_clear": toe_clear,
        "heel_clear": heel_clear,
        "toe_pos": toe_pos,
        "heel_pos": heel_pos,
        "toe_terrain_z": toe_tz,
        "heel_terrain_z": heel_tz,
        "toe_valid": toe_valid,
        "heel_valid": heel_valid,
        "sole_pitch_rad": sole_pitch_rad,
    }
    if squeeze_batch:
        return {k: v.squeeze(0) for k, v in out.items()}
    return out


def query_sole_terrain_height_cpu(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    feet_ids: Sequence[int],
    *,
    ray_start_above_point_m: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cast 4 exact downward floor rays at left/right toe and heel world XY on CPU MuJoCo."""
    if model.nmocap > 0:
        mujoco.mj_kinematics(model, data)
    toe_loc = np.asarray(SOLE_TOE_LOCAL_XYZ, dtype=np.float64)
    heel_loc = np.asarray(SOLE_HEEL_LOCAL_XYZ, dtype=np.float64)
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomgroup = np.zeros(6, dtype=np.uint8)
    geomgroup[V3_TERRAIN_FLOOR_GROUP] = 1
    geomid = np.empty(1, dtype=np.int32)
    pnt = np.empty(3, dtype=np.float64)

    toe_pos = np.empty((2, 3), dtype=np.float64)
    heel_pos = np.empty((2, 3), dtype=np.float64)
    toe_tz = np.empty(2, dtype=np.float64)
    heel_tz = np.empty(2, dtype=np.float64)

    for fidx, bid in enumerate(feet_ids):
        bpos = data.xpos[bid]
        bmat = data.xmat[bid].reshape(3, 3)
        tp = bpos + bmat @ toe_loc
        hp = bpos + bmat @ heel_loc
        toe_pos[fidx] = tp
        heel_pos[fidx] = hp
        for pt, out_arr in ((tp, toe_tz), (hp, heel_tz)):
            z0 = float(pt[2]) + float(ray_start_above_point_m)
            pnt[0], pnt[1], pnt[2] = float(pt[0]), float(pt[1]), z0
            dist = float(mujoco.mj_ray(model, data, pnt, ray_dir, geomgroup, True, -1, geomid))
            out_arr[fidx] = VOID_FLOOR_Z if dist < 0.0 else (z0 - dist)
    return toe_pos, heel_pos, toe_tz, heel_tz


def query_height_scan_cpu(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    root_pos: np.ndarray | None = None,
    root_quat: np.ndarray | None = None,
    extero_valid: float = 1.0,
    ray_start_above_root_m: float = 1.5,
) -> np.ndarray:
    """Cast 17x11 downward floor rays in ego yaw frame on CPU MuJoCo (ignoring overhangs & robot geoms)."""
    if float(extero_valid) <= 0.5:
        return np.zeros(V3_HEIGHT_SCAN_DIM, dtype=np.float32)

    if model.nmocap > 0:
        mujoco.mj_kinematics(model, data)
    rp = np.asarray(data.qpos[:3] if root_pos is None else root_pos, dtype=np.float64)
    rq = np.asarray(data.qpos[3:7] if root_quat is None else root_quat, dtype=np.float64)
    world_xy = v3_height_scan_points_world(rp[:2], rq)

    ray_z0 = float(rp[2]) + float(ray_start_above_root_m)
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomgroup = np.zeros(6, dtype=np.uint8)
    geomgroup[V3_TERRAIN_FLOOR_GROUP] = 1
    geomid = np.empty(1, dtype=np.int32)
    pnt = np.empty(3, dtype=np.float64)
    out = np.empty(V3_HEIGHT_SCAN_DIM, dtype=np.float32)

    for i in range(V3_HEIGHT_SCAN_DIM):
        pnt[0] = float(world_xy[i, 0])
        pnt[1] = float(world_xy[i, 1])
        pnt[2] = ray_z0
        dist = float(mujoco.mj_ray(model, data, pnt, ray_dir, geomgroup, True, -1, geomid))
        if dist < 0.0:
            out[i] = V3_HEIGHT_SCAN_MIN_M
        else:
            hit_z = ray_z0 - dist
            rel_z = hit_z - float(rp[2])
            out[i] = float(np.clip(rel_z, V3_HEIGHT_SCAN_MIN_M, V3_HEIGHT_SCAN_MAX_M))
    return out


class V3CPUTerrainWorld:
    """Single-env 100 Hz implicit-PD CPU MuJoCo 3.15.0 world over any V3 terrain tile or arena."""

    def __init__(
        self,
        mass: str = "light",
        tile_id: str = "flat",
        *,
        hot: bool = False,
        seed: int = 17,
        implicit_kd: bool = V3_IMPLICIT_KD,
        arena: bool = False,
        categories: Sequence[str] | None = None,
        include_micro_lips: bool = False,
    ) -> None:
        self.mass = mass
        self.hot = bool(hot)
        self.tile_id = tile_id
        self.implicit_kd = bool(implicit_kd)
        if arena:
            arena_cats = V3_TERRAIN_CATEGORIES if categories is None else tuple(categories)
            self.model, self.layout = build_v3_arena_model(
                mass,
                categories=arena_cats,
                seed=seed,
                implicit_kd=implicit_kd,
                include_micro_lips=include_micro_lips,
            )
        else:
            self.model, self.layout = build_v3_tile_model(
                mass,
                tile_id,
                seed=seed,
                implicit_kd=implicit_kd,
                include_micro_lips=include_micro_lips,
            )
        self.tile = self.layout.tile_by_id[tile_id]
        self.data = mujoco.MjData(self.model)
        self.drive = V3ImplicitDrive(self.model, mass, hot=hot, implicit_kd=implicit_kd)
        self.spec = _v3_robot_spec(mass)
        self.torso_id = int(self.model.body("torso").id)
        self.head_body_id = int(self.model.body("head_roll").id)
        self.beak_site_id = int(self.model.site("beak_tip").id)
        self.feet_ids = [int(self.model.body(f"{side}_ankle_roll").id) for side in ("left", "right")]
        self.floor_geom_set = frozenset(
            gid for gids in self.layout.floor_geom_ids_by_tile.values() for gid in gids
        )
        self.env_geom_mask = np.array(
            [
                self.model.geom_bodyid[g] == 0
                or self.model.body_mocapid[self.model.geom_bodyid[g]] >= 0
                for g in range(self.model.ngeom)
            ],
            dtype=bool,
        )
        self.head_geom_mask = np.array(
            [
                any(tok in (self.model.geom(g).name or "") for tok in ("head", "bill", "beak"))
                for g in range(self.model.ngeom)
            ],
            dtype=bool,
        )
        self.steps = 0
        self.reset()

    def reset(self, *, tile_id: str | None = None, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None, hot: bool | None = None) -> None:
        if tile_id is not None:
            self.tile_id = tile_id
            self.tile = self.layout.tile_by_id[tile_id]
        if hot is not None:
            self.hot = bool(hot)
        self.drive = V3ImplicitDrive(self.model, self.mass, hot=self.hot, implicit_kd=self.implicit_kd)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = spawn_qpos_for_tile(self.model, self.tile, self.mass) if qpos is None else qpos
        if qvel is not None:
            self.data.qvel[:] = qvel
        self.steps = 0
        mujoco.mj_forward(self.model, self.data)

    def step(self, targets: np.ndarray, *, substeps: int = V3_SUBSTEPS, wrench: np.ndarray | None = None) -> dict[str, Any]:
        targets = np.asarray(targets, dtype=np.float64)
        lo, hi = self.drive.ranges.T
        if targets.shape != (V3_N_JOINTS,) or not np.isfinite(targets).all():
            raise ValueError("Expected finite 18-D radian target vector")
        if np.any(targets < lo - 1e-7) or np.any(targets > hi + 1e-7):
            raise ValueError("Position target outside V3 command bounds")

        foot_load_sub = np.zeros((substeps, 2), dtype=np.float64)
        foot_normal_sub = np.zeros((substeps, 2), dtype=np.float64)
        foot_fx_sub = np.zeros((substeps, 2), dtype=np.float64)
        foot_fy_sub = np.zeros((substeps, 2), dtype=np.float64)
        foot_horiz_force_sub = np.zeros((substeps, 2), dtype=np.float64)
        hb_sub: list[float] = []
        other_sub: list[float] = []
        self_pen_min = 0.0
        pos_power_max = 0.0
        peak_torque = 0.0
        hard_lo, hard_hi = self.spec.hard_ranges.T
        qadr = self.drive.qadr
        rom_excess_all18 = 0.0
        rom_excess_nonbeak = 0.0
        raw = np.zeros(6, dtype=np.float64)

        def _accum_rom() -> None:
            nonlocal rom_excess_all18, rom_excess_nonbeak
            q_j = self.data.qpos[qadr]
            ex = np.maximum(0.0, np.maximum(hard_lo - q_j, q_j - hard_hi))
            rom_excess_all18 = max(rom_excess_all18, float(np.max(ex)))
            nb = max(float(np.max(ex[:V3_BEAK_AXIS])), float(np.max(ex[V3_BEAK_AXIS + 1 :])))
            rom_excess_nonbeak = max(rom_excess_nonbeak, nb)

        for s in range(substeps):
            _accum_rom()
            self.data.xfrc_applied.fill(0.0)
            if wrench is not None:
                self.data.xfrc_applied[:] = wrench
            self.drive.apply(self.data, targets)
            mujoco.mj_step(self.model, self.data)
            rec = self.drive.observe(self.data)
            pos_power_max = max(pos_power_max, float(rec["positive_joint_power"]))
            peak_torque = max(peak_torque, float(np.max(np.abs(rec["actual_joint_torque"]))))
            self.drive.history.clear()
            self.steps += 1
            _accum_rom()

            hb_s = 0.0
            other_s = 0.0
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                e1 = bool(self.env_geom_mask[g1])
                e2 = bool(self.env_geom_mask[g2])
                if not e1 and not e2:
                    self_pen_min = min(self_pen_min, float(c.dist))
                    continue
                if e1 and e2:
                    continue
                mujoco.mj_contactForce(self.model, self.data, i, raw)
                fn = max(0.0, float(raw[0]))
                f_world = raw[:3] @ c.frame.reshape(3, 3)
                sign = 1.0 if e1 else -1.0
                fx = sign * float(f_world[0])
                fy = sign * float(f_world[1])
                signed_fz = max(0.0, sign * float(f_world[2]))
                other_g = g2 if e1 else g1
                other_b = int(self.model.geom_bodyid[other_g])
                if other_b in self.feet_ids:
                    fidx = self.feet_ids.index(other_b)
                    foot_load_sub[s, fidx] += signed_fz
                    foot_normal_sub[s, fidx] += fn
                    foot_fx_sub[s, fidx] += fx
                    foot_fy_sub[s, fidx] += fy
                elif self.head_geom_mask[other_g]:
                    hb_s += fn
                else:
                    other_s += fn
            foot_horiz_force_sub[s] = np.hypot(foot_fx_sub[s], foot_fy_sub[s])
            hb_sub.append(hb_s)
            other_sub.append(other_s)

        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        foot_load = foot_load_sub[-1]
        foot_normal = foot_normal_sub[-1]
        foot_horiz_force = np.max(foot_horiz_force_sub, axis=0) if substeps > 0 else np.zeros(2, dtype=np.float64)
        head_beak_n = max(hb_sub) if hb_sub else 0.0
        other_force_n = max(other_sub) if other_sub else 0.0
        foot_contact = (np.maximum(foot_load, foot_normal) > V3_FOOT_CONTACT_FORCE_THRESHOLD_N).astype(np.float32)
        head_z_m = min(
            float(self.data.xipos[self.head_body_id, 2]),
            float(self.data.site_xpos[self.beak_site_id, 2]),
        )
        foot_pos = np.stack([self.data.xipos[b].copy() for b in self.feet_ids], axis=0)
        foot_body_pos = np.stack([self.data.xpos[b].copy() for b in self.feet_ids], axis=0)
        foot_rot = np.stack([self.data.xmat[b].reshape(3, 3).copy() for b in self.feet_ids], axis=0)
        foot_up = np.array([float(self.data.xmat[b, 8]) for b in self.feet_ids], dtype=np.float64)
        _, _, toe_tz, heel_tz = query_sole_terrain_height_cpu(self.model, self.data, self.feet_ids)
        sole_info = compute_sole_toe_heel_clearance(
            foot_body_pos,
            foot_rot,
            toe_terrain_z=toe_tz,
            heel_terrain_z=heel_tz,
        )
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "foot_load": foot_load,
            "foot_normal": foot_normal,
            "foot_horiz_force": foot_horiz_force,
            "foot_horiz_force_sub": foot_horiz_force_sub,
            "foot_contact": foot_contact,
            "head_beak_force_n": head_beak_n,
            "head_beak_substeps_n": hb_sub,
            "other_force_n": other_force_n,
            "head_z_m": head_z_m,
            "torso_xipos_z_m": float(self.data.xipos[self.torso_id, 2]),
            "torso_com": self.data.subtree_com[self.torso_id].copy(),
            "torso_rot": self.data.xmat[self.torso_id].reshape(3, 3).copy(),
            "foot_pos": foot_pos,
            "foot_body_pos": foot_body_pos,
            "foot_rot": foot_rot,
            "foot_up": foot_up,
            "sole_clearance": sole_info["min_clear"].numpy(),
            "sole_toe_clear": sole_info["toe_clear"].numpy(),
            "sole_heel_clear": sole_info["heel_clear"].numpy(),
            "sole_pitch_rad": sole_info["sole_pitch_rad"].numpy(),
            "self_penetration_min_m": self_pen_min,
            "rom_excess_all18": rom_excess_all18,
            "rom_excess_nonbeak": rom_excess_nonbeak,
            "positive_power_w": pos_power_max,
            "peak_torque_nm": peak_torque,
            "max_thermal": float(np.max(self.drive.thermal)),
            "ncon": int(self.data.ncon),
        }

    def query_height_scan(self, *, extero_valid: float = 1.0) -> np.ndarray:
        return query_height_scan_cpu(self.model, self.data, extero_valid=extero_valid)

    def compute_sole_clearance(self) -> dict[str, Tensor]:
        """Compute exact toe/heel lowest sole clearance against local CPU MuJoCo floor rays."""
        mujoco.mj_kinematics(self.model, self.data)
        foot_body_pos = np.stack([self.data.xpos[b].copy() for b in self.feet_ids], axis=0)
        foot_rot = np.stack([self.data.xmat[b].reshape(3, 3).copy() for b in self.feet_ids], axis=0)
        _, _, toe_tz, heel_tz = query_sole_terrain_height_cpu(self.model, self.data, self.feet_ids)
        return compute_sole_toe_heel_clearance(
            foot_body_pos,
            foot_rot,
            toe_terrain_z=toe_tz,
            heel_terrain_z=heel_tz,
        )


class V3SensorActuatorDR:
    """Category-12 height-scan noise, patch masking, 1-2 frame lag, and 50% blind dropout DR."""

    def __init__(self, num_envs: int, device: torch.device | str, cfg: V3SensorActuatorDRConfig | None = None) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cfg = cfg or V3SensorActuatorDRConfig()
        self.rng = torch.Generator(device=self.device).manual_seed(self.cfg.seed)
        self.lag_buffer = torch.zeros((self.num_envs, 3, V3_HEIGHT_SCAN_DIM), device=self.device, dtype=torch.float32)
        self.env_lag = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.env_blind = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.reset(torch.ones(self.num_envs, device=self.device, dtype=torch.bool))

    def reset(self, mask: Tensor, initial_scan: Tensor | None = None) -> None:
        mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
        if not bool(mask.any()):
            return
        n = int(mask.sum().item())
        lo_lag, hi_lag = self.cfg.obs_lag_frames_range
        self.env_lag[mask] = torch.randint(lo_lag, hi_lag + 1, (n,), device=self.device, generator=self.rng)
        self.env_blind[mask] = (
            torch.rand(n, device=self.device, generator=self.rng) < self.cfg.blind_dropout_prob
            if self.cfg.enabled
            else torch.zeros(n, device=self.device, dtype=torch.bool)
        )
        if initial_scan is not None:
            self.lag_buffer[mask] = initial_scan[mask].unsqueeze(1).expand(-1, 3, -1)
        else:
            self.lag_buffer[mask] = 0.0

    def apply(self, clean_scan: Tensor, *, force_blind: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return (extero_valid [N, 1], randomized_height_scan [N, 187]) with strict blind zeroing."""
        scan = clean_scan.clamp(V3_HEIGHT_SCAN_MIN_M, V3_HEIGHT_SCAN_MAX_M)
        self.lag_buffer[:, 1:] = self.lag_buffer[:, :-1].clone()
        self.lag_buffer[:, 0] = scan

        if not self.cfg.enabled:
            valid = torch.ones((self.num_envs, 1), device=self.device, dtype=torch.float32)
            if force_blind is not None:
                valid = torch.where(force_blind[:, None], torch.zeros_like(valid), valid)
            return valid, torch.where(valid > 0.5, scan, torch.zeros_like(scan))

        idx = torch.arange(self.num_envs, device=self.device)
        lagged = self.lag_buffer[idx, self.env_lag.clamp(0, 2)].clone()

        if self.cfg.height_noise_std_m > 0.0:
            noise = torch.randn(lagged.shape, device=self.device, dtype=lagged.dtype, generator=self.rng)
            lagged = lagged + self.cfg.height_noise_std_m * noise

        if self.cfg.patch_mask_prob > 0.0:
            do_patch = torch.rand(self.num_envs, device=self.device, generator=self.rng) < self.cfg.patch_mask_prob
            if bool(do_patch.any()):
                grid = lagged.view(self.num_envs, 17, 11)
                px, py = self.cfg.patch_mask_size_xy
                pid = do_patch.nonzero().flatten()
                x0 = torch.randint(0, max(1, 17 - px + 1), (len(pid),), device=self.device, generator=self.rng)
                y0 = torch.randint(0, max(1, 11 - py + 1), (len(pid),), device=self.device, generator=self.rng)
                for dx in range(px):
                    for dy in range(py):
                        grid[pid, x0 + dx, y0 + dy] = 0.0
                lagged = grid.view(self.num_envs, V3_HEIGHT_SCAN_DIM)

        blind = self.env_blind if force_blind is None else (self.env_blind | force_blind)
        valid = (~blind).float().unsqueeze(-1)
        out_scan = torch.where(valid > 0.5, lagged.clamp(V3_HEIGHT_SCAN_MIN_M, V3_HEIGHT_SCAN_MAX_M), torch.zeros_like(lagged))
        return valid, out_scan


# ---------------------------------------------------------------------------
# GPU MJWarp 3.15.0 Batched Drive, Height-Scan, and Terrain Arena
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _init_warp_mjw() -> tuple[Any, Any]:
    import sys
    import warp as wp

    mode = wp.DeterministicMode.NOT_GUARANTEED
    if "mujoco_warp" in sys.modules and (
        wp.config.deterministic != mode or wp.config.deterministic_max_records != 32
    ):
        pass
    else:
        wp.config.deterministic = mode
        wp.config.deterministic_max_records = 32
    wp.init()
    import mujoco_warp as mjw

    return wp, mjw


@lru_cache(maxsize=1)
def _build_v3_warp_kernels():
    wp, _mjw = _init_warp_mjw()
    from mujoco_warp._src import ray as mjw_ray
    from mujoco_warp._src.support import contact_force_fn
    from mujoco_warp._src.types import ContactType, GeomType, vec5
    from .. import batchdrive as bd

    # Ensure stringified type annotations (from __future__ import annotations) resolve in Warp codegen.
    globals()["wp"] = wp
    globals()["vec5"] = vec5
    globals()["bd"] = bd
    globals()["contact_force_fn"] = contact_force_fn

    _GEOM_BOX = wp.constant(int(GeomType.BOX))
    _GEOM_PLANE = wp.constant(int(GeomType.PLANE))
    _GEOM_MESH = wp.constant(int(GeomType.MESH))
    _CONSTRAINT = wp.constant(int(ContactType.CONSTRAINT))
    F = bd.F
    V2 = bd.V2
    Vec18 = bd.Vec18

    @wp.kernel(enable_backward=False)
    def _observe_v3(
        p: bd.Parameters,
        s: bd.State,
        actual: wp.array2d(dtype=wp.float32),
        thermal_period_steps: int,
    ):
        world = wp.tid()
        bad = s.invalid[world] or not s.pending[world]
        left_hip = p.hr[0]
        right_hip = p.hr[1]
        if not bad:
            for j in range(18):
                a = actual[world, j]
                if a != s.sent[world, j] or wp.abs(F(a)) > s.envelope[world, j]:
                    bad = True
        s.pending[world] = False
        if bad:
            s.invalid[world] = True
            return

        leg_source = F(0.0)
        hip_supply = F(0.0)
        for side in range(2):
            pitch = p.ankles[side, 0]
            roll = p.ankles[side, 1]
            motor_w = bd._leg_power(
                V2(F(actual[world, pitch]), F(actual[world, roll])),
                V2(s.speed[world, pitch], s.speed[world, roll]),
            )
            volts = bd._voltage(motor_w)
            s.motor_v[world, side] = volts
            leg_source += motor_w * bd.SOURCE_V / volts
            hr = p.hr[side]
            supply = bd._hip_current(F(actual[world, hr]), s.speed[world, hr])
            hip_supply += supply
            if s.armed[world] and (motor_w > s.local_cap[world, side] or supply > bd.HR_SUPPLY_CAP):
                bad = True
        pack_a = leg_source / bd.PACK_CONVERTER_EFFICIENCY / F(36.0) + hip_supply + p.aux_a
        if s.armed[world] and (pack_a - p.aux_a) * F(36.0) > p.pack_cap:
            bad = True

        count = s.count[world] + 1
        for j in range(18):
            tau = F(actual[world, j])
            cont = p.joint[j, 4]
            standstill = F(1.0)
            if wp.abs(s.speed[world, j]) < bd.STANDSTILL_SPEED:
                standstill = bd.STANDSTILL_HEAT_FACTOR
            load = tau / cont
            factor = F(1.0)
            if j == left_hip or j == right_hip:
                side = 0
                if j == right_hip:
                    side = 1
                ratio = bd._phase(tau) / bd._phase(cont)
                load = (cont * ratio * wp.sqrt(standstill)) / cont
                for h in range(3):
                    decay = p.history_decay[h]
                    s.history[world, h, side] = (
                        decay * s.history[world, h, side] + (F(1.0) - decay) * (ratio * ratio) * standstill
                    )
            elif p.joint[j, 7] != F(0.0):
                factor = standstill
            accum = s.accumulator[world, j] + (load * load) * factor
            if count >= thermal_period_steps:
                s.thermal[world, j] = (
                    p.heat_decay * s.thermal[world, j]
                    + (F(1.0) - p.heat_decay) * accum / F(thermal_period_steps)
                )
                accum = F(0.0)
            s.accumulator[world, j] = accum
        if count >= thermal_period_steps:
            count = 0
        s.count[world] = count
        s.invalid[world] = bad

    @wp.kernel(enable_backward=False)
    def _height_scan_gpu_kernel(
        qpos: wp.array2d(dtype=wp.float32),
        local_xy: wp.array(dtype=wp.vec2),
        extero_valid: wp.array(dtype=wp.float32),
        env_tile_id: wp.array(dtype=wp.int32),
        tile_floor_geoms: wp.array2d(dtype=wp.int32),
        tile_floor_count: wp.array(dtype=wp.int32),
        geom_type: wp.array(dtype=wp.int32),
        geom_size: wp.array2d(dtype=wp.vec3),
        geom_dataid: wp.array2d(dtype=wp.int32),
        geom_xpos: wp.array2d(dtype=wp.vec3),
        geom_xmat: wp.array2d(dtype=wp.mat33),
        nmeshface: int,
        mesh_vertadr: wp.array(dtype=wp.int32),
        mesh_faceadr: wp.array(dtype=wp.int32),
        mesh_vert: wp.array(dtype=wp.vec3),
        mesh_face: wp.array(dtype=wp.vec3i),
        ray_start_above_root_m: float,
        out_scan: wp.array2d(dtype=wp.float32),
    ):
        worldid, rayid = wp.tid()
        if extero_valid[worldid] <= 0.5:
            out_scan[worldid, rayid] = 0.0
            return

        rx = qpos[worldid, 0]
        ry = qpos[worldid, 1]
        rz = qpos[worldid, 2]
        qw = qpos[worldid, 3]
        qx = qpos[worldid, 4]
        qy = qpos[worldid, 5]
        qz = qpos[worldid, 6]
        yaw = wp.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy = wp.cos(yaw)
        sy = wp.sin(yaw)

        loc = local_xy[rayid]
        wx = rx + cy * loc[0] - sy * loc[1]
        wy = ry + sy * loc[0] + cy * loc[1]
        ray_z0 = rz + ray_start_above_root_m
        pnt = wp.vec3(wx, wy, ray_z0)
        vec = wp.vec3(0.0, 0.0, -1.0)

        tid = env_tile_id[worldid]
        cnt = tile_floor_count[tid]
        min_dist = float(1.0e12)
        size_row = worldid % geom_size.shape[0]
        dataid_row = worldid % geom_dataid.shape[0]

        for k in range(cnt):
            gid = tile_floor_geoms[tid, k]
            gtype = geom_type[gid]
            gpos = geom_xpos[worldid, gid]
            gmat = geom_xmat[worldid, gid]
            gsize = geom_size[size_row, gid]
            dist = float(-1.0)
            if gtype == _GEOM_BOX:
                dist, _box_all, _box_n = mjw_ray.ray_box(gpos, gmat, gsize, pnt, vec)
            elif gtype == _GEOM_PLANE:
                dist, _plane_n = mjw_ray.ray_plane(gpos, gmat, gsize, pnt, vec)
            elif gtype == _GEOM_MESH:
                dist, _mesh_n = mjw_ray.ray_mesh(
                    nmeshface,
                    mesh_vertadr,
                    mesh_faceadr,
                    mesh_vert,
                    mesh_face,
                    geom_dataid[dataid_row, gid],
                    gpos,
                    gmat,
                    gsize,
                    pnt,
                    vec,
                )
            if dist >= 0.0 and dist < min_dist:
                min_dist = dist

        if min_dist >= 1.0e11:
            out_scan[worldid, rayid] = -1.0
        else:
            hit_z = ray_z0 - min_dist
            out_scan[worldid, rayid] = wp.clamp(hit_z - rz, -1.0, 0.6)

    @wp.kernel(enable_backward=False)
    def _sole_terrain_height_gpu_kernel(
        left_foot_body: int,
        right_foot_body: int,
        body_xpos: wp.array2d(dtype=wp.vec3),
        body_xmat: wp.array2d(dtype=wp.mat33),
        sole_local_pts: wp.array(dtype=wp.vec3),
        env_tile_id: wp.array(dtype=wp.int32),
        tile_floor_geoms: wp.array2d(dtype=wp.int32),
        tile_floor_count: wp.array(dtype=wp.int32),
        geom_type: wp.array(dtype=wp.int32),
        geom_size: wp.array2d(dtype=wp.vec3),
        geom_dataid: wp.array2d(dtype=wp.int32),
        geom_xpos: wp.array2d(dtype=wp.vec3),
        geom_xmat: wp.array2d(dtype=wp.mat33),
        nmeshface: int,
        mesh_vertadr: wp.array(dtype=wp.int32),
        mesh_faceadr: wp.array(dtype=wp.int32),
        mesh_vert: wp.array(dtype=wp.vec3),
        mesh_face: wp.array(dtype=wp.vec3i),
        ray_start_above_point_m: float,
        void_floor_z: float,
        out_sole_pts: wp.array3d(dtype=wp.float32),
        out_terrain_z: wp.array2d(dtype=wp.float32),
    ):
        # pid: 0=L_toe, 1=L_heel, 2=R_toe, 3=R_heel
        worldid, pid = wp.tid()
        bid = left_foot_body
        if pid >= 2:
            bid = right_foot_body
        local_p = sole_local_pts[pid % 2]
        bpos = body_xpos[worldid, bid]
        bmat = body_xmat[worldid, bid]
        wpnt = bpos + (bmat @ local_p)
        out_sole_pts[worldid, pid, 0] = wpnt[0]
        out_sole_pts[worldid, pid, 1] = wpnt[1]
        out_sole_pts[worldid, pid, 2] = wpnt[2]

        ray_z0 = wpnt[2] + ray_start_above_point_m
        pnt = wp.vec3(wpnt[0], wpnt[1], ray_z0)
        vec = wp.vec3(0.0, 0.0, -1.0)

        tid = env_tile_id[worldid]
        cnt = tile_floor_count[tid]
        min_dist = float(1.0e12)
        size_row = worldid % geom_size.shape[0]
        dataid_row = worldid % geom_dataid.shape[0]

        for k in range(cnt):
            gid = tile_floor_geoms[tid, k]
            gtype = geom_type[gid]
            gpos = geom_xpos[worldid, gid]
            gmat = geom_xmat[worldid, gid]
            gsize = geom_size[size_row, gid]
            dist = float(-1.0)
            if gtype == _GEOM_BOX:
                dist, _box_all, _box_n = mjw_ray.ray_box(gpos, gmat, gsize, pnt, vec)
            elif gtype == _GEOM_PLANE:
                dist, _plane_n = mjw_ray.ray_plane(gpos, gmat, gsize, pnt, vec)
            elif gtype == _GEOM_MESH:
                dist, _mesh_n = mjw_ray.ray_mesh(
                    nmeshface,
                    mesh_vertadr,
                    mesh_faceadr,
                    mesh_vert,
                    mesh_face,
                    geom_dataid[dataid_row, gid],
                    gpos,
                    gmat,
                    gsize,
                    pnt,
                    vec,
                )
            if dist >= 0.0 and dist < min_dist:
                min_dist = dist

        if min_dist >= 1.0e11:
            out_terrain_z[worldid, pid] = void_floor_z
        else:
            out_terrain_z[worldid, pid] = ray_z0 - min_dist

    @wp.kernel(enable_backward=False)
    def _scale_kp_targets(
        qpos: wp.array2d(dtype=wp.float32),
        qadr: wp.array(dtype=wp.int32),
        targets: wp.array2d(dtype=wp.float32),
        kp_scale: wp.array2d(dtype=wp.float32),
        cmd_lo: wp.array(dtype=wp.float32),
        cmd_hi: wp.array(dtype=wp.float32),
        out_targets: wp.array2d(dtype=wp.float32),
    ):
        w, j = wp.tid()
        scale = kp_scale[w, j]
        if scale == 1.0:
            out_targets[w, j] = targets[w, j]
        else:
            tgt = wp.clamp(targets[w, j], cmd_lo[j], cmd_hi[j])
            q = qpos[w, qadr[j]]
            out_targets[w, j] = q + scale * (tgt - q)

    @wp.kernel(enable_backward=False)
    def _v3_before_substep(
        substep: int,
        qpos: wp.array2d(dtype=wp.float32),
        qadr: wp.array(dtype=wp.int32),
        hard_lo: wp.array(dtype=wp.float32),
        hard_hi: wp.array(dtype=wp.float32),
        overflow: wp.array(dtype=wp.int32),
        foot_load_sub: wp.array3d(dtype=wp.float32),
        foot_normal_sub: wp.array3d(dtype=wp.float32),
        foot_fx_sub: wp.array3d(dtype=wp.float32),
        foot_fy_sub: wp.array3d(dtype=wp.float32),
        foot_horiz_force_sub: wp.array3d(dtype=wp.float32),
        head_bill_force_sub: wp.array2d(dtype=wp.float32),
        other_force_sub: wp.array2d(dtype=wp.float32),
        self_pen_sub: wp.array2d(dtype=wp.float32),
        rom_excess_sub: wp.array2d(dtype=wp.float32),
        pos_power_sub: wp.array2d(dtype=wp.float32),
    ):
        w = wp.tid()
        if substep == 0:
            overflow[w] = 0
        ex = float(0.0)
        for j in range(18):
            q = qpos[w, qadr[j]]
            if not wp.isfinite(q):
                ex = wp.inf
                break
            ex = wp.max(ex, wp.max(hard_lo[j] - q, q - hard_hi[j]))
        rom_excess_sub[w, substep] = ex
        head_bill_force_sub[w, substep] = 0.0
        other_force_sub[w, substep] = 0.0
        self_pen_sub[w, substep] = 0.0
        pos_power_sub[w, substep] = 0.0
        for side in range(2):
            foot_load_sub[w, substep, side] = 0.0
            foot_normal_sub[w, substep, side] = 0.0
            foot_fx_sub[w, substep, side] = 0.0
            foot_fy_sub[w, substep, side] = 0.0
            foot_horiz_force_sub[w, substep, side] = 0.0

    @wp.kernel(enable_backward=False)
    def _v3_collect_contacts(
        nworld: int,
        substep: int,
        cone: int,
        nacon: wp.array(dtype=wp.int32),
        nefc: wp.array(dtype=wp.int32),
        njmax: int,
        worldid_arr: wp.array(dtype=wp.int32),
        geom_arr: wp.array(dtype=wp.vec2i),
        type_arr: wp.array(dtype=wp.int32),
        dist_arr: wp.array(dtype=wp.float32),
        frame_arr: wp.array(dtype=wp.mat33),
        friction_arr: wp.array(dtype=vec5),
        dim_arr: wp.array(dtype=wp.int32),
        efc_address_arr: wp.array2d(dtype=wp.int32),
        adhesion_arr: wp.array(dtype=wp.float32),
        efc_force: wp.array2d(dtype=wp.float32),
        geom_role: wp.array(dtype=wp.int32),
        foot_load_sub: wp.array3d(dtype=wp.float32),
        foot_normal_sub: wp.array3d(dtype=wp.float32),
        foot_fx_sub: wp.array3d(dtype=wp.float32),
        foot_fy_sub: wp.array3d(dtype=wp.float32),
        head_bill_force_sub: wp.array2d(dtype=wp.float32),
        other_force_sub: wp.array2d(dtype=wp.float32),
        self_pen_sub: wp.array2d(dtype=wp.float32),
    ):
        cid = wp.tid()
        if cid >= nacon[0] or (type_arr[cid] & _CONSTRAINT) == 0:
            return
        w = worldid_arr[cid]
        if w < 0 or w >= nworld or nefc[w] > njmax:
            return
        pair = geom_arr[cid]
        g1, g2 = pair[0], pair[1]
        if g1 < 0 or g2 < 0:
            return
        r1 = geom_role[g1]
        r2 = geom_role[g2]
        if r1 != 0 and r2 != 0:
            wp.atomic_min(self_pen_sub, w, substep, dist_arr[cid])
            return
        if r1 == 0 and r2 == 0:
            return
        row = efc_address_arr[cid, 0]
        if row < 0 or row >= njmax:
            return
        reaction = contact_force_fn(
            cone,
            frame_arr,
            friction_arr,
            dim_arr,
            efc_address_arr,
            adhesion_arr,
            efc_force,
            njmax,
            nacon,
            w,
            cid,
            False,
        )
        fn = wp.max(0.0, reaction[0])
        dir_sign = float(1.0)
        rob_role = r2
        if r2 == 0:
            dir_sign = -1.0
            rob_role = r1
        f_raw = wp.spatial_top(reaction) @ frame_arr[cid]
        fx = dir_sign * f_raw[0]
        fy = dir_sign * f_raw[1]
        fz = wp.max(0.0, dir_sign * f_raw[2])
        if rob_role == 1:
            wp.atomic_add(foot_load_sub, w, substep, 0, fz)
            wp.atomic_add(foot_normal_sub, w, substep, 0, fn)
            wp.atomic_add(foot_fx_sub, w, substep, 0, fx)
            wp.atomic_add(foot_fy_sub, w, substep, 0, fy)
        elif rob_role == 2:
            wp.atomic_add(foot_load_sub, w, substep, 1, fz)
            wp.atomic_add(foot_normal_sub, w, substep, 1, fn)
            wp.atomic_add(foot_fx_sub, w, substep, 1, fx)
            wp.atomic_add(foot_fy_sub, w, substep, 1, fy)
        elif rob_role == 3:
            wp.atomic_add(head_bill_force_sub, w, substep, fn)
        else:
            wp.atomic_add(other_force_sub, w, substep, fn)

    @wp.kernel(enable_backward=False)
    def _v3_after_substep(
        substep: int,
        last_substep: int,
        torso_body: int,
        head_body: int,
        beak_site: int,
        qpos: wp.array2d(dtype=wp.float32),
        qvel: wp.array2d(dtype=wp.float32),
        qadr: wp.array(dtype=wp.int32),
        dadr: wp.array(dtype=wp.int32),
        hard_lo: wp.array(dtype=wp.float32),
        hard_hi: wp.array(dtype=wp.float32),
        actuator_force: wp.array2d(dtype=wp.float32),
        xipos: wp.array2d(dtype=wp.vec3),
        site_xpos: wp.array2d(dtype=wp.vec3),
        foot_load_sub: wp.array3d(dtype=wp.float32),
        foot_fx_sub: wp.array3d(dtype=wp.float32),
        foot_fy_sub: wp.array3d(dtype=wp.float32),
        foot_horiz_force_sub: wp.array3d(dtype=wp.float32),
        rom_excess_sub: wp.array2d(dtype=wp.float32),
        torso_xipos_z_sub: wp.array2d(dtype=wp.float32),
        head_z_sub: wp.array2d(dtype=wp.float32),
        pos_power_sub: wp.array2d(dtype=wp.float32),
        out_foot_load: wp.array2d(dtype=wp.float32),
        out_foot_horiz_force: wp.array2d(dtype=wp.float32),
    ):
        w = wp.tid()
        post_rom = float(0.0)
        for j in range(18):
            q = qpos[w, qadr[j]]
            if not wp.isfinite(q):
                post_rom = wp.inf
                break
            post_rom = wp.max(post_rom, wp.max(hard_lo[j] - q, q - hard_hi[j]))
        rom_excess_sub[w, substep] = wp.max(rom_excess_sub[w, substep], post_rom)
        torso_xipos_z_sub[w, substep] = xipos[w, torso_body][2]
        head_z_sub[w, substep] = wp.min(xipos[w, head_body][2], site_xpos[w, beak_site][2])
        pos_p = float(0.0)
        for j in range(18):
            pj = actuator_force[w, j] * qvel[w, dadr[j]]
            if pj > 0.0:
                pos_p += pj
        pos_power_sub[w, substep] = pos_p
        for side in range(2):
            fx = foot_fx_sub[w, substep, side]
            fy = foot_fy_sub[w, substep, side]
            fh = wp.sqrt(fx * fx + fy * fy)
            foot_horiz_force_sub[w, substep, side] = fh
            if substep == 0:
                out_foot_horiz_force[w, side] = fh
            else:
                out_foot_horiz_force[w, side] = wp.max(out_foot_horiz_force[w, side], fh)
        if substep == last_substep:
            out_foot_load[w, 0] = foot_load_sub[w, substep, 0]
            out_foot_load[w, 1] = foot_load_sub[w, substep, 1]

    return (
        _observe_v3,
        _height_scan_gpu_kernel,
        _sole_terrain_height_gpu_kernel,
        _scale_kp_targets,
        _v3_before_substep,
        _v3_collect_contacts,
        _v3_after_substep,
    )


class V3BatchDrive:
    """100 Hz MJWarp batched drive reusing BatchDrive apply kernel with V3 implicit kd & 2-substep thermal."""

    def __init__(
        self,
        model: mujoco.MjModel,
        mass: str,
        nworld: int,
        device: str,
        *,
        implicit_kd: bool = V3_IMPLICIT_KD,
        dt: float = V3_PHYSICS_DT,
        thermal_period_steps: int = V3_SUBSTEPS,
    ) -> None:
        wp, _ = _init_warp_mjw()
        from .. import batchdrive as bd

        observe_v3, _, _, _, _, _, _ = _build_v3_warp_kernels()
        self._observe_kernel = observe_v3
        self._apply_kernel = bd._apply
        self.device = wp.get_device(str(device))
        self.nworld = int(nworld)
        self.mass = mass
        self.implicit_kd = bool(implicit_kd)
        self.thermal_period_steps = int(thermal_period_steps)

        d = V3ImplicitDrive(model, mass, hot=False, implicit_kd=implicit_kd, dt_override=dt)
        official = d.official
        self.parameters = p = bd.Parameters()
        self.state = bd.State()
        self._tensors: dict[str, Tensor] = {}

        def upload(value: Any, dtype: Any) -> Any:
            return wp.array(np.ascontiguousarray(value), dtype=dtype, device=self.device)

        p.qadr = upload(d.qadr, wp.int32)
        p.dadr = upload(d.dadr, wp.int32)
        p.hr = upload(d.hr, wp.int32)
        p.ankles = upload(d.ankle_indices, wp.int32)
        p.history_decay = upload(np.exp(-dt / np.array([10.0, 30.0, 60.0])), bd.F)
        p.heat_decay = float(np.exp(-thermal_period_steps * dt / d.thermal_tau))
        p.aux_a = d.aux_a
        _, shared = d.budget.update(
            official.PACK_V, [official.SOURCE_LOW_V] * 2, d.motor_v, d.aux_a, d.available_pack_a
        )
        p.pack_cap = float(shared / official.ETA)
        p.local_current = float(min(10.0, max(0.0, (official.SOURCE_LOW_V - 0.025 - 22.10) / official.HOT_PATH_OHM)))

        kd_arr = np.zeros(V3_N_JOINTS, dtype=np.float64) if implicit_kd else d.nominal_kd
        joint = np.column_stack((d.ranges, d.kp, kd_arr, d.cont, np.ones((18, 2)), np.zeros(18)))
        curves = np.zeros((18, 6, 3))
        sizes = np.zeros(18, dtype=np.int32)
        for j, name in enumerate(d.names):
            if j in d.direct:
                knots = official.direct_curve(name)
                knots[:, 0] *= 22.0 / 24.0
            elif name in official.OEM:
                rated, rpm, unloaded = official.OEM[name]
                knots = np.column_stack((np.array([0.0, rpm, unloaded]) * np.pi / 30.0, [rated, rated, 0.0]))
            else:
                motor = (
                    official.Motor(27.0, 9.0, 36.0, 112.0, 48.0)
                    if j in d.hr
                    else official.MOTORS[d.motor_keys[j]]
                )
                voltage = d.voltage if motor.rated_v == 48.0 else motor.rated_v
                if j in d.hr:
                    voltage = official.PACK_V
                joint[j, 5:7] = [30.0 / np.pi, min(voltage / motor.rated_v, 1.0)]
                knots = np.array([[0.0, motor.peak], [motor.rated_rpm, motor.rated], [motor.free_rpm, 0.0]])
            sizes[j] = len(knots)
            curves[j, : len(knots), :2] = knots
            curves[j, 1 : len(knots), 2] = np.diff(knots[:, 1]) / np.diff(knots[:, 0])
        for key in ("rs00", "rs05", "rs06", "dm_j4340p_2ec_v1_1"):
            joint[d.individual_motor.get(key, np.zeros(0, dtype=int)), 7] = 1.0
        p.joint = upload(joint, bd.F)
        p.curve = upload(curves, bd.F)
        p.curve_size = upload(sizes, wp.int32)

        self._initial = {"motor_v": float(official.SOURCE_LOW_V), "armed": True, "reduced": True}
        shapes = {
            "thermal": (18,),
            "accumulator": (18,),
            "history": (3, 2),
            "motor_v": (2,),
            "count": (),
            "armed": (),
            "reduced": (),
            "recover_count": (),
            "pending": (),
            "invalid": (),
            "speed": (18,),
            "envelope": (18,),
            "sent": (18,),
            "local_cap": (2,),
        }
        bool_names = {"armed", "reduced", "pending", "invalid"}
        count_names = {"count", "recover_count"}
        for name, trailing in shapes.items():
            dtype = bd.F
            if name in bool_names:
                dtype = wp.bool
            elif name in count_names:
                dtype = wp.int32
            elif name == "sent":
                dtype = wp.float32
            array = wp.full((nworld, *trailing), self._initial.get(name, 0), dtype=dtype, device=self.device)
            setattr(self.state, name, array)
            self._tensors[name] = wp.to_torch(array)
        self._reset_values = {
            name: tuple(
                torch.full((), self._reset_value(name, hot), dtype=tensor.dtype, device=tensor.device)
                for hot in (False, True)
            )
            for name, tensor in self._tensors.items()
        }
        self.thermal = self._tensors["thermal"]
        self.invalid = self._tensors["invalid"]
        self.ctrl = self._tensors["sent"]
        self.leg_guard_gain_wp = wp.zeros((nworld, 2), dtype=bd.F, device=self.device)
        self.pack_guard_gain_wp = wp.zeros(nworld, dtype=bd.F, device=self.device)

    def _reset_value(self, name: str, hot: bool) -> Any:
        if name in ("thermal", "history"):
            return 0.5 if hot else 0.0
        return self._initial.get(name, 0)

    def reset(self, indices: Any = None, hot: bool = False) -> None:
        if indices is None:
            selected: Any = slice(None)
        elif isinstance(indices, slice):
            selected = indices
        else:
            t = torch.as_tensor(indices, device=self.thermal.device)
            selected = t if t.dtype == torch.bool else t.long()
        for name, tensor in self._tensors.items():
            if isinstance(selected, torch.Tensor) and selected.dtype == torch.bool:
                mask = selected.view((self.nworld,) + (1,) * (tensor.ndim - 1))
                torch.where(mask, self._reset_values[name][int(hot)], tensor, out=tensor)
            else:
                tensor[selected] = self._reset_value(name, hot)

    def apply(self, qpos_wp: Any, qvel_wp: Any, targets_wp: Any, ctrl_wp: Any) -> None:
        wp, _ = _init_warp_mjw()
        wp.launch(
            self._apply_kernel,
            self.nworld,
            inputs=[self.parameters, self.state, qpos_wp, qvel_wp, targets_wp],
            outputs=[ctrl_wp, self.leg_guard_gain_wp, self.pack_guard_gain_wp],
            device=self.device,
            block_dim=32,
        )

    def observe(self, actuator_force_wp: Any) -> None:
        wp, _ = _init_warp_mjw()
        wp.launch(
            self._observe_kernel,
            self.nworld,
            inputs=[self.parameters, self.state, actuator_force_wp, self.thermal_period_steps],
            device=self.device,
            block_dim=32,
        )


def query_height_scan_gpu(
    wmodel: Any,
    wdata: Any,
    *,
    local_xy_wp: Any,
    extero_valid_wp: Any,
    env_tile_id_wp: Any,
    tile_floor_geoms_wp: Any,
    tile_floor_count_wp: Any,
    out_scan_wp: Any,
    device: str = "cuda:0",
    ray_start_above_root_m: float = 1.5,
) -> None:
    """Launch vectorized Warp 17x11 downward floor height-scan across all worlds."""
    wp, _ = _init_warp_mjw()
    _, scan_kernel, _, _, _, _, _ = _build_v3_warp_kernels()
    wp.launch(
        scan_kernel,
        dim=(int(wdata.nworld), V3_HEIGHT_SCAN_DIM),
        inputs=[
            wdata.qpos,
            local_xy_wp,
            extero_valid_wp,
            env_tile_id_wp,
            tile_floor_geoms_wp,
            tile_floor_count_wp,
            wmodel.geom_type,
            wmodel.geom_size,
            wmodel.geom_dataid,
            wdata.geom_xpos,
            wdata.geom_xmat,
            int(wmodel.nmeshface),
            wmodel.mesh_vertadr,
            wmodel.mesh_faceadr,
            wmodel.mesh_vert,
            wmodel.mesh_face,
            float(ray_start_above_root_m),
        ],
        outputs=[out_scan_wp],
        device=str(device),
    )


def query_sole_terrain_height_gpu(
    wmodel: Any,
    wdata: Any,
    *,
    left_foot_body: int,
    right_foot_body: int,
    sole_local_pts_wp: Any,
    env_tile_id_wp: Any,
    tile_floor_geoms_wp: Any,
    tile_floor_count_wp: Any,
    out_sole_pts_wp: Any,
    out_terrain_z_wp: Any,
    device: str = "cuda:0",
    ray_start_above_point_m: float = 0.8,
) -> None:
    """Launch vectorized Warp 4-ray (L/R toe & heel) downward floor height query across all worlds."""
    wp, _ = _init_warp_mjw()
    _, _, sole_kernel, _, _, _, _ = _build_v3_warp_kernels()
    wp.launch(
        sole_kernel,
        dim=(int(wdata.nworld), 4),
        inputs=[
            int(left_foot_body),
            int(right_foot_body),
            wdata.xpos,
            wdata.xmat,
            sole_local_pts_wp,
            env_tile_id_wp,
            tile_floor_geoms_wp,
            tile_floor_count_wp,
            wmodel.geom_type,
            wmodel.geom_size,
            wmodel.geom_dataid,
            wdata.geom_xpos,
            wdata.geom_xmat,
            int(wmodel.nmeshface),
            wmodel.mesh_vertadr,
            wmodel.mesh_faceadr,
            wmodel.mesh_vert,
            wmodel.mesh_face,
            float(ray_start_above_point_m),
            float(VOID_FLOOR_Z),
        ],
        outputs=[out_sole_pts_wp, out_terrain_z_wp],
        device=str(device),
    )


class V3GPUTerrainWorld:
    """Batched MJWarp 3.15.0 100 Hz implicit-PD terrain arena with live 17x11 height-scan & DR."""

    def __init__(
        self,
        num_envs: int,
        *,
        mass: str = "light",
        tile_id: str | None = None,
        categories: Sequence[str] = V3_TERRAIN_CATEGORIES,
        device: str = "cuda:0",
        nconmax: int = 80,
        njmax: int = 384,
        seed: int = 17,
        implicit_kd: bool = V3_IMPLICIT_KD,
        dr: V3SensorActuatorDRConfig | None = None,
        enable_physics_dr: bool = True,
        use_cuda_graph: bool = True,
        include_micro_lips: bool = False,
    ) -> None:
        wp, mjw = _init_warp_mjw()
        self.wp = wp
        self.mjw = mjw
        self.num_envs = int(num_envs)
        self.mass = mass
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("V3GPUTerrainWorld requires CUDA")
        self.implicit_kd = bool(implicit_kd)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.enable_physics_dr = bool(enable_physics_dr)
        self.include_micro_lips = bool(include_micro_lips)
        self.dr_cfg = dr or V3SensorActuatorDRConfig(enabled=enable_physics_dr)

        if tile_id is not None:
            self.model, self.layout = build_v3_tile_model(
                mass,
                tile_id,
                seed=seed,
                implicit_kd=implicit_kd,
                include_micro_lips=include_micro_lips,
            )
        else:
            self.model, self.layout = build_v3_arena_model(
                mass,
                categories=categories,
                seed=seed,
                implicit_kd=implicit_kd,
                include_micro_lips=include_micro_lips,
            )
        self.spec = _v3_robot_spec(mass)

        self.compute_stream = torch.cuda.Stream(device=self.device)
        self.warp_stream = wp.stream_from_torch(self.compute_stream)

        batch_sizes: dict[str, int] = {}
        if enable_physics_dr:
            batch_sizes = {
                "geom_friction": self.num_envs,
                "geom_solref": self.num_envs,
                "dof_damping": self.num_envs,
            }

        with torch.cuda.stream(self.compute_stream), wp.ScopedStream(self.warp_stream):
            self.wmodel = mjw.put_model(self.model, batch_sizes=batch_sizes)
            self.wdata = mjw.make_data(self.model, nworld=self.num_envs, nconmax=int(nconmax), njmax=int(njmax))
            self.driver = V3BatchDrive(
                self.model,
                mass,
                self.num_envs,
                str(self.device),
                implicit_kd=implicit_kd,
                dt=V3_PHYSICS_DT,
                thermal_period_steps=V3_SUBSTEPS,
            )

            # Build per-tile floor geom lookup table for O(geoms_in_tile) height-scan
            num_tiles = len(self.layout.tiles)
            max_fg = max(len(self.layout.floor_geom_ids_by_tile[t.tile_id]) for t in self.layout.tiles)
            fg_mat = np.full((num_tiles, max_fg), -1, dtype=np.int32)
            fg_cnt = np.zeros(num_tiles, dtype=np.int32)
            spawn_bank = np.zeros((num_tiles, 27), dtype=np.float32)
            for ti, t in enumerate(self.layout.tiles):
                gids = self.layout.floor_geom_ids_by_tile[t.tile_id]
                fg_cnt[ti] = len(gids)
                fg_mat[ti, : len(gids)] = gids
                spawn_bank[ti] = spawn_qpos_for_tile(self.model, t, mass).astype(np.float32)

            self.spawn_bank = torch.as_tensor(spawn_bank, device=self.device, dtype=torch.float32)
            self.env_tile_id = torch.arange(self.num_envs, device=self.device, dtype=torch.int32) % num_tiles
            self.env_tile_id_wp = wp.from_torch(self.env_tile_id)
            self.tile_floor_geoms_wp = wp.array(fg_mat, dtype=wp.int32, device=str(self.device))
            self.tile_floor_count_wp = wp.array(fg_cnt, dtype=wp.int32, device=str(self.device))

            local_xy = v3_height_scan_points_local()
            self.local_xy_wp = wp.array(local_xy, dtype=wp.vec2, device=str(self.device))
            self.extero_valid = torch.ones(self.num_envs, device=self.device, dtype=torch.float32)
            self.extero_valid_wp = wp.from_torch(self.extero_valid)
            self.raw_height_scan = torch.zeros((self.num_envs, V3_HEIGHT_SCAN_DIM), device=self.device, dtype=torch.float32)
            self.raw_height_scan_wp = wp.from_torch(self.raw_height_scan)

            self.targets = torch.zeros((self.num_envs, V3_N_JOINTS), device=self.device, dtype=torch.float32)
            self.wtargets = wp.from_torch(self.targets)
            self.effective_targets = torch.zeros((self.num_envs, V3_N_JOINTS), device=self.device, dtype=torch.float32)
            self.weffective_targets = wp.from_torch(self.effective_targets)
            self.env_kp_scale = torch.ones((self.num_envs, V3_N_JOINTS), device=self.device, dtype=torch.float32)
            self.env_kp_scale_wp = wp.from_torch(self.env_kp_scale)
            self.env_friction_scale = torch.ones(self.num_envs, device=self.device, dtype=torch.float32)
            self.env_damping_scale = torch.ones(self.num_envs, device=self.device, dtype=torch.float32)

            self.qadr_wp = wp.array(self.spec.qpos_adr.astype(np.int32), dtype=wp.int32, device=str(self.device))
            self.dadr_wp = wp.array(self.spec.qvel_adr.astype(np.int32), dtype=wp.int32, device=str(self.device))
            self.hard_lo_wp = wp.array(self.spec.hard_ranges[:, 0].astype(np.float32), dtype=wp.float32, device=str(self.device))
            self.hard_hi_wp = wp.array(self.spec.hard_ranges[:, 1].astype(np.float32), dtype=wp.float32, device=str(self.device))
            self.cmd_lo_wp = wp.array(self.spec.command_ranges[:, 0].astype(np.float32), dtype=wp.float32, device=str(self.device))
            self.cmd_hi_wp = wp.array(self.spec.command_ranges[:, 1].astype(np.float32), dtype=wp.float32, device=str(self.device))

            self.qpos = wp.to_torch(self.wdata.qpos)
            self.qvel = wp.to_torch(self.wdata.qvel)
            self.overflow = wp.to_torch(self.wdata.overflow)
            self._subtree_com_all = wp.to_torch(self.wdata.subtree_com)
            self._xpos_all = wp.to_torch(self.wdata.xpos)
            self._xipos_all = wp.to_torch(self.wdata.xipos)
            self._xmat_all = wp.to_torch(self.wdata.xmat)
            self.thermal = self.driver.thermal
            self.invalid = self.driver.invalid
            self.leg_guard_gain = wp.to_torch(self.driver.leg_guard_gain_wp)

            sole_local_np = np.asarray([SOLE_TOE_LOCAL_XYZ, SOLE_HEEL_LOCAL_XYZ], dtype=np.float32)
            self.sole_local_pts_wp = wp.array(sole_local_np, dtype=wp.vec3, device=str(self.device))
            self.sole_world_pts = torch.zeros((self.num_envs, 4, 3), device=self.device, dtype=torch.float32)
            self.sole_world_pts_wp = wp.from_torch(self.sole_world_pts)
            self.sole_terrain_z = torch.full((self.num_envs, 4), float(VOID_FLOOR_Z), device=self.device, dtype=torch.float32)
            self.sole_terrain_z_wp = wp.from_torch(self.sole_terrain_z)

            self.foot_load = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
            self.foot_load_wp = wp.from_torch(self.foot_load)
            self.foot_load_sub = torch.zeros((self.num_envs, V3_SUBSTEPS, 2), device=self.device, dtype=torch.float32)
            self.foot_load_sub_wp = wp.from_torch(self.foot_load_sub)
            self.foot_normal_sub = torch.zeros((self.num_envs, V3_SUBSTEPS, 2), device=self.device, dtype=torch.float32)
            self.foot_normal_sub_wp = wp.from_torch(self.foot_normal_sub)
            self.foot_fx_sub = torch.zeros((self.num_envs, V3_SUBSTEPS, 2), device=self.device, dtype=torch.float32)
            self.foot_fx_sub_wp = wp.from_torch(self.foot_fx_sub)
            self.foot_fy_sub = torch.zeros((self.num_envs, V3_SUBSTEPS, 2), device=self.device, dtype=torch.float32)
            self.foot_fy_sub_wp = wp.from_torch(self.foot_fy_sub)
            self.foot_horiz_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS, 2), device=self.device, dtype=torch.float32)
            self.foot_horiz_force_sub_wp = wp.from_torch(self.foot_horiz_force_sub)
            self.foot_horiz_force = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
            self.foot_horiz_force_wp = wp.from_torch(self.foot_horiz_force)
            self.head_bill_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), device=self.device, dtype=torch.float32)
            self.head_bill_force_sub_wp = wp.from_torch(self.head_bill_force_sub)
            self.other_force_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), device=self.device, dtype=torch.float32)
            self.other_force_sub_wp = wp.from_torch(self.other_force_sub)
            self.self_pen_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), device=self.device, dtype=torch.float32)
            self.self_pen_sub_wp = wp.from_torch(self.self_pen_sub)
            self.rom_excess_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), device=self.device, dtype=torch.float32)
            self.rom_excess_sub_wp = wp.from_torch(self.rom_excess_sub)
            self.torso_xipos_z_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), device=self.device, dtype=torch.float32)
            self.torso_xipos_z_sub_wp = wp.from_torch(self.torso_xipos_z_sub)
            self.head_z_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), device=self.device, dtype=torch.float32)
            self.head_z_sub_wp = wp.from_torch(self.head_z_sub)
            self.pos_power_sub = torch.zeros((self.num_envs, V3_SUBSTEPS), device=self.device, dtype=torch.float32)
            self.pos_power_sub_wp = wp.from_torch(self.pos_power_sub)

            self.torso_id = int(self.model.body("torso").id)
            self.head_body_id = int(self.model.body("head_roll").id)
            self.beak_site_id = int(self.model.site("beak_tip").id)
            self.left_foot_body = int(self.model.body("left_ankle_roll").id)
            self.right_foot_body = int(self.model.body("right_ankle_roll").id)
            self.robot_max_body_id = int(self.model.nbody - self.model.nmocap - 1)
            self.xfrc_applied = wp.to_torch(self.wdata.xfrc_applied)
            self.mocap_quat = wp.to_torch(self.wdata.mocap_quat) if self.model.nmocap > 0 else None

            geom_role_np = np.zeros(self.model.ngeom, dtype=np.int32)
            for g in range(self.model.ngeom):
                b = int(self.model.geom_bodyid[g])
                if b == 0 or int(self.model.body_mocapid[b]) >= 0:
                    geom_role_np[g] = 0
                elif b == self.left_foot_body:
                    geom_role_np[g] = 1
                elif b == self.right_foot_body:
                    geom_role_np[g] = 2
                else:
                    gname = self.model.geom(g).name or ""
                    geom_role_np[g] = 3 if any(tok in gname for tok in ("head", "bill", "beak")) else 4
            self.geom_role_wp = wp.array(geom_role_np, dtype=wp.int32, device=str(self.device))

            _, _, _, scale_kp_k, before_k, contact_k, after_k = _build_v3_warp_kernels()
            self._scale_kp_kernel = scale_kp_k
            self._before_kernel = before_k
            self._contact_kernel = contact_k
            self._after_kernel = after_k
            self.sensor_dr = V3SensorActuatorDR(self.num_envs, self.device, self.dr_cfg)
            self.base_dof_damping = wp.to_torch(self.wmodel.dof_damping).clone()
            self.base_geom_friction = wp.to_torch(self.wmodel.geom_friction).clone()
            self.base_geom_solref = wp.to_torch(self.wmodel.geom_solref).clone()

            self._graph = None
            self._warmed = False
            self.sim_time_s = 0.0

        self.reset(torch.ones(self.num_envs, device=self.device, dtype=torch.bool))

    @property
    def torso_com(self) -> Tensor:
        return self._subtree_com_all[:, self.torso_id, :]

    @property
    def torso_xipos(self) -> Tensor:
        return self._xipos_all[:, self.torso_id, :]

    @property
    def torso_rot(self) -> Tensor:
        return self._xmat_all[:, self.torso_id].reshape(self.num_envs, 3, 3)

    @property
    def foot_pos(self) -> Tensor:
        return torch.stack(
            (self._xipos_all[:, self.left_foot_body, :], self._xipos_all[:, self.right_foot_body, :]),
            dim=1,
        )

    @property
    def foot_body_pos(self) -> Tensor:
        return torch.stack(
            (self._xpos_all[:, self.left_foot_body, :], self._xpos_all[:, self.right_foot_body, :]),
            dim=1,
        )

    @property
    def foot_rot(self) -> Tensor:
        return torch.stack(
            (
                self._xmat_all[:, self.left_foot_body].reshape(self.num_envs, 3, 3),
                self._xmat_all[:, self.right_foot_body].reshape(self.num_envs, 3, 3),
            ),
            dim=1,
        )

    @property
    def sole_toe_terrain_z(self) -> Tensor:
        return self.sole_terrain_z[:, 0::2]

    @property
    def sole_heel_terrain_z(self) -> Tensor:
        return self.sole_terrain_z[:, 1::2]

    @property
    def foot_up(self) -> Tensor:
        return torch.stack(
            (
                self._xmat_all[:, self.left_foot_body].reshape(self.num_envs, 9)[:, 8],
                self._xmat_all[:, self.right_foot_body].reshape(self.num_envs, 9)[:, 8],
            ),
            dim=1,
        )

    def _apply_physics_dr(self, mask: Tensor) -> None:
        idx = mask.nonzero().flatten()
        if len(idx) == 0:
            return
        n = len(idx)
        lo_kp, hi_kp = self.dr_cfg.kp_scale_range
        kp_s = lo_kp + (hi_kp - lo_kp) * torch.rand(
            (n, V3_N_JOINTS), device=self.device, generator=self.sensor_dr.rng
        )
        self.env_kp_scale[idx] = kp_s

        if self.wmodel.dof_damping.shape[0] != self.num_envs:
            return
        lo_d, hi_d = self.dr_cfg.damping_scale_range
        d_scale = lo_d + (hi_d - lo_d) * torch.rand((n, 1), device=self.device, generator=self.sensor_dr.rng)
        self.env_damping_scale[idx] = d_scale[:, 0]
        dd = self.wp.to_torch(self.wmodel.dof_damping)
        dd[idx] = self.base_dof_damping[idx] * d_scale

        lo_f, hi_f = self.dr_cfg.friction_range
        f_val = lo_f + (hi_f - lo_f) * torch.rand((n, 1), device=self.device, generator=self.sensor_dr.rng)
        self.env_friction_scale[idx] = f_val[:, 0] / float(DEFAULT_FRICTION[0])
        gf = self.wp.to_torch(self.wmodel.geom_friction)
        gf[idx, :, 0] = f_val

    @torch.no_grad()
    def reset(
        self,
        mask: Tensor | None = None,
        qpos: Tensor | None = None,
        qvel: Tensor | None = None,
        hot: bool = False,
        *,
        thermal: Tensor | None = None,
        hot_mask: Tensor | None = None,
        tile_ids: Tensor | None = None,
    ) -> None:
        if mask is None:
            mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        else:
            mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
        if not bool(mask.any()):
            return
        caller = torch.cuda.current_stream(self.device)
        self.compute_stream.wait_stream(caller)
        with torch.cuda.stream(self.compute_stream), self.wp.ScopedStream(self.warp_stream):
            if tile_ids is not None:
                t_ids = torch.as_tensor(tile_ids, device=self.device, dtype=torch.int32)
                if t_ids.shape[0] == self.num_envs:
                    self.env_tile_id[mask] = t_ids[mask]
                else:
                    self.env_tile_id[mask] = t_ids
            if qpos is None:
                target_q = self.spawn_bank[self.env_tile_id.long()]
                torch.where(mask[:, None], target_q, self.qpos, out=self.qpos)
            else:
                q_t = torch.as_tensor(qpos, device=self.device, dtype=torch.float32)
                torch.where(mask[:, None], q_t, self.qpos, out=self.qpos)
            if qvel is None:
                self.qvel[mask] = 0.0
            else:
                v_t = torch.as_tensor(qvel, device=self.device, dtype=torch.float32)
                torch.where(mask[:, None], v_t, self.qvel, out=self.qvel)
            self.xfrc_applied[mask] = 0.0
            self.wp.to_torch(self.wdata.time)[mask] = 0.0
            self.wp.to_torch(self.wdata.qacc_warmstart)[mask] = 0.0
            self.overflow.masked_fill_(mask, 0)
            if hot_mask is not None:
                hm = torch.as_tensor(hot_mask, device=self.device, dtype=torch.bool)
                if bool((mask & ~hm).any()):
                    self.driver.reset(mask & ~hm, hot=False)
                if bool((mask & hm).any()):
                    self.driver.reset(mask & hm, hot=True)
            else:
                self.driver.reset(mask, hot=hot)
            if thermal is not None:
                th_t = torch.as_tensor(thermal, device=self.device, dtype=torch.float64)
                if th_t.shape[0] == self.num_envs:
                    self.driver.thermal[mask] = th_t[mask]
                else:
                    self.driver.thermal[mask] = th_t
            if self.dr_cfg.enabled and self.enable_physics_dr:
                self._apply_physics_dr(mask)
            else:
                self.env_kp_scale[mask] = 1.0
                self.env_friction_scale[mask] = 1.0
                self.env_damping_scale[mask] = 1.0
            self.mjw.kinematics(self.wmodel, self.wdata)
            self.mjw.com_pos(self.wmodel, self.wdata)
            self.mjw.com_vel(self.wmodel, self.wdata)
            self.extero_valid.fill_(1.0)
            self.query_height_scan()
            self.query_sole_terrain_height()
            self.sensor_dr.reset(mask, self.raw_height_scan)
            self.foot_load[mask] = 0.0
            self.foot_load_sub[mask] = 0.0
            self.foot_normal_sub[mask] = 0.0
            self.foot_fx_sub[mask] = 0.0
            self.foot_fy_sub[mask] = 0.0
            self.foot_horiz_force_sub[mask] = 0.0
            self.foot_horiz_force[mask] = 0.0
            self.head_bill_force_sub[mask] = 0.0
            self.other_force_sub[mask] = 0.0
            self.self_pen_sub[mask] = 0.0
            self.rom_excess_sub[mask] = 0.0
            self.torso_xipos_z_sub[mask] = self.torso_xipos[mask, 2:3]
            hz0 = torch.minimum(
                self._xipos_all[mask, self.head_body_id, 2],
                self.wp.to_torch(self.wdata.site_xpos)[mask, self.beak_site_id, 2],
            )
            self.head_z_sub[mask] = hz0[:, None]
            self.pos_power_sub[mask] = 0.0
        caller.wait_stream(self.compute_stream)

    def _substep_and_scan(self) -> None:
        for s in range(V3_SUBSTEPS):
            self.wp.launch(
                self._before_kernel,
                self.num_envs,
                inputs=[
                    s,
                    self.wdata.qpos,
                    self.qadr_wp,
                    self.hard_lo_wp,
                    self.hard_hi_wp,
                    self.wdata.overflow,
                    self.foot_load_sub_wp,
                    self.foot_normal_sub_wp,
                    self.foot_fx_sub_wp,
                    self.foot_fy_sub_wp,
                    self.foot_horiz_force_sub_wp,
                    self.head_bill_force_sub_wp,
                    self.other_force_sub_wp,
                    self.self_pen_sub_wp,
                    self.rom_excess_sub_wp,
                    self.pos_power_sub_wp,
                ],
                device=str(self.device),
                block_dim=64,
            )
            self.wp.launch(
                self._scale_kp_kernel,
                dim=(self.num_envs, V3_N_JOINTS),
                inputs=[
                    self.wdata.qpos,
                    self.qadr_wp,
                    self.wtargets,
                    self.env_kp_scale_wp,
                    self.cmd_lo_wp,
                    self.cmd_hi_wp,
                ],
                outputs=[self.weffective_targets],
                device=str(self.device),
            )
            self.driver.apply(self.wdata.qpos, self.wdata.qvel, self.weffective_targets, self.wdata.ctrl)
            self.mjw.step(self.wmodel, self.wdata)
            self.driver.observe(self.wdata.actuator_force)
            self.wp.launch(
                self._contact_kernel,
                self.wdata.naconmax,
                inputs=[
                    self.num_envs,
                    s,
                    int(self.wmodel.opt.cone),
                    self.wdata.nacon,
                    self.wdata.nefc,
                    int(self.wdata.njmax),
                    self.wdata.contact.worldid,
                    self.wdata.contact.geom,
                    self.wdata.contact.type,
                    self.wdata.contact.dist,
                    self.wdata.contact.frame,
                    self.wdata.contact.friction,
                    self.wdata.contact.dim,
                    self.wdata.contact.efc_address,
                    self.wdata.contact.adhesion,
                    self.wdata.efc.force,
                    self.geom_role_wp,
                    self.foot_load_sub_wp,
                    self.foot_normal_sub_wp,
                    self.foot_fx_sub_wp,
                    self.foot_fy_sub_wp,
                    self.head_bill_force_sub_wp,
                    self.other_force_sub_wp,
                    self.self_pen_sub_wp,
                ],
                device=str(self.device),
                block_dim=128,
            )
            self.wp.launch(
                self._after_kernel,
                self.num_envs,
                inputs=[
                    s,
                    V3_SUBSTEPS - 1,
                    self.torso_id,
                    self.head_body_id,
                    self.beak_site_id,
                    self.wdata.qpos,
                    self.wdata.qvel,
                    self.qadr_wp,
                    self.dadr_wp,
                    self.hard_lo_wp,
                    self.hard_hi_wp,
                    self.wdata.actuator_force,
                    self.wdata.xipos,
                    self.wdata.site_xpos,
                    self.foot_load_sub_wp,
                    self.foot_fx_sub_wp,
                    self.foot_fy_sub_wp,
                    self.foot_horiz_force_sub_wp,
                    self.rom_excess_sub_wp,
                    self.torso_xipos_z_sub_wp,
                    self.head_z_sub_wp,
                    self.pos_power_sub_wp,
                    self.foot_load_wp,
                    self.foot_horiz_force_wp,
                ],
                device=str(self.device),
                block_dim=64,
            )
        self.mjw.kinematics(self.wmodel, self.wdata)
        self.mjw.com_pos(self.wmodel, self.wdata)
        self.query_height_scan()
        self.query_sole_terrain_height()

    def query_height_scan(self, *, extero_valid: Tensor | None = None) -> Tensor:
        if extero_valid is not None:
            self.extero_valid.copy_(torch.as_tensor(extero_valid, device=self.device, dtype=torch.float32).view(-1))
        query_height_scan_gpu(
            self.wmodel,
            self.wdata,
            local_xy_wp=self.local_xy_wp,
            extero_valid_wp=self.extero_valid_wp,
            env_tile_id_wp=self.env_tile_id_wp,
            tile_floor_geoms_wp=self.tile_floor_geoms_wp,
            tile_floor_count_wp=self.tile_floor_count_wp,
            out_scan_wp=self.raw_height_scan_wp,
            device=str(self.device),
        )
        return self.raw_height_scan

    def query_sole_terrain_height(self) -> Tensor:
        query_sole_terrain_height_gpu(
            self.wmodel,
            self.wdata,
            left_foot_body=self.left_foot_body,
            right_foot_body=self.right_foot_body,
            sole_local_pts_wp=self.sole_local_pts_wp,
            env_tile_id_wp=self.env_tile_id_wp,
            tile_floor_geoms_wp=self.tile_floor_geoms_wp,
            tile_floor_count_wp=self.tile_floor_count_wp,
            out_sole_pts_wp=self.sole_world_pts_wp,
            out_terrain_z_wp=self.sole_terrain_z_wp,
            device=str(self.device),
        )
        return self.sole_terrain_z

    def compute_sole_clearance(self, *, use_height_scan: bool = False) -> dict[str, Tensor]:
        """Compute exact toe/heel lowest sole clearance [N, 2] against local terrain height."""
        if use_height_scan:
            return compute_sole_toe_heel_clearance(
                self.foot_body_pos,
                self.foot_rot,
                raw_height_scan=self.raw_height_scan,
                root_pos=self.qpos[:, :3],
                root_quat=self.qpos[:, 3:7],
            )
        return compute_sole_toe_heel_clearance(
            self.foot_body_pos,
            self.foot_rot,
            toe_terrain_z=self.sole_toe_terrain_z,
            heel_terrain_z=self.sole_heel_terrain_z,
        )

    @torch.no_grad()
    def set_torso_wrench(self, force_xyz: Tensor, torque_xyz: Tensor | None = None) -> None:
        """Write external torso wrench (world frame) in-place before step()."""
        caller = torch.cuda.current_stream(self.device)
        self.compute_stream.wait_stream(caller)
        with torch.cuda.stream(self.compute_stream):
            f_t = torch.as_tensor(force_xyz, device=self.device, dtype=torch.float32)
            self.xfrc_applied[:, self.torso_id, :3] = f_t
            if torque_xyz is not None:
                t_t = torch.as_tensor(torque_xyz, device=self.device, dtype=torch.float32)
                self.xfrc_applied[:, self.torso_id, 3:6] = t_t
        caller.wait_stream(self.compute_stream)

    @torch.no_grad()
    def snapshot(self) -> dict[str, Any]:
        self.compute_stream.synchronize()
        drv_state = {k: t.detach().clone() for k, t in self.driver._tensors.items()}
        state: dict[str, Any] = {
            "qpos": self.qpos.detach().clone(),
            "qvel": self.qvel.detach().clone(),
            "xfrc_applied": self.xfrc_applied.detach().clone(),
            "env_tile_id": self.env_tile_id.detach().clone(),
            "env_kp_scale": self.env_kp_scale.detach().clone(),
            "env_friction_scale": self.env_friction_scale.detach().clone(),
            "env_damping_scale": self.env_damping_scale.detach().clone(),
            "sim_time_s": float(self.sim_time_s),
            "driver": drv_state,
            "sensor_dr": {
                "lag_buffer": self.sensor_dr.lag_buffer.detach().clone(),
                "env_lag": self.sensor_dr.env_lag.detach().clone(),
                "env_blind": self.sensor_dr.env_blind.detach().clone(),
                "rng": self.sensor_dr.rng.get_state(),
            },
        }
        if self.wmodel.dof_damping.shape[0] == self.num_envs:
            state["dof_damping"] = self.wp.to_torch(self.wmodel.dof_damping).detach().clone()
            state["geom_friction"] = self.wp.to_torch(self.wmodel.geom_friction).detach().clone()
        return state

    @torch.no_grad()
    def restore(self, state: dict[str, Any]) -> None:
        caller = torch.cuda.current_stream(self.device)
        self.compute_stream.wait_stream(caller)
        with torch.cuda.stream(self.compute_stream), self.wp.ScopedStream(self.warp_stream):
            self.qpos.copy_(state["qpos"].to(self.device))
            self.qvel.copy_(state["qvel"].to(self.device))
            self.xfrc_applied.copy_(state["xfrc_applied"].to(self.device))
            self.env_tile_id.copy_(state["env_tile_id"].to(self.device))
            self.env_kp_scale.copy_(state["env_kp_scale"].to(self.device))
            self.env_friction_scale.copy_(state["env_friction_scale"].to(self.device))
            self.env_damping_scale.copy_(state["env_damping_scale"].to(self.device))
            self.sim_time_s = float(state.get("sim_time_s", 0.0))
            for k, val in state["driver"].items():
                self.driver._tensors[k].copy_(val.to(self.driver._tensors[k].device))
            sd = state["sensor_dr"]
            self.sensor_dr.lag_buffer.copy_(sd["lag_buffer"].to(self.device))
            self.sensor_dr.env_lag.copy_(sd["env_lag"].to(self.device))
            self.sensor_dr.env_blind.copy_(sd["env_blind"].to(self.device))
            self.sensor_dr.rng.set_state(sd["rng"].cpu())
            if "dof_damping" in state and self.wmodel.dof_damping.shape[0] == self.num_envs:
                self.wp.to_torch(self.wmodel.dof_damping).copy_(state["dof_damping"].to(self.device))
                self.wp.to_torch(self.wmodel.geom_friction).copy_(state["geom_friction"].to(self.device))
            self.mjw.kinematics(self.wmodel, self.wdata)
            self.mjw.com_pos(self.wmodel, self.wdata)
            self.mjw.com_vel(self.wmodel, self.wdata)
            self.extero_valid.fill_(1.0)
            self.query_height_scan()
            self.query_sole_terrain_height()
        caller.wait_stream(self.compute_stream)

    @torch.no_grad()
    def step(
        self,
        targets: Tensor,
        *,
        apply_sensor_dr: bool = False,
        apply_dynamic_perturb: bool = False,
        clear_wrench: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Advance 1 policy tick (2 substeps at 100 Hz) and compute live 17x11 height-scan."""
        caller = torch.cuda.current_stream(self.device)
        self.compute_stream.wait_stream(caller)
        with torch.cuda.stream(self.compute_stream), self.wp.ScopedStream(self.warp_stream):
            self.targets.copy_(torch.as_tensor(targets, device=self.device, dtype=torch.float32))
            if clear_wrench:
                self.xfrc_applied[:, self.torso_id, :3] = 0.0
            if apply_dynamic_perturb:
                self.sim_time_s += V3_POLICY_DT
                if self.mocap_quat is not None:
                    tilt = math.radians(self.dr_cfg.tilt_max_deg) * math.sin(2.0 * math.pi * 0.5 * self.sim_time_s)
                    self.mocap_quat[:, 0, 0] = math.cos(0.5 * tilt)
                    self.mocap_quat[:, 0, 1] = 0.0
                    self.mocap_quat[:, 0, 2] = math.sin(0.5 * tilt)
                    self.mocap_quat[:, 0, 3] = 0.0
                if self.dr_cfg.push_prob_per_tick > 0.0:
                    trig = torch.rand(self.num_envs, device=self.device, generator=self.sensor_dr.rng) < self.dr_cfg.push_prob_per_tick
                    self.xfrc_applied[:, self.torso_id, :3] = 0.0
                    if bool(trig.any()):
                        nt = int(trig.sum().item())
                        ang = 2.0 * math.pi * torch.rand(nt, device=self.device, generator=self.sensor_dr.rng)
                        mag = 16.348 * 9.81 * 0.08
                        self.xfrc_applied[trig, self.torso_id, 0] = mag * ang.cos()
                        self.xfrc_applied[trig, self.torso_id, 1] = mag * ang.sin()

            if not self._warmed:
                self._substep_and_scan()
                self._warmed = True
            elif not self.use_cuda_graph:
                self._substep_and_scan()
            else:
                if self._graph is None:
                    with self.wp.ScopedCapture(stream=self.warp_stream) as cap:
                        self._substep_and_scan()
                    self._graph = cap.graph
                self.wp.capture_launch(self._graph, stream=self.warp_stream)

            if apply_sensor_dr:
                valid, scan = self.sensor_dr.apply(self.raw_height_scan)
            else:
                valid = self.extero_valid.unsqueeze(-1)
                scan = self.raw_height_scan
        caller.wait_stream(self.compute_stream)
        return valid, scan

    def close(self) -> None:
        self.compute_stream.synchronize()


class V3DualMassTerrainWorld:
    """Balanced dual-mass (50% light + 50% heavy) 4-corner GPU V3 terrain world."""

    def __init__(
        self,
        num_envs: int,
        *,
        tile_id: str | None = None,
        categories: Sequence[str] = V3_TERRAIN_CATEGORIES,
        device: str = "cuda:0",
        nconmax: int = 80,
        njmax: int = 384,
        seed: int = 17,
        implicit_kd: bool = V3_IMPLICIT_KD,
        dr: V3SensorActuatorDRConfig | None = None,
        enable_physics_dr: bool = True,
        use_cuda_graph: bool = True,
        include_micro_lips: bool = False,
    ) -> None:
        if num_envs < 2 or num_envs % 2 != 0:
            raise ValueError(f"V3DualMassTerrainWorld requires an even num_envs >= 2, got {num_envs}")
        self.num_envs = int(num_envs)
        self.half = self.num_envs // 2
        self.device = torch.device(device)
        self.include_micro_lips = bool(include_micro_lips)
        dr_l = dr or V3SensorActuatorDRConfig(enabled=enable_physics_dr, seed=seed)
        dr_h = V3SensorActuatorDRConfig(
            enabled=dr_l.enabled,
            height_noise_std_m=dr_l.height_noise_std_m,
            patch_mask_prob=dr_l.patch_mask_prob,
            patch_mask_size_xy=dr_l.patch_mask_size_xy,
            obs_lag_frames_range=dr_l.obs_lag_frames_range,
            blind_dropout_prob=dr_l.blind_dropout_prob,
            physics_dt_range_s=dr_l.physics_dt_range_s,
            damping_scale_range=dr_l.damping_scale_range,
            kp_scale_range=dr_l.kp_scale_range,
            friction_range=dr_l.friction_range,
            payload_mass_kg_range=dr_l.payload_mass_kg_range,
            push_prob_per_tick=dr_l.push_prob_per_tick,
            push_fraction_range=dr_l.push_fraction_range,
            tilt_max_deg=dr_l.tilt_max_deg,
            seed=int(dr_l.seed) + 1009,
        )
        self.light_world = V3GPUTerrainWorld(
            self.half,
            mass="light",
            tile_id=tile_id,
            categories=categories,
            device=str(self.device),
            nconmax=nconmax,
            njmax=njmax,
            seed=seed,
            implicit_kd=implicit_kd,
            dr=dr_l,
            enable_physics_dr=enable_physics_dr,
            use_cuda_graph=use_cuda_graph,
            include_micro_lips=include_micro_lips,
        )
        self.heavy_world = V3GPUTerrainWorld(
            self.half,
            mass="heavy",
            tile_id=tile_id,
            categories=categories,
            device=str(self.device),
            nconmax=nconmax,
            njmax=njmax,
            seed=seed,
            implicit_kd=implicit_kd,
            dr=dr_h,
            enable_physics_dr=enable_physics_dr,
            use_cuda_graph=use_cuda_graph,
            include_micro_lips=include_micro_lips,
        )
        self.worlds = (self.light_world, self.heavy_world)
        self.spec = self.light_world.spec
        self.layout = self.light_world.layout
        self.dr_cfg = dr_l

        self.env_mass_id = torch.cat(
            (
                torch.zeros(self.half, device=self.device, dtype=torch.long),
                torch.ones(self.half, device=self.device, dtype=torch.long),
            ),
            dim=0,
        )
        # Alternate cold/hot inside each half so corners (0:lc, 1:lh, 2:hc, 3:hh) are balanced
        hot_half = (torch.arange(self.half, device=self.device, dtype=torch.long) % 2) == 1
        self.env_hot_mask = torch.cat((hot_half, hot_half), dim=0)
        self.env_corner_id = self.env_mass_id * 2 + self.env_hot_mask.long()

        # Re-reset with alternating hot mask
        self.reset(torch.ones(self.num_envs, device=self.device, dtype=torch.bool))

    def _sync_views(self) -> None:
        lw, hw = self.light_world, self.heavy_world
        self.qpos = torch.cat((lw.qpos, hw.qpos), dim=0)
        self.qvel = torch.cat((lw.qvel, hw.qvel), dim=0)
        self.torso_com = torch.cat((lw.torso_com, hw.torso_com), dim=0)
        self.torso_xipos = torch.cat((lw.torso_xipos, hw.torso_xipos), dim=0)
        self.torso_rot = torch.cat((lw.torso_rot, hw.torso_rot), dim=0)
        self.foot_pos = torch.cat((lw.foot_pos, hw.foot_pos), dim=0)
        self.foot_body_pos = torch.cat((lw.foot_body_pos, hw.foot_body_pos), dim=0)
        self.foot_rot = torch.cat((lw.foot_rot, hw.foot_rot), dim=0)
        self.foot_up = torch.cat((lw.foot_up, hw.foot_up), dim=0)
        self.foot_load = torch.cat((lw.foot_load, hw.foot_load), dim=0)
        self.foot_load_sub = torch.cat((lw.foot_load_sub, hw.foot_load_sub), dim=0)
        self.foot_normal_sub = torch.cat((lw.foot_normal_sub, hw.foot_normal_sub), dim=0)
        self.foot_horiz_force = torch.cat((lw.foot_horiz_force, hw.foot_horiz_force), dim=0)
        self.foot_horiz_force_sub = torch.cat((lw.foot_horiz_force_sub, hw.foot_horiz_force_sub), dim=0)
        self.sole_world_pts = torch.cat((lw.sole_world_pts, hw.sole_world_pts), dim=0)
        self.sole_terrain_z = torch.cat((lw.sole_terrain_z, hw.sole_terrain_z), dim=0)
        self.sole_toe_terrain_z = torch.cat((lw.sole_toe_terrain_z, hw.sole_toe_terrain_z), dim=0)
        self.sole_heel_terrain_z = torch.cat((lw.sole_heel_terrain_z, hw.sole_heel_terrain_z), dim=0)
        self.head_bill_force_sub = torch.cat((lw.head_bill_force_sub, hw.head_bill_force_sub), dim=0)
        self.other_force_sub = torch.cat((lw.other_force_sub, hw.other_force_sub), dim=0)
        self.self_pen_sub = torch.cat((lw.self_pen_sub, hw.self_pen_sub), dim=0)
        self.rom_excess_sub = torch.cat((lw.rom_excess_sub, hw.rom_excess_sub), dim=0)
        self.torso_xipos_z_sub = torch.cat((lw.torso_xipos_z_sub, hw.torso_xipos_z_sub), dim=0)
        self.head_z_sub = torch.cat((lw.head_z_sub, hw.head_z_sub), dim=0)
        self.pos_power_sub = torch.cat((lw.pos_power_sub, hw.pos_power_sub), dim=0)
        self.raw_height_scan = torch.cat((lw.raw_height_scan, hw.raw_height_scan), dim=0)
        self.thermal = torch.cat((lw.thermal, hw.thermal), dim=0)
        self.invalid = torch.cat((lw.invalid, hw.invalid), dim=0)
        self.overflow = torch.cat((lw.overflow, hw.overflow), dim=0)
        self.leg_guard_gain = torch.cat((lw.leg_guard_gain, hw.leg_guard_gain), dim=0)
        self.env_tile_id = torch.cat((lw.env_tile_id, hw.env_tile_id), dim=0)
        self.env_kp_scale = torch.cat((lw.env_kp_scale, hw.env_kp_scale), dim=0)
        self.env_friction_scale = torch.cat((lw.env_friction_scale, hw.env_friction_scale), dim=0)
        self.env_damping_scale = torch.cat((lw.env_damping_scale, hw.env_damping_scale), dim=0)

    @torch.no_grad()
    def set_torso_wrench(self, force_xyz: Tensor, torque_xyz: Tensor | None = None) -> None:
        f_t = torch.as_tensor(force_xyz, device=self.device, dtype=torch.float32)
        t_t = torch.as_tensor(torque_xyz, device=self.device, dtype=torch.float32) if torque_xyz is not None else None
        self.light_world.set_torso_wrench(f_t[: self.half], t_t[: self.half] if t_t is not None else None)
        self.heavy_world.set_torso_wrench(f_t[self.half :], t_t[self.half :] if t_t is not None else None)

    @torch.no_grad()
    def reset(
        self,
        mask: Tensor | None = None,
        qpos: Tensor | None = None,
        qvel: Tensor | None = None,
        *,
        thermal: Tensor | None = None,
        tile_ids: Tensor | None = None,
    ) -> None:
        if mask is None:
            mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        else:
            mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
        if not bool(mask.any()):
            return
        m_l = mask[: self.half]
        m_h = mask[self.half :]
        self.light_world.reset(
            m_l,
            qpos[: self.half] if qpos is not None else None,
            qvel[: self.half] if qvel is not None else None,
            thermal=thermal[: self.half] if thermal is not None else None,
            hot_mask=self.env_hot_mask[: self.half],
            tile_ids=tile_ids[: self.half] if tile_ids is not None else None,
        )
        self.heavy_world.reset(
            m_h,
            qpos[self.half :] if qpos is not None else None,
            qvel[self.half :] if qvel is not None else None,
            thermal=thermal[self.half :] if thermal is not None else None,
            hot_mask=self.env_hot_mask[self.half :],
            tile_ids=tile_ids[self.half :] if tile_ids is not None else None,
        )
        self._sync_views()

    @torch.no_grad()
    def step(
        self,
        targets: Tensor,
        *,
        apply_sensor_dr: bool = False,
        apply_dynamic_perturb: bool = False,
        clear_wrench: bool = False,
    ) -> tuple[Tensor, Tensor]:
        t = torch.as_tensor(targets, device=self.device, dtype=torch.float32)
        vl, sl = self.light_world.step(
            t[: self.half],
            apply_sensor_dr=apply_sensor_dr,
            apply_dynamic_perturb=apply_dynamic_perturb,
            clear_wrench=clear_wrench,
        )
        vh, sh = self.heavy_world.step(
            t[self.half :],
            apply_sensor_dr=apply_sensor_dr,
            apply_dynamic_perturb=apply_dynamic_perturb,
            clear_wrench=clear_wrench,
        )
        self._sync_views()
        return torch.cat((vl, vh), dim=0), torch.cat((sl, sh), dim=0)

    def compute_sole_clearance(self, *, use_height_scan: bool = False) -> dict[str, Tensor]:
        """Compute exact toe/heel lowest sole clearance [N, 2] against local terrain height."""
        if use_height_scan:
            return compute_sole_toe_heel_clearance(
                self.foot_body_pos,
                self.foot_rot,
                raw_height_scan=self.raw_height_scan,
                root_pos=self.qpos[:, :3],
                root_quat=self.qpos[:, 3:7],
            )
        return compute_sole_toe_heel_clearance(
            self.foot_body_pos,
            self.foot_rot,
            toe_terrain_z=self.sole_toe_terrain_z,
            heel_terrain_z=self.sole_heel_terrain_z,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "light": self.light_world.snapshot(),
            "heavy": self.heavy_world.snapshot(),
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.light_world.restore(state["light"])
        self.heavy_world.restore(state["heavy"])
        self._sync_views()

    def close(self) -> None:
        self.light_world.close()
        self.heavy_world.close()
