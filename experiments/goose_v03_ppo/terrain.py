"""Seeded native MuJoCo training ground for Goose R3, separate from the plant."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from math import pi
from pathlib import Path

import mujoco
import numpy as np

from .plant import XML_SHA, load_model, source_directory

PREFIX = "r3_terrain_"
HALF_WIDTH_M = 48.
GRID = 1025
APRON_M = .30
RAMP_M = .18
BURIED_M = .004
HEIGHTS = {"mild": .005, "moderate": .010, "benchmark": .020}
SEEDS = {
    "train": (50401, 50419, 50423, 50441, 50459, 50461, 50497, 50503),
    "heldout": (70423, 70429, 70439, 70451, 70457, 70459, 70481, 70487),
}


def terrain_ids(split, levels=("mild", "moderate")):
    """Literal disjoint seed cohorts, independent of actor reset seeds."""
    return tuple(f"{split}-{level}-{index}" for level in levels for index in range(len(SEEDS[split])))


def terrain_case(terrain_id):
    if terrain_id == "flat":
        return None
    for split, seeds in SEEDS.items():
        for level, peak in HEIGHTS.items():
            for index, seed in enumerate(seeds):
                if terrain_id == f"{split}-{level}-{index}":
                    return split, level, seed, peak
    raise ValueError(f"Unknown R3 terrain id {terrain_id!r}")


def terrain_samples(terrain_id):
    """Meters from the pinned plane; row and column are world Y and X."""
    case = terrain_case(terrain_id)
    if case is None:
        raise ValueError("Flat has no heightfield samples")
    _, _, seed, peak = case
    rng = np.random.default_rng(seed)
    coords = np.linspace(-HALF_WIDTH_M, HALF_WIDTH_M, GRID)
    x, y = coords[None], coords[:, None]
    values = np.zeros((GRID, GRID))
    # Superpose waves with non-commensurate wavelengths and random phase/yaw.
    # Wide wavelengths keep the introductory surface continuous at shoe scale.
    for amplitude, wavelength, direction, phase in zip(
            (1., .55, .38, .20, .12), rng.uniform(.64, 2.25, 5),
            rng.uniform(0., 2 * pi, 5), rng.uniform(0., 2 * pi, 5), strict=True):
        values += amplitude * np.cos((2 * pi / wavelength) *
                                     (np.cos(direction) * x + np.sin(direction) * y) + phase)
    values -= values.min()
    values /= values.max()
    values = peak * (.12 + .88 * values)
    # This hfield is physically below the original active floor at spawn.
    # The outer border fades below it too, avoiding a slab edge.
    radius = np.hypot(x, y)
    inside = np.clip((radius - APRON_M) / RAMP_M, 0., 1.)
    bound = HALF_WIDTH_M - np.maximum(np.abs(x), np.abs(y))
    outside = np.clip(bound / .8, 0., 1.)
    transition = (.5 - .5 * np.cos(pi * inside)) * (.5 - .5 * np.cos(pi * outside))
    return -BURIED_M + transition * (values + BURIED_M)


def assert_unchanged_robot(frozen, scene):
    """Compiled source equivalence by name; world geom order may move."""
    for name in ("nq", "nv", "nu", "nbody", "njnt", "nmesh"):
        if getattr(frozen, name) != getattr(scene, name):
            raise ValueError(f"Terrain changed source {name}")
    ids = np.array([scene.geom(frozen.geom(i).name).id for i in range(frozen.ngeom)])
    for field in (
        "geom_type", "geom_bodyid", "geom_pos", "geom_quat", "geom_size", "geom_dataid",
        "geom_contype", "geom_conaffinity", "geom_margin", "geom_gap", "geom_condim",
        "geom_friction", "geom_solmix", "geom_solref", "geom_solimp",
    ):
        np.testing.assert_array_equal(getattr(frozen, field), getattr(scene, field)[ids], err_msg=field)
    for field in (
        "body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat",
        "jnt_range", "jnt_type", "jnt_pos", "jnt_axis", "jnt_qposadr", "jnt_dofadr",
        "mesh_vert", "mesh_vertadr", "mesh_vertnum", "mesh_face", "eq_data",
        "eq_type", "eq_obj1id", "eq_obj2id", "actuator_trnid", "actuator_gear",
        "exclude_signature",
    ):
        np.testing.assert_array_equal(getattr(frozen, field), getattr(scene, field), err_msg=field)


@lru_cache(maxsize=8)
def load_terrain_model(mass, terrain_id):
    """Compile native static terrain with the unchanged R3 source robot."""
    frozen = load_model(mass)
    if terrain_case(terrain_id) is None:
        return frozen
    spec = mujoco.MjSpec.from_file(str(source_directory(mass) / "robot.xml"))
    floor = spec.geom("ground")
    values = terrain_samples(terrain_id)
    low, high = float(values.min()), float(values.max())
    normalized = ((values - low) / (high - low)).astype(np.float32)
    terrain_name = PREFIX + terrain_id.replace("-", "_")
    field = spec.add_hfield(name=terrain_name, size=(HALF_WIDTH_M, HALF_WIDTH_M, high-low, .05),
                            nrow=GRID, ncol=GRID, userdata=normalized.ravel().tolist())
    spec.worldbody.add_geom(
        name=terrain_name, type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
        pos=(0., 0., float(floor.pos[2]) + low), contype=floor.contype, conaffinity=floor.conaffinity,
        condim=floor.condim, priority=floor.priority, friction=floor.friction.copy(),
        margin=floor.margin, gap=floor.gap, solmix=floor.solmix, solref=floor.solref.copy(),
        solimp=floor.solimp.copy(), group=floor.group, material=floor.material, rgba=floor.rgba.copy(),
    )
    model = spec.compile()
    assert_unchanged_robot(frozen, model)
    if len(surface_geom_ids(model)) != 2:
        raise RuntimeError("Expected original ground plus one native hfield")
    return model


@lru_cache(maxsize=16)
def surface_geom_ids(model):
    return frozenset(i for i in range(model.ngeom)
                     if model.geom(i).name == "ground" or model.geom(i).name.startswith(PREFIX))


def ground_heights(model, xy):
    """Native top support heights for (..., 2) world XY coordinates."""
    xy = np.asarray(xy, dtype=float)
    if xy.shape[-1:] != (2,) or not np.isfinite(xy).all():
        raise ValueError("Expected finite (..., 2) XY points")
    floor_id = model.geom("ground").id
    floor = float(model.geom_pos[floor_id, 2])
    patches = surface_geom_ids(model) - {floor_id}
    height = np.full(xy.shape[:-1], floor)
    for gid in patches:
        hfield = int(model.geom_dataid[gid])
        nx, ny = int(model.hfield_ncol[hfield]), int(model.hfield_nrow[hfield])
        hx, hy, scale, _ = model.hfield_size[hfield]
        origin = model.geom_pos[gid]
        half = np.array([hx, hy])
        coords = (xy - origin[:2] + half) / (2. * half)
        inside = np.all((coords >= 0.) & (coords <= 1.), axis=-1)
        if not np.any(inside):
            continue
        grid = coords[inside] * [nx-1, ny-1]
        ix, iy = np.minimum(grid.astype(int), [nx-2, ny-2]).T
        u, v = (grid - np.column_stack((ix, iy))).T
        adr = int(model.hfield_adr[hfield])
        values = model.hfield_data[adr:adr + nx*ny].reshape(ny, nx)
        a, b, c, d = (values[r, c].astype(float) for r, c in
                      ((iy, ix), (iy, ix+1), (iy+1, ix), (iy+1, ix+1)))
        triangle = np.where(u >= v, a + u*(b-a) + v*(d-b), a + v*(c-a) + u*(d-c))
        height[inside] = np.maximum(height[inside], origin[2] + scale * triangle)
    return height


def ground_height(model, x, y):
    return float(ground_heights(model, [x, y]))


def terrain_identity(mass, terrain_id, model=None):
    model = load_terrain_model(mass, terrain_id) if model is None else model
    case = terrain_case(terrain_id)
    receipt = {"id": terrain_id, "base_xml_sha256": XML_SHA[mass], "scene_source_sha256":
               sha256(Path(__file__).read_bytes()).hexdigest(), "surface_geoms":
               [model.geom(i).name for i in sorted(surface_geom_ids(model))]}
    if case is not None:
        split, level, seed, peak = case
        floor = ground_height(model, 0., 0.)
        scale = float(model.hfield_size[0, 2])
        patch = next(i for i in surface_geom_ids(model) if model.geom(i).name.startswith(PREFIX))
        receipt.update({
            "split": split, "level": level, "seed": seed, "requested_peak_above_floor_m": peak,
            "actual_peak_above_floor_m": float(model.geom_pos[patch, 2] + scale - floor),
            "sample_grid_yx": [GRID, GRID], "domain_half_width_m": HALF_WIDTH_M, "spawn_apron_radius_m": APRON_M,
            "native_hfield_sha256": sha256(np.asarray(model.hfield_data, dtype="<f4").tobytes()).hexdigest(),
        })
    return receipt
