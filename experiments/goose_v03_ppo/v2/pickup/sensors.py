"""Solve-time robot, cargo, and WorkingFace pad sensors for CargoFastWorld."""

from types import SimpleNamespace

import mujoco
import mujoco_warp as mjw
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import ContactType, vec5
import numpy as np
import warp as wp

from ...cargo import CargoBinding
from ...evaluate import RawTrace
from ...fast_sensors import (
    BROADPHASE,
    CONSTRAINT,
    NARROWPHASE,
    NEFC,
    _foot_tree,
    _seed_axis,
)
from ...plant import SUBSTEPS

wp.set_module_options({
    "enable_backward": False,
    "fuse_fp": False,
    "fast_math": False,
    "deterministic_max_records": 0,
})

GEOM_BOX = wp.constant(int(mujoco.mjtGeom.mjGEOM_BOX))
GEOM_ELLIPSOID = wp.constant(int(mujoco.mjtGeom.mjGEOM_ELLIPSOID))
GEOM_CYLINDER = wp.constant(int(mujoco.mjtGeom.mjGEOM_CYLINDER))


@wp.struct
class CargoGeometry:
    body: wp.array(dtype=int)
    geom_side: wp.array(dtype=int)
    floor: int
    floor_z: float
    qadr: wp.array(dtype=int)
    ranges: wp.array(dtype=wp.vec2)
    vertices: wp.array(dtype=wp.vec3)
    lower: wp.array(dtype=wp.vec3)
    upper: wp.array(dtype=wp.vec3)
    nodes: wp.array(dtype=wp.vec3i)
    roots: wp.array(dtype=int)
    seeds: wp.array2d(dtype=wp.vec3)

    is_cargo: wp.array(dtype=int)
    is_bill: wp.array(dtype=int)
    geom_pad: wp.array(dtype=int)
    cargo_geoms: wp.array(dtype=int)
    cargo_geom_types: wp.array(dtype=int)
    cargo_geom_sizes: wp.array(dtype=wp.vec3)
    pad_gids: wp.array(dtype=int)

    pad_nplanes: wp.array(dtype=int)
    pad_planes: wp.array2d(dtype=wp.vec4)
    pad_inner: wp.array2d(dtype=int)


@wp.struct
class CargoContacts:
    dist: wp.array(dtype=float)
    pos: wp.array(dtype=wp.vec3)
    frame: wp.array(dtype=wp.mat33)
    friction: wp.array(dtype=vec5)
    dim: wp.array(dtype=int)
    geom: wp.array(dtype=wp.vec2i)
    efc_address: wp.array2d(dtype=int)
    worldid: wp.array(dtype=int)
    type: wp.array(dtype=int)
    adhesion: wp.array(dtype=float)


@wp.struct
class CargoReadings:
    foot_load: wp.array3d(dtype=float)
    foot_normal: wp.array3d(dtype=float)
    clearance: wp.array3d(dtype=float)
    leg_gain: wp.array3d(dtype=float)
    ankle_speed: wp.array3d(dtype=float)
    rom_excess: wp.array2d(dtype=float)
    forbidden: wp.array2d(dtype=float)
    self_pen: wp.array2d(dtype=float)
    slip_speed: wp.array3d(dtype=float)
    overflow: wp.array2d(dtype=int)

    pad_force: wp.array3d(dtype=float)
    pad_normal: wp.array4d(dtype=float)
    raw_pad_force: wp.array3d(dtype=float)
    cargo_ground_force: wp.array2d(dtype=float)
    robot_cargo_force: wp.array2d(dtype=float)
    non_bill_cargo_force: wp.array2d(dtype=float)
    cargo_clearance: wp.array2d(dtype=float)


@wp.func
def _cargo_rom(geometry: CargoGeometry, qpos: wp.array2d(dtype=float), world: int) -> float:
    excess = float(0.0)
    for joint in range(geometry.qadr.shape[0]):
        q = qpos[world, geometry.qadr[joint]]
        if not wp.isfinite(q):
            return wp.inf
        limit = geometry.ranges[joint]
        excess = wp.max(excess, wp.max(limit[0] - q, q - limit[1]))
    return excess


@wp.func
def _working_face_contains(
    geometry: CargoGeometry,
    pad_idx: int,
    rot: wp.mat33,
    gpos: wp.vec3,
    pos: wp.vec3,
    outward: wp.vec3,
    distance: float,
) -> bool:
    midpoint = pos - 0.5 * distance * outward - gpos
    local_pt = wp.transpose(rot) * midpoint
    local_n = wp.transpose(rot) * outward
    n_planes = geometry.pad_nplanes[pad_idx]
    max_offset = float(-1e9)
    has_inner = int(0)
    for k in range(n_planes):
        pl = geometry.pad_planes[pad_idx, k]
        pnorm = wp.vec3(pl[0], pl[1], pl[2])
        offset = wp.dot(pnorm, local_pt) + pl[3]
        max_offset = wp.max(max_offset, offset)
        if geometry.pad_inner[pad_idx, k] != 0:
            if wp.abs(offset) <= 0.00045 and wp.dot(pnorm, local_n) >= 0.7:
                has_inner = 1
    return (max_offset <= 0.001) and (has_inner != 0)


@wp.kernel
def _cargo_before(
    geometry: CargoGeometry,
    readings: CargoReadings,
    qpos: wp.array2d(dtype=float),
    substep: int,
    physics_overflow: wp.array(dtype=int),
):
    world = wp.tid()
    physics_overflow[world] = 0
    readings.rom_excess[world, substep] = _cargo_rom(geometry, qpos, world)
    readings.forbidden[world, substep] = 0.0
    readings.self_pen[world, substep] = 0.0
    readings.cargo_ground_force[world, substep] = 0.0
    readings.robot_cargo_force[world, substep] = 0.0
    readings.non_bill_cargo_force[world, substep] = 0.0
    for side in range(2):
        readings.foot_load[world, substep, side] = 0.0
        readings.foot_normal[world, substep, side] = 0.0
        readings.slip_speed[world, substep, side] = 0.0
        readings.pad_force[world, substep, side] = 0.0
        readings.raw_pad_force[world, substep, side] = 0.0
        for axis in range(3):
            readings.pad_normal[world, substep, side, axis] = 0.0


@wp.kernel
def _cargo_collect_contacts(
    geometry: CargoGeometry,
    readings: CargoReadings,
    nworld: int,
    cone: int,
    contacts: CargoContacts,
    nacon: wp.array(dtype=int),
    nefc: wp.array(dtype=int),
    njmax: int,
    efc_force: wp.array2d(dtype=float),
    body_root: wp.array(dtype=int),
    cvel: wp.array2d(dtype=wp.spatial_vector),
    subtree_com: wp.array2d(dtype=wp.vec3),
    geom_xpos: wp.array2d(dtype=wp.vec3),
    geom_xmat: wp.array2d(dtype=wp.mat33),
    substep: int,
):
    cid = wp.tid()
    if cid >= nacon[0] or (contacts.type[cid] & CONSTRAINT) == 0:
        return
    world = contacts.worldid[cid]
    if world < 0 or world >= nworld:
        return
    pair = contacts.geom[cid]
    g0 = pair[0]
    g1 = pair[1]
    if g0 < 0 or g1 < 0:
        return

    c0 = geometry.is_cargo[g0]
    c1 = geometry.is_cargo[g1]

    # Case 1: Contact involving cargo (cargo <-> floor or cargo <-> robot)
    if c0 != 0 or c1 != 0:
        if c0 != 0 and c1 != 0:
            return
        other = g1 if c0 != 0 else g0
        row = contacts.efc_address[cid, 0]
        if row < 0 or row >= njmax or nefc[world] > njmax:
            return
        reaction = contact_force_fn(
            cone, contacts.frame, contacts.friction, contacts.dim, contacts.efc_address,
            contacts.adhesion, efc_force, njmax, nacon, world, cid, False,
        )
        normal_force = float(reaction[0])
        if normal_force <= 0.0:
            return
        if other == geometry.floor:
            wp.atomic_add(readings.cargo_ground_force, world, substep, normal_force)
            return

        wp.atomic_add(readings.robot_cargo_force, world, substep, normal_force)
        if geometry.is_bill[other] == 0:
            wp.atomic_add(readings.non_bill_cargo_force, world, substep, normal_force)
        pad_idx = geometry.geom_pad[other]
        if pad_idx >= 0:
            wp.atomic_add(readings.raw_pad_force, world, substep, pad_idx, normal_force)
            frame = contacts.frame[cid]
            outward = frame[0] if g0 == other else -frame[0]
            if _working_face_contains(
                geometry,
                pad_idx,
                geom_xmat[world, other],
                geom_xpos[world, other],
                contacts.pos[cid],
                outward,
                contacts.dist[cid],
            ):
                wp.atomic_add(readings.pad_force, world, substep, pad_idx, normal_force)
                wp.atomic_add(readings.pad_normal, world, substep, pad_idx, 0, normal_force * outward[0])
                wp.atomic_add(readings.pad_normal, world, substep, pad_idx, 1, normal_force * outward[1])
                wp.atomic_add(readings.pad_normal, world, substep, pad_idx, 2, normal_force * outward[2])
        return

    # Case 2: Non-cargo robot <-> robot self collision
    if g0 != geometry.floor and g1 != geometry.floor:
        wp.atomic_min(readings.self_pen, world, substep, contacts.dist[cid])
        return

    # Case 3: Non-cargo robot <-> floor
    direction = float(1.0)
    other = g1
    if g1 == geometry.floor:
        direction = -1.0
        other = g0
    row = contacts.efc_address[cid, 0]
    if row < 0 or row >= njmax or nefc[world] > njmax:
        return
    reaction = contact_force_fn(
        cone, contacts.frame, contacts.friction, contacts.dim, contacts.efc_address,
        contacts.adhesion, efc_force, njmax, nacon, world, cid, False,
    )
    frame = contacts.frame[cid]
    vertical_force = direction * (wp.spatial_top(reaction) @ frame)[2]
    side = geometry.geom_side[other]
    if side < 0:
        wp.atomic_add(readings.forbidden, world, substep, wp.max(0.0, vertical_force))
        return
    wp.atomic_add(readings.foot_load, world, substep, side, vertical_force)
    normal_force = wp.max(0.0, reaction[0])
    if normal_force > 0.0:
        wp.atomic_add(readings.foot_normal, world, substep, side, normal_force)
        body = geometry.body[side]
        velocity = cvel[world, body]
        offset = contacts.pos[cid] - subtree_com[world, body_root[body]]
        point_velocity = wp.spatial_bottom(velocity) + wp.cross(wp.spatial_top(velocity), offset)
        normal = frame[0]
        tangential = point_velocity - wp.dot(normal, point_velocity) * normal
        wp.atomic_add(readings.slip_speed, world, substep, side, normal_force * wp.length(tangential))


@wp.kernel
def _cargo_foot_clearance(
    geometry: CargoGeometry,
    xpos: wp.array2d(dtype=wp.vec3),
    xmat: wp.array2d(dtype=wp.mat33),
    substep: int,
    out: wp.array3d(dtype=float),
):
    world, side = wp.tid()
    body = geometry.body[side]
    up = xmat[world, body][2]
    if not wp.isfinite(up[0]) or not wp.isfinite(up[1]) or not wp.isfinite(up[2]):
        out[world, substep, side] = wp.nan
        return

    threshold = 0.4 * wp.max(wp.abs(up[0]), wp.max(wp.abs(up[1]), wp.abs(up[2])))
    seed = 9 * _seed_axis(up[0], threshold) + 3 * _seed_axis(up[1], threshold) + _seed_axis(up[2], threshold)
    best = wp.dot(up, geometry.seeds[side, seed])
    node_index = geometry.roots[side]
    end = geometry.nodes[node_index][0]
    while node_index < end:
        node = geometry.nodes[node_index]
        lo = geometry.lower[node_index]
        hi = geometry.upper[node_index]
        corner = wp.vec3(
            wp.where(up[0] < 0.0, hi[0], lo[0]),
            wp.where(up[1] < 0.0, hi[1], lo[1]),
            wp.where(up[2] < 0.0, hi[2], lo[2]),
        )
        if wp.dot(corner, up) >= best:
            node_index = node[0]
        else:
            for point in range(node[1], node[1] + node[2]):
                best = wp.min(best, wp.dot(geometry.vertices[point], up))
            node_index += 1
    out[world, substep, side] = best + xpos[world, body][2] - geometry.floor_z


@wp.kernel
def _cargo_clearance_kernel(
    geometry: CargoGeometry,
    geom_xpos: wp.array2d(dtype=wp.vec3),
    geom_xmat: wp.array2d(dtype=wp.mat33),
    substep: int,
    out: wp.array2d(dtype=float),
):
    world = wp.tid()
    min_clr = float(1e9)
    for idx in range(2):
        gid = geometry.cargo_geoms[idx]
        z = geom_xpos[world, gid][2]
        vertical = geom_xmat[world, gid][2]
        if not wp.isfinite(z) or not wp.isfinite(vertical[0]) or not wp.isfinite(vertical[1]) or not wp.isfinite(vertical[2]):
            out[world, substep] = wp.nan
            return
        gtype = geometry.cargo_geom_types[idx]
        sz = geometry.cargo_geom_sizes[idx]
        radius = float(0.0)
        if gtype == GEOM_BOX:
            radius = wp.abs(vertical[0]) * sz[0] + wp.abs(vertical[1]) * sz[1] + wp.abs(vertical[2]) * sz[2]
        elif gtype == GEOM_ELLIPSOID:
            vx = vertical[0] * sz[0]
            vy = vertical[1] * sz[1]
            vz = vertical[2] * sz[2]
            radius = wp.sqrt(vx * vx + vy * vy + vz * vz)
        elif gtype == GEOM_CYLINDER:
            radius = sz[0] * wp.sqrt(vertical[0] * vertical[0] + vertical[1] * vertical[1]) + sz[1] * wp.abs(vertical[2])
        min_clr = wp.min(min_clr, z - radius - geometry.floor_z)
    out[world, substep] = min_clr


@wp.kernel
def _cargo_after(
    geometry: CargoGeometry,
    readings: CargoReadings,
    qpos: wp.array2d(dtype=float),
    leg_guard_gain: wp.array2d(dtype=wp.float64),
    ankles: wp.array2d(dtype=int),
    speed: wp.array2d(dtype=wp.float64),
    physics_overflow: wp.array(dtype=int),
    nacon: wp.array(dtype=int),
    ncollision: wp.array(dtype=int),
    nefc: wp.array(dtype=int),
    naconmax: int,
    njmax: int,
    substep: int,
):
    world = wp.tid()
    overflow = physics_overflow[world]
    if nacon[0] > naconmax:
        overflow = overflow | NARROWPHASE
    if ncollision[0] > naconmax:
        overflow = overflow | BROADPHASE
    if nefc[world] > njmax:
        overflow = overflow | NEFC
    readings.overflow[world, substep] = overflow
    readings.rom_excess[world, substep] = wp.max(readings.rom_excess[world, substep], _cargo_rom(geometry, qpos, world))
    for side in range(2):
        weight = readings.foot_normal[world, substep, side]
        if weight > 0.0:
            readings.slip_speed[world, substep, side] = readings.slip_speed[world, substep, side] / weight
        readings.leg_gain[world, substep, side] = float(leg_guard_gain[world, side])
        for axis in range(2):
            readings.ankle_speed[world, substep, 2 * side + axis] = float(speed[world, ankles[side, axis]])


class CargoSensors:
    """Solve-time robot + cargo + WorkingFace pad contact sensors on a Warp stream."""

    channels = (
        "foot_load", "foot_normal", "clearance", "leg_gain", "ankle_speed",
        "rom_excess", "forbidden", "self_pen", "slip_speed", "overflow",
        "pad_force", "pad_normal", "raw_pad_force",
        "cargo_ground_force", "robot_cargo_force", "non_bill_cargo_force",
        "cargo_clearance",
    )

    def __init__(self, model, spec, cargo: CargoBinding, wmodel, data, driver, device):
        if (mujoco.__version__, mjw.__version__, wp.__version__) != ("3.15.0", "3.15.0", "1.15.0"):
            raise ValueError("CargoSensors requires the pinned Plane315 runtimes")
        reference = RawTrace(SimpleNamespace(model=model))
        floor = reference.floor
        if (reference.rough or model.nflex or model.geom_bodyid[floor] != 0
                or np.count_nonzero(model.geom_bodyid == 0) != 1
                or model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE
                or not np.array_equal(model.geom_quat[floor], (1., 0., 0., 0.))
                or model.opt.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST
                or int(model.opt.enableflags) & int(mujoco.mjtEnableBit.mjENBL_SLEEP)):
            raise ValueError("CargoSensors requires the pinned one-plane R3 geometry and solve staging")

        self.device = wp.get_device(str(device))
        self.wmodel, self.data, self.driver = wmodel, data, driver
        self.geometry = geom = CargoGeometry()
        self.contacts = CargoContacts()
        self.readings = CargoReadings()

        def upload(value, dtype):
            return wp.array(np.ascontiguousarray(value), dtype=dtype, device=self.device)

        geom.body = upload(reference.feet, int)
        geom_side = np.full(model.ngeom, -1, dtype=np.int32)
        for side, body in enumerate(reference.feet):
            geom_side[model.geom_bodyid == body] = side
        geom.geom_side = upload(geom_side, int)
        geom.floor = floor
        geom.floor_z = float(model.geom_pos[floor, 2])
        geom.qadr = upload(spec.qpos_adr, int)
        geom.ranges = upload(spec.hard_ranges.astype(np.float32), wp.vec2)
        vertices, lower, upper, nodes, roots, seeds = _foot_tree(reference)
        geom.vertices = upload(vertices, wp.vec3)
        geom.lower = upload(lower, wp.vec3)
        geom.upper = upload(upper, wp.vec3)
        geom.nodes = upload(nodes, wp.vec3i)
        geom.roots = upload(roots, int)
        geom.seeds = upload(seeds, wp.vec3)

        is_cargo = np.zeros(model.ngeom, dtype=np.int32)
        for gid in cargo.geoms:
            is_cargo[gid] = 1
        geom.is_cargo = upload(is_cargo, int)

        is_bill = np.zeros(model.ngeom, dtype=np.int32)
        for gid in cargo.bill:
            is_bill[gid] = 1
        geom.is_bill = upload(is_bill, int)

        pad_gids = [
            model.geom(name).id
            for name in ("upper_grip_cassette_pad__grip_plane", "lower_grip_cassette_pad__grip_plane")
        ]
        geom_pad = np.full(model.ngeom, -1, dtype=np.int32)
        for idx, gid in enumerate(pad_gids):
            geom_pad[gid] = idx
        geom.geom_pad = upload(geom_pad, int)
        geom.pad_gids = upload(pad_gids, int)

        c_geoms = sorted(cargo.geoms)
        geom.cargo_geoms = upload(c_geoms, int)
        geom.cargo_geom_types = upload([int(model.geom_type[g]) for g in c_geoms], int)
        geom.cargo_geom_sizes = upload(np.array([model.geom_size[g] for g in c_geoms], dtype=np.float32), wp.vec3)

        faces = [cargo.pads[gid] for gid in pad_gids]
        max_planes = max(len(f.planes) for f in faces)
        planes_arr = np.zeros((2, max_planes, 4), dtype=np.float32)
        inner_arr = np.zeros((2, max_planes), dtype=np.int32)
        nplanes = np.zeros(2, dtype=np.int32)
        for idx, f in enumerate(faces):
            n = len(f.planes)
            nplanes[idx] = n
            planes_arr[idx, :n] = f.planes.astype(np.float32)
            inner_arr[idx, :n] = f.inner.astype(np.int32)
        geom.pad_nplanes = upload(nplanes, int)
        geom.pad_planes = upload(planes_arr, wp.vec4)
        geom.pad_inner = upload(inner_arr, int)

        for name in ("dist", "pos", "frame", "friction", "dim", "geom", "efc_address", "worldid", "type", "adhesion"):
            setattr(self.contacts, name, getattr(data.contact, name))

        for channel in self.channels:
            shape = (data.nworld, SUBSTEPS)
            if channel == "ankle_speed":
                shape += (4,)
            elif channel in ("foot_load", "foot_normal", "clearance", "leg_gain", "slip_speed", "pad_force", "raw_pad_force"):
                shape += (2,)
            elif channel == "pad_normal":
                shape += (2, 3)
            dtype = int if channel == "overflow" else float
            array = wp.zeros(shape, dtype=dtype, device=self.device)
            setattr(self.readings, channel, array)
            setattr(self, channel, wp.to_torch(array))

    def before_step(self, substep):
        wp.launch(
            _cargo_before,
            self.data.nworld,
            [self.geometry, self.readings, self.data.qpos, substep, self.data.overflow],
            device=self.device,
            block_dim=64,
        )

    def after_step(self, substep):
        d, m, driver = self.data, self.wmodel, self.driver
        wp.launch(
            _cargo_collect_contacts,
            d.naconmax,
            [
                self.geometry, self.readings, d.nworld, int(m.opt.cone), self.contacts,
                d.nacon, d.nefc, d.njmax, d.efc.force, m.body_rootid, d.cvel, d.subtree_com,
                d.geom_xpos, d.geom_xmat, substep,
            ],
            device=self.device,
            block_dim=128,
        )
        wp.launch(
            _cargo_foot_clearance,
            (d.nworld, 2),
            [self.geometry, d.xpos, d.xmat, substep, self.readings.clearance],
            device=self.device,
            block_dim=32,
        )
        wp.launch(
            _cargo_clearance_kernel,
            d.nworld,
            [self.geometry, d.geom_xpos, d.geom_xmat, substep, self.readings.cargo_clearance],
            device=self.device,
            block_dim=64,
        )
        wp.launch(
            _cargo_after,
            d.nworld,
            [
                self.geometry, self.readings, d.qpos, driver.leg_guard_gain_wp, driver.parameters.ankles,
                driver.state.speed, d.overflow, d.nacon, d.ncollision, d.nefc, d.naconmax, d.njmax, substep,
            ],
            device=self.device,
            block_dim=64,
        )
