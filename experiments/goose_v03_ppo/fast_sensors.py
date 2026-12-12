"""Solve-time telemetry for the pinned Goose R3 flat MJWarp sampler."""

from itertools import product
from types import SimpleNamespace

import mujoco
import mujoco_warp as mjw
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import ContactType, vec5
import numpy as np
import warp as wp

from .evaluate import RawTrace
from .plant import SUBSTEPS

wp.set_module_options({
    "enable_backward": False,
    "fuse_fp": False,
    "fast_math": False,
    "deterministic_max_records": 0,
})

CONSTRAINT = wp.constant(int(ContactType.CONSTRAINT))
BROADPHASE = wp.constant(int(mjw.OverflowType.BROADPHASE))
NARROWPHASE = wp.constant(int(mjw.OverflowType.NARROWPHASE))
NEFC = wp.constant(int(mjw.OverflowType.NEFC))


@wp.struct
class Geometry:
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


@wp.struct
class Contacts:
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
class Readings:
    foot_load: wp.array3d(dtype=float)
    foot_normal: wp.array3d(dtype=float)
    clearance: wp.array3d(dtype=float)
    leg_gain: wp.array3d(dtype=float)
    ankle_speed: wp.array3d(dtype=float)
    rom_excess: wp.array2d(dtype=float)
    forbidden: wp.array2d(dtype=float)
    self_pen: wp.array2d(dtype=float)
    slip_speed: wp.array3d(dtype=float)
    slip_weight: wp.array3d(dtype=float)
    positive_fz_slip: bool
    overflow: wp.array2d(dtype=int)


@wp.func
def _rom(geometry: Geometry, qpos: wp.array2d(dtype=float), world: int) -> float:
    excess = float(0.0)
    for joint in range(geometry.qadr.shape[0]):
        q = qpos[world, geometry.qadr[joint]]
        if not wp.isfinite(q):
            return wp.inf
        limit = geometry.ranges[joint]
        excess = wp.max(excess, wp.max(limit[0] - q, q - limit[1]))
    return excess


@wp.kernel
def _before(
    geometry: Geometry,
    readings: Readings,
    qpos: wp.array2d(dtype=float),
    substep: int,
    physics_overflow: wp.array(dtype=int),
):
    world = wp.tid()
    # MJWarp's overflow word is sticky until cleared. Start a new solve receipt.
    physics_overflow[world] = 0
    readings.rom_excess[world, substep] = _rom(geometry, qpos, world)
    readings.forbidden[world, substep] = 0.0
    readings.self_pen[world, substep] = 0.0
    for side in range(2):
        readings.foot_load[world, substep, side] = 0.0
        readings.foot_normal[world, substep, side] = 0.0
        readings.slip_speed[world, substep, side] = 0.0
        if readings.positive_fz_slip:
            readings.slip_weight[world, substep, side] = 0.0


@wp.kernel
def _collect_contacts(
    geometry: Geometry,
    readings: Readings,
    nworld: int,
    cone: int,
    contacts: Contacts,
    nacon: wp.array(dtype=int),
    nefc: wp.array(dtype=int),
    njmax: int,
    efc_force: wp.array2d(dtype=float),
    body_root: wp.array(dtype=int),
    cvel: wp.array2d(dtype=wp.spatial_vector),
    subtree_com: wp.array2d(dtype=wp.vec3),
    substep: int,
):
    cid = wp.tid()
    if cid >= nacon[0] or (contacts.type[cid] & CONSTRAINT) == 0:
        return
    world = contacts.worldid[cid]
    if world < 0 or world >= nworld:
        return
    pair = contacts.geom[cid]
    if pair[0] < 0 or pair[1] < 0:
        return
    if pair[0] != geometry.floor and pair[1] != geometry.floor:
        wp.atomic_min(readings.self_pen, world, substep, contacts.dist[cid])
        return

    direction = float(1.0)
    other = pair[1]
    if pair[1] == geometry.floor:
        direction = -1.0
        other = pair[0]
    row = contacts.efc_address[cid, 0]
    # A truncated cone can leave later components at address -1 even when
    # its first constraint row fit. Such a world's forces are incomplete.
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
    weight = normal_force
    if readings.positive_fz_slip:
        weight = wp.max(0.0, vertical_force)
    if weight > 0.0:
        body = geometry.body[side]
        velocity = cvel[world, body]
        offset = contacts.pos[cid] - subtree_com[world, body_root[body]]
        # The CPU contact Jacobian treats the solver's contact midpoint as
        # attached to the shoe. Use the same point at the input geometry.
        point_velocity = wp.spatial_bottom(velocity) + wp.cross(wp.spatial_top(velocity), offset)
        normal = frame[0]
        tangential = point_velocity - wp.dot(normal, point_velocity) * normal
        if readings.positive_fz_slip:
            wp.atomic_add(readings.slip_weight, world, substep, side, weight)
        wp.atomic_add(readings.slip_speed, world, substep, side, weight * wp.length(tangential))


@wp.func
def _seed_axis(component: float, threshold: float) -> int:
    if component < -threshold:
        return 0
    if component > threshold:
        return 2
    return 1


@wp.kernel
def _clearance(
    geometry: Geometry,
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
def _after(
    geometry: Geometry,
    readings: Readings,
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
    readings.rom_excess[world, substep] = wp.max(readings.rom_excess[world, substep], _rom(geometry, qpos, world))
    for side in range(2):
        weight = readings.foot_normal[world, substep, side]
        if readings.positive_fz_slip:
            weight = readings.slip_weight[world, substep, side]
        if weight > 0.0:
            weighted = readings.slip_speed[world, substep, side]
            readings.slip_speed[world, substep, side] = weighted / weight
        readings.leg_gain[world, substep, side] = float(leg_guard_gain[world, side])
        for axis in range(2):
            readings.ankle_speed[world, substep, 2 * side + axis] = float(speed[world, ankles[side, axis]])


def _foot_tree(geometry):
    """Bake the six sole meshes in their link frames, preserving every vertex."""
    lower, upper, nodes, roots, vertices, seeds = [], [], [], [], [], []
    model = geometry.m
    directions = np.array(list(product((-1., 0., 1.), repeat=3)))

    def add(points):
        index = len(nodes)
        lo, hi = points.min(axis=0), points.max(axis=0)
        lower.append(lo)
        upper.append(hi)
        nodes.append(None)
        begin = len(vertices)
        count = 0
        if len(points) <= 16:
            count = len(points)
            vertices.extend(points)
        else:
            axis = np.argmax(hi - lo)
            ordered = points[np.argsort(points[:, axis], kind="stable")]
            mid = len(ordered) // 2
            add(ordered[:mid])
            add(ordered[mid:])
        # A pruned subtree advances directly to the index following its last child.
        nodes[index] = (len(nodes), begin, count)

    rot = np.empty(9)
    for side, geoms in enumerate(geometry.foot_geoms):
        foot = []
        for geom in geoms:
            if (model.geom_bodyid[geom] != geometry.feet[side]
                    or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH):
                raise ValueError("Pinned sole meshes must be attached to their ankle roll links")
            mujoco.mju_quat2Mat(rot, model.geom_quat[geom])
            foot.append(geometry.foot_mesh[geom] @ rot.reshape(3, 3).T + model.geom_pos[geom])
        points = np.concatenate(foot).astype(np.float32)
        roots.append(len(nodes))
        seeds.append(points[(points @ directions.T).argmin(axis=0)])
        add(points)
    return vertices, lower, upper, nodes, roots, seeds


class FastSensors:
    """Write solve histories on the group's Warp stream.

    Feet are ordered left and right. Vertical and compressive normal forces
    are in N. Clearance and signed minimum self-penetration are in m. Slip is
    the normal-force-weighted tangential speed of the solve's contact midpoints
    treated as shoe-attached points, in m/s. Ankle speeds are signed rad/s in
    left pitch, left roll, right pitch, right roll order. Local leg gains
    precede the common pack guard.
    Overflow marks incomplete or failed solve receipts.
    """

    channels = (
        "foot_load", "foot_normal", "clearance", "leg_gain", "ankle_speed",
        "rom_excess", "forbidden", "self_pen", "slip_speed", "overflow",
    )

    def __init__(self, model, spec, wmodel, data, driver, device, *, positive_fz_slip=False):
        if (mujoco.__version__, mjw.__version__, wp.__version__) != ("3.15.0", "3.15.0", "1.15.0"):
            raise ValueError("FastSensors requires the pinned Plane315 runtimes")
        reference = RawTrace(SimpleNamespace(model=model))
        floor = reference.floor
        if (reference.rough or model.nflex or model.geom_bodyid[floor] != 0
                or np.count_nonzero(model.geom_bodyid == 0) != 1
                or model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE
                or not np.array_equal(model.geom_quat[floor], (1., 0., 0., 0.))
                or model.opt.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST
                or int(model.opt.enableflags) & int(mujoco.mjtEnableBit.mjENBL_SLEEP)):
            raise ValueError("FastSensors requires the pinned one-plane R3 geometry and solve staging")
        self.device = wp.get_device(str(device))
        self.wmodel, self.data, self.driver = wmodel, data, driver
        self.geometry = geom = Geometry()
        self.contacts = Contacts()
        self.readings = Readings()
        self.readings.positive_fz_slip = positive_fz_slip
        if positive_fz_slip:
            self.readings.slip_weight = wp.zeros((data.nworld, SUBSTEPS, 2),
                                                  dtype=float, device=self.device)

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
        for name in ("dist", "pos", "frame", "friction", "dim", "geom", "efc_address", "worldid", "type", "adhesion"):
            setattr(self.contacts, name, getattr(data.contact, name))

        for channel in self.channels:
            shape = (data.nworld, SUBSTEPS)
            if channel == "ankle_speed":
                shape += (4,)
            elif channel in ("foot_load", "foot_normal", "clearance", "leg_gain", "slip_speed"):
                shape += (2,)
            dtype = int if channel == "overflow" else float
            array = wp.zeros(shape, dtype=dtype, device=self.device)
            setattr(self.readings, channel, array)
            setattr(self, channel, wp.to_torch(array))

    def before_step(self, substep):
        wp.launch(_before, self.data.nworld,
                  [self.geometry, self.readings, self.data.qpos, substep, self.data.overflow],
                  device=self.device, block_dim=64)

    def after_step(self, substep):
        d, m, driver = self.data, self.wmodel, self.driver
        wp.launch(_collect_contacts, d.naconmax,
                  [self.geometry, self.readings, d.nworld, int(m.opt.cone), self.contacts,
                   d.nacon, d.nefc, d.njmax, d.efc.force, m.body_rootid, d.cvel, d.subtree_com, substep],
                  device=self.device, block_dim=128)
        wp.launch(_clearance, (d.nworld, 2),
                  [self.geometry, d.xpos, d.xmat, substep, self.readings.clearance],
                  device=self.device, block_dim=32)
        wp.launch(_after, d.nworld,
                  [self.geometry, self.readings, d.qpos, driver.leg_guard_gain_wp, driver.parameters.ankles,
                   driver.state.speed, d.overflow, d.nacon, d.ncollision, d.nefc, d.naconmax, d.njmax, substep],
                  device=self.device, block_dim=64)
