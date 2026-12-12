"""Free cargo and contact-based evaluation for the frozen Goose R3 CPU plant."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, sin
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from experiments.goose_v02_vla.scene import _object_shapes, _payload, _values

from .plant import NativeWorld, load_model, source_directory


KINDS = ("standard", "blue", "red")
SHELL_NAMES = ("upper_bill_shell", "lower_bill_shell")
PAD_NAMES = tuple(f"{side}_grip_cassette_pad__grip_plane" for side in ("upper", "lower"))


@dataclass(frozen=True)
class CargoPose:
    x: float = 0.82886376
    y: float = 0.
    yaw: float = 0.
    drop_height: float = .0001


@lru_cache(maxsize=16)
def cargo_model(kind: str, mass: str, pose: CargoPose):
    if kind not in KINDS:
        raise ValueError(f"Unknown cargo kind {kind!r}")
    if not np.isfinite([pose.x, pose.y, pose.yaw, pose.drop_height]).all() or pose.drop_height < 0:
        raise ValueError("Cargo pose must be finite and at or above ground")
    source = source_directory(mass)
    root = ET.parse(source / "robot.xml").getroot()
    for mesh in root.findall("./asset/mesh"):
        mesh.set("file", str(source / mesh.get("file")))
    world = root.find("worldbody")
    ground_z = float(world.find("geom[@name='ground']").get("pos").split()[2])
    color = "red" if kind == "red" else "blue"
    payload = "standard" if kind == "standard" else "household"
    _payload(world, color, (pose.x, pose.y), payload, None)
    body = world.find(f"body[@name='payload_{color}']")
    half_height = max(-offset[2] + size[-1] for _, _, size, offset, _ in _object_shapes(payload, color))
    body.set("pos", _values([pose.x, pose.y, ground_z + half_height + pose.drop_height]))
    body.set("quat", _values([cos(pose.yaw / 2), 0., 0., sin(pose.yaw / 2)]))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    frozen = load_model(mass)
    model.opt.disableflags = frozen.opt.disableflags
    # The insert is append-only. The physical evaluator must remain valid if the
    # compiler changes how it orders bodies, geoms, equalities or inertias.
    for count, fields in (
        (frozen.nbody, ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat")),
        (frozen.ngeom, ("geom_type", "geom_bodyid", "geom_pos", "geom_quat", "geom_size", "geom_friction",
                        "geom_contype", "geom_conaffinity", "geom_solref", "geom_solimp", "geom_dataid")),
        (frozen.njnt, ("jnt_type", "jnt_pos", "jnt_axis", "jnt_range", "jnt_qposadr", "jnt_dofadr")),
        (frozen.nmesh, ("mesh_vertadr", "mesh_vertnum")),
    ):
        for field in fields:
            np.testing.assert_array_equal(getattr(frozen, field), getattr(model, field)[:count], err_msg=field)
    for field in ("mesh_vert", "eq_type", "eq_obj1id", "eq_obj2id", "eq_data",
                  "actuator_trnid", "actuator_gear", "exclude_signature"):
        np.testing.assert_array_equal(getattr(frozen, field), getattr(model, field), err_msg=field)
    if model.nq != frozen.nq + 7 or model.nv != frozen.nv + 6 or model.ngeom != frozen.ngeom + 2:
        raise ValueError("Expected only two geoms on one additional free body")
    return model


@dataclass
class WorkingFace:
    """Convex collision envelope with the inward-facing surfaces selected."""

    gid: int
    vertices: np.ndarray
    planes: np.ndarray
    inner: np.ndarray

    @classmethod
    def bind(cls, model, name, side):
        geom = model.geom(name)
        mesh = model.mesh(int(geom.dataid[0]))
        start = int(mesh.vertadr[0])
        vertices = model.mesh_vert[start:start + int(mesh.vertnum[0])].astype(float)
        planes = ConvexHull(vertices).equations
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, geom.quat)
        inward = rotation.reshape(3, 3).T @ np.array([0., 0., side])
        inner = planes[:, :3] @ inward >= .8
        if not np.any(inner):
            raise ValueError(f"No inward-facing hull facets on {name}")
        return cls(geom.id, vertices, planes, inner)

    def contains(self, data, pos, normal, distance):
        rotation = data.geom_xmat[self.gid].reshape(3, 3)
        local = rotation.T @ (pos - .5 * distance * normal - data.geom_xpos[self.gid])
        offset = self.planes[:, :3] @ local + self.planes[:, 3]
        # Contacts contain the solver's midpoint and gap. Admit the on-face
        # point with a small tolerance for native convex solver noise.
        return bool(offset.max() <= .001 and np.any(
            self.inner & (np.abs(offset) <= .00045) & (self.planes[:, :3] @ (rotation.T @ normal) >= .7)
        ))

    def polygon_world(self, data):
        vertices = self.vertices[np.any(
            np.abs(self.vertices @ self.planes[self.inner, :3].T + self.planes[self.inner, 3]) < 3e-8, axis=1)]
        return vertices @ data.geom_xmat[self.gid].reshape(3, 3).T + data.geom_xpos[self.gid]


class CargoBinding:
    def __init__(self, model, kind):
        color = "red" if kind == "red" else "blue"
        self.kind = kind
        self.body = model.body(f"payload_{color}").id
        self.free = model.joint(f"payload_{color}_free")
        if int(self.free.type[0]) != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Cargo requires an unconstrained free joint")
        self.qadr = int(self.free.qposadr[0])
        self.dadr = int(self.free.dofadr[0])
        self.geoms = frozenset(np.flatnonzero(model.geom_bodyid == self.body).tolist())
        self.ground = model.geom("ground").id
        self.floor = float(model.geom_pos[self.ground, 2])
        self.torso = model.body("torso").id
        self.pads = {f.gid: f for f in (WorkingFace.bind(model, PAD_NAMES[0], -1),
                                       WorkingFace.bind(model, PAD_NAMES[1], 1))}
        self.foot = frozenset(model.geom(f"{side}_{part}").id for side in ("right", "left")
                              for part in ("flat_rounded_sole", "shoe_heel", "shoe_forefoot"))
        self.bill = frozenset(model.geom(name).id for name in SHELL_NAMES) | self.pads.keys()
        self.robot = frozenset(i for i in range(model.ngeom)
                               if int(model.geom_bodyid[i]) not in (0, self.body)
                               and (model.geom_contype[i] or model.geom_conaffinity[i]))
        if len(self.robot) != 45 or len(self.geoms) != 2:
            raise ValueError(f"R3 cargo scene requires 45 robot geoms and 2 cargo geoms, got {len(self.robot)}, {len(self.geoms)}")
        self.weight = float(model.body_mass[self.body] * abs(model.opt.gravity[2]))

    def clearance(self, model, data):
        heights = []
        for gid in self.geoms:
            vertical = data.geom_xmat[gid].reshape(3, 3)[2]
            size = model.geom_size[gid]
            kind = model.geom_type[gid]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                radius = np.abs(vertical) @ size
            elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                radius = np.linalg.norm(vertical * size)
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                radius = size[0] * np.linalg.norm(vertical[:2]) + size[1] * abs(vertical[2])
            else:
                raise ValueError(f"Unhandled cargo geometry type {kind}")
            heights.append(data.geom_xpos[gid, 2] - radius - self.floor)
        return min(heights)


class CargoWorld(NativeWorld):
    def __init__(self, kind="standard", pose=CargoPose(), mass="light", hot=False):
        super().__init__(mass=mass, hot=hot, model=cargo_model(kind, mass, pose))
        self.cargo = CargoBinding(self.model, kind)


class PickupGrader:
    """Read every physical substep. Never writes dynamics or issues commands."""

    def __init__(self, world, *, placement_xy=None, placement_radius=.065):
        self.cargo = world.cargo
        self.scratch = mujoco.MjData(world.model)
        self.placement_xy = None if placement_xy is None else np.array(placement_xy, dtype=float)
        self.placement_radius = placement_radius
        self.started = float(world.data.time)
        self.last_time = self.started
        self.hold = self.placed = self.drop = self.regrasp = 0.
        self.pickup_at = self.place_at = self.carry_at = self.drop_at = self.regrasp_at = None
        self.anchor = self.last_yaw = None
        self.yaw = self.max_yaw = self.forward = self.max_forward = 0.
        self.interrupted = False
        self.peak_clearance = self.peak_dual_clearance = self.peak_lift_hold = 0.
        self.peak_forces = np.zeros(2)
        self.touch_s = 0.
        self.dual_s = 0.
        self.dual_transitions = 0
        self.did_dual = False
        self.collisions = set()
        self.lifted = False
        self.sample = None

    def __call__(self, world, pre_qpos, record):
        model, data, cargo = world.model, world.data, self.cargo
        time = float(data.time)
        dt = time - self.last_time
        self.last_time = time
        if abs(dt - model.opt.timestep) > 1e-8:
            raise ValueError("Grading requires every native simulation substep")
        now = time - self.started
        forces = dict.fromkeys(cargo.pads, 0.)
        normals = {gid: np.zeros(3) for gid in cargo.pads}
        floor_force = robot_force = non_bill_force = 0.
        forbidden_ground = False
        have_pad = False
        wrench = np.empty(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            a, b = int(contact.geom1), int(contact.geom2)
            if cargo.ground in (a, b):
                other = b if a == cargo.ground else a
                if other in cargo.robot and other not in cargo.foot:
                    mujoco.mj_contactForce(model, data, i, wrench)
                    if wrench[0] > .01:
                        self.collisions.add(model.geom(other).name)
                        forbidden_ground = True
            if (a in cargo.geoms) == (b in cargo.geoms):
                continue
            other = b if a in cargo.geoms else a
            mujoco.mj_contactForce(model, data, i, wrench)
            force = float(wrench[0])
            if force <= 0:
                continue
            if other == cargo.ground:
                floor_force += force
            elif other in cargo.robot:
                robot_force += force
                if other not in cargo.bill:
                    non_bill_force += force
                if other in cargo.pads:
                    if not have_pad:
                        self.scratch.qpos[:] = pre_qpos
                        mujoco.mj_kinematics(model, self.scratch)
                        have_pad = True
                    outward = contact.frame[:3] if a == other else -contact.frame[:3]
                    if cargo.pads[other].contains(self.scratch, contact.pos, outward, contact.dist):
                        forces[other] += force
                        normals[other] += force * outward
        first, second = normals.values()
        dual = (min(forces.values()) >= max(.03, .08 * cargo.weight)
                and np.dot(first, second) < -.5 * np.linalg.norm(first) * np.linalg.norm(second))
        np.maximum(self.peak_forces, list(forces.values()), out=self.peak_forces)
        self.touch_s += dt * (robot_force > .01)
        self.dual_s += dt * dual
        self.dual_transitions += bool(dual and not self.did_dual)
        self.did_dual = dual
        height = cargo.clearance(model, data)
        self.peak_clearance = max(self.peak_clearance, height)
        if dual:
            self.peak_dual_clearance = max(self.peak_dual_clearance, height)
        clean_support = floor_force <= .02 and non_bill_force <= .02 and not forbidden_ground
        self.lifted = dual and clean_support and height >= .030
        self.sample = {"height_m": float(height), "pad_force_n": list(forces.values()),
                       "cargo_ground_n": floor_force, "robot_cargo_force_n": robot_force,
                       "non_bill_cargo_n": non_bill_force,
                       "dual": bool(dual), "lifted": bool(self.lifted),
                       "forbidden_ground": forbidden_ground}
        self.hold = self.hold + dt if self.lifted else 0.
        self.peak_lift_hold = max(self.peak_lift_hold, self.hold)
        root_xy = data.xpos[cargo.torso, :2]
        rot = data.xmat[cargo.torso].reshape(3, 3)
        heading = atan2(rot[1, 0], rot[0, 0])
        if self.pickup_at is None and self.hold >= 1. - 1e-9 and now <= 20. + 1e-9:
            self.pickup_at = now
            self.anchor = root_xy.copy(), np.array([cos(heading), sin(heading)])
            self.last_yaw = heading
        if self.pickup_at is None:
            return
        if self.carry_at is None and not self.interrupted:
            if not dual or not clean_support:
                self.interrupted = True
            else:
                self.forward = float((root_xy - self.anchor[0]) @ self.anchor[1])
                self.yaw += atan2(sin(heading - self.last_yaw), cos(heading - self.last_yaw))
                self.last_yaw = heading
                self.max_forward = max(self.max_forward, self.forward)
                self.max_yaw = max(self.max_yaw, abs(self.yaw))
                if self.forward >= 2. and abs(self.yaw) >= np.pi / 3:
                    self.carry_at = now
        qvel = data.qvel[cargo.dadr:cargo.dadr + 6]
        settled = (floor_force >= .5 * cargo.weight and robot_force <= .02
                   and np.linalg.norm(qvel[:3]) <= .02 and np.linalg.norm(qvel[3:]) <= .2)
        at_goal = (self.placement_xy is None or
                   np.linalg.norm(data.xipos[cargo.body, :2] - self.placement_xy) <= self.placement_radius)
        self.placed = self.placed + dt if settled and at_goal and not forbidden_ground else 0.
        if self.place_at is None and self.placed >= 2. - 1e-9 and now <= 20. + 1e-9:
            self.place_at = now
        if self.carry_at is not None and self.drop_at is None:
            self.drop = self.drop + dt if settled else 0.
            if self.drop >= .15 - 1e-9:
                self.drop_at = now
                self.regrasp = 0.
        if self.drop_at is not None and self.regrasp_at is None:
            self.regrasp = self.regrasp + dt if self.lifted else 0.
            if self.regrasp >= 1. - 1e-9:
                self.regrasp_at = now

    def result(self):
        return {
            "pickup_at": self.pickup_at, "place_at": self.place_at, "carry_at": self.carry_at,
            "drop_at": self.drop_at, "regrasp_at": self.regrasp_at,
            "pickup_place_by_20s": self.pickup_at is not None and self.place_at is not None,
            "carry_drop_regrasp": self.regrasp_at is not None,
            "peak_clearance_m": self.peak_clearance,
            "peak_dual_clearance_m": self.peak_dual_clearance,
            "peak_load_hold_s": self.peak_lift_hold, "dual_pad_force_max_n": self.peak_forces.tolist(),
            "cargo_touch_s": self.touch_s, "dual_pad_s": self.dual_s,
            "dual_pad_transitions": self.dual_transitions, "carry_interrupted": self.interrupted,
            "forward_max_m": self.max_forward, "yaw_max_deg": np.rad2deg(self.max_yaw).item(),
            "forbidden_ground_geoms": sorted(self.collisions),
        }
