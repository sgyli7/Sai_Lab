"""CPU source007 scene. Every policy tick executes the variant's frozen drive once."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .appearance import insert_appearance

ARTIFACTS = Path(__file__).resolve().parents[2] / "Bevy_Sim2Sim/artifacts"
BUNDLES = {
    "43": ("goose_v02_source007_exterior_roles_20261120", "43d76cb4add70f8f7e4c27cde7876eccabecb7eb540677fccb9e9b3b6728698d"),
    "58": ("goose_v02_source007_functional_contacts_20261120", "fe542f55826b8270f374553ba1bb107fa45ee73b525ee7617ca021ce31eb89af"),
    "594": ("goose_v02_source007_contact_lite_20261120", "e77ded8c60c50635da4af35cf9a346893e037c671c26f2d7ee245757362ca279"),
    "007": ("goose_v02_source007_training_handoff_20261110", "7ed715573c28fc88b8c501fa230fbe15a777af50b5d6562901aa7526684288a8"),
}
CAMERA = "goose_head_rgb"
ZONE_RADIUS = 0.065


def _values(a):
    return " ".join(format(float(v), ".16g") for v in a)


def _module(name, file, *, package=False):
    spec = importlib.util.spec_from_file_location(
        name, file, submodule_search_locations=[str(file.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bundle_path(variant):
    return ARTIFACTS / BUNDLES[str(variant)][0] / "bundle"


@lru_cache(maxsize=4)
def _source(variant):
    """Namespace the four frozen drivers, which use different candidate allowlists."""
    bundle = bundle_path(variant)
    manifest = (bundle / "bundle_manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != BUNDLES[variant][1]:
        raise ValueError(f"Wrong {variant} source manifest")
    for name, digest in json.loads(manifest)["files"].items():
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Damaged {variant} source: {name}")
    namespace = "_sailab_frozen_goose_" + variant
    root = bundle / "runtime_tools" / "bevy_microduck_tools"
    _module(namespace, root / "__init__.py", package=True)
    native = importlib.import_module(namespace + ".goose.closeout_native50")
    original = native.make_source_runtime(bundle / "robot.xml", bundle / "contract.json")
    # The reference source imports public helper names at module load; all action
    # arithmetic subsequently uses the contract passed by the caller.
    if str(root.parent) not in sys.path:
        sys.path.append(str(root.parent))
    feedback = _module(namespace + "_standing", bundle / "reference_inputs/reference_controller_source.py")
    parameters = json.loads((bundle / "reference_inputs/reference_action.json").read_text())
    constant = json.loads((bundle / "reference_inputs/constant_reference.json").read_text())["constant_normalized_action"]
    return native, original.model, original.contract, feedback.reference_action, parameters, np.array(constant)


def _layout(seed, near, object_x=None):
    rng = np.random.default_rng(seed)
    sides = np.array([-1., 1.])
    rng.shuffle(sides)
    x = (.275 if near else .72) if object_x is None else float(object_x)
    if not np.isfinite(x):
        raise ValueError("object_x must be finite")
    positions = {color: (float(x + rng.uniform(-.01, .01)),
                         float(side * .07 + rng.uniform(-.004, .004)))
                 for color, side in zip(("red", "blue"), sides)}
    rng.shuffle(sides)
    zones = {color: np.array([x + (.155 if near else 2.245), side * (.12 if near else .34)])
             for color, side in zip(("yellow", "blue"), sides)}
    return positions, zones


def _object_shapes(payload, color):
    # Coordinates are body-local metres. Synthetic household surrogates have
    # explicit geometry, density distribution and mass, not catalogue measurements.
    if payload in ("standard", "fixture", "standard100"):
        return [("body", "box", (.018, .017, .010), (0., 0., 0.), .9),
                ("tab", "box", (.014, .010, .002), (-.031, 0., .003), .1)]
    if payload not in ("household", "daily", "everyday"):
        raise ValueError("payload must be standard or household")
    if color == "red":
        return [("body", "ellipsoid", (.023, .016, .007), (0., 0., 0.), .78),
                ("tab", "box", (.029, .006, .002), (-.046, 0., .001), .22)]
    return [("body", "cylinder", (.023, .007), (0., 0., 0.), .9),
            ("tab", "box", (.010, .009, .002), (-.030, 0., .001), .1)]


def _payload(world, color, position, payload, mass_kg):
    shapes = _object_shapes(payload, color)
    mass = (.100 if payload in ("standard", "fixture", "standard100") else
            (.018 if color == "red" else .012)) if mass_kg is None else float(mass_kg)
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("mass_kg must be finite and positive")
    center = sum(np.array(pos) * share for _, _, _, pos, share in shapes)
    inertia = np.zeros(3)
    half_height = max(-pos[2] + size[-1] for _, _, size, pos, _ in shapes)
    name = "payload_" + color
    body = ET.SubElement(world, "body", name=name, pos=_values([*position, half_height + .0001]))
    for suffix, kind, half, pos, share in shapes:
        if kind == "cylinder":
            radius, length = half
            moments = np.array([radius**2 / 4 + length**2 / 3] * 2 + [radius**2 / 2])
        else:
            squares = np.square(half)
            moments = (squares.sum() - squares) / (5 if kind == "ellipsoid" else 3)
        delta = pos - center
        inertia += mass * share * (moments + delta @ delta - delta**2)
        ET.SubElement(body, "geom", name=f"{name}_{suffix}", type=kind, size=_values(half),
                      pos=_values(pos), contype="1", conaffinity="3", friction=".65 .01 .002",
                      solref=".005 1", solimp=".95 .99 .001", density="0", group="0",
                      rgba="0.93 0.08 0.04 1" if color == "red" else "0.04 0.30 0.93 1")
    # These compound shapes are mirror-symmetric across their XZ plane. Their
    # translated component centres also generate a (small) true Ixz term.
    ixz = -sum(mass * share * (pos[0]-center[0]) * (pos[2]-center[2])
               for _, _, _, pos, share in shapes)
    ET.SubElement(body, "inertial", pos=_values(center), mass=str(mass),
                  fullinertia=_values([*inertia, 0, ixz, 0]))
    ET.SubElement(body, "freejoint", name=name + "_free")


def build_scene_xml(variant, seed=0, near=True, *, payload="standard", with_objects=True,
                    task_index=0, mass_kg=None, appearance=False, visuals=None, object_x=None):
    """Materialize the static XML. task_index selects a prompt outside physics."""
    del task_index
    if visuals is not None:
        appearance = visuals
    bundle = bundle_path(variant)
    root = ET.parse(bundle / "robot.xml").getroot()
    root.find("compiler").set("meshdir", str(bundle))
    head = root.find(".//body[@name='head_roll']")
    # Lens/board centres from source007's catalog glass and board meshes.
    # Midpoint of glass AABB, 28 mm assembly translation, 15 mm runtime shift,
    # minus head_roll zero-pose origin. Optical +forward pitches down 20 deg.
    f = np.array([.175506455 - .169759390, 0., .637148422 - .639240180])
    f /= np.linalg.norm(f)
    right = np.array([0., -1., 0.])
    # A ray from the glass centre hits its opaque surface after 0.566 mm.
    # Place the virtual aperture 1 mm outward along the actual glass normal.
    aperture = np.array([.175506455-.06745, 0., .637148422+.028+.015-.660805]) + .001 * f
    ET.SubElement(head, "camera", name=CAMERA, pos=_values(aperture), xyaxes=_values([*right, *np.cross(right, f)]),
                  fovy="72")
    # Fingertip-scale objects must not vanish inside a default far-scene near plane.
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "map", znear=".001")
    world = root.find("worldbody")
    positions, zones = _layout(seed, near, object_x)
    if with_objects:
        for color, pos in positions.items():
            _payload(world, color, pos, payload, mass_kg)
        for color, xy in zones.items():
            ET.SubElement(world, "site", name="zone_"+color, type="cylinder",
                          size=f"{ZONE_RADIUS} .0002", pos=_values([*xy, .0002]),
                          rgba=".96 .73 .06 1" if color == "yellow" else ".06 .56 .84 1")
    if appearance:
        insert_appearance(root, bundle)
    return ET.tostring(root, encoding="unicode")


def verify_robot(source, model):
    """Bind robot objects by names, allowing added world geoms/body indices."""
    for i in range(1, source.nbody):
        name = source.body(i).name
        b = model.body(name)
        for field in ("mass", "inertia", "ipos", "iquat", "pos", "quat"):
            np.testing.assert_allclose(getattr(source.body(i),field), getattr(b,field), atol=1e-12, rtol=0)
    for i in range(source.njnt):
        joint = source.joint(i)
        new = model.joint(joint.name)
        for field in ("type", "pos", "axis", "range", "qposadr", "dofadr"):
            np.testing.assert_array_equal(getattr(joint,field), getattr(new,field))
    for i in range(source.ngeom):
        g = source.geom(i)
        new = model.geom(g.name)
        assert_owner = source.body(int(source.geom_bodyid[i])).name
        if model.body(int(model.geom_bodyid[new.id])).name != assert_owner:
            raise ValueError(f"changed geom owner: {g.name}")
        for field in ("type","size","pos","quat","contype","conaffinity","friction","solref","solimp"):
            np.testing.assert_allclose(getattr(g,field), getattr(new,field), rtol=0, atol=1e-10)
    for field in ("actuator_trnid","actuator_gear","actuator_forcerange","eq_type","eq_obj1id","eq_obj2id","eq_data","exclude_signature"):
        np.testing.assert_array_equal(getattr(source, field), getattr(model, field))


class TaskScene:
    camera_name = CAMERA
    zone_radius = ZONE_RADIUS

    def __init__(self, variant, runtime, seed, near, with_objects, feedback, params, constant, object_x):
        self.variant, self.runtime = variant, runtime
        self.bundle = bundle_path(variant)
        self.model, self.data, self.contract = runtime.model, runtime.data, runtime.contract
        self.beak_mapping = runtime.beak_mapping
        self.action_joint_names = tuple(self.contract["joint_order"])
        self._feedback, self._parameters, self._constant = feedback, params, constant
        self.objects, self.object_geoms = {}, {}
        m = self.model
        from .appearance import THEME
        theme_parts = sum(m.geom(i).name.startswith("theme_part_") for i in range(m.ngeom))
        self.appearance = {"visible_theme_parts": theme_parts,
                           "theme_manifest_sha256": hashlib.sha256((THEME / "theme_manifest.json").read_bytes()).hexdigest() if theme_parts else None,
                           "vertical_fov_deg": 72, "fov_source": "virtual intrinsics; not an OEM calibration",
                           "camera_frame": "catalog glass / board; virtual pupil 1 mm in front of glass centre"}
        self.ground = m.geom("ground").id
        self.pads = {side: m.geom(side + "_grip_cassette_pad__grip_plane").id for side in ("upper","lower")}
        self.sole_geoms = {m.geom(side+"_flat_rounded_sole__"+part).id
                           for side in ("left","right") for part in ("support","upper_support")}
        robot_bodies = {m.body(x["name"]).id for x in self.contract["bodies"]}
        self.robot_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] in robot_bodies
                            and (m.geom_contype[i] or m.geom_conaffinity[i])}
        self.zones = _layout(seed, near, object_x)[1] if with_objects else {}
        if with_objects:
            for color in ("red", "blue"):
                bid = m.body("payload_" + color).id
                self.objects[color] = bid
                self.object_geoms[color] = tuple(np.flatnonzero(m.geom_bodyid == bid).tolist())
        self.external_geoms = {g for g in self.robot_geoms if m.geom_contype[g] & 3 or m.geom_conaffinity[g] & 1}
        if variant in ("43","58") and (len(self.robot_geoms) != int(variant)
                                      or len(self.external_geoms) != int(variant) - 12):
            raise ValueError("Robot external / joint-only geometry membership changed")

    @property
    def tick(self):
        return self.runtime.physics_integrations

    @property
    def command(self):
        return self.runtime.commands

    @command.setter
    def command(self, value):
        a = np.asarray(value, dtype=float)
        if a.shape != (3,) or not np.isfinite(a).all():
            raise ValueError("Expected three finite velocity commands")
        self.runtime.commands[:] = a

    def standing_action(self):
        return self._feedback(self.data.qpos, self.data.qvel, self._constant,
                              self.contract, self._parameters)[0]

    def observation(self):
        return self.runtime.observations()

    def step(self, action18):
        action = np.asarray(action18, dtype=float)
        if action.shape != (18,) or not np.isfinite(action).all() or np.abs(action).max() > 1:
            raise ValueError("Expected 18 finite normalized motor targets")
        result = self.runtime.step(action)
        # The frozen drive updates end-of-tick body transforms after solving.
        # Refresh mounted cameras from those transforms without recomputing the
        # contact solver or replacing the impulses for the completed interval.
        mujoco.mj_camlight(self.model, self.data)
        return result


def make_scene(variant, seed=0, near=True, *, payload="standard", with_objects=True,
               task_index=0, mass_kg=None, appearance=False, visuals=None, object_x=None):
    variant = str(variant)
    native, source, contract, feedback, params, constant = _source(variant)
    xml = build_scene_xml(variant, seed, near, payload=payload, with_objects=with_objects,
                          task_index=task_index, mass_kg=mass_kg, appearance=appearance, visuals=visuals, object_x=object_x)
    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
    verify_robot(source, model)
    runtime = native.CloseoutSourceRuntime(model, contract)
    return TaskScene(variant, runtime, seed, near, with_objects, feedback, params, constant, object_x)
