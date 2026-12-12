"""Bindings to the unmodified R3 MuJoCo model and its official drive."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
import importlib.util
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "Bevy_Sim2Sim/artifacts"
HANDOFF = ARTIFACTS / "goose_v03r3_280_handoff_20261130"
BUNDLE = HANDOFF / "bundle"
OUTPUT = ARTIFACTS / "goose_v03r3_ppo_20261202"
PHYSICS_DT = .005
POLICY_DT = .020
SUBSTEPS = 4
STATE = mujoco.mjtState.mjSTATE_INTEGRATION
ZIP_SHA = "016be0d27d94a1dd8c956c4741e03c347ed0082a968b91e0178308c9752dadaa"
XML_SHA = {
    "light": "4666d4b42374dbc69e618b232128e9b2dcb22fe8a64ddc736fe6ceb437934c02",
    "heavy": "205aa9596b68b7a929c2fed2532a3a193bdf6c398143f5968215997cc93f1ded",
}


def digest(path):
    with Path(path).open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def source_directory(mass):
    if mass not in XML_SHA:
        raise ValueError(f"Unknown official mass variant {mass!r}")
    return BUNDLE / "sailab" / mass


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temp.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    temp.replace(path)


def write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temp.open("xb") as output:
        np.savez_compressed(output, **arrays)
        output.flush()
        os.fsync(output.fileno())
    temp.replace(path)


@lru_cache(maxsize=2)
def source_identity(mass):
    base = source_directory(mass)
    sailab = base.parent
    release = json.loads((sailab / "training_release.json").read_text())
    pins_path = sailab / "pins.json"
    if digest(pins_path) != release["runtime_pins"]["sha256"]:
        raise RuntimeError("Official pins.json differs from the delivered receipt")
    pins = json.loads(pins_path.read_text())[mass]
    if pins["robot.xml"] != XML_SHA[mass]:
        raise RuntimeError(f"Wrong R3 root model for {mass}")
    files = {**pins, **release["variant_extra_files"][mass]}
    for name, value in files.items():
        requested = (base / name.removeprefix("asset:")).resolve(strict=True)
        if not requested.is_relative_to(base) or digest(requested) != value:
            raise RuntimeError(f"Official {mass} input differs from the delivery: {name}")
    return files


def verify_bundle():
    archive = HANDOFF / "goose_v03r3_280_simulation_001.zip"
    if digest(archive) != ZIP_SHA:
        raise RuntimeError("Archive differs from the delivered R3 ZIP")
    manifest = BUNDLE / "manifest.sha256"
    rows = manifest.read_text().splitlines()
    for row in rows:
        expected, file = row.split(maxsplit=1)
        path = (BUNDLE / file.removeprefix("*")).resolve(strict=True)
        if not path.is_relative_to(BUNDLE) or digest(path) != expected:
            raise RuntimeError(f"Bundle manifest mismatch: {file}")
    models = {mass: source_identity(mass)["robot.xml"] for mass in XML_SHA}
    release = json.loads((BUNDLE / "sailab/training_release.json").read_text())
    return {
        "archive_sha256": ZIP_SHA,
        "verified_files": len(rows),
        "robot_xml": models,
        "official_training_finalized": release["finalized_for_training"],
        "official_gates": {name: gate["pass"] for name, gate in release["gates"].items()},
        "scope": "SaiLab simulation research",
    }


@lru_cache(maxsize=2)
def contract(mass):
    source_identity(mass)
    return json.loads((source_directory(mass) / "contract.json").read_text())


def load_model(mass):
    if mujoco.__version__ != "3.15.0" or mujoco.mj_versionString() != "3.15.0":
        raise RuntimeError("Goose R3 requires MuJoCo Python and native runtime 3.15.0")
    source_identity(mass)
    model = mujoco.MjModel.from_xml_path(str(source_directory(mass) / "robot.xml"))
    if (model.nq, model.nv, model.nu, model.nbody) != (27, 26, 18, 22):
        raise RuntimeError("Unexpected official R3 model dimensions")
    return model


@lru_cache(maxsize=2)
def drive_library(mass):
    source_identity(mass)
    base = source_directory(mass)
    name = f"_goose_r3_official_drive_{mass}"
    spec = importlib.util.spec_from_file_location(name, base / "drive.py")
    module = importlib.util.module_from_spec(spec)
    keys = ("derating", "goose_v03r2_drive")
    prior = {key: sys.modules.pop(key, None) for key in keys}
    search = sys.path[:]
    try:
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = search
        for key, value in prior.items():
            sys.modules.pop(key, None)
            if value is not None:
                sys.modules[key] = value


def make_drive(mass, model, hot):
    driver = drive_library(mass).Drive(model, contract(mass), hot=hot)
    driver.instances.remove(driver)
    return driver


@dataclass(frozen=True)
class RobotSpec:
    names: tuple[str, ...]
    qpos_adr: np.ndarray
    qvel_adr: np.ndarray
    hard_ranges: np.ndarray
    command_ranges: np.ndarray
    stand: np.ndarray
    neutral: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    mass: float


def spec_for(mass, model, drive=None):
    c = contract(mass)
    drive = make_drive(mass, model, False) if drive is None else drive
    if drive.names != tuple(c["joint_order"]) or drive.names[5] != "beak_input_rotor":
        raise RuntimeError("Robot actuator order differs from the official contract")
    stand = np.array(c["keyframes"]["stand_neutral"]["qpos"])
    by_name = {row["name"]: row for row in c["joints"]}
    center, scale = (
        np.array([by_name[name][key] for name in drive.names])
        for key in ("action_center_rad", "action_scale_rad")
    )
    if not np.allclose(np.stack((center - scale, center + scale), -1), drive.ranges,
                       rtol=0, atol=1.e-14):
        raise RuntimeError("Action range and official contract do not agree")
    return RobotSpec(drive.names, drive.qadr.copy(), drive.dadr.copy(),
                     model.jnt_range[list(drive.joints)].copy(), drive.ranges.copy(),
                     stand, stand[drive.qadr], center, scale, drive.kp.copy(),
                     drive.kd.copy(), float(model.body_subtreemass[model.body("torso").id]))


class NativeWorld:
    """One free-root CPU world. Observers see input-pose collision and solved forces."""

    def __init__(self, mass="light", hot=False, model=None):
        self.mass = mass
        self.hot = hot
        self.model = load_model(mass) if model is None else model
        m = self.model
        if (float(m.opt.timestep), m.nu, m.body("torso").id) != (PHYSICS_DT, 18, 1):
            raise ValueError("Scene changed the R3 model order or clock")
        self.data = mujoco.MjData(m)
        self.drive = make_drive(mass, m, hot)
        self.spec = spec_for(mass, m, self.drive)
        self.steps = 0
        self.reset()

    def reset(self, qpos=None, qvel=None, hot=None):
        if hot is not None:
            self.hot = bool(hot)
        self.drive = make_drive(self.mass, self.model, self.hot)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:27] = self.spec.stand
        if qpos is not None:
            self.data.qpos[:] = qpos
        if qvel is not None:
            self.data.qvel[:] = qvel
        self.steps = 0
        self.forward()

    def forward(self):
        mujoco.mj_forward(self.model, self.data)

    def snapshot(self):
        state = np.empty(mujoco.mj_stateSize(self.model, STATE))
        mujoco.mj_getState(self.model, self.data, state, STATE)
        return {"integration": state, "drive": self.drive.checkpoint_state(),
                "steps": self.steps, "mass": self.mass, "hot": self.hot}

    def restore(self, snapshot):
        if snapshot["mass"] != self.mass:
            raise ValueError("Cannot restore state from another mass variant")
        self.hot = snapshot["hot"]
        self.drive.restore_checkpoint_state(snapshot["drive"])
        self.steps = snapshot["steps"]
        mujoco.mj_setState(self.model, self.data, snapshot["integration"], STATE)
        self.forward()
        mujoco.mj_setState(self.model, self.data, snapshot["integration"], STATE)

    def step(self, targets, observer=None, wrench=None):
        targets = np.asarray(targets, dtype=np.float64)
        lo, hi = self.spec.command_ranges.T
        if targets.shape != (18,) or not np.isfinite(targets).all():
            raise ValueError("Expected one finite 18-axis radian command")
        if np.any(targets < lo - 1.e-7) or np.any(targets > hi + 1.e-7):
            raise ValueError("Position command outside the official drive bounds")
        data = self.data
        for _ in range(SUBSTEPS):
            data.xfrc_applied.fill(0.)
            if callable(wrench):
                value = wrench(self)
                if value is not None:
                    data.xfrc_applied[:] = value
            elif wrench is not None:
                data.xfrc_applied[:] = wrench
            before = data.qpos.copy() if observer is not None else None
            time = data.time
            self.drive.apply(data, targets)
            mujoco.mj_step(self.model, data)
            if abs(data.time - time - PHYSICS_DT) > 1.e-9:
                raise RuntimeError(f"Unexpected MuJoCo step clock at {self.steps}")
            record = self.drive.observe(data)
            if observer is not None:
                record["power"] = self.drive.audit[-1]
                observer(self, before, record)
            self.drive.history.clear()
            self.drive.audit.clear()
            self.steps += 1
