"""Run the qualified finite squat command on a live native idle controller."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .continuous import Observer, posture, replay
from .dispatch import Skill, command_vector
from .evaluate import RawTrace, score_safety
from .plant import (
    NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, source_identity,
    verify_bundle, write_json, write_npz,
)
from .policy import N_JOINTS, OBS_DIM, body_vector
from .squat_phase import START_PHASE, TICKS, measure_state
from .teacher import CASES, FoldEvidence, commands

RELEASE = OUTPUT / "squat_phase_release"
ENTER_TICKS = 20
EXIT_TICKS = 50
IDLE_BEFORE_TICKS = 200
IDLE_AFTER_TICKS = 500
STAND_COMMAND = command_vector(Skill.STAND)


def verified_files(manifest):
    data = json.loads(manifest.read_text())
    if (data["version"] != 1 or data["skill"] != "phase_squat_cycle"
            or data["control_period_s"] != POLICY_DT or data["physics_period_s"] != PHYSICS_DT):
        raise ValueError("Unsupported bounded squat release")
    files = {}
    for name, member in data["files"].items():
        path = (manifest.parent / member["path"]).resolve(strict=True)
        if digest(path) != member["sha256"]:
            raise ValueError(f"Release file SHA-256 differs: {path}")
        files[name] = path
    return files


def session(path, dimensions):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    def interface(nodes):
        return [(node.name, node.type, node.shape[-1]) for node in nodes]

    if (interface(model.get_inputs()) != [(name, "tensor(float)", width) for name, width in dimensions]
            or interface(model.get_outputs()) != [("targets", "tensor(float)", N_JOINTS)]):
        raise ValueError(f"Unexpected ONNX interface: {path}")
    return model


class BoundedSquat:
    """One held-stand to held-stand native squat. Keep the caller's world and Observer."""

    def __init__(self, manifest):
        self.files = verified_files(manifest)
        self.stand = session(self.files["stand_actor"], [("obs", OBS_DIM)])
        self.squat = session(self.files["squat_actor"], [("command", 2), ("encoders", 36), ("balance", 6)])

    def idle_targets(self, obs):
        return self.stand.run(["targets"], {"obs": obs})[0][0]

    def squat_targets(self, world, tick, yaw):
        qpos, qvel = world.data.qpos, world.data.qvel
        command = np.array([[POLICY_DT*tick, yaw]], dtype=np.float32)
        encoders = measure_state(world.spec, qpos, qvel).astype(np.float32)[None]
        quat = torch.tensor(qpos[3:7], dtype=torch.float32)
        down = body_vector(quat, quat.new_tensor([0., 0., -1.]))
        balance = np.r_[down.numpy(), qvel[3:6]].astype(np.float32)[None]
        return self.squat.run(["targets"], {"command": command, "encoders": encoders, "balance": balance})[0][0]

    @staticmethod
    def advance(world, observer, targets, measure):
        if targets[5] != 0.:
            raise ValueError("Bounded closed-beak skill received a nonzero beak request")
        world.step(targets, measure)
        observer.set_previous(targets)

    def idle(self, world, observer, count, measure=None, record=None):
        for _ in range(count):
            targets = self.idle_targets(observer.observe(world, STAND_COMMAND))
            self.advance(world, observer, targets, measure)
            if record is not None:
                record(targets)

    @staticmethod
    def cycle_yaw(yaw_order):
        if yaw_order not in (-1, 1):
            raise ValueError("Expected yaw order +1 (positive first) or -1 (negative first)")
        return yaw_order * commands(START_PHASE + np.arange(TICKS)*POLICY_DT)[:, 8]

    def cycle_target(self, world, observation, tick, yaw, entry_target=None):
        """Return the command for one tick of the verified squat and exit."""
        if not 0 <= tick < TICKS + EXIT_TICKS:
            raise ValueError("Squat cycle tick is outside the verified interval")
        phase_tick = min(tick, TICKS - 1)
        phase_targets = self.squat_targets(world, phase_tick, yaw[phase_tick])
        targets = phase_targets
        if tick < ENTER_TICKS:
            incoming = tick / ENTER_TICKS
            alpha = incoming * incoming * (3 - 2 * incoming)
            if entry_target is not None and tick == 0:
                return entry_target.copy()
            previous = self.idle_targets(observation) if entry_target is None else entry_target
            targets = (1-alpha)*previous + alpha*phase_targets
        elif tick >= TICKS:
            incoming = (tick - TICKS) / EXIT_TICKS
            alpha = incoming * incoming * (3 - 2 * incoming)
            targets = (1-alpha)*phase_targets + alpha*self.idle_targets(observation)
        return targets.astype(np.float32)

    def run(self, world, observer, yaw_order=1, measure=None, record=None):
        """Execute the fixed 11 s clock then 1 s exit blend with no state reset."""
        yaw = self.cycle_yaw(yaw_order)
        _, held = posture(world)
        if not held or observer.history is None:
            raise ValueError("The squat requires an established live held stand and its observer history")
        for tick in range(TICKS + EXIT_TICKS):
            obs = observer.observe(world, STAND_COMMAND)
            targets = self.cycle_target(world, obs, tick, yaw)
            self.advance(world, observer, targets, measure)
            if record is not None:
                record(targets)


def idle_evidence(rows, xy, origin):
    steady = ((np.abs(rows[:, 1]) <= .015) & (rows[:, 3] > 1.) & (rows[:, 9] >= .99)
              & (np.linalg.norm(xy - origin, axis=1) <= .015))
    return {"stable_substeps": int(steady.sum()), "total_substeps": len(rows), "pass": bool(steady.all())}


def run_case(job):
    mass, hot, manifest, output, yaw_order = job
    torch.set_num_threads(1)
    controller = BoundedSquat(manifest)
    world = NativeWorld(mass, hot)
    observer = Observer(world.spec)
    raw, fold = RawTrace(world), FoldEvidence(world)
    initial = world.snapshot()
    poses, velocities = [world.data.qpos.copy()], [world.data.qvel.copy()]
    targets = []

    def measure(plant, before, drive):
        raw(plant, before, drive)
        fold(plant, before, drive)

    def record(action):
        targets.append(action.copy())
        poses.append(world.data.qpos.copy())
        velocities.append(world.data.qvel.copy())

    controller.idle(world, observer, IDLE_BEFORE_TICKS, measure, record)
    controller.run(world, observer, yaw_order, measure, record)
    controller.idle(world, observer, IDLE_AFTER_TICKS, measure, record)
    final = world.snapshot()
    start = IDLE_BEFORE_TICKS * SUBSTEPS
    end = start + TICKS * SUBSTEPS
    rows = np.asarray(fold.rows)
    local = rows[start:end].copy()
    local[:, 0] -= rows[start, 0]
    cycle_fold = FoldEvidence(world)
    cycle_fold.rows = local
    phase = START_PHASE + np.arange(TICKS)*POLICY_DT
    _, phase_score = cycle_fold.summarize(phase, TICKS * SUBSTEPS)
    xy = raw.arrays()["qpos"][:, :2]
    warmup = round(1. / PHYSICS_DT)
    idle_before = idle_evidence(rows[warmup:start], xy[warmup:start], poses[warmup//SUBSTEPS][:2])
    idle_after = idle_evidence(rows[end:], xy[end:], poses[end//SUBSTEPS][:2])
    safety = score_safety(raw, world.spec)
    result = {"initial": initial, "final": final, "qpos": np.array(poses), "qvel": np.array(velocities),
              "targets": np.array(targets), "failure": None}
    name = f"{mass}_{'hot' if hot else 'cold'}"
    path = output / f"{name}.npz"
    write_npz(path, **{key: result[key] for key in ("qpos", "qvel", "targets")},
              physics_evidence=rows, initial_integration=initial["integration"], final_integration=final["integration"])
    return name, {
        "pass": bool(phase_score["pass"] and idle_before["pass"] and idle_after["pass"] and safety["pass"]
                     and final["steps"] - initial["steps"] == len(targets)*SUBSTEPS),
        "phase": phase_score, "idle_before": idle_before, "idle_after": idle_after, "safety": safety,
        "trace_sha256": digest(path), "yaw_order": yaw_order, "model_identity": source_identity(mass),
        "initial_drive": initial["drive"], "initial_steps": initial["steps"],
        "final_drive": final["drive"], "final_steps": final["steps"],
    }


def replay_case(job):
    name, entry, output = job
    mass, temp = name.split("_")
    path = output/f"{name}.npz"
    if digest(path) != entry["trace_sha256"] or source_identity(mass) != entry["model_identity"]:
        raise ValueError(f"Result trace or plant identity differs for {name}")
    with np.load(path, allow_pickle=False) as trace:
        result = {key: trace[key] for key in ("qpos", "qvel", "targets")}
        for label in ("initial", "final"):
            result[label] = {"mass": mass, "hot": temp == "hot", "integration": trace[f"{label}_integration"],
                             "drive": entry[f"{label}_drive"], "steps": entry[f"{label}_steps"]}
    result["failure"] = None
    return name, replay(NativeWorld(mass, temp == "hot"), result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "replay"))
    parser.add_argument("--manifest", type=Path, default=RELEASE/"release.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--yaw-order", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    verify_bundle()
    output = args.output or RELEASE / ("native" if args.yaw_order == 1 else "reversed")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.stage == "run":
            cases = dict(pool.map(run_case, [(mass, hot, args.manifest, output, args.yaw_order)
                                             for mass, hot in CASES]))
            report = {"manifest_sha256": digest(args.manifest), "cases": cases}
            passed = sum(entry["pass"] for entry in cases.values())
            write_json(output/"summary.json", {**report, "passed": passed})
        else:
            report = json.loads((output/"summary.json").read_text())
            cases = dict(pool.map(replay_case, [(name, entry, output)
                                                for name, entry in report["cases"].items()]))
            passed = sum(all(result.values()) for result in cases.values())
            write_json(output/"replay.json", {
                "summary_sha256": digest(output/"summary.json"), "cases": cases, "passed": passed,
            })
    print(f"{args.stage}: {passed}/{len(CASES)} passed", flush=True)
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
