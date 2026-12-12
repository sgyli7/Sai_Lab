"""Run and independently replay continuous R3 command evidence on the native CPU plant."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from .dispatch import Command, Dispatcher, Skill, command_vector
from .plant import NativeWorld, digest, source_identity, write_json, write_npz
from .policy import (
    ABI_VERSION, COMMAND_NAMES, HISTORY, N_JOINTS, OBS_DIM, ActionMap, observation, student_frame,
)
from .scheduler import Scheduler


class BoundActor:
    """Load a CPU actor with an explicitly named skill and matching model interface."""

    def __init__(self, path, manifest, spec, clock):
        import onnxruntime as ort

        self.identity = digest(path)
        data = json.loads(manifest.read_text())
        contract = data["contract"]
        if (data["onnx_sha256"] != self.identity
            or contract["observation_abi"] != ABI_VERSION
            or tuple(contract["joint_names"]) != tuple(spec.names)
            or not np.array_equal(contract["command_ranges"], spec.command_ranges)
            or not np.array_equal(contract["neutral"], spec.neutral)
            or tuple(data.get("command_layout", COMMAND_NAMES)) != COMMAND_NAMES
            or data.get("control_period_s", clock.command_dt) != clock.command_dt):
            raise ValueError(f"Actor manifest does not match the R3 model contract: {manifest}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1
            or (inputs[0].name, inputs[0].type, inputs[0].shape[-1]) != ("obs", "tensor(float)", OBS_DIM)
            or (outputs[0].name, outputs[0].type, outputs[0].shape[-1]) != ("targets", "tensor(float)", N_JOINTS)):
            raise ValueError(f"Unexpected actor interface: {path}")

    def __call__(self, obs):
        return self.session.run(["targets"], {"obs": obs})[0][0]


class Observer:
    """Keep the same proprioception and actual prior action across skill changes."""

    def __init__(self, spec):
        lower, upper = torch.tensor(spec.command_ranges, dtype=torch.float32).T
        self.neutral = torch.tensor(spec.neutral, dtype=torch.float32)
        self.actions = ActionMap(lower, self.neutral, upper)
        self.qadr = torch.tensor(spec.qpos_adr, dtype=torch.long)
        self.vadr = torch.tensor(spec.qvel_adr, dtype=torch.long)
        self.previous = torch.zeros((1, N_JOINTS))
        self.history = None

    def observe(self, world, command):
        qpos = torch.tensor(world.data.qpos.copy(), dtype=torch.float32)[None]
        qvel = torch.tensor(world.data.qvel.copy(), dtype=torch.float32)[None]
        frame = student_frame(qpos, qvel, self.previous, self.qadr, self.vadr, self.neutral)
        self.history = (frame[:, None, :].repeat(1, HISTORY, 1) if self.history is None
                        else torch.cat((self.history[:, 1:], frame[:, None, :]), dim=1))
        return observation(self.history, torch.from_numpy(command)[None]).numpy()

    def set_previous(self, targets):
        self.previous = self.actions.encode(torch.tensor(targets, dtype=torch.float32))[None]


def posture(world):
    qpos, qvel = world.data.qpos, world.data.qvel
    if not (np.isfinite(qpos).all() and np.isfinite(qvel).all()):
        raise ValueError("Nonfinite plant state")
    upright = 1. - 2. * (qpos[4] ** 2 + qpos[5] ** 2)
    fallen = upright < np.cos(np.deg2rad(65.))
    recovered = (upright >= .99 and np.linalg.norm(qvel[:3]) <= .015
                 and abs(qpos[2] - world.spec.stand[2]) <= .015)
    return fallen, recovered


def execute(world, actors, schedule, ticks, context_for=None):
    """Run one world, returning attempted actions even when a rollout fails."""
    clock = Scheduler()
    dispatcher = Dispatcher(actors)
    observer = Observer(world.spec)
    initial = world.snapshot()
    qpos = [world.data.qpos.copy()]
    qvel = [world.data.qvel.copy()]
    targets, observations, decisions = [], [], []
    failure = None
    for tick in range(ticks):
        try:
            for command in schedule.get(tick, ()):
                dispatcher.submit(command)
            fallen, recovered = posture(world)
            context = context_for(world) if context_for else None
            decision = dispatcher.select(tick, fallen, recovered, context)
            entry = {"tick": tick, "model_time_s": float(world.data.time),
                     "skill": decision.skill, "sequence": decision.sequence, "reason": decision.reason}
            decisions.append(entry)
            if decision.skill is None:
                failure = {"tick": tick, "phase": "dispatch", "reason": decision.reason}
                break
            vector = command_vector(decision.skill, decision.command, context)
            if not np.isfinite(vector).all():
                raise ValueError("Command exceeds the actor's float32 input representation")
            obs = observer.observe(world, vector)
            action = np.asarray(actors[decision.skill](obs), dtype=np.float64)
            lo, hi = world.spec.command_ranges.T
            if (action.shape != (N_JOINTS,) or not np.isfinite(action).all()
                or np.any(action < lo - 1e-7) or np.any(action > hi + 1e-7)):
                raise ValueError("Actor emitted invalid absolute joint targets")
        except Exception as error:
            failure = {"tick": tick, "phase": "actor_or_dispatch", "reason": str(error)}
            break
        targets.append(action)
        observations.append(obs[0])
        try:
            previous_time = world.data.time
            world.step(action)
            clock.tick += clock.period
            if (world.steps != initial["steps"] + clock.tick
                or abs(world.data.time - previous_time - clock.command_dt) > 1e-9):
                raise RuntimeError("Plant did not advance exactly four physics substeps")
        except Exception as error:
            failure = {"tick": tick, "phase": "plant", "reason": str(error)}
            break
        observer.set_previous(action)
        qpos.append(world.data.qpos.copy())
        qvel.append(world.data.qvel.copy())
    final = world.snapshot()
    return {
        "initial": initial, "final": final,
        "qpos": np.array(qpos), "qvel": np.array(qvel),
        "targets": np.array(targets).reshape(-1, N_JOINTS),
        "observations": np.array(observations).reshape(-1, OBS_DIM),
        "decisions": decisions, "events": dispatcher.events, "failure": failure,
    }


def replay(world, result):
    """Reproduce all completed motion from action18 and the initial integration/drive state."""
    world.restore(result["initial"])
    qpos = [world.data.qpos.copy()]
    qvel = [world.data.qvel.copy()]
    error = None
    for target in result["targets"]:
        try:
            world.step(target)
        except Exception as exc:
            error = str(exc)
            break
        qpos.append(world.data.qpos.copy())
        qvel.append(world.data.qvel.copy())
    final = world.snapshot()
    failure = result["failure"]
    plant_error = failure["reason"] if failure and failure["phase"] == "plant" else None
    return {
        "qpos_identical": np.array_equal(qpos, result["qpos"]),
        "qvel_identical": np.array_equal(qvel, result["qvel"]),
        "integration_identical": np.array_equal(final["integration"], result["final"]["integration"]),
        "drive_identical": final["drive"] == result["final"]["drive"],
        "clock_identical": final["steps"] == result["final"]["steps"],
        "plant_error_identical": error == plant_error,
    }


def save(output, result, world, actors, ticks, replay_result, scenario_sha256):
    trace = output / "trace.npz"
    keys = ("qpos", "qvel", "targets", "observations")
    write_npz(trace, **{key: result[key] for key in keys},
              initial_integration=result["initial"]["integration"],
              final_integration=result["final"]["integration"])
    clock = Scheduler()
    report = {
        "version": 1, "status": "stopped" if result["failure"] else "duration completed",
        "diagnostic_only": True, "failure": result["failure"],
        "model": {"mass": world.mass, "hot": result["initial"]["hot"], "mujoco": mujoco.__version__,
                  "source_identity": source_identity(world.mass)},
        "scenario_sha256": scenario_sha256,
        "trace_sha256": digest(trace),
        "actors": {skill: actor.identity for skill, actor in actors.items()},
        "physics_period_s": clock.physics_dt, "command_period_s": clock.command_dt,
        "initial_steps": result["initial"]["steps"], "final_steps": result["final"]["steps"],
        "initial_drive": result["initial"]["drive"], "final_drive": result["final"]["drive"],
        "requested_ticks": ticks, "completed_ticks": len(result["qpos"]) - 1,
        "events": result["events"], "decisions": result["decisions"], "replay": replay_result,
    }
    write_json(output / "report.json", report)
    return report


def verify(output):
    """Open only the frozen CPU model and stored evidence. No policy process is needed."""
    report = json.loads((output / "report.json").read_text())
    model = report["model"]
    trace = output / "trace.npz"
    if (digest(trace) != report["trace_sha256"]
        or model["source_identity"] != source_identity(model["mass"])
        or model["mujoco"] != mujoco.__version__):
        raise ValueError("Stored trace or native runtime identity has changed")
    with np.load(trace, allow_pickle=False) as arrays:
        result = {key: arrays[key] for key in ("qpos", "qvel", "targets")}
        for label in ("initial", "final"):
            result[label] = {"integration": arrays[f"{label}_integration"],
                             "mass": model["mass"], "hot": model["hot"],
                             "drive": report[f"{label}_drive"], "steps": report[f"{label}_steps"]}
    result["failure"] = report["failure"]
    return replay(NativeWorld(model["mass"], model["hot"]), result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="mode")
    run = modes.add_parser("run")
    run.add_argument("scenario", type=Path)
    run.add_argument("output", type=Path)
    check = modes.add_parser("verify")
    check.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "verify":
        verdict = verify(args.output)
        print(json.dumps(verdict, indent=2))
        return int(not all(verdict.values()))

    scenario = json.loads(args.scenario.read_text())
    ticks = scenario["ticks"]
    if type(ticks) is not int or ticks <= 0:
        parser.error("scenario ticks must be a positive integer")
    world = NativeWorld(scenario.get("mass", "light"), scenario.get("hot", False))
    actors = {}
    for name, binding in scenario["actors"].items():
        skill = Skill(name)
        if skill == Skill.STOP:
            parser.error("Stop uses the explicitly bound stand actor")
        actor = args.scenario.parent / binding["actor"]
        manifest = args.scenario.parent / binding["manifest"]
        actors[skill] = BoundActor(actor, manifest, world.spec, Scheduler())
    schedule = {}
    for packet in scenario["packets"]:
        arrival = packet["arrival_tick"]
        if type(arrival) is not int or not 0 <= arrival < ticks:
            parser.error("arrival tick outside the requested simulation")
        command = Command.from_json({k: v for k, v in packet.items() if k != "arrival_tick"})
        schedule.setdefault(arrival, []).append(command)
    result = execute(world, actors, schedule, ticks)
    replay_result = replay(NativeWorld(world.mass, world.hot), result)
    report = save(args.output, result, world, actors, ticks, replay_result, digest(args.scenario))
    print(json.dumps({key: report[key] for key in ("status", "failure", "completed_ticks", "replay")}, indent=2))
    return int(bool(result["failure"]) or not all(replay_result.values()))


if __name__ == "__main__":
    raise SystemExit(main())
