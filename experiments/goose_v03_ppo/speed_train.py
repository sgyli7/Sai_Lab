"""Continue a verified native R3 run as a bounded speed-specialist segment."""

from __future__ import annotations

import argparse
import fcntl
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import signal

import numpy as np
import torch

from . import fast_refine_train as fork, fast_train as v1
from .plant import OUTPUT, PHYSICS_DT, POLICY_DT


SEGMENT = "speed_segment.json"
CARRIER = "speed_learner_segment"
SCHEMA = "goose-r3-speed-specialist-v1"
DEFAULT_BANK = OUTPUT / "fast_gpu_20261203"
NATIVE_KEYS = (
    "variant", "actor_contract", "actor_observation_count", "privileged_observation_count",
    "phase_frequency_hz", "actor_period_s", "physical_period_s", "physics_substeps",
    "worlds", "horizon", "transitions_per_update", "world_layout", "cases", "scene_sha256",
    "native_source", "nconmax", "njmax", "rsl_rl",
)
PLANT_FILES = ("batchdrive.py", "gpu.py", "fast_world.py", "fast_sensors.py",
               "mixed_model.py", "plant.py", "policy.py", "direct_locomotion.py")


def read_parent(path):
    path = path.resolve(strict=True)
    number = path.stem.removeprefix("update_")
    if not number.isdecimal() or path.name != f"update_{int(number):05d}.pt":
        raise ValueError("A new speed segment requires a numbered run checkpoint and its published ONNX")
    receipt = path.with_name(f"policy_{number}.json")
    result = v1.read_publication(receipt)
    if not result or result[1] != path:
        raise ValueError("Parent PT and ONNX do not match a committed publication")
    manifest = result[0]
    saved = torch.load(path, map_location="cpu", weights_only=False)
    ident = saved["identity"]
    update = saved["update"]
    if (v1.digest(path) != manifest["checkpoint_sha256"] or update != int(number)
        or manifest["checkpoint_update"] != update or ident["skill"] != "run"
        or any(manifest.get(key) != value for key, value in ident.items())
        or (ident["actor_observation_count"], ident["actor_contract"]["action_count"], ident["phase_frequency_hz"],
            ident["physical_period_s"], ident["actor_period_s"]) != (266, 18, 1.5, PHYSICS_DT, POLICY_DT)):
        raise ValueError("Parent is not a verified native R3 run with the 266/18/1.5 Hz actor ABI")
    if not all(key in saved["ppo"] for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict")):
        raise ValueError("Parent lacks the complete PPO learner")
    if not all(key in saved["task"] for key in ("world", "history", "command", "last_target", "phase", "rng")):
        raise ValueError("Parent lacks the complete native task and drive snapshot")
    source = {
        "checkpoint": str(path), "checkpoint_sha256": manifest["checkpoint_sha256"],
        "actor": str(receipt.parent / manifest["actor"]), "actor_sha256": manifest["actor_sha256"],
        "policy_manifest": str(receipt), "policy_manifest_sha256": v1.digest(receipt),
        "update": update, "already_consumed_control_steps": saved["row"]["control_steps"],
        "training_seconds": saved["row"]["training_seconds"], "learning_rate": saved["lr"],
        "parent_specialist_segment": saved["task"].get(CARRIER, {}).get("segment"),
    }
    return saved, source


class LastSolveMeter:
    """Read the fourth native solve before the task can reset failed rows."""

    def __init__(self, world):
        self.world = world
        self.force = [group.wp.to_torch(group.data.actuator_force) for group in world.groups]
        self.speed = [group.driver._tensors["speed"] for group in world.groups]

    def stats(self, task, healthy):
        if self.world.grouped:
            force, speed = torch.cat(self.force), torch.cat(self.speed)
        else:
            order = self.world._to_public
            force = self.force[0].index_select(0, order)
            speed = self.speed[0].index_select(0, order)
        valid = healthy & force.isfinite().all(1) & speed.isfinite().all(1)
        absolute_torque = force.abs().amax(1)
        positive_power = (force * speed).clamp_min(0.).sum(1).float()
        result = {}
        for number, label in enumerate(task.buckets):
            if number == 0:
                continue
            selected = valid & (task.bucket == number)
            torque = torch.where(selected, absolute_torque, 0.)
            power = torch.where(selected, positive_power, 0.)
            head = f"speed_{label}_last_solve"
            result[f"{head}_measured_ticks"] = selected.sum()
            result[f"{head}_peak_joint_abs_torque_nm_sum"] = torque.sum()
            result[f"{head}_peak_joint_abs_torque_nm_max"] = torque.max()
            result[f"{head}_positive_mechanical_power_w_sum"] = power.sum()
            result[f"{head}_positive_mechanical_power_w_max"] = power.max()
        return result


def task_factory(args, options):
    from .fast_world import FastWorld
    from .speed_task import SpeedTask, load_speed_bank

    class MeasuredSpeedTask(SpeedTask):
        def _stats(self, reward, healthy, active, *rest):
            values = super()._stats(reward, healthy, active, *rest)
            values.update(self.last_solve_meter.stats(self, healthy))
            return values

    world = FastWorld(args.worlds, device="cuda:0", grouped=args.grouped,
                      nconmax=args.nconmax, njmax=args.njmax)
    try:
        bank = load_speed_bank(world.spec, root=options.bank_root, parent_path=options.parent)
        task = MeasuredSpeedTask(world, bank, speed_min=options.speed_min,
                                 speed_max=options.speed_max, seed=args.seed)
        task.last_solve_meter = LastSolveMeter(world)
        return task
    except BaseException:
        world.close()
        raise


def compatible(native, candidate):
    changed = [key for key in NATIVE_KEYS if candidate.get(key) != native.get(key)]
    files = {name: v1.digest(Path(__file__).with_name(name)) for name in PLANT_FILES}
    changed += [name for name, digest in files.items() if native["code_sha256"].get(name) != digest]
    if changed:
        raise ValueError(f"Parent belongs to a different native world or learner ABI: {', '.join(changed)}")
    return files


def stage_contract(args, options, task, parent, source, native_code):
    files = dict(native_code)
    for name in ("fast_task.py", "fast_train.py", "fast_refine_train.py", "fast_run_refine.py",
                 "fast_brake_task.py", "fast_brake_train.py", "speed_task.py", "speed_train.py",
                 "v02_velocity_baseline.py", "v02_mirror.py"):
        path = Path(__file__).with_name(name)
        if path.is_file():
            files[name] = v1.digest(path)
    return v1.json_values({
        "schema": SCHEMA, "source": source, "source_hashes": files, "specialist": task.specialist_metadata(),
        "speed_min_m_s": options.speed_min, "speed_max_m_s": options.speed_max,
        "bank_root": str(options.bank_root),
        "specialist_schedule_updates": options.schedule_updates,
        "worlds": args.worlds, "horizon": args.horizon, "samples_per_update": args.worlds * args.horizon,
        "absolute_index_rule": "parent update plus new completed updates",
        "learner": "frozen native PPO loop with inherited actor, critic, optimizer, exploration and RNG",
        "actuation_metrics": "last of four solves; measured joint torque and pre-solve joint speed, positive mechanical power only",
        "parent_scope": parent["identity"].get("refinement"),
    })


def next_receipts(output, segment):
    for receipt in sorted((*output.glob("policy_*.json"), *output.glob("recovery_*.json"))):
        try:
            manifest = json.loads(receipt.read_text())
        except (OSError, ValueError):
            continue
        update = manifest.get("checkpoint_update", 0)
        if update <= segment["source"]["update"]:
            continue
        sidecar = output / f"{'speed_recovery' if receipt.name.startswith('recovery_') else 'speed'}_{update:05d}.json"
        if sidecar.is_file():
            continue
        verified = v1.read_publication(receipt)
        if not verified:
            continue
        rows = output / "training.jsonl"
        newest = None
        if rows.is_file():
            for line in rows.read_text().splitlines():
                try:
                    row = json.loads(line)
                    if row.get("update") == update:
                        newest = row
                        break
                except (ValueError, AttributeError):
                    break
        if newest is None:
            # Emergency checkpoints and a pre-journal power interruption contain the same update row.
            newest = torch.load(verified[1], map_location="cpu", weights_only=False)["row"]
        metrics = newest["task_metrics"]
        velocities = {}
        for key, samples in metrics.items():
            if not key.startswith("speed_vx") or not key.endswith("_measured_speed_sum_m_s"):
                continue
            name = key.removeprefix("speed_").removesuffix("_measured_speed_sum_m_s")
            prefix = f"speed_{name}"
            safe = metrics.get(f"{prefix}_safe_ticks", 0)
            last = f"{prefix}_last_solve"
            measured = metrics.get(f"{last}_measured_ticks", 0)
            velocities[name] = {
                "requested_ticks": metrics.get(f"{prefix}_ticks", 0), "safe_ticks": safe,
                "mean_measured_speed_m_s": samples / safe if safe else None,
                "actuation_measured_ticks": measured,
                "mean_peak_joint_abs_torque_nm": metrics[f"{last}_peak_joint_abs_torque_nm_sum"] / measured if measured else None,
                "max_joint_abs_torque_nm": metrics[f"{last}_peak_joint_abs_torque_nm_max"] if measured else None,
                "mean_positive_mechanical_power_w": metrics[f"{last}_positive_mechanical_power_w_sum"] / measured if measured else None,
                "max_positive_mechanical_power_w": metrics[f"{last}_positive_mechanical_power_w_max"] if measured else None,
            }
        source = segment["source"]
        new_updates = update - source["update"]
        v1.write_json(sidecar, {**segment, "absolute_update": update, "new_updates": new_updates,
                               "new_control_steps": new_updates * segment["samples_per_update"],
                               "specialist_training_seconds": newest["training_seconds"] - source["training_seconds"],
                               "checkpoint": str(verified[1]), "checkpoint_sha256": manifest["checkpoint_sha256"],
                               "actor": manifest.get("actor"), "actor_sha256": manifest.get("actor_sha256"),
                               "numbered_policy_manifest": str(receipt), "speed_buckets": velocities,
                               "specialist_progress": metrics.get("specialist_progress_max"),
                               "training_metrics": metrics})
        v1.fsync_directory(output)


def identical_snapshot(a, b):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        # Preserve identical NaN payloads and negative zero in diagnostic state.
        packed_a = a.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        packed_b = b.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        return torch.equal(packed_a, packed_b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(identical_snapshot(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and type(a) is type(b):
        return len(a) == len(b) and all(identical_snapshot(x, y) for x, y in zip(a, b, strict=True))
    return a == b


class SpeedStage:
    """Adapt migration and the segment clock to the unchanged fast_train loop."""

    def __init__(self, task, output, *, resume, finished):
        self.task = task
        self.output = output
        self.is_resume = resume
        self.finished = finished
        self.segment = None

    def __getattr__(self, name):
        return getattr(self.task, name)

    def restore(self, state):
        if self.is_resume:
            carrier = state.get(CARRIER)
            if not carrier or carrier["segment"] != self.segment or carrier["absolute_update"] != self.finished:
                raise ValueError("Resume requires the same specialist recipe, code, speed window and base")
            self.task.restore(state)
        else:
            report = self.task.migrate_parent(state)
            proof = self.task.snapshot()
            for name in ("world", "history", "phase", "last_target", "rng"):
                if not identical_snapshot(proof[name], state[name]):
                    raise ValueError(f"Speed migration changed the inherited {name}")
            observation = self.task.observe()["actor"]
            expected = state["history"].flatten(1).to(observation.device).nan_to_num(0., 0., 0.)
            if not torch.equal(observation[:, :expected.shape[1]], expected):
                raise ValueError("The first specialist actor frame differs from the inherited physical history")
            v1.write_json(self.output / "speed_migration.json",
                          {"parent_update": self.finished, "preserved_history": True,
                           "preserved_task_rng": True, "preserved_native_world_and_drive": True,
                           "report": report})

    def set_progress(self, _base_clock):
        # Existing PPO drives the update boundary. The mature course remains frozen;
        # only the specialist command distribution uses this new segment clock.
        self.finished += 1
        if (self.finished - 1) % 25 == 0:
            next_receipts(self.output, self.segment)
        new = self.finished - self.segment["source"]["update"]
        self.progress_specialist = min(1., (new - 1) / max(1, self.segment["specialist_schedule_updates"] - 1))
        self.task.set_progress(1.)
        self.task.set_specialist_progress(self.progress_specialist)

    def snapshot(self):
        return {**self.task.snapshot(), CARRIER: {"segment": self.segment, "absolute_update": self.finished}}

    def step(self, raw):
        obs, terminal, reward, done, timeout, metrics = self.task.step(raw)
        metrics["specialist_progress_max"] = reward.new_tensor(self.progress_specialist)
        return obs, terminal, reward, done, timeout, metrics


def train(options, *, make_task=task_factory, stop_requested=lambda: False):
    if version("rsl-rl-lib") != v1.RSL_VERSION:
        raise RuntimeError(f"RSL-RL {v1.RSL_VERSION} required")
    options.parent = options.parent.resolve()
    options.output = options.output.resolve()
    if options.output.is_relative_to(options.parent.parent):
        raise ValueError("Use a separate output for the specialist segment")
    parent, source = read_parent(options.parent)
    args = fork.learner_args(parent["identity"])
    args.schedule_updates = min(args.schedule_updates, parent["update"] + 1)
    args.updates = parent["update"] + options.updates
    options.output.mkdir(parents=True, exist_ok=True)
    with (options.output / fork.OWNER_LOCK).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = v1.resume_checkpoint(options.output, options.resume) if options.resume else None
        existing = (saved or {}).get("task", {}).get(CARRIER, {}).get("segment", {})
        if saved and not existing:
            raise ValueError("Original run checkpoints start a speed segment through --parent")
        for name, key, default in (("speed_min", "speed_min_m_s", .60), ("speed_max", "speed_max_m_s", 1.),
                                   ("schedule_updates", "specialist_schedule_updates", 625),
                                   ("bank_root", "bank_root", DEFAULT_BANK)):
            if getattr(options, name) is None:
                setattr(options, name, existing.get(key, default))
        options.bank_root = Path(options.bank_root).resolve()
        if options.speed_min > options.speed_max:
            raise ValueError("The minimum command must not exceed the maximum")
        previous = saved or parent
        if not parent["update"] <= previous["update"] < args.updates:
            raise ValueError("--updates is the total new budget since --parent and must exceed the completed count")
        segment_path = options.output / SEGMENT
        config = options.output / v1.CONFIG
        if config.exists() and not segment_path.exists():
            raise ValueError("The output belongs to an existing non-specialist learner")
        if not saved and (any(options.output.glob("policy_*.json")) or any(options.output.glob("recovery_*.json"))
                          or (options.output / "training.jsonl").exists()):
            raise FileExistsError("Use --resume to continue the existing specialist")
        torch.set_num_threads(1)
        random.seed(args.seed)
        np.random.seed(args.seed % 2**32)
        torch.manual_seed(args.seed)
        task = make_task(args, options)
        try:
            torch.set_float32_matmul_precision(args.matmul_precision if task.dev.type == "cuda" else "highest")
            adapter = SpeedStage(task, options.output, resume=bool(saved), finished=previous["update"])
            ident = v1.identity_for(args, adapter)
            frozen = compatible(parent["identity"], ident)
            segment = stage_contract(args, options, task, parent, source, frozen)
            adapter.segment = segment
            if saved and saved["task"].get(CARRIER, {}).get("segment") != segment:
                raise ValueError("A change to the speed range, archive or schedule requires a published --parent and new output")
            if segment_path.is_file():
                if json.loads(segment_path.read_text()) != segment:
                    raise ValueError("Output belongs to a different speed segment")
            else:
                v1.write_json(segment_path, segment)
                v1.fsync_directory(options.output)
            continuation = saved or {**parent, "identity": ident}
            try:
                return v1.train_stage(args, adapter, config, continuation, stop_requested)
            finally:
                next_receipts(options.output, segment)
        finally:
            close = getattr(task.world, "close", None)
            if close:
                close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--updates", type=int, required=True, help="Total new updates from the parent")
    parser.add_argument("--resume", nargs="?", const="auto", metavar="CHECKPOINT")
    parser.add_argument("--bank-root", type=Path)
    parser.add_argument("--speed-min", type=float, help="Default at a new fork is 0.60 m/s")
    parser.add_argument("--speed-max", type=float, help="Default at a new fork is 1.00 m/s")
    parser.add_argument("--schedule-updates", type=int, help="New updates in the specialist curriculum (default 625)")
    args = parser.parse_args(argv)
    speeds = tuple(s for s in (args.speed_min, args.speed_max) if s is not None)
    if (args.updates < 1 or (args.schedule_updates is not None and args.schedule_updates < 1)
        or any(not math.isfinite(s) or s <= 0. for s in speeds) or (len(speeds) == 2 and speeds[0] > speeds[1])):
        parser.error("Use positive budgets and a finite positive speed interval")
    return args


def main():
    stopping = False

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    train(parse_args(), stop_requested=lambda: stopping)


if __name__ == "__main__":
    main()
