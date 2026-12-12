"""Test additional hip and knee pitch travel against the matched native run control."""

from __future__ import annotations

import argparse
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import random
import signal
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from . import fast_refine_train as fork, fast_train as v1
from .direct_locomotion import PREVIOUS_TARGET
from .fast_task import FastVelocityTask
from .policy import OBS_DIM

RAMP_UPDATES = 50
JOINTS = ("right_hip_pitch", "right_knee_pitch", "left_hip_pitch", "left_knee_pitch")
ARM = "sagittal"


class SagittalTargets(nn.Module):
    """Preserve the direct map, adding a bounded continuous tail to four raw axes."""

    def __init__(self, baseline, joint_order):
        super().__init__()
        self.baseline = baseline
        self.growth = 0.
        direct = baseline.original
        axes = torch.tensor([joint_order.index(name) for name in JOINTS], device=direct.center.device)
        self.register_buffer("axes", axes)
        for name in ("center", "scale", "lower", "upper"):
            self.register_buffer(name, getattr(direct, name).index_select(0, axes))

    def _desired(self, raw):
        raw = raw.index_select(-1, self.axes)
        nominal = self.center + self.scale * raw.clamp(-1., 1.)
        tail = self.scale * (self.growth * raw.sign() * (raw.abs() - 1.).clamp(0., 1.))
        ordinary = nominal.maximum(self.lower).minimum(self.upper)
        extended = (nominal + tail).maximum(self.lower).minimum(self.upper)
        return ordinary, extended

    def pitch_delta(self, raw, obs):
        """Absolute target delta with the actual shared previous command and filter."""
        ordinary, extended = self._desired(raw)
        direct = self.baseline.original
        previous = direct.position(obs[..., :OBS_DIM][..., PREVIOUS_TARGET]).index_select(-1, self.axes)
        ordinary = previous + direct.action_gain * (ordinary - previous)
        extended = previous + direct.action_gain * (extended - previous)
        return ordinary, extended

    def forward(self, raw, obs):
        targets = self.baseline(raw, obs)
        if self.growth == 0.:
            return targets
        ordinary, extended = self.pitch_delta(raw, obs)
        unchanged = targets.index_select(-1, self.axes)
        replacement = torch.where(ordinary != extended, extended, unchanged)
        return targets.index_copy(-1, self.axes, replacement)


class SagittalRunTask(FastVelocityTask):
    def __init__(self, world, seed):
        super().__init__(world, skill="run", seed=seed)
        self.action_model = self.actions = SagittalTargets(self.action_model, tuple(world.spec.names))

    @torch.no_grad()
    def step(self, raw):
        if self.action_model.growth > 0.:
            ordinary, extended = self.action_model.pitch_delta(raw.nan_to_num(0., 0., 0.), self.actor_obs())
            delta = (extended - ordinary).abs()
            used, total, maximum = (delta > 0.).sum(0), delta.sum(0), delta.amax(0)
        else:
            used = total = maximum = raw.new_zeros(len(JOINTS))
        obs, terminal, reward, done, timeout, stats = super().step(raw)
        for index, joint in enumerate(JOINTS):
            stats[f"sagittal_{joint}_used_ticks"] = used[index]
            stats[f"sagittal_{joint}_extra_rad_sum"] = total[index]
            stats[f"sagittal_{joint}_extra_rad_max"] = maximum[index]
        return obs, terminal, reward, done, timeout, stats

    def snapshot(self):
        return {**super().snapshot(), "sagittal_growth": self.action_model.growth}

    def restore(self, state):
        super().restore(state)
        self.action_model.growth = state.get("sagittal_growth", 0.)


def task_factory(args):
    from .fast_world import FastWorld

    world = FastWorld(args.worlds, device="cuda:0", grouped=args.grouped,
                      nconmax=args.nconmax, njmax=args.njmax)
    try:
        return SagittalRunTask(world, args.seed)
    except BaseException:
        world.close()
        raise


def identity_for(args, task, parent, lineage):
    identity = v1.identity_for(args, task)
    folder = Path(__file__).parent
    sources = identity["code_sha256"]
    baseline_sources = {name: sources.get(name) for name in parent["identity"]["code_sha256"]}
    baseline_sources["fast_task.py"] = v1.digest(folder / "fast_task.py")
    comparable = {**identity, "code_sha256": baseline_sources}
    if comparable != parent["identity"]:
        changed = [key for key, item in parent["identity"].items() if comparable.get(key) != item]
        raise ValueError(f"The matched control configuration changed: {', '.join(changed)}")
    sources.update(baseline_sources)
    for path in (Path(__file__), Path(fork.__file__)):
        sources[path.name] = v1.digest(path)
    identity["refinement"] = {
        "arm": ARM, "parent": lineage, "comparison": "matched run control",
        "control_comparator": {"absolute_update": 525, "new_updates": 200},
        "action_tail": {"joints": JOINTS, "growth_first_update": 0., "growth_last_ramp_update": 1.,
                        "ramp_updates": RAMP_UPDATES, "start_raw_abs": 1., "max_extra_raw_abs": 1.,
                        "scales_rad": task.action_model.scale.tolist(),
                        "joint_command_lower_rad": task.action_model.lower.tolist(),
                        "joint_command_upper_rad": task.action_model.upper.tolist(),
                        "filter_gain": task.direct_action.action_gain},
        "extra_travel_metric": "fraction of all sampled joint commands with nonzero additional issued radians, holding the prior target fixed",
    }
    return v1.json_values(identity)


def deployment_task(task):
    """With zero growth, send the exact original export module to the exporter."""
    actions = task.action_model
    return SimpleNamespace(dev=task.dev, skill=task.skill, phase_hz=task.phase_hz, observe=task.observe,
                           action_model=actions if actions.growth else actions.baseline)


def publish(output, saved, task, ppo, *, recovery=None):
    before = perf_counter()
    path = v1.publish(output, saved, deployment_task(task), ppo, recovery=recovery)
    row = saved["row"]
    receipt = {**saved["identity"]["refinement"], "absolute_update": saved["update"],
               "new_updates": row["refinement_update"], "new_control_steps": row["new_control_steps"],
               "growth": row["sagittal_growth"], "per_joint": row["sagittal_usage"],
               "training_seconds_since_fork": row["refinement_training_seconds"] + perf_counter() - before,
               "checkpoint": path.name, "checkpoint_sha256": v1.digest(path)}
    if recovery:
        receipt["recovery_reason"] = recovery
    v1.write_json(output / f"refinement_{saved['update']:05d}.json", receipt)
    v1.fsync_directory(output)
    return path


def usage(metrics, transitions):
    return {axis: {"used_fraction": metrics[f"sagittal_{axis}_used_ticks"] / transitions,
                   "used_ticks": int(metrics[f"sagittal_{axis}_used_ticks"]),
                   "mean_abs_extra_rad": metrics[f"sagittal_{axis}_extra_rad_sum"] / transitions,
                   "max_abs_extra_rad": metrics[f"sagittal_{axis}_extra_rad_max"]} for axis in JOINTS}


def train_stage(options, args, task, parent, lineage, saved, stop_requested):
    output, device = options.output, task.dev
    config = output / v1.CONFIG
    torch.set_float32_matmul_precision(args.matmul_precision if device.type == "cuda" else "highest")
    identity = identity_for(args, task, parent, lineage)
    if saved and saved["identity"] != identity:
        raise ValueError("Resume must use the sagittal arm with the identical parent and source hashes")
    previous = saved or parent
    target = parent["update"] + options.updates
    if previous["update"] >= target:
        raise ValueError("--updates must exceed the completed count since the shared fork")

    ppo = v1.walk.build(task, args, args.horizon)
    ppo.desired_kl = args.kl_target
    ppo.entropy_coef = identity["ppo"]["entropy_coef"]
    task.restore(previous["task"])
    ppo.load(previous["ppo"], load_cfg=None, strict=True)
    ppo.learning_rate = previous["lr"]
    v1.restore_random(previous["rng"], device)
    v1.constrain_exploration(ppo, task)
    ppo.train_mode()
    ppo.actor.obs_normalizer.eval()
    initial_actor = parent["initial_actor"]
    metadata = {"identity": identity, "initial_actor": initial_actor}
    if config.is_file() and json.loads(config.read_text()) != metadata:
        raise ValueError("Output directory belongs to a different training arm")
    if not config.is_file():
        v1.write_json(config, metadata)
        v1.fsync_directory(output)
    elapsed = 0.
    if saved:
        v1.repair_journal(output, saved)
        elapsed = saved["row"]["refinement_training_seconds"]
        try:
            receipt = json.loads((output / f"refinement_{saved['update']:05d}.json").read_text())
            checkpoint = output / receipt["checkpoint"]
            same = options.resume == "auto" or checkpoint == Path(options.resume).resolve()
            if same and v1.digest(checkpoint) == receipt["checkpoint_sha256"]:
                elapsed = receipt["training_seconds_since_fork"]
        except (KeyError, OSError, TypeError, ValueError):
            pass

    begin = perf_counter()
    good, last_published, checkpoint = saved, previous["update"], None
    transitions = identity["transitions_per_update"]
    try:
        for update in range(previous["update"] + 1, target + 1):
            task.set_progress(parent["task"]["progress"])
            growth = min(1., (update - parent["update"] - 1) / (RAMP_UPDATES - 1))
            task.action_model.growth = growth
            obs = task.observe()
            v1.sync(device)
            started = perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            _, metrics, action_metrics = v1.collect(ppo, task, args, obs)
            v1.sync(device)
            collected = perf_counter()
            sample = v1.kl_sample(ppo)
            losses = ppo.update()
            kl = v1.kl_measure(ppo, sample)
            v1.validate_optimizer(ppo)
            v1.sync(device)
            optimized = perf_counter()
            row = fork.update_row(update, parent, ppo, task, metrics, action_metrics, losses, kl,
                                  elapsed + optimized - begin, started, collected, optimized)
            row.update(sagittal_growth=growth, sagittal_usage=usage(metrics, transitions))
            json.dumps(row, allow_nan=False)
            good = v1.snapshot(identity, initial_actor, update, task, ppo, row)
            ending = stop_requested()
            if row["refinement_update"] % 25 == 0 or update == target or ending:
                checkpoint = publish(output, good, task, ppo)
                last_published = update
            row["full_iteration_seconds"] = perf_counter() - started
            row["full_iteration_control_steps_per_second"] = transitions / row["full_iteration_seconds"]
            v1.append_journal(output, row)
            if ending:
                break
    except BaseException as error:
        if good is not None and good["update"] > last_published:
            try:
                publish(output, good, task, ppo, recovery=f"{type(error).__name__}: {error}")
            except Exception as recovery_error:
                error.add_note(f"Sagittal recovery failed: {recovery_error}")
        raise
    return checkpoint


def train(options, *, make_task=task_factory, stop_requested=lambda: False):
    if version("rsl-rl-lib") != v1.RSL_VERSION:
        raise RuntimeError(f"RSL-RL {v1.RSL_VERSION} required")
    options.output = options.output.resolve()
    if options.output.is_relative_to(options.parent.resolve().parent):
        raise ValueError("Use an independent directory outside the run325 publication")
    parent, lineage = fork.read_parent(options.parent)
    args = fork.learner_args(parent["identity"])
    options.output.mkdir(parents=True, exist_ok=True)
    with (options.output / fork.OWNER_LOCK).open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = v1.resume_checkpoint(options.output, options.resume) if options.resume else None
        if saved and saved["identity"].get("refinement", {}).get("arm") != ARM:
            raise ValueError("Use --parent for the shared publication and --resume for a sagittal checkpoint")
        config = options.output / v1.CONFIG
        if config.is_file() and json.loads(config.read_text())["identity"].get("refinement", {}).get("arm") != ARM:
            raise ValueError("The output already belongs to a different training arm")
        if not saved and ((options.output / "training.jsonl").exists() or any(options.output.glob("policy_*.json"))
                          or any(options.output.glob("recovery_*.json"))):
            raise FileExistsError("Choose a new sagittal directory or resume its checkpoint")
        torch.set_num_threads(1)
        random.seed(args.seed)
        np.random.seed(args.seed % 2**32)
        torch.manual_seed(args.seed)
        task = make_task(args)
        try:
            return train_stage(options, args, task, parent, lineage, saved, stop_requested)
        finally:
            close = getattr(task.world, "close", None)
            if close:
                close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True, help="The verified native run325 PT")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=200, help="Total additional updates since the shared fork")
    parser.add_argument("--resume", nargs="?", const="auto", metavar="CHECKPOINT")
    args = parser.parse_args(argv)
    if args.updates < 1:
        parser.error("--updates must be positive")
    return args


def main():
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    train(parse_args(), stop_requested=lambda: stopping)


if __name__ == "__main__":
    main()
