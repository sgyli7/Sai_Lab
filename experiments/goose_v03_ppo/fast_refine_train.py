"""Continue the same native run checkpoint as a control or flight refinement arm."""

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

from . import fast_train as v1

PARENT_UPDATE = 325
PARENT_SHA256 = "e292e0355171022810f92f3b2251203195b45b5ec51aac004aae74cb181f28b1"
ROLLOUT_SHAPE = (4096, 24)
REFINEMENT_SCHEDULE = 200
OWNER_LOCK = ".fast_train.lock"


def read_parent(path):
    """Verify the exact shared learner and its paired CPU-evaluable publication."""
    path = path.resolve(strict=True)
    receipt = path.with_name(f"policy_{PARENT_UPDATE:05d}.json")
    checked = v1.read_publication(receipt)
    if not checked or checked[1] != path:
        raise ValueError("The run325 parent requires its intact numbered PT and ONNX publication")
    manifest = checked[0]
    if manifest["checkpoint_sha256"] != PARENT_SHA256:
        raise ValueError("The parent PT does not match the verified run325 A/B baseline")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if v1.digest(path) != PARENT_SHA256:
        raise ValueError("The shared parent changed while being read")
    ident = saved["identity"]
    if (saved["update"] != PARENT_UPDATE or ident["skill"] != "run"
        or (ident["worlds"], ident["horizon"]) != ROLLOUT_SHAPE or saved["task"]["progress"] != 1.):
        raise ValueError("The shared checkpoint must have a mature 4096 × 24 run curriculum")
    if any(manifest.get(key) != val for key, val in ident.items()):
        raise ValueError("Run325 checkpoint configuration and publication disagree")
    return saved, {"checkpoint": str(path), "checkpoint_sha256": PARENT_SHA256,
                   "manifest": str(receipt), "manifest_sha256": v1.digest(receipt),
                   "actor": str(receipt.parent / manifest["actor"]), "actor_sha256": manifest["actor_sha256"],
                   "update": saved["update"], "control_steps": saved["row"]["control_steps"],
                   "course_progress": saved["task"]["progress"], "learning_rate": saved["lr"]}


def learner_args(identity):
    return SimpleNamespace(skill="run", seed=identity["seed"], horizon=identity["horizon"],
                           worlds=identity["worlds"], grouped=identity["world_layout"] == "grouped",
                           schedule_updates=identity["schedule_updates"], nconmax=identity["nconmax"],
                           njmax=identity["njmax"], matmul_precision=identity["matmul_precision"],
                           lr=identity["ppo"]["learning_rate"], kl_target=identity["ppo"]["desired_kl"],
                           leg_std_rad=identity["exploration"]["leg_target_std_rad"],
                           sigma=v1.OLD_MAX_STD, sigma_min=v1.MIN_STD, sigma_max=v1.MAX_STD)


def task_factory(args, arm):
    from .fast_task import FastVelocityTask
    from .fast_world import FastWorld

    task_type = FastVelocityTask
    if arm == "flight":
        from .fast_run_refine import RefinedRunTask

        task_type = RefinedRunTask
    world = FastWorld(args.worlds, device="cuda:0", grouped=args.grouped,
                      nconmax=args.nconmax, njmax=args.njmax)
    try:
        return task_type(world, skill="run", seed=args.seed)
    except BaseException:
        world.close()
        raise


def refinement_identity(args, task, arm, parent, source):
    candidate = v1.identity_for(args, task)
    original = parent["identity"]
    candidate_code = candidate["code_sha256"].copy()
    if arm == "flight":
        baseline_task = Path(__file__).with_name("fast_task.py")
        candidate_code[baseline_task.name] = v1.digest(baseline_task)
    comparable_code = {key: candidate_code.get(key) for key in original["code_sha256"]}
    if comparable_code != original["code_sha256"]:
        changed = [key for key, val in original["code_sha256"].items() if comparable_code[key] != val]
        raise ValueError(f"Frozen run325 sources changed: {', '.join(changed)}")
    candidate["code_sha256"] = original["code_sha256"]
    changed = [key for key, val in original.items() if candidate.get(key) != val]
    if changed:
        raise ValueError(f"Refinement learner or deployment ABI changed: {', '.join(changed)}")
    if arm == "control" and candidate_code != original["code_sha256"]:
        raise ValueError("The control arm must use the unchanged mature run task")
    wrapper = Path(__file__)
    candidate["code_sha256"] = {**candidate_code, wrapper.name: v1.digest(wrapper)}
    candidate["refinement"] = {"arm": arm, "parent": source, "schedule_updates": REFINEMENT_SCHEDULE,
                               "course_progress": source["course_progress"],
                               "restored": ["actor and critic", "observation normalizers", "Adam and learning rate",
                                            "Gaussian standard deviation", "learner and task RNG", "world and drive",
                                            "in-flight task commands and history"],
                               "comparison": "two recipes"}
    if arm == "flight":
        candidate["refinement"]["recipe"] = task.refinement_metadata()
        candidate["refinement"]["new_state_initialization"] = {
            "imu_relative_heading": "zero at the restored boundary",
            "stop_anchor": "current restored physical COM",
            "flight_transfer": "empty; support and flight must be observed after the fork",
            "long_course": "starts on future resets; no reconstructed trajectory",
            "refinement_progress": 0.,
        }
    return v1.json_values(candidate)


def publish(output, checkpoint, task, ppo, *, recovery=None):
    """Use the numbered trainer ABI and add a separate measured refinement receipt."""
    started = perf_counter()
    path = v1.publish(output, checkpoint, task, ppo, recovery=recovery)
    export_seconds = perf_counter() - started
    row = checkpoint["row"]
    receipt = output / f"refinement_{checkpoint['update']:05d}.json"
    status = "learner recovery" if recovery else "training candidate"
    previous = v1.json_values(checkpoint["identity"]["refinement"])
    v1.write_json(receipt, {**previous, "checkpoint": path.name, "checkpoint_sha256": v1.digest(path),
                           "absolute_update": checkpoint["update"], "scope": status,
                           "new_updates": row["refinement_update"], "new_control_steps": row["new_control_steps"],
                           "training_seconds_since_fork": row["refinement_training_seconds"] + export_seconds,
                           "publication_seconds": export_seconds,
                           "last_iteration_control_steps_per_second": row["control_steps_per_second"]})
    v1.fsync_directory(output)
    return path


def update_row(absolute_update, parent, ppo, task, metrics, action_metrics, losses, kl,
               elapsed, started, collected, optimized):
    transitions = parent["identity"]["transitions_per_update"]
    new_updates = absolute_update - parent["update"]
    newly_trained = new_updates * transitions
    sigma = ppo.actor.distribution.log_std_param.detach().exp()
    return {
        "update": absolute_update, "transitions": absolute_update * transitions,
        "control_steps": absolute_update * transitions, "refinement_update": new_updates,
        "new_control_steps": newly_trained, "parent_control_steps": parent["row"]["control_steps"],
        "course_progress": parent["task"]["progress"], "collection_seconds": collected - started,
        "optimization_seconds": optimized - collected,
        "control_steps_per_second": transitions / (optimized - started),
        "training_seconds": parent["row"]["training_seconds"] + elapsed,
        "refinement_training_seconds": elapsed,
        "refinement_control_steps_per_second": newly_trained / elapsed,
        "learning_rate": ppo.learning_rate, "mean_reward": metrics["reward_actual_sum"] / transitions,
        "task_metrics": metrics, "kl_old_to_new": kl, "device_memory": v1.device_memory(task.dev),
        "mode_occupancy": {"velocity_fraction": metrics["active_ticks"] / transitions,
                           "stand_fraction": 1. - metrics["active_ticks"] / transitions},
        "command_coverage": {key.removeprefix("bucket_").removesuffix("_ticks"): value / transitions
                             for key, value in metrics.items() if key.startswith("bucket_") and key.endswith("_ticks")
                             and not key.endswith("_healthy_ticks")},
        "exploration": {**action_metrics, "raw_std_by_joint": sigma.tolist(),
                        "unclipped_target_std_rad_by_joint":
                            (sigma * task.direct_action.scale * task.direct_action.action_gain).tolist()},
        "losses": losses,
    }


def train_stage(options, args, task, parent, lineage, saved, stop_requested):
    output, config = options.output, options.output / v1.CONFIG
    device = task.dev
    torch.set_float32_matmul_precision(args.matmul_precision if device.type == "cuda" else "highest")
    identity = refinement_identity(args, task, options.arm, parent, lineage)
    previous = saved or parent
    if saved and saved["identity"] != identity:
        changed = [key for key, value in identity.items() if saved["identity"].get(key) != value]
        raise ValueError(f"Resume must use the same refinement arm and sources: {', '.join(changed)}")
    if not parent["update"] <= previous["update"] < parent["update"] + options.updates:
        raise ValueError("--updates must exceed the number of completed updates since the common fork")

    ppo = v1.walk.build(task, args, args.horizon)
    ppo.desired_kl = args.kl_target
    ppo.entropy_coef = parent["identity"]["ppo"]["entropy_coef"]
    task.restore(previous["task"])
    ppo.load(previous["ppo"], load_cfg=None, strict=True)
    ppo.learning_rate = previous["lr"]
    v1.restore_random(previous["rng"], device)
    v1.constrain_exploration(ppo, task)
    ppo.train_mode()
    ppo.actor.obs_normalizer.eval()
    initial_actor = parent["initial_actor"]
    metadata = {"identity": identity, "initial_actor": initial_actor}
    if config.is_file():
        if json.loads(config.read_text()) != metadata:
            raise ValueError("The output belongs to a different learner or refinement arm")
    else:
        v1.write_json(config, metadata)
        v1.fsync_directory(output)
    if saved:
        v1.repair_journal(output, saved)

    stage_started = perf_counter()
    ref_elapsed = saved["row"]["refinement_training_seconds"] if saved else 0.
    if saved:
        try:
            receipt = output / f"refinement_{saved['update']:05d}.json"
            record = json.loads(receipt.read_text())
            checkpoint_path = output / record["checkpoint"]
            local_checkpoint = options.resume == "auto" or checkpoint_path == Path(options.resume).resolve()
            if (local_checkpoint and checkpoint_path.is_file() and v1.digest(checkpoint_path) == record["checkpoint_sha256"]
                and record.get("parent") == lineage and record.get("arm") == options.arm):
                ref_elapsed = record["training_seconds_since_fork"]
        except (OSError, KeyError, TypeError, ValueError):
            pass
    target = parent["update"] + options.updates
    latest_good, last_published, checkpoint_path = saved, previous["update"], None
    try:
        for update in range(previous["update"] + 1, target + 1):
            task.set_progress(parent["task"]["progress"])
            refinement_progress = min(1., (update - parent["update"] - 1) / max(1, REFINEMENT_SCHEDULE - 1))
            if options.arm == "flight" and hasattr(task, "set_refinement_progress"):
                task.set_refinement_progress(refinement_progress)
            obs = task.observe()
            v1.sync(device)
            started = perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            _, metrics, action_metrics = v1.collect(ppo, task, args, obs)
            v1.sync(device)
            collected = perf_counter()
            old_distribution = v1.kl_sample(ppo)
            losses = ppo.update()
            kl = v1.kl_measure(ppo, old_distribution)
            v1.validate_optimizer(ppo)
            v1.sync(device)
            optimized = perf_counter()
            row = update_row(update, parent, ppo, task, metrics, action_metrics, losses, kl,
                             ref_elapsed + optimized - stage_started, started, collected, optimized)
            if options.arm == "flight" and hasattr(task, "set_refinement_progress"):
                row["refinement_progress"] = refinement_progress
            json.dumps(row, allow_nan=False)
            latest_good = v1.snapshot(identity, initial_actor, update, task, ppo, row)
            ending = stop_requested()
            if row["refinement_update"] % 25 == 0 or update == target or ending:
                checkpoint_path = publish(output, latest_good, task, ppo)
                last_published = update
            row["full_iteration_seconds"] = perf_counter() - started
            row["full_iteration_control_steps_per_second"] = identity["transitions_per_update"] / row["full_iteration_seconds"]
            v1.append_journal(output, row)
            if ending:
                break
    except BaseException as error:
        if latest_good is not None and latest_good["update"] > last_published:
            try:
                publish(output, latest_good, task, ppo, recovery=f"{type(error).__name__}: {error}")
            except Exception as recovery_error:
                error.add_note(f"Refinement recovery failed: {recovery_error}")
        raise
    return checkpoint_path


def train(options, *, make_task=task_factory, stop_requested=lambda: False):
    if version("rsl-rl-lib") != v1.RSL_VERSION:
        raise RuntimeError(f"RSL-RL {v1.RSL_VERSION} required")
    options.output = options.output.resolve()
    if options.output.is_relative_to(options.parent.resolve().parent):
        raise ValueError("Use a new output directory independent from the run325 baseline")
    parent, lineage = read_parent(options.parent)
    args = learner_args(parent["identity"])
    options.output.mkdir(parents=True, exist_ok=True)
    with (options.output / OWNER_LOCK).open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = v1.resume_checkpoint(options.output, options.resume) if options.resume else None
        config = options.output / v1.CONFIG
        if saved and "refinement" not in saved["identity"]:
            raise ValueError("Use --parent for the original publication and --resume for a refinement publication")
        if not saved and (any(options.output.glob("policy_*.json")) or any(options.output.glob("recovery_*.json"))
                          or (options.output / "training.jsonl").exists()):
            raise FileExistsError("Choose a new arm directory or resume its refinement checkpoint")
        if config.is_file() and "refinement" not in json.loads(config.read_text())["identity"]:
            raise ValueError("The output already belongs to the unchanged v1 learner")
        torch.set_num_threads(1)
        random.seed(args.seed)
        np.random.seed(args.seed % 2**32)
        torch.manual_seed(args.seed)
        task = make_task(args, options.arm)
        try:
            return train_stage(options, args, task, parent, lineage, saved, stop_requested)
        finally:
            close = getattr(task.world, "close", None)
            if close:
                close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True, help="Verified reference run325 PT")
    parser.add_argument("--arm", choices=("control", "flight"), required=True)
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
