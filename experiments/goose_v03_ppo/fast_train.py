"""Train or resume R3 walking and running PPO on the batched native GPU plant."""

from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
from importlib.metadata import version
import inspect
import json
import math
import os
from pathlib import Path
import random
import signal
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from . import direct_locomotion, v02_mirror, v02_velocity_baseline as walk
from .direct_initial_mean import actor_contract
from .gait_rhythm_train import PPO_PARAMETERS
from .learn import RSL_VERSION, atomic_save
from .plant import PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, source_identity, write_json
from .policy import BEAK_AXIS, BEAK_COMMAND, COMMAND_DIM, N_JOINTS, OBS_DIM
from .v02_run_method import ENTROPY as RUN_ENTROPY, LR as RUN_LR

SCHEMA = "goose-v03r3-fast-ppo-v1"
Q1300 = walk.DEFAULT / "v02_walk_method_r3" / "update_01300.pt"
Q1300_SHA256 = "635f1df17a4158ac31262e8987601cfeb591a51ae4375db9702db36a787134f8"
MIN_STD = .07
MAX_STD = .35
OLD_MAX_STD = .135
WALK_LR = 7.5e-5
PHASE_TAIL = ["sin_nominal_phase", "cos_nominal_phase"]
CONFIG = "training_config.json"


def json_values(value):
    """Use the same representation in checkpoint and JSON metadata."""
    return json.loads(json.dumps(value, allow_nan=False))


def identity_for(args, task):
    world = task.world
    shape = task.observe()
    n = world.num_envs
    if (shape["actor"].shape != (n, walk.ACTOR_DIM) or shape["actor"].dtype != torch.float32
        or shape["privileged"].ndim != 2 or shape["privileged"].shape[0] != n
        or shape["privileged"].shape[1] == 0 or shape["privileged"].dtype != torch.float32):
        raise ValueError("Expected 266 float32 actor inputs plus flat float32 privileged inputs")
    original = SimpleNamespace(action_model=task.direct_action, world=world, knee_bend=task.knee_bend)
    files = {Path(path) for path in (
        __file__, walk.__file__, v02_mirror.__file__, direct_locomotion.__file__,
        inspect.getfile(type(task)), inspect.getfile(type(world)),
    )}
    for filename in ("fast_sensors.py", "batchdrive.py", "mixed_model.py", "gpu.py", "policy.py",
                     "plant.py", "terrain.py", "gait_rhythm_train.py", "v02_run_method.py"):
        path = Path(__file__).with_name(filename)
        if path.is_file():
            files.add(path)
    ppo = {**PPO_PARAMETERS, "learning_rate": args.lr, "desired_kl": args.kl_target}
    if args.skill == "run":
        ppo["entropy_coef"] = RUN_ENTROPY
    return json_values({
        "schema": SCHEMA, "variant": "Goose V0.3R3 280", "skill": args.skill,
        "seed": args.seed, "device": str(task.dev), "worlds": n, "horizon": args.horizon,
        "world_layout": "grouped" if args.grouped else "mixed", "schedule_updates": args.schedule_updates,
        "transitions_per_update": n * args.horizon, "actor_observation_count": walk.ACTOR_DIM,
        "privileged_observation_count": shape["privileged"].shape[-1],
        "actor_contract": actor_contract(original), "phase_frequency_hz": task.phase_hz,
        "actor_period_s": POLICY_DT, "physical_period_s": PHYSICS_DT, "physics_substeps": SUBSTEPS,
        "run_speed_cap_m_s": getattr(task, "run_speed_cap", None) if args.skill == "run" else None,
        "native_source": {mass: source_identity(mass) for mass in ("light", "heavy")},
        "scene_sha256": getattr(world, "scene_sha", None), "cases": getattr(world, "cases", None),
        "nconmax": args.nconmax, "njmax": args.njmax,
        "rsl_rl": RSL_VERSION, "torch": torch.__version__, "ppo": ppo, "mirror_loss_coefficient": 1.,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "actor_normalization": "frozen; inherited from source", "critic_normalization": "running",
        "exploration": {"raw_global_min_std": MIN_STD, "raw_leg_max_std": MAX_STD,
                        "leg_target_std_rad": args.leg_std_rad, "initial_max_raw_increase": .10,
                        "upper_raw_max_std": OLD_MAX_STD, "zero_scale_std": "frozen inherited value"},
        "code_sha256": {path.name: digest(path) for path in sorted(files)},
    })


def initialize_actor(ppo, identity, task, path):
    """Accept only the pinned CPU walking actor or a published compatible fast walk."""
    path = path.resolve(strict=True)
    file_sha = digest(path)
    if file_sha != Q1300_SHA256:
        manifest = path.with_name(path.name.replace("update_", "policy_", 1)).with_suffix(".json")
        publication = read_publication(manifest)
        if publication is None or publication[1] != path:
            raise ValueError("Initial fast walking checkpoint requires its verified policy_NNNNN.json")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if digest(path) != file_sha:
        raise ValueError("Initial actor checkpoint changed during validation")
    prior = json_values(saved["identity"])
    for key in ("native_source", "actor_contract", "actor_observation_count", "actor_period_s",
                "physical_period_s", "rsl_rl"):
        if prior[key] != identity[key]:
            raise ValueError(f"Incompatible source actor contract field {key}")
    is_fast_walk = prior.get("schema") == SCHEMA and prior.get("skill") == "walk"
    is_cpu_walk = file_sha == Q1300_SHA256 and prior.get("comparison") == "V0.2 walking core on R3 native physics"
    if saved["update"] < 1 or prior["phase_frequency_hz"] != 1.2 or not (is_fast_walk or is_cpu_walk):
        raise ValueError("Initial weights must come from a completed compatible R3 walk update")
    actor = saved["ppo"]["actor_state_dict"]
    if any(not bool(value.isfinite().all()) for value in actor.values()):
        raise ValueError("Initial actor contains nonfinite values")
    ppo.load(saved["ppo"], {"actor": True}, strict=True)
    log_std = ppo.actor.distribution.log_std_param
    initial_upper = OLD_MAX_STD if is_cpu_walk else MAX_STD
    with torch.no_grad():
        inherited = log_std.exp().clamp(MIN_STD, initial_upper)
        scale = task.direct_action.scale * task.direct_action.action_gain
        leg = (torch.arange(N_JOINTS, device=task.dev) >= 6) & (scale > 0)
        preferred = (identity["exploration"]["leg_target_std_rad"] / scale.clamp_min(1e-8))
        widened = inherited.maximum(preferred.minimum(inherited + .10)).clamp(max=MAX_STD)
        initial = torch.where(leg, widened, inherited)
        log_std.copy_(initial.log())
    return {"checkpoint": str(path), "sha256": file_sha, "walk_update": saved["update"],
            "walk_control_steps": saved["update"] * prior["transitions_per_update"],
            "inherited_raw_std": inherited.tolist(), "initialized_raw_std": initial.tolist(),
            "initialized_unclipped_target_std_rad": (initial * scale).tolist(),
            "loaded": ["actor mean", "actor observation normalizer", "actor exploration scale"],
            "critic_and_optimizer": "fresh"}


def constrain_exploration(ppo, task):
    """Enforce per-axis bounds at every optimizer step, including quiet joints."""
    parameter = ppo.actor.distribution.log_std_param
    zero_scale = task.direct_action.scale == 0
    is_leg = torch.arange(N_JOINTS, device=task.dev) >= 6
    fixed = parameter.detach().clone()
    cap = torch.where(is_leg, math.log(MAX_STD), math.log(OLD_MAX_STD))

    @torch.no_grad()
    def bound(_optimizer=None, _args=None, _kwargs=None):
        constrained = parameter.clamp_min(math.log(MIN_STD)).minimum(cap)
        parameter.copy_(torch.where(zero_scale, fixed, constrained))

    bound()
    ppo.optimizer.register_step_post_hook(bound)


def random_state(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_random(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def fsync(path):
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def read_publication(path, *, checkpoint_only=False):
    """A numbered receipt is committed only after the checksummed files exist."""
    try:
        manifest = json.loads(path.read_text())
        if manifest["schema"] != SCHEMA:
            return None
        if any(Path(manifest[key]).name != manifest[key] for key in ("checkpoint", "actor") if key in manifest):
            return None
        checkpoint = (path.parent / manifest["checkpoint"]).resolve(strict=True)
        if digest(checkpoint) != manifest["checkpoint_sha256"]:
            return None
        if not checkpoint_only and "actor" in manifest and digest(path.parent / manifest["actor"]) != manifest["actor_sha256"]:
            return None
        return manifest, checkpoint
    except (OSError, KeyError, TypeError, ValueError):
        return None


def resume_checkpoint(output, requested):
    receipts = list(output.glob("policy_[0-9]*.json")) + list(output.glob("recovery_[0-9]*.json"))
    def update_number(path):
        suffix = path.stem.rsplit("_", 1)[-1]
        return (int(suffix) if suffix.isdecimal() else -1, path.stem.startswith("policy_"))

    current = None
    for receipt in sorted(receipts, key=update_number, reverse=True):
        current = read_publication(receipt, checkpoint_only=True)
        if current is not None:
            break
    if requested == "auto":
        if current is None:
            raise ValueError("No verified training publication or recovery checkpoint in the output")
        path = current[1]
    else:
        path = Path(requested).resolve(strict=True)
        prefix = "recovery_" if path.name.startswith("recovery_") else "policy_"
        receipt = path.with_name(prefix + path.stem.rsplit("_", 1)[-1] + ".json")
        verified = read_publication(receipt, checkpoint_only=True)
        if receipt.is_file() and (verified is None or verified[1] != path):
            raise ValueError(f"Resume checkpoint does not match its publication {receipt}")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["identity"].get("schema") != SCHEMA or saved["update"] < 1:
        raise ValueError("Use --init-checkpoint to import a different training line")
    if current and current[0]["checkpoint_update"] > saved["update"]:
        raise ValueError("The output contains a newer valid update. Use that update or a new output directory.")
    return saved


def repair_journal(output, saved):
    """Retain rows through the recovered checkpoint and remove a torn write."""
    path = output / "training.jsonl"
    rows = []
    if path.is_file():
        with path.open("rb") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    update = row["update"]
                    if not line.endswith(b"\n") or update > saved["update"] or (rows and update != rows[-1]["update"] + 1):
                        break
                    rows.append(row)
                except (KeyError, TypeError, ValueError):
                    break
    if not rows or rows[-1]["update"] < saved["update"]:
        rows.append(saved["row"])
    with NamedTemporaryFile(mode="w", dir=output, prefix=".training.", encoding="utf-8", delete=False) as handle:
        staging = Path(handle.name)
        try:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            staging.replace(path)
            fsync_directory(output)
        finally:
            staging.unlink(missing_ok=True)


def append_journal(output, row):
    line = json.dumps(row, allow_nan=False)
    with (output / "training.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(line, flush=True)


def publish(output, checkpoint, task, ppo, *, recovery=None):
    ident = checkpoint["identity"]
    update = checkpoint["update"]
    suffix = f"{update:05d}"
    actor_path = output / f"actor_{suffix}.onnx"
    checkpoint_path = output / f"update_{suffix}.pt"
    receipt = output / f"policy_{suffix}.json"
    if recovery:
        checkpoint_path = output / f"recovery_{suffix}.pt"
        receipt = output / f"recovery_{suffix}.json"
    if receipt.is_file() and read_publication(receipt):
        raise FileExistsError(f"Publication already committed at {receipt}")
    public = {**ident, "initial_actor": checkpoint["initial_actor"], "checkpoint_update": update,
              "training_control_steps": update * ident["transitions_per_update"],
              "checkpoint": checkpoint_path.name, "scope": "training candidate",
              "course_progress": checkpoint["row"]["course_progress"]}
    if recovery:
        public.update(scope="learner recovery", recovery_reason=recovery)
    else:
        # Export must not move the training RNG relative to save/resume.
        with torch.random.fork_rng(devices=[task.dev.index] if task.dev.type == "cuda" else []):
            parity = walk.export(task, ppo, actor_path)
        fsync(actor_path)
        public.update(actor=actor_path.name, actor_sha256=digest(actor_path), parity_rad=parity,
                      input={"name": "obs", "size": walk.ACTOR_DIM, "dtype": "float32", "tail": PHASE_TAIL},
                      output={"name": "targets", "shape": [N_JOINTS], "unit": "absolute radians"},
                      deployment_clock={"initial_phase_rad": 0., "frequency_hz": task.phase_hz,
                                        "advance_once_per_control_including_idle": True},
                      evaluator={"walk": "walk_full_qualification", "run": "v02_run_eval"}[task.skill])
    atomic_save(checkpoint, checkpoint_path)
    fsync_directory(output)
    write_json(receipt, {**public, "checkpoint_sha256": digest(checkpoint_path)})
    fsync_directory(output)
    print(json.dumps({"checkpoint_update": update, "publication": str(receipt), "scope": public["scope"]}), flush=True)
    return checkpoint_path


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def device_memory(device):
    if device.type != "cuda":
        return None
    free, total = torch.cuda.mem_get_info(device)
    return {"torch_allocated_bytes": torch.cuda.memory_allocated(device),
            "torch_reserved_bytes": torch.cuda.memory_reserved(device),
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "device_used_bytes": total - free, "device_total_bytes": total}


@torch.no_grad()
def collect(ppo, task, args, obs):
    raw_clips, bound_clips, physical_noise, telemetry = [], [], [], []
    mapper = task.direct_action
    default_enabled = mapper.scale != 0
    for _ in range(args.horizon):
        actions = ppo.act(obs)
        mu = ppo.actor.output_distribution_params[0]
        actor_obs = obs["actor"]
        beak_requested = actor_obs[:, OBS_DIM - COMMAND_DIM + BEAK_COMMAND] != 0.
        enabled = default_enabled.expand_as(actions).clone()
        enabled[:, BEAK_AXIS] = beak_requested
        raw_clips.append(((actions.abs() > 1.) & enabled).sum(0))
        clamped = actions.clamp(-1., 1.)
        affine = mapper.center + mapper.scale * clamped
        affine[:, BEAK_AXIS] = .40 * clamped[:, BEAK_AXIS]
        bound_clips.append((((affine < mapper.lower) | (affine > mapper.upper)) & enabled).sum(0))
        issued_difference = task.action_model(actions, actor_obs) - task.action_model(mu, actor_obs)
        physical_noise.append(issued_difference.square().sum(0))
        obs, terminal, reward, done, timeout, stats = task.step(actions)
        terminal_value = ppo.critic(terminal).squeeze(-1)
        timeout_value = torch.where(timeout, terminal_value, 0.)
        ppo.process_env_step(obs, reward + ppo.gamma * timeout_value, done, {})
        scalars = [torch.as_tensor(value, device=task.dev) for value in stats.values()]
        telemetry.append(torch.stack([*scalars, reward.sum(), done.sum(), timeout.sum()]))
    ppo.compute_returns(obs)
    batch = torch.stack(telemetry)
    names = [*stats, "reward_actual_sum", "episode_ends", "episode_timeouts"]
    totals, minimums, maximums = torch.stack((batch.sum(0), batch.amin(0), batch.amax(0))).cpu().tolist()
    metrics = {name: maximums[i] if name.endswith("_max") else minimums[i] if name.endswith("_min")
               else totals[i] for i, name in enumerate(names)}
    transitions = args.horizon * task.world.num_envs
    action_metrics = {
        "raw_clip_fraction_by_joint": (torch.stack(raw_clips).sum(0) / transitions).tolist(),
        "command_bound_clip_fraction_by_joint": (torch.stack(bound_clips).sum(0) / transitions).tolist(),
        "measured_issued_noise_rms_rad_by_joint": (torch.stack(physical_noise).sum(0) / transitions).sqrt().tolist(),
    }
    return obs, metrics, action_metrics


@torch.no_grad()
def kl_sample(ppo):
    storage = ppo.storage
    obs = storage.observations.flatten(0, 1)
    stride = max(1, len(obs) // 2048)
    sampled = obs[::stride]
    old = tuple(x.flatten(0, 1)[::stride] for x in storage.distribution_params)
    return sampled, old


@torch.no_grad()
def kl_measure(ppo, sample):
    sampled, old = sample
    new_mean = ppo.actor(sampled)
    distribution = ppo.actor.distribution
    distribution.update(new_mean)
    kl = ppo.actor.get_kl_divergence(old, distribution.params)
    return {"mean": float(kl.mean()), "p95": float(torch.quantile(kl, .95)), "sample_count": kl.numel()}


def snapshot(identity, source, update, task, ppo, row):
    return {"identity": identity, "initial_actor": source, "update": update,
            "task": task.snapshot(), "ppo": deepcopy(ppo.save()), "lr": ppo.learning_rate,
            "rng": random_state(task.dev), "row": row.copy()}


@torch.no_grad()
def validate_optimizer(ppo):
    tensors = [*ppo.actor.parameters(), *ppo.critic.parameters()]
    tensors.extend(value for state in ppo.optimizer.state.values() for value in state.values()
                   if isinstance(value, torch.Tensor) and value.ndim and value.is_floating_point())
    if not bool(torch.stack(torch._foreach_norm(tensors, float("inf"))).isfinite().all()):
        raise RuntimeError("PPO update produced nonfinite model or optimizer state")


def train(args, task_factory, stop_requested=lambda: False):
    if version("rsl-rl-lib") != RSL_VERSION:
        raise RuntimeError(f"RSL-RL {RSL_VERSION} required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = output / CONFIG
    with (output / ".fast_train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = resume_checkpoint(output, args.resume) if args.resume else None
        if not config.is_file():
            existing_artifacts = any(path.exists() for path in (config, output / "training.jsonl", output / "policy.json"))
            existing_artifacts |= any(next(output.glob(pattern), None) is not None
                                      for pattern in ("update_*.pt", "actor_*.onnx", "policy_*.json", "recovery_*.pt"))
            if existing_artifacts:
                raise FileExistsError("Use a fresh output directory or resume the existing fast training")
        elif not saved:
            receipts = [*output.glob("policy_*.json"), *output.glob("recovery_*.json")]
            if (output / "training.jsonl").exists() or any(read_publication(path, checkpoint_only=True) for path in receipts):
                raise FileExistsError("Resume the existing fast training to retain its completed updates")
        previous = saved["update"] if saved else 0
        if args.updates <= previous:
            raise ValueError("--updates must be above the resumed absolute update number")
        if args.schedule_updates is None:
            args.schedule_updates = saved["identity"]["schedule_updates"] if saved else 200
        if args.lr is None:
            args.lr = saved["identity"]["ppo"]["learning_rate"] if saved else (WALK_LR if args.skill == "walk" else RUN_LR)
        if args.kl_target is None:
            args.kl_target = saved["identity"]["ppo"]["desired_kl"] if saved else PPO_PARAMETERS["desired_kl"]
        if args.leg_std_rad is None:
            args.leg_std_rad = saved["identity"]["exploration"]["leg_target_std_rad"] if saved else .040
        if args.matmul_precision is None:
            args.matmul_precision = saved["identity"]["matmul_precision"] if saved else "high"
        torch.set_num_threads(1)
        random.seed(args.seed)
        np.random.seed(args.seed % 2**32)
        torch.manual_seed(args.seed)
        task = task_factory(args)
        try:
            return train_stage(args, task, config, saved, stop_requested)
        finally:
            close = getattr(task.world, "close", None)
            if close:
                close()


def train_stage(args, task, config, saved, stop_requested):
    output = config.parent
    device = task.dev
    torch.set_float32_matmul_precision(args.matmul_precision if device.type == "cuda" else "highest")
    identity = identity_for(args, task)
    args.sigma, args.sigma_min, args.sigma_max = OLD_MAX_STD, MIN_STD, MAX_STD
    ppo = walk.build(task, args, args.horizon)
    ppo.desired_kl = args.kl_target
    if args.skill == "run":
        ppo.entropy_coef = RUN_ENTROPY
    previous, elapsed = 0, 0.
    if saved:
        if identity != saved["identity"]:
            changed = [key for key, value in identity.items() if value != saved["identity"].get(key)]
            raise ValueError(f"Same-stage configuration changed on resume: {', '.join(changed)}")
        task.restore(saved["task"])
        ppo.load(saved["ppo"], load_cfg=None, strict=True)
        ppo.learning_rate = saved["lr"]
        restore_random(saved["rng"], device)
        source = saved["initial_actor"]
        previous, elapsed = saved["update"], saved["row"]["training_seconds"]
    else:
        source = initialize_actor(ppo, identity, task, args.init_checkpoint or Q1300)
    constrain_exploration(ppo, task)
    ppo.train_mode()
    ppo.actor.obs_normalizer.eval()
    metadata = {"identity": identity, "initial_actor": source}
    if config.is_file():
        if json.loads(config.read_text()) != metadata:
            raise ValueError("Output directory belongs to a different training stage")
    else:
        write_json(config, metadata)
        fsync_directory(output)
    if saved:
        repair_journal(output, saved)
    start = perf_counter()
    last_good = saved
    last_published = previous
    checkpoint_path = None
    transitions = identity["transitions_per_update"]
    try:
        for update in range(previous + 1, args.updates + 1):
            progress = min(1., (update - 1) / max(1, args.schedule_updates - 1))
            task.set_progress(progress)
            obs = task.observe()
            sync(device)
            step_start = perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            obs, metrics, action_metrics = collect(ppo, task, args, obs)
            sync(device)
            collected = perf_counter()
            sample = kl_sample(ppo)
            losses = ppo.update()
            kl = kl_measure(ppo, sample)
            validate_optimizer(ppo)
            sigma = ppo.actor.distribution.log_std_param.detach().exp()
            sync(device)
            optimized = perf_counter()
            row = {
                "update": update, "transitions": update * transitions, "control_steps": update * transitions,
                "course_progress": progress, "collection_seconds": collected - step_start,
                "optimization_seconds": optimized - collected,
                "control_steps_per_second": transitions / (optimized - step_start),
                "training_seconds": elapsed + optimized - start, "learning_rate": ppo.learning_rate,
                "mean_reward": metrics["reward_actual_sum"] / transitions, "task_metrics": metrics,
                "mode_occupancy": {"velocity_fraction": metrics["active_ticks"] / transitions,
                                   "stand_fraction": 1. - metrics["active_ticks"] / transitions},
                "command_coverage": {key.removeprefix("bucket_").removesuffix("_ticks"): value / transitions
                                     for key, value in metrics.items()
                                     if key.startswith("bucket_") and key.endswith("_ticks")
                                     and not key.endswith("_healthy_ticks")},
                "kl_old_to_new": kl, "device_memory": device_memory(device),
                "exploration": {**action_metrics, "raw_std_by_joint": sigma.tolist(),
                                "unclipped_target_std_rad_by_joint":
                                    (sigma * task.direct_action.scale * task.direct_action.action_gain).tolist()},
                "losses": losses,
            }
            row["cumulative_control_steps_per_second"] = row["control_steps"] / row["training_seconds"]
            json.dumps(row, allow_nan=False)
            last_good = snapshot(identity, source, update, task, ppo, row)
            ending = stop_requested()
            if update in (1, 5, args.updates) or update % 25 == 0 or ending:
                checkpoint_path = publish(output, last_good, task, ppo)
                last_published = update
            completed = perf_counter()
            row["full_iteration_seconds"] = completed - step_start
            row["full_iteration_control_steps_per_second"] = transitions / row["full_iteration_seconds"]
            append_journal(output, row)
            if ending:
                break
    except BaseException as error:
        if last_good is not None and last_good["update"] > last_published:
            try:
                publish(output, last_good, task, ppo, recovery=f"{type(error).__name__}: {error}")
            except Exception as recovery_error:
                error.add_note(f"Recovery write failed: {recovery_error}")
        raise
    return checkpoint_path


def gpu_task(args):
    from .fast_world import FastWorld
    from .fast_task import FastVelocityTask

    world = FastWorld(args.worlds, device="cuda:0", grouped=args.grouped,
                      nconmax=args.nconmax, njmax=args.njmax)
    try:
        return FastVelocityTask(world, skill=args.skill, seed=args.seed)
    except BaseException:
        close = getattr(world, "close", None)
        if close:
            close()
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", required=True, choices=("walk", "run"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--updates", required=True, type=int, help="Absolute update to finish this invocation")
    parser.add_argument("--schedule-updates", type=int, help="Stage course duration, independent of --updates")
    parser.add_argument("--seed", type=int, default=17)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init-checkpoint", type=Path)
    source.add_argument("--resume", nargs="?", const="auto", metavar="CHECKPOINT")
    parser.add_argument("--grouped", action="store_true")
    parser.add_argument("--nconmax", type=int, default=64)
    parser.add_argument("--njmax", type=int, default=320)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--kl-target", type=float)
    parser.add_argument("--leg-std-rad", type=float, help="Warm-start single-control leg target exploration")
    parser.add_argument("--matmul-precision", choices=("high", "highest"))
    args = parser.parse_args(argv)
    if args.worlds < 4 or args.worlds % 4 or min(args.horizon, args.updates, args.nconmax, args.njmax) < 1:
        parser.error("Use a positive multiple of four worlds and positive rollout, update and solver sizes")
    if args.schedule_updates is not None and args.schedule_updates < 2:
        parser.error("--schedule-updates must be at least 2")
    if args.skill == "run" and not (args.init_checkpoint or args.resume):
        parser.error("Pass a walking update via --init-checkpoint or a same-stage --resume checkpoint")
    for name in ("lr", "kl_target", "leg_std_rad"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0.):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    return args


def main():
    args = parse_args()
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    train(args, gpu_task, stop_requested=lambda: stopping)


if __name__ == "__main__":
    main()
