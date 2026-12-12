"""Train direct R3 locomotion with native CPU physics and the 264-value actor ABI."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch import nn

from . import cpu, policy, terrain
from .direct_post_step import PostStepStarts
from .direct_initial_mean import actor_contract, load_initial_mean
from .gait_rhythm_train import PPO_PARAMETERS, ExportedRhythmActor, checked_device
from .learn import RSL_VERSION, atomic_save, initialize_scratch_normalizer
from .plant import NativeWorld, PHYSICS_DT, POLICY_DT, digest, source_identity, write_json
from .policy import COMMAND_NAMES, N_JOINTS, OBS_DIM
from .qualification import Actor as QualificationActor, Phase, command, onnx_session

TRANSITIONS = 24_576
INTERVAL = 25
CORNERS = tuple((mass, hot) for mass in ("light", "heavy") for hot in (False, True))


def cases_for(worlds):
    if worlds < 4 or worlds % 4:
        raise ValueError("World count must provide all four mass and temperature corners")
    result = []
    size = worlds // 4
    for index, (mass, hot) in enumerate(CORNERS):
        for local in range(size):
            rough = local % 2 == 1
            if size % 2 and local == size - 1:
                rough = index in (1, 2)
            level = ("mild", "moderate")[(index + local // 2) % 2]
            scene = f"train-{level}-{index}" if rough else "flat"
            result.append((mass, hot, scene))
    return result


def make_ppo(task, device, worlds, rollout, sigma, lr=None, sigma_min=.035, sigma_max=.10):
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage

    obs = task.observe()
    if obs["actor"].shape != (worlds, OBS_DIM) or obs["actor"].dtype != torch.float32:
        raise ValueError("Direct actor must expose the fixed 264-float32 observation ABI")
    groups = {"actor": ["actor"], "critic": ["actor", "privileged"]}
    config = dict(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True)
    actor = MLPModel(
        obs, groups, "actor", N_JOINTS, **config,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": sigma,
                          "std_type": "log", "std_range": (sigma_min, sigma_max)},
    )
    critic = MLPModel(obs, groups, "critic", 1, **config)
    tail = [layer for layer in actor.mlp.modules() if isinstance(layer, nn.Linear)][-1]
    nn.init.zeros_(tail.weight)
    nn.init.zeros_(tail.bias)
    initialize_scratch_normalizer(actor)
    storage = RolloutStorage("rl", worlds, rollout, obs, (N_JOINTS,), str(device))
    parameters = PPO_PARAMETERS if lr is None else {**PPO_PARAMETERS, "learning_rate": lr}
    return PPO(actor, critic, storage, device=str(device), **parameters)


def validate_normalizer(actor):
    normalizer = actor.obs_normalizer
    tensors = [getattr(normalizer, field) for field in ("_mean", "_std", "_var")]
    if (normalizer.training or int(normalizer.count) != 0
        or any(t.shape != (1, OBS_DIM) or not bool(t.isfinite().all()) for t in tensors)
        or not bool((normalizer._std > 0).all())):
        raise ValueError("The deployment actor requires its frozen physical observation transform")
    torch.testing.assert_close(normalizer._var, normalizer._std.square(), rtol=1e-6, atol=1e-7)


@torch.no_grad()
def export(task, ppo, destination, stage):
    import onnx

    validate_normalizer(ppo.actor)
    model = ExportedRhythmActor(ppo.actor, task.action_model).cpu().eval()
    sample = task.observe()["actor"][:8].detach().cpu()
    with NamedTemporaryFile(dir=destination.parent, suffix=".onnx", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.onnx.export(
            model, sample, str(temporary), input_names=["obs"], output_names=["targets"],
            dynamic_axes={"obs": {0: "batch"}, "targets": {0: "batch"}}, opset_version=17, dynamo=False,
        )
        onnx.checker.check_model(str(temporary))
        sha = digest(temporary)
        session = onnx_session(temporary, sha)
        world = NativeWorld("light", False)
        lo, hi = world.spec.command_ranges.T

        def compare(inputs, actual):
            expected = model(inputs).numpy()
            if (actual.shape != expected.shape or actual.shape[-1] != N_JOINTS
                or not np.isfinite(actual).all() or np.any(actual < lo - 1e-7) or np.any(actual > hi + 1e-7)):
                raise ValueError("Exported actor violated the absolute command contract")
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)
            return float(np.abs(actual - expected).max())

        singleton = compare(sample[:1], session.run(["targets"], {"obs": sample[:1].numpy()})[0])
        probe = torch.cat((sample, sample[:1]))
        batch_error = compare(probe, session.run(["targets"], {"obs": probe.numpy()})[0])
        qualifier = QualificationActor(world, temporary, sha)
        velocities = {"forward": (.18, 0., 0.), "omni": (.16, -.1, .3), "run": (.50, 0., 0.)}
        phases = [Phase("stand", .04), Phase("motion", .08, velocities[stage], "velocity"),
                  Phase("stop", .04)]
        sequence_error = 0.
        for i, descriptor in enumerate(phases):
            for tick in range(round(descriptor.duration / POLICY_DT)):
                cmd = command(descriptor, tick * POLICY_DT)
                actual = qualifier(cmd)
                sample_next = np.concatenate((qualifier.history.ravel(), cmd))[None]
                sequence_error = max(sequence_error, compare(torch.from_numpy(sample_next), actual[None]))
                world.step(actual)
        tail = [layer for layer in ppo.actor.mlp.modules() if isinstance(layer, nn.Linear)][-1]
        result = {
            "singleton_error_rad": singleton, "multi_batch_error_rad": batch_error,
            "qualification_sequence_error_rad": sequence_error,
            "qualification_sequence_ticks": sum(round(p.duration / POLICY_DT) for p in phases),
            "max_abs_actor_tail_weight": float(tail.weight.detach().abs().max()),
        }
        temporary.replace(destination)
        return result
    finally:
        temporary.unlink(missing_ok=True)


def identity_for(args, world, task_module, transitions, post_step_starts=None, initial_actor=False):
    paths = [__file__, task_module.__file__, cpu.__file__, policy.__file__, terrain.__file__,
             Path(__file__).with_name("gait_exact_sensor.py"), Path(__file__).with_name("learn.py")]
    if getattr(args, "support_progress", False):
        paths.append(Path(__file__).with_name("support_progress.py"))
    if post_step_starts is not None:
        paths.append(Path(__file__).with_name("direct_post_step.py"))
    if initial_actor:
        paths.append(Path(__file__).with_name("direct_initial_mean.py"))
    identity = {
        "stage": args.stage, "workers": args.workers, "seed": args.seed,
        "sigma": args.sigma, "sigma_min": args.sigma_min, "sigma_max": args.sigma_max,
        "knee_bend": args.knee_bend, "official_start_fraction": args.official_start_fraction,
        "motion_only": getattr(args,"motion_only",False),
        "discovery_reward": getattr(args,"discovery_reward",False),
        "support_progress": getattr(args,"support_progress",False),
        "action_gain": args.action_gain, "device": str(world.device), "transitions_per_update": transitions,
        "rsl_rl": RSL_VERSION, "ppo": {**PPO_PARAMETERS, "learning_rate": args.lr}, "cases": world.cases,
        "scene_sha256": world.scene_sha, "physical_period_s": PHYSICS_DT, "actor_period_s": POLICY_DT,
        "native_source": {mass: source_identity(mass) for mass, _ in CORNERS},
        "code_sha256": {Path(path).name: digest(path) for path in paths},
    }
    if post_step_starts is not None:
        identity["post_step_starts"] = post_step_starts.identity
    if getattr(args,"alternating_support",False):
        identity["alternating_support"] = {
            "stance_window_s": .120, "weighted_dominance_s": .020,
            "forward_footprint": "alternating credited sides",
        }
    return identity


def train(args, *, transitions_per_update=TRANSITIONS):
    # Only the isolated test harness uses a nonproduction transition count.
    from . import direct_locomotion

    if version("rsl-rl-lib") != RSL_VERSION:
        raise RuntimeError(f"RSL-RL {RSL_VERSION} required")
    device = checked_device(args.device)
    if transitions_per_update < args.worlds or transitions_per_update % args.worlds or transitions_per_update % 4:
        raise ValueError("The rollout must divide across worlds and four minibatches")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    bank_path = getattr(args, "post_step_starts", None)
    initial_actor_path = getattr(args, "initial_actor_mean", None)
    if initial_actor_path and args.resume:
        raise ValueError("Initial actor mean applies only to a fresh training run")
    cp = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    old_source = cp["identity"].get("initial_actor_mean") if cp else None
    inherited = bool(initial_actor_path or old_source)
    post_step_starts = PostStepStarts(bank_path) if bank_path else None
    cases = cases_for(args.worlds)
    world = cpu.CPUVectorWorld(
        args.worlds, device, cases, workers=args.workers, measure_support=True,
        measure_impact=True, measure_exact=True,
    )
    try:
        task = direct_locomotion.DirectTask(
            world, seed=args.seed, stage=args.stage, action_gain=args.action_gain,
            knee_bend=args.knee_bend, official_start_fraction=args.official_start_fraction,
            motion_only=getattr(args,"motion_only",False),
            discovery_reward=getattr(args,"discovery_reward",False),
            support_progress=getattr(args,"support_progress",False), post_step_starts=post_step_starts,
            support_lock_metrics=inherited, alternating_support=getattr(args,"alternating_support",False),
        )
        rollout = transitions_per_update // args.worlds
        ppo = make_ppo(task, device, args.worlds, rollout, args.sigma, args.lr, args.sigma_min, args.sigma_max)
        identity = identity_for(args, world, direct_locomotion, transitions_per_update, post_step_starts, inherited)
        identity["actor_contract"] = actor_contract(task)
        if initial_actor_path:
            identity["initial_actor_mean"] = load_initial_mean(ppo.actor, initial_actor_path, identity)
            print(json.dumps({"event":"initial_actor_mean", **identity["initial_actor_mean"]}), flush=True)
        elif old_source is not None:
            if old_source["actor_contract"] != identity["actor_contract"]:
                raise ValueError("Resumed actor mean binding differs from the current action contract")
            identity["initial_actor_mean"] = old_source
        old_update, old_seconds = 0, 0.
        if cp:
            if cp["identity"] != identity or not 0 < cp["update"] < args.updates:
                raise ValueError("Resume requires the identical stage, native layout, scripts and a later update")
            task.restore(cp["task"])
            ppo.load(cp["ppo"], load_cfg=None, strict=True)
            ppo.learning_rate = cp["learning_rate"]
            torch.set_rng_state(cp["torch_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(cp["cuda_rng"], device)
            old_update, old_seconds = cp["update"], cp["seconds"]
        ppo.train_mode()
        ppo.actor.obs_normalizer.eval()
        validate_normalizer(ppo.actor)
        obs = task.observe()
        start = perf_counter()
        for update in range(old_update + 1, args.updates + 1):
            totals = None
            with torch.no_grad():
                for _ in range(rollout):
                    action = ppo.act(obs)
                    obs, terminal, reward, done, timeout, stats = task.step(action)
                    bootstrap = ppo.critic(terminal).squeeze(-1)
                    ppo.process_env_step(obs, reward + ppo.gamma * bootstrap * timeout, done, {})
                    if totals is None:
                        totals = {key: torch.zeros((), device=device) for key in stats}
                    if stats.keys() != totals.keys():
                        raise ValueError("Direct task metrics changed during rollout")
                    for key, value in stats.items():
                        totals[key] += torch.as_tensor(value, device=device).sum()
                ppo.compute_returns(obs)
            losses = ppo.update()
            metrics = {key: float(value) for key, value in totals.items()}
            if post_step_starts is not None or getattr(args,"alternating_support",False):
                metrics["support_progress_delta_m"] = (metrics["bank_support_progress_delta_m"] +
                                                       metrics["normal_support_progress_delta_m"])
            sigma = (ppo.actor.distribution.log_std_param.detach().clamp(
                *ppo.actor.distribution.log_std_range).exp().cpu().numpy())
            row = dict(
                event="update", stage=args.stage, update=update, transitions=update * transitions_per_update,
                seconds=old_seconds + perf_counter() - start, learning_rate=ppo.learning_rate,
                mean_reward=metrics.get("reward", 0.) / transitions_per_update,
                safe_moving_ticks=int(metrics["safe_moving_ticks"]),
                learned_sigma_min=float(sigma.min()), learned_sigma_mean=float(sigma.mean()),
                learned_sigma_max=float(sigma.max()),
                learned_sigma_by_joint=dict(zip(world.spec.names, sigma.tolist(), strict=True)),
                **losses, task_metrics=metrics,
            )
            line = json.dumps(row, allow_nan=False)
            print(line, flush=True)
            with (args.output / "training.jsonl").open("a") as stream:
                stream.write(line + "\n")
            if update % INTERVAL == 0 or update == args.updates:
                ckpt = args.output / f"update_{update:05d}.pt"
                atomic_save({
                    "identity": identity, "update": update, "ppo": ppo.save(), "task": task.snapshot(),
                    "learning_rate": ppo.learning_rate, "seconds": row["seconds"],
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                }, ckpt)
                actor = args.output / f"actor_{update:05d}.onnx"
                validation = export(task, ppo, actor, args.stage)
                write_json(args.output / "policy.json", {
                    **identity, "actor": actor.name, "actor_sha256": digest(actor),
                    "checkpoint": ckpt.name, "checkpoint_sha256": digest(ckpt), "checkpoint_update": update,
                    "input": {"name": "obs", "size": OBS_DIM, "command_order": COMMAND_NAMES},
                    "output": {"name": "targets", "absolute_radians": True, "joint_order": world.spec.names},
                    "actor_normalization": "Frozen physical scales embedded in export",
                    "validation": validation, "scope": "Exploratory direct native locomotion",
                })
                print(json.dumps({"event": "checkpoint", "update": update, **validation}), flush=True)
        return ckpt
    finally:
        world.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("forward", "omni", "run"), default="forward")
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--updates", type=int, default=25)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sigma", type=float, default=.075)
    parser.add_argument("--sigma-min", type=float, default=.035)
    parser.add_argument("--sigma-max", type=float, default=.10)
    parser.add_argument("--knee-bend", type=float, default=.12)
    parser.add_argument("--official-start-fraction", type=float, default=.25)
    parser.add_argument("--motion-only", action="store_true", help="Hold the nonzero command for each whole episode, for the command exposure ablation")
    parser.add_argument("--discovery-reward", action="store_true", help="Use signed traction on the fixed forward axis during exploration")
    parser.add_argument("--support-progress", action="store_true",
                        help="Credit fixed-heading motion only within confirmed foot support")
    parser.add_argument("--post-step-starts", type=Path,
                        help="Verified original native post-contact states on flat ground")
    parser.add_argument("--initial-actor-mean", type=Path,
                        help="Initialize only the actor mean from a compatible direct-PPO checkpoint")
    parser.add_argument("--alternating-support", action="store_true",
                        help="Credit alternating forward placements at their first proven loaded footprint")
    parser.add_argument("--action-gain", type=float, default=.55)
    parser.add_argument("--lr", type=float, default=PPO_PARAMETERS["learning_rate"])
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.alternating_support and not args.support_progress:
        parser.error("--alternating-support requires forward motion-only --support-progress")
    if args.initial_actor_mean and (args.resume or not args.support_progress):
        parser.error("--initial-actor-mean requires fresh --support-progress training")
    if args.post_step_starts and not args.support_progress:
        parser.error("--post-step-starts requires --support-progress")
    if args.support_progress and (args.stage != "forward" or not args.motion_only):
        parser.error("--support-progress requires --stage forward --motion-only")
    if args.worlds < 4 or args.worlds % 4 or TRANSITIONS % args.worlds or not 1 <= args.workers <= 8:
        parser.error("Use at least four worlds in balanced groups dividing 24,576, and 1–8 workers")
    if not 1e-6 <= args.sigma_min <= args.sigma <= args.sigma_max or not np.isfinite(args.sigma_max):
        parser.error("Require finite 1e-6 <= sigma-min <= sigma <= sigma-max")
    if (args.updates < 1 or not 0. < args.action_gain <= 1. or not np.isfinite(args.lr) or args.lr <= 0.
        or not np.isfinite(args.knee_bend) or args.knee_bend < 0. or not 0. <= args.official_start_fraction <= 1.):
        parser.error("Require valid updates, learning rate, action gain, knee bend and official-start fraction")
    train(args)


if __name__ == "__main__":
    main()
