"""Diagnose the BC-to-PPO observation-statistics change on native CPU worlds."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from .cpu import CPUVectorWorld
from .learn import Config, Task, build_ppo, clone_teacher, teacher_data
from .plant import OUTPUT, write_json
from .policy import COMMAND_NAMES, OBS_DIM, export_actor
from .squat_teacher_bank import simulate


def obs_batch(data):
    return TensorDict({"actor": data}, batch_size=[len(data)])


def export_and_replay(ppo, task, label, directory, anchors, teacher_directory):
    actor_path = directory / f"{label}.onnx"
    error = export_actor(ppo.actor, task.actions, actor_path, anchors)
    native = simulate((teacher_directory, None, "light", False, 17, 0., 0., 0., 0, actor_path, 0.))
    return {"onnx_torch_max_abs_rad": error, "native": native, "actor": str(actor_path)}


def describe(fixed, live, data, device_actions):
    normalized_fixed = fixed.obs_normalizer(data)
    normalized_live = live.obs_normalizer(data)
    raw_fixed = fixed(obs_batch(data))
    raw_live = live(obs_batch(data))
    target_fixed = device_actions(raw_fixed)
    target_live = device_actions(raw_live)
    distribution = live.distribution
    std = distribution.log_std_param.clamp(*distribution.log_std_range).exp()
    kl = 0.5 * ((raw_live - raw_fixed) / std).square().sum(1)
    delta = (target_live - target_fixed).abs()
    stats = (live.obs_normalizer.mean - fixed.obs_normalizer.mean).abs()
    std_delta = (live.obs_normalizer.std - fixed.obs_normalizer.std).abs()
    return {
        "count": int(live.obs_normalizer.count),
        "max_native_absolute_rad": float(delta[0].max()),
        "max_anchor_target_delta_rad": float(delta.max()),
        "rms_anchor_target_delta_rad": float(delta.square().mean().sqrt()),
        "kl_same_weights_native_anchor": float(kl[0]),
        "kl_same_weights_mean_anchors": float(kl.mean()),
        "kl_same_weights_max_anchor": float(kl.max()),
        "normalized_anchor_rms": float((normalized_live - normalized_fixed).square().mean().sqrt()),
        "statistics_max_mean_change": float(stats.max()),
        "statistics_max_std_change": float(std_delta.max()),
        "native_target_before_rad": target_fixed[0].tolist(),
        "native_target_after_rad": target_live[0].tolist(),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=OUTPUT / "squat_teacher")
    parser.add_argument("--output", type=Path, default=OUTPUT / "normalization_probe")
    parser.add_argument("--eps", type=float, nargs="+", default=[.01, .03, .06, .10])
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--effective-worlds", type=int, default=1024)
    parser.add_argument("--ticks", type=int, default=24)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.worlds < 4 or args.worlds % 4 or args.effective_worlds < args.worlds or args.effective_worlds % args.worlds:
        parser.error("Use a world count divisible by four and an effective count divisible by worlds")
    if args.ticks < 1:
        parser.error("Use at least one physical rollout tick")
    if any(not np.isfinite(eps) or eps <= 0 for eps in args.eps):
        parser.error("Normalization epsilon must be finite and positive")
    args.output.mkdir(parents=True, exist_ok=True)
    teachers = sorted(args.teacher.glob("*.npz"))
    cases = [(mass, hot) for mass in ("light", "heavy") for hot in (False, True)
             for _ in range(args.worlds // 4)]
    world = CPUVectorWorld(args.worlds, "cpu", cases, workers=4)
    try:
        config = Config(curriculum="squat", transitions=24_576, seed=args.seed)
        trials = []
        for eps in args.eps:
            torch.manual_seed(args.seed)
            task = Task(world, "squat")
            task.initialize(args.seed)
            ppo = build_ppo(task, config, bc=True)
            ppo.actor.obs_normalizer.eps = eps
            bc = clone_teacher(ppo, task, teachers, 40)
            fixed = deepcopy(ppo.actor)
            live = ppo.actor
            anchors_teacher, _ = teacher_data(teachers[-1], task)
            anchors_trial = task.observe()["actor"][:1]
            anchors_stand = anchors_trial.clone()
            anchors_stand[:, -len(COMMAND_NAMES):] = 0.
            anchors_stand[:, -len(COMMAND_NAMES)] = 1.
            anchors = torch.cat((anchors_stand, anchors_trial, anchors_teacher[::60]))
            assert anchors.shape[1] == OBS_DIM
            start_count = int(live.obs_normalizer.count)
            checkpoints = {}
            total_done = 0
            label = f"eps_{eps:g}"
            obs_at_action, means_at_action = [], []
            with torch.no_grad():
                obs = task.observe()
                for tick in range(1, args.ticks + 1):
                    actions = live(obs, stochastic_output=True)
                    obs_at_action.append(obs["actor"].clone())
                    means_at_action.append(live.output_mean.clone())
                    obs, _, _, done, _ = task.step(actions)
                    total_done += int(done.sum())
                    # Reweight this shared physical exposure to the 1024-row
                    # rollout used by R1. This leaves means and variances unchanged.
                    replicated = obs["actor"].repeat(args.effective_worlds // args.worlds, 1)
                    live.update_normalization(obs_batch(replicated))
                    if tick in (1, 2, 4, 8, 16, args.ticks):
                        checkpoints[tick] = describe(fixed, live, anchors, task.actions)
                logged_obs = obs_batch(torch.cat(obs_at_action))
                logged_means = torch.cat(means_at_action)
                final_means = live(logged_obs)
                std = live.distribution.log_std_param.clamp(*live.distribution.log_std_range).exp()
                kl_at_update = 0.5 * ((final_means - logged_means) / std).square().sum(1)
                kl_at_update = kl_at_update.reshape(args.ticks, args.worlds)
                for source, candidate in zip(fixed.parameters(), live.parameters(), strict=True):
                    torch.testing.assert_close(source, candidate, atol=0, rtol=0)
                drifted = export_and_replay(ppo, task, label + "_drifted", args.output, anchors, args.teacher)
                ppo.actor = fixed
                frozen = export_and_replay(ppo, task, label + "_frozen", args.output, anchors, args.teacher)
            result = {
                "eps": eps, "initial_bc": bc, "start_stat_count": start_count,
                "resets_during_actual_cpu_exposure": total_done,
                "gradient_updates": 0, "shared_anchor_drift": checkpoints,
                "kl_of_final_normalization_against_recorded_means": {
                    "all_steps_mean": float(kl_at_update.mean()),
                    "first_step_mean": float(kl_at_update[0].mean()),
                    "last_step_mean": float(kl_at_update[-1].mean()),
                    "fraction_above_twice_target_kl": float((kl_at_update > .02).float().mean()),
                },
                "native_frozen": frozen, "native_drifted": drifted,
                "joint_names": world.spec.names,
            }
            trials.append(result)
            print(label, bc["target_rmse_degrees"], checkpoints[1]["max_native_absolute_rad"],
                  checkpoints[args.ticks]["max_native_absolute_rad"],
                  frozen["native"]["hold_substeps"], drifted["native"]["hold_substeps"], flush=True)
            write_json(args.output / "report.json", {
                "worlds": args.worlds, "effective_worlds": args.effective_worlds,
                "ticks": args.ticks, "seed": args.seed, "trials": trials,
                "method": "Exact native CPU exposure with repeated rows for R1 moment weights",
            })
    finally:
        world.close()


if __name__ == "__main__":
    main()
