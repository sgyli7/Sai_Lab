"""One bounded mixed-rollout attempt at the complete R3 squat cycle."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from .incremental import CASES, float_array
from .plant import NativeWorld, OUTPUT, POLICY_DT, digest, write_json, write_npz
from .policy import HISTORY, observation, student_frame, export_actor
from .squat_depth_probe import continuous_commands
from .squat_delta_probe import TICKS
from .squat_hold_curriculum import source_for
from .squat_rise_dagger import TRAIN_CASES, advance_history, distill, policy_from
from .squat_teacher_bank import first_fault
from .teacher import FoldEvidence, smoothstep


def session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@torch.no_grad()
def replay(key, teacher, actor, baseline, rise, mapping, beta, output, use_ramp, settle, blend):
    mass, thermal = key.split("_")
    world = NativeWorld(mass, thermal == "hot")
    source_path, src = source_for(teacher, key) if beta else (None, None)
    phase = np.arange(TICKS) * POLICY_DT - .8
    if beta and len(src["targets"]) != TICKS:
        raise ValueError("Unexpected quiet teacher command duration")
    if use_ramp:
        requests = continuous_commands(phase)
    else:
        from .teacher import commands
        requests = commands(phase)
    idle = phase < settle
    requests[idle] = 0.0
    requests[idle, 0] = 1.0
    # The source data below are used only to label mixed rollout states.
    # The beta=0 rollout reads neither qref nor target values in its policy.
    qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
    vadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
    previous = world.spec.neutral.copy()
    initial = student_frame(float_array(world.data.qpos[None]), float_array(world.data.qvel[None]),
                            mapping.encode(float_array(previous[None])), qadr, vadr, mapping.neutral)
    history = initial[:, None].repeat(1, HISTORY, 1)
    track = FoldEvidence(world)
    qpos, qvel, drive = [], [], []
    chosen, labels, exact, exact_labels, action_log = [], [], [], [], []
    lo, hi = world.spec.command_ranges.T
    bounds = mapping.delta_limit.numpy()

    def observe(world, before, record):
        track(world, before, record)
        qpos.append(world.data.qpos.copy())
        qvel.append(world.data.qvel.copy())
        drive.append(np.r_[record["actual_joint_torque"], record["thermal"], record["positive_joint_power"]])

    for tick, request in enumerate(requests):
        command = float_array(request[None])
        obs = observation(history, command)
        if phase[tick] < settle:
            action = baseline.run(["targets"], {"obs": obs.numpy()})[0][0]
        elif phase[tick] >= 6.6 - 1e-9:
            action = rise.run(["targets"], {"obs": obs.numpy()})[0][0]
        else:
            if isinstance(actor, torch.nn.Module):
                raw = actor(TensorDict({"actor": obs}, batch_size=[1]))
                predicted = mapping.from_observation(raw, obs)[0].numpy()
            else:
                predicted = actor.run(["targets"], {"obs": obs.numpy()})[0][0]
            action = predicted
            if beta:
                reference = src["targets"][tick]
                q_error = (src["qpos"][tick] - world.data.qpos)[world.spec.qpos_adr]
                v_error = (src["qvel"][tick] - world.data.qvel)[world.spec.qvel_adr]
                desired = reference + np.clip(.35 * (q_error + .025 * v_error), -.012, .012)
                desired = np.clip(previous + np.clip(desired - previous, -bounds, bounds), lo, hi)
                desired[5] = 0.
                fraction = beta * float(smoothstep((phase[tick] - settle) / blend)) if blend else beta
                action = (1.-fraction)*predicted + fraction*desired
                chosen.append(obs[0].numpy().copy())
                labels.append(mapping.encode_delta(float_array(desired), mapping.encode(float_array(previous))).numpy())
                indices = np.arange(tick - 3, tick + 1)
                prior = float_array(src["targets"][indices - 1])
                frames = student_frame(float_array(src["qpos"][indices]), float_array(src["qvel"][indices]),
                                       mapping.encode(prior), qadr, vadr, mapping.neutral)[None]
                exact.append(observation(frames, command)[0].numpy())
                exact_labels.append(mapping.encode_delta(float_array(reference), mapping.encode(prior[-1])).numpy())
        if not (np.isfinite(action).all() and action[5] == 0.):
            raise RuntimeError("Candidate violated the quiet action surface")
        world.step(action, observe)
        previous = action
        action_log.append(action.copy())
        history = advance_history(history, world, previous, mapping, qadr, vadr)

    raw, result = track.summarize(phase, world.steps)
    hold_stop = round((6.6 + .8) / .005)
    hold_fault = first_fault(raw[:hold_stop])
    result.update(case=key, teacher_weight=beta, first_fault=first_fault(raw),
                  descent_held=bool(result["hold_substeps"] == 400 and hold_fault is None
                                    and result["neck_yaw_deg"][0] <= -14.5
                                    and result["neck_yaw_deg"][1] >= 14.5),
                  pre_rise_fault=hold_fault, source_sha256=digest(source_path) if source_path else None)
    arrays = output / f"{key}.npz"
    write_npz(arrays, physics_qpos=qpos, physics_qvel=qvel, physics_audit=drive, targets=action_log,
              command=requests, substeps=raw)
    result["raw_trace"] = str(arrays)
    if beta and result["descent_held"] and key in TRAIN_CASES:
        path = output / f"labels_{key}.npz"
        write_npz(path, obs=chosen, delta=labels, exact=exact, exact_delta=exact_labels)
        result["labels"] = str(path)
        return result, tuple(torch.as_tensor(np.asarray(x), dtype=torch.float32)
                             for x in (chosen, labels, exact, exact_labels))
    return result, None


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stand", type=Path, required=True)
    parser.add_argument("--rise", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=OUTPUT / "squat_quiet_teacher")
    parser.add_argument("--out", type=Path, default=OUTPUT / "squat_cycle_dagger")
    parser.add_argument("--ramp", action="store_true")
    parser.add_argument("--descent", type=Path,
                        help="Score a complete teacher-free actor stack, without loading source traces")
    parser.add_argument("--settle", type=float, default=0.)
    parser.add_argument("--blend", type=float, default=0.)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    args.out.mkdir(parents=True, exist_ok=True)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor, mapping = policy_from(source)
    actor.obs_normalizer.eval()
    stand = session(args.stand)
    rise = session(args.rise)
    report = {"checkpoint_sha256": digest(args.checkpoint), "stand_sha256": digest(args.stand),
              "rise_sha256": digest(args.rise), "ramp": args.ramp, "settle_after_request_s": args.settle,
              "mixed_teacher_blend_s": args.blend, "train_cases": TRAIN_CASES,
              "control_only": "stand idle; trained descent/hold; fixed autonomous seeded-rise candidate",
              "iterations": []}
    if args.descent:
        descent = session(args.descent)
        pure = [replay(key, args.teacher, descent, stand, rise, mapping, 0., args.out, args.ramp,
                       args.settle, 0.)[0] for key in CASES]
        write_json(args.out / "report.json", {**report, "teacher_files_opened": False,
                   "descent_sha256": digest(args.descent), "teacher_zero": pure})
        print("Teacher-free full squat", sum(row["pass"] for row in pure), "/", len(pure), flush=True)
        return
    bank = []
    for beta in (.8, .5, .2):
        stage = args.out / f"teacher_{beta:g}"
        stage.mkdir(exist_ok=True)
        mixed, train = [], []
        for key in CASES:
            row, items = replay(key, args.teacher, actor, stand, rise, mapping, beta, stage, args.ramp, args.settle, args.blend)
            mixed.append(row)
            if items is not None:
                train.append(items)
            print(beta, key, row["hold_substeps"], row["neck_yaw_deg"], row["pass"], row["first_fault"],
                  flush=True)
        record = {"teacher_weight": beta, "mixed": mixed}
        report["iterations"].append(record)
        if len(train) != len(TRAIN_CASES):
            record["stop"] = "A training case lacked a physically valid complete descent and held look"
            write_json(args.out / "report.json", report)
            break
        bank.extend(train)
        sample, count = distill(actor, bank, mapping.delta_limit)
        path = stage / "descent_actor.onnx"
        parity = export_actor(actor, mapping, path, sample)
        weights = stage / "descent_actor.pt"
        labels = sorted(args.out.glob("teacher_*/labels_*.npz"))
        torch.save({
            "ppo": {"actor_state_dict": actor.state_dict()},
            "setup": {key: source["setup"][key] for key in ("contract", "config", "rsl_rl")},
            "provenance": {
                "parent_checkpoint": str(args.checkpoint.resolve()), "parent_sha256": digest(args.checkpoint),
                "onnx_sha256": digest(path), "label_sha256": {str(p): digest(p) for p in labels},
                "epsilon": actor.obs_normalizer.eps, "seed": 17, "epochs": 100, "lr": 1e-4,
            },
        }, weights)
        deployment = session(path)
        pure = stage / "teacher_zero"
        pure.mkdir(exist_ok=True)
        tests = [replay(key, args.teacher, deployment, stand, rise, mapping, 0., pure, args.ramp, args.settle, args.blend)[0]
                 for key in CASES]
        record.update(teacher_zero=tests, descent_sha256=digest(path), descent_actor_state_sha256=digest(weights),
                      onnx_parity_rad=parity,
                      labels_per_group=count)
        write_json(args.out / "report.json", report)
        print("Teacher-zero full squat", sum(t["pass"] for t in tests), "/", len(tests), flush=True)
        if all(t["pass"] for t in tests):
            break


if __name__ == "__main__":
    main()
