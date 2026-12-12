"""Native squat teacher feedback and reproducible reset-bank trials."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .plant import NativeWorld, OUTPUT, POLICY_DT, digest, write_json, write_npz
from .teacher import FoldEvidence


def multiply_quaternions(first, second):
    scalar = first[0] * second[0] - first[1:] @ second[1:]
    vector = first[0] * second[1:] + second[0] * first[1:] + np.cross(first[1:], second[1:])
    return np.r_[scalar, vector]


def perturbed_start(world, seed, amplitude):
    q = world.spec.stand.copy()
    v = np.zeros(world.model.nv)
    if not amplitude:
        return q, v
    rng = np.random.default_rng(seed)
    roll, pitch, yaw = .005 * amplitude * rng.uniform(-1., 1., 3)
    angles = [np.array([np.cos(a / 2), *axis * np.sin(a / 2)])
              for a, axis in zip((roll, pitch, yaw), np.eye(3), strict=True)]
    q[3:7] = multiply_quaternions(angles[2], multiply_quaternions(*angles[:2]))
    q[:2] += .005 * amplitude * rng.uniform(-1., 1., 2)
    lo, hi = world.spec.hard_ranges.T
    joints = world.spec.qpos_adr
    q[joints] = np.clip(q[joints] + .003 * amplitude * rng.uniform(-1., 1., len(joints)), lo, hi)
    v[:6] = .020 * amplitude * rng.uniform(-1., 1., 6)
    v[world.spec.qvel_adr] = .035 * amplitude * rng.uniform(-1., 1., len(joints))
    return q, v


def targets_with_feedback(world, targets, qref, vref, gain, gyro_gain):
    q, v = world.data.qpos, world.data.qvel
    spec = world.spec
    joint_error = qref[spec.qpos_adr] - q[spec.qpos_adr]
    rate_error = vref[spec.qvel_adr] - v[spec.qvel_adr]
    correction = gain * (joint_error + .025 * rate_error)
    # Match torso roll and pitch angular velocity without using any contact
    # decisions. Ankle roll axes agree, and ankle pitch axes are mirrored.
    roll, pitch = gyro_gain * (vref[3:5] - v[3:5])
    correction[[11, 17]] += roll
    correction[[10, 16]] += (-pitch, pitch)
    lower, upper = spec.command_ranges.T
    return np.clip(targets + np.clip(correction, -.055, .055), lower, upper)


def first_fault(rows):
    bad = ((rows[:, 6] > .001) | (rows[:, 7] > 0)
           | (rows[:, 8] > .5) | (rows[:, 12] > .0005) | (rows[:, 13] > 750))
    if not bad.any():
        return None
    idx = np.flatnonzero(bad)[0]
    row = rows[idx]
    return {"elapsed_s": float(row[0]), "rom_excess_rad": float(row[6]),
            "self_collision_count": int(row[7]), "forbidden_force_n": float(row[8]),
            "beak_pin_error_m": float(row[12]), "positive_power_w": float(row[13])}


def simulate(job):
    (teacher_directory, output, mass, hot, seed, amplitude, gain, gyro_gain,
     neutral_prefix, actor_path, push_n) = job
    world = NativeWorld(mass, hot)
    tag = f"{mass}_{'hot' if hot else 'cold'}"
    source = teacher_directory / f"{tag}.npz"
    with np.load(source, allow_pickle=False) as data:
        phase, command, proposal = data["phase"], data["command"], data["targets"]
        qref, vref = data["qpos"], data["qvel"]
    world.reset(*perturbed_start(world, seed, amplitude))
    evidence = FoldEvidence(world)
    random = np.random.default_rng(seed)
    push_angle = random.uniform(-np.pi, np.pi)
    force = np.zeros_like(world.data.xfrc_applied)
    force[evidence.torso, :2] = push_n * np.array([np.cos(push_angle), np.sin(push_angle)])
    push_at = [1.0, 3.5, 4.5, 7.5][seed % 4] if push_n else None
    spec = world.spec
    if actor_path:
        import onnxruntime as ort
        import torch
        from .policy import ActionMap, student_frame, observation
        session = ort.InferenceSession(str(actor_path), providers=["CPUExecutionProvider"])
        lo, hi = torch.tensor(spec.command_ranges.T, dtype=torch.float32)
        neutral = torch.tensor(spec.neutral, dtype=torch.float32)
        mapping = ActionMap(lo, neutral, hi)
        qadr = torch.from_numpy(spec.qpos_adr).long()
        vadr = torch.from_numpy(spec.qvel_adr).long()
        last = torch.zeros(1, 18)
        history = None

    poses, velocities, targets = [world.data.qpos.copy()], [world.data.qvel.copy()], []
    first_actor_jump = None
    for step in range(len(phase)):
        if actor_path:
            q = torch.tensor(world.data.qpos[None], dtype=torch.float32)
            v = torch.tensor(world.data.qvel[None], dtype=torch.float32)
            frame = student_frame(q, v, last, qadr, vadr, neutral)
            history = (frame[:, None].repeat(1, 4, 1) if history is None
                       else torch.cat((history[:, 1:], frame[:, None]), dim=1))
        if step < neutral_prefix:
            action = spec.neutral
        elif actor_path:
            obs = observation(history, torch.from_numpy(command[step:step+1]))
            action = session.run(["targets"], {"obs": obs.numpy()})[0][0]
            if first_actor_jump is None:
                previous = targets[-1] if targets else spec.neutral
                axis = int(np.argmax(np.abs(action - previous)))
                first_actor_jump = {
                    "axis": spec.names[axis], "elapsed_s": step * POLICY_DT,
                    "target_jump_rad": float(action[axis] - previous[axis]),
                    "teacher_error_rad": float(np.max(np.abs(action - proposal[step]))),
                }
        else:
            action = targets_with_feedback(world, proposal[step], qref[step], vref[step], gain, gyro_gain)
        push = force if push_at is not None and push_at <= phase[step] < push_at + .119 else None
        world.step(action, evidence, wrench=push)
        if actor_path:
            last = mapping.encode(torch.as_tensor(action, dtype=torch.float32))[None]
        poses.append(world.data.qpos.copy())
        velocities.append(world.data.qvel.copy())
        targets.append(action.copy())

    raw, summary = evidence.summarize(phase, world.steps)
    summary.update(world=tag, seed=seed, amplitude=amplitude, joint_feedback_gain=gain,
                   gyro_gain=gyro_gain, neutral_prefix_s=neutral_prefix*POLICY_DT,
                   earliest_fault=first_fault(raw), teacher_sha256=digest(source),
                   actor_sha256=digest(actor_path) if actor_path else None,
                   push_phase_s=push_at, push_force_n=push_n, first_actor_jump=first_actor_jump)
    if summary["pass"] and actor_path is None and output is not None:
        method = "feedback" if gain or gyro_gain else "replay"
        filename = output / f"{tag}_{seed}_{method}_{amplitude:g}_{gain:g}_{gyro_gain:g}_push{push_n:g}.npz"
        write_npz(filename, qpos=poses, qvel=velocities, targets=targets, command=command,
                  phase=phase, substeps=raw)
        summary["trace"] = str(filename)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=OUTPUT / "squat_teacher")
    parser.add_argument("--output", type=Path, default=OUTPUT / "squat_teacher_bank")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 30, 31, 32])
    parser.add_argument("--amplitude", nargs="+", type=float, default=[0.0])
    parser.add_argument("--gain", nargs="+", type=float, default=[0., .35])
    parser.add_argument("--gyro", nargs="+", type=float, default=[0.])
    parser.add_argument("--push", nargs="+", type=float, default=[25., 50.],
                        help="Independent horizontal torso disturbances in newtons for 120ms")
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--actor-prefix", nargs="+", type=int, default=[0, 40])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or any(prefix < 0 or prefix >= 550 for prefix in args.actor_prefix):
        parser.error("Use positive workers and neutral prefix shorter than the measured trace")
    for values in (args.amplitude, args.gain, args.gyro, args.push):
        if not all(np.isfinite(value) and value >= 0.0 for value in values):
            parser.error("Perturbation and feedback parameters must be finite and non-negative")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.actor:
        jobs = [(args.teacher, None, "light", False, 17, 0., 0., 0., prefix, args.actor, 0.)
                for prefix in args.actor_prefix]
    else:
        jobs = [(args.teacher, args.output, mass, hot, seed, amplitude, gain, gyro, 0, None, push)
                for mass in ("light", "heavy") for hot in (False, True)
                for seed in args.seeds for amplitude in args.amplitude
                for gain in args.gain for gyro in args.gyro for push in args.push]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = []
        for result in pool.map(simulate, jobs):
            results.append(result)
            print(result["world"], result["seed"], result["joint_feedback_gain"],
                  result["gyro_gain"], result["push_force_n"], result["neutral_prefix_s"], result["pass"],
                  result["hold_substeps"], result["earliest_fault"], flush=True)
    filename = "actor_prefix_trials.json" if args.actor else "teacher_trials.json"
    if not args.actor:
        passed = [row for row in results if row["pass"]]
        if passed:
            samples = {name: [] for name in ("qpos", "qvel", "targets", "command", "previous_targets")}
            for row in passed:
                with np.load(row["trace"], allow_pickle=False) as episode:
                    # Sample sparsely within phases for reference-state resets.
                    ids = np.flatnonzero((episode["command"][:, 2] == 1.) & (np.arange(len(episode["phase"])) % 5 == 0))
                    for name in ("qpos", "qvel", "targets", "command"):
                        samples[name].extend(episode[name][ids])
                    samples["previous_targets"].extend(episode["targets"][np.maximum(0, ids - 1)])
            write_npz(args.output / "reset_bank.npz", **samples)
    write_json(args.output / filename, {"passed": sum(row["pass"] for row in results), "trials": results})


if __name__ == "__main__":
    main()
