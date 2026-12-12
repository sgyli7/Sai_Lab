"""Bounded native intervention experiment for the learned low-hold squat actor."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

from .incremental import CASES, IncrementalActionMap, float_array
from .learn import Config, build_ppo
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz
from .policy import COMMAND_DIM, export_actor, observation, student_frame
from .squat_hold_curriculum import hold_valid, score_rise, source_for
from .squat_teacher_bank import first_fault
from .teacher import FoldEvidence

TRAIN_CASES = ("light_hot", "heavy_cold")


def advance_history(history, world, previous, mapping, qadr, vadr):
    latest = student_frame(float_array(world.data.qpos[None]), float_array(world.data.qvel[None]),
                           mapping.encode(float_array(previous[None])), qadr, vadr, mapping.neutral)
    return torch.cat((history[:, 1:], latest[:, None]), dim=1)


def collect(key, src_dir, actor, mapping, output, seconds, gain):
    mass, hot = key.split("_")
    world = NativeWorld(mass, hot == "hot")
    path, src = source_for(src_dir, key)
    qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
    vadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
    ids = np.arange(312, 316)
    prior = float_array(src["targets"][ids - 1])
    history = student_frame(float_array(src["qpos"][ids]), float_array(src["qvel"][ids]),
                            mapping.encode(prior), qadr, vadr, mapping.neutral)[None]
    previous = prior[-1].numpy().copy()
    world.reset(src["qpos"][315], src["qvel"][315])
    evidence = FoldEvidence(world)
    command = torch.zeros(1, COMMAND_DIM)
    command[0, 0] = 1.
    takeover = round(seconds / POLICY_DT)
    source_start = int(np.searchsorted(src["phase"], 6.6 - 1e-9))
    corrected, labels, exact, exact_labels, poses, velocities = [], [], [], [], [], []
    lower, upper = world.spec.command_ranges.T
    limit = mapping.delta_limit.numpy()
    action_jump = None
    for tick in range(200):
        obs = observation(history, command)
        if tick < takeover:
            action = actor.run(["targets"], {"obs": obs.numpy()})[0][0]
        else:
            source = min(source_start + tick - takeover, len(src["targets"]) - 1)
            target = src["targets"][source]
            dq = (src["qvel"][source] - world.data.qvel)[world.spec.qvel_adr]
            err = (src["qpos"][source] - world.data.qpos)[world.spec.qpos_adr]
            teacher = target + np.clip(gain * (err + .025 * dq), -.012, .012)
            action = np.clip(previous + np.clip(teacher - previous, -limit, limit), lower, upper)
            action[5] = 0.
            if tick == takeover:
                action_jump = float(np.abs(action - previous).max())
            corrected.append(obs[0].numpy().copy())
            labels.append(mapping.encode_delta(float_array(action), mapping.encode(float_array(previous))).numpy())
            poses.append(world.data.qpos.copy())
            velocities.append(world.data.qvel.copy())

            exact_ids = np.arange(source - 3, source + 1)
            source_prev = float_array(src["targets"][exact_ids - 1])
            frames = student_frame(float_array(src["qpos"][exact_ids]), float_array(src["qvel"][exact_ids]),
                                   mapping.encode(source_prev), qadr, vadr, mapping.neutral)[None]
            exact.append(observation(frames, command)[0].numpy())
            exact_labels.append(mapping.encode_delta(float_array(target), mapping.encode(source_prev[-1])).numpy())
        world.step(action, evidence)
        previous = action
        history = advance_history(history, world, previous, mapping, qadr, vadr)

    records = np.asarray(evidence.rows)
    fault = first_fault(records)
    stable = ((abs(records[:, 1]) <= .015) & (records[:, 9] >= .99)
              & (records[:, 10] <= .015) & (records[:, 3] > 1.))
    windows = np.flatnonzero(np.convolve(stable, np.ones(200, dtype=int), mode="valid") == 200)
    rise_time = float(windows[0] * PHYSICS_DT) if len(windows) else None
    authorized = bool(fault is None and rise_time is not None and 2.0 <= rise_time <= 3.0
                      and stable[-200:].all() and hold_valid(records[:1])[0])
    report = {"case": key, "intervention_s": seconds, "feedback_gain": gain,
              "safe_rise_in_window": authorized, "elapsed_to_stability_s": rise_time,
              "first_fault": fault, "first_action_jump_rad": action_jump, "teacher_sha256": digest(path)}
    if authorized and key in TRAIN_CASES:
        destination = output / f"corrected_{key}.npz"
        write_npz(destination, qpos=poses, qvel=velocities, obs=corrected, target_delta=labels,
                  exact_obs=exact, exact_target_delta=exact_labels, native_substeps=records)
        report["admitted_data"] = str(destination)
        return report, tuple(torch.as_tensor(np.array(v), dtype=torch.float32)
                             for v in (corrected, labels, exact, exact_labels))
    return report, None


def policy_from(checkpoint):
    setup = checkpoint["setup"]
    contract = setup["contract"]
    mapping = IncrementalActionMap.from_contract(contract)
    history = checkpoint["task"]["history"][:1]
    cmd = checkpoint["task"]["command"][:1]
    example = observation(history, cmd)
    obs = TensorDict({"actor": example, "privileged": torch.zeros(1, 1)}, batch_size=[1])
    task = SimpleNamespace(num_envs=1, device=torch.device("cpu"), observe=lambda: obs)
    ppo = build_ppo(task, Config(transitions=4), bc=False)
    ppo.load(checkpoint["ppo"], load_cfg={"actor": True}, strict=True)
    ppo.actor.obs_normalizer.eps = contract["actor_normalization"]["epsilon"]
    return ppo.actor, mapping


def distill(actor, bank, limit):
    corrected_x, corrected_y, exact_x, exact_y = (torch.cat(chunk) for chunk in zip(*bank, strict=True))
    n = len(corrected_x)
    if n != len(exact_x):
        raise ValueError("Expected balanced exact and learner-state labels")
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-4)
    for _ in range(100):
        corrected = torch.randperm(n)
        exact = torch.randperm(n)
        for a, b in zip(corrected.split(128), exact.split(128), strict=True):
            x = torch.cat((corrected_x[a], exact_x[b]))
            y = torch.cat((corrected_y[a], exact_y[b]))
            td = TensorDict({"actor": x}, batch_size=[len(x)])
            # Weight by allowed physical increments in radians.
            loss = ((actor(td) - y) * limit).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return corrected_x, n


def main():
    from onnxruntime import InferenceSession, SessionOptions

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=OUTPUT / "squat_quiet_teacher")
    parser.add_argument("--out", type=Path, default=OUTPUT / "squat_rise_dagger")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    args.out.mkdir(parents=True, exist_ok=True)
    actor, mapping = policy_from(torch.load(args.checkpoint, map_location="cpu", weights_only=False))
    options = SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    initial = InferenceSession(str(args.actor), options, providers=["CPUExecutionProvider"])
    trials, bank = [], []
    for key in CASES:
        receipt, admitted = collect(key, args.teacher, initial, mapping, args.out, .40, .35)
        trials.append(receipt)
        if admitted:
            bank.append(admitted)
        print(receipt, flush=True)
    report = {"source_checkpoint_sha256": digest(args.checkpoint), "source_onnx_sha256": digest(args.actor),
              "train_cases": TRAIN_CASES, "interventions": trials, "candidate": None}
    write_json(args.out / "report.json", report)
    if len(bank) != len(TRAIN_CASES):
        return
    actor.obs_normalizer.eval()
    examples, count = distill(actor, bank, mapping.delta_limit)
    candidate = args.out / "candidate.onnx"
    error = export_actor(actor, mapping, candidate, examples)
    score = score_rise(candidate, args.teacher, args.out)
    report["candidate"] = {"diagnostic_only": not all(row["pass"] for row in score),
                           "onnx_sha256": digest(candidate), "onnx_error_rad": error,
                           "exact_rows": count, "learner_state_rows": count, "native": score}
    write_json(args.out / "report.json", report)
    print("Independent seeded rise passes:", sum(row["pass"] for row in score), "/", len(score), flush=True)


if __name__ == "__main__":
    main()
