"""One bounded mixed-rollout DAgger schedule for low-state squat rise."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from .incremental import CASES, float_array
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, digest, write_json, write_npz
from .policy import COMMAND_DIM, observation, student_frame, export_actor
from .squat_hold_curriculum import hold_valid, score_rise, source_for
from .squat_rise_dagger import TRAIN_CASES, advance_history, distill, policy_from
from .squat_teacher_bank import first_fault
from .teacher import FoldEvidence


@torch.no_grad()
def mixture(key, src_dir, actor, mapping, beta, output):
    mass, temp = key.split("_")
    world = NativeWorld(mass, temp == "hot")
    path, data = source_for(src_dir, key)
    qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
    vadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
    ids = np.arange(312, 316)
    previous_rows = float_array(data["targets"][ids - 1])
    history = student_frame(float_array(data["qpos"][ids]), float_array(data["qvel"][ids]),
                            mapping.encode(previous_rows), qadr, vadr, mapping.neutral)[None]
    previous = previous_rows[-1].numpy().copy()
    world.reset(data["qpos"][315], data["qvel"][315])
    watch = FoldEvidence(world)
    command = torch.zeros((1, COMMAND_DIM))
    command[0, 0] = 1.
    ref_first = np.searchsorted(data["phase"], 6.6 - 1e-9)
    limit = mapping.delta_limit.numpy()
    lo, hi = world.spec.command_ranges.T
    samples, labels, exact, exact_labels = [], [], [], []
    executed, advisor_actions = [], []
    for tick in range(200):
        obs = observation(history, command)
        output_tensor = actor(TensorDict({"actor": obs}, batch_size=[1]))
        proposal = mapping.from_observation(output_tensor, obs)[0].numpy()
        index = min(ref_first + tick, len(data["targets"]) - 1)
        reference = data["targets"][index]
        err = (data["qpos"][index] - world.data.qpos)[world.spec.qpos_adr]
        rate = (data["qvel"][index] - world.data.qvel)[world.spec.qvel_adr]
        corrected = reference + np.clip(.35 * (err + .025 * rate), -.012, .012)
        corrected = np.clip(previous + np.clip(corrected - previous, -limit, limit), lo, hi)
        corrected[5] = 0.
        action = (1.-beta) * proposal + beta * corrected
        samples.append(obs[0].numpy().copy())
        labels.append(mapping.encode_delta(float_array(corrected), mapping.encode(float_array(previous))).numpy())
        ref_ids = np.arange(index - 3, index + 1)
        ref_prior = float_array(data["targets"][ref_ids-1])
        ref_history = student_frame(float_array(data["qpos"][ref_ids]), float_array(data["qvel"][ref_ids]),
                                    mapping.encode(ref_prior), qadr, vadr, mapping.neutral)[None]
        exact.append(observation(ref_history, command)[0].numpy())
        exact_labels.append(mapping.encode_delta(float_array(reference), mapping.encode(ref_prior[-1])).numpy())
        executed.append(action.copy())
        advisor_actions.append(corrected.copy())
        world.step(action, watch)
        previous = action
        history = advance_history(history, world, previous, mapping, qadr, vadr)
    raw = np.array(watch.rows)
    fault = first_fault(raw)
    stable = ((abs(raw[:, 1]) <= .015) & (raw[:, 9] >= .99)
              & (raw[:, 10] <= .015) & (raw[:, 3] > 1.))
    good = np.flatnonzero(np.convolve(stable, np.ones(200, dtype=int), mode="valid") == 200)
    rise_time = float(good[0] * PHYSICS_DT) if len(good) else None
    valid = bool(fault is None and rise_time is not None and rise_time <= 3.
                 and stable[-200:].all() and hold_valid(raw[:1])[0])
    row = {"case": key, "teacher_weight": beta, "source_sha256": digest(path),
           "pass": valid, "rise_s": rise_time, "end_depth_m": float(raw[-1, 1]),
           "first_safety_fault": fault}
    row_path = output / f"mix_{key}.npz"
    write_npz(row_path, substeps=raw, executed_rad=executed, corrected_rad=advisor_actions)
    row["path"] = str(row_path)
    if valid and key in TRAIN_CASES:
        bank_path = output / f"labels_{key}.npz"
        write_npz(bank_path, obs=samples, label=labels, exact=exact, exact_label=exact_labels)
        row["labels"] = str(bank_path)
        return row, tuple(torch.as_tensor(np.asarray(item), dtype=torch.float32)
                          for item in (samples, labels, exact, exact_labels))
    return row, None


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--teacher", type=Path, default=OUTPUT / "squat_quiet_teacher")
    parser.add_argument("--out", type=Path, default=OUTPUT / "squat_mixed_dagger")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    args.out.mkdir(parents=True, exist_ok=True)
    actor, mapping = policy_from(torch.load(args.checkpoint, map_location="cpu", weights_only=False))
    actor.obs_normalizer.eval()
    data = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": digest(args.checkpoint),
            "train_cases": TRAIN_CASES, "iterations": [], "teacher_weight_at_validation": 0.}
    bank = []
    for beta in (.8, .5, .2):
        out = args.out / f"teacher_{beta:g}"
        out.mkdir(exist_ok=True)
        records, admitted = [], []
        for key in CASES:
            item, samples = mixture(key, args.teacher, actor, mapping, beta, out)
            records.append(item)
            if samples is not None:
                admitted.append(samples)
            print(item, flush=True)
        stage = {"teacher_weight": beta, "rollouts": records, "updated": False}
        data["iterations"].append(stage)
        if not all(r["pass"] for r in records) or len(admitted) != len(TRAIN_CASES):
            stage["stopping_reason"] = "Mixed stage did not establish safe rise in all four starts"
            write_json(args.out / "report.json", data)
            break
        bank.extend(admitted)
        sample, count = distill(actor, bank, mapping.delta_limit)
        policy = out / "candidate.onnx"
        error = export_actor(actor, mapping, policy, sample)
        step = score_rise(policy, args.teacher, out)
        stage.update(updated=True, exact_rows=count, learner_state_rows=count,
                     candidate_sha256=digest(policy), onnx_parity_error_rad=error, actor_only=step)
        write_json(args.out / "report.json", data)
        print("Actor only after", beta, sum(r["pass"] for r in step), "/", len(step), flush=True)
        if all(r["pass"] for r in step):
            break


if __name__ == "__main__":
    main()
