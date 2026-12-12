"""Prepare quiet low squat reset histories and score independent native rises."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import torch

from .incremental import ACTION_FIELD, CASES, BEAK_AXIS, float_array
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz
from .policy import ActionMap, HISTORY, N_JOINTS, student_frame, observation
from .squat_teacher_bank import first_fault
from .teacher import FoldEvidence


def source_for(teacher_dir, key):
    path = teacher_dir / f"{key}.npz"
    with np.load(path, allow_pickle=False) as stream:
        rows = {key: stream[key] for key in ("qpos", "qvel", "targets", "phase")}
    if not (rows["targets"][:, BEAK_AXIS] == 0).all():
        raise ValueError(f"Squat source contains nonzero A5: {path}")
    return path, rows


def hold_valid(rows):
    return ((rows[:, 1] >= .190) & (rows[:, 1] <= .200)
            & (rows[:, 2] >= .190) & (rows[:, 2] <= .205)
            & (rows[:, 3] > 1.) & (rows[:, 4] <= 1.)
            & (rows[:, 5] >= .040) & (rows[:, 6] <= .001)
            & (rows[:, 7] == 0.) & (rows[:, 8] <= .5)
            & (rows[:, 12] <= .0005) & (rows[:, 13] <= 750.))


def make_bank(teacher_dir, receipt_path, output):
    receipt = json.loads(receipt_path.read_text())
    if receipt["valid_full_3s"] != 16:
        raise ValueError("Missing original 16-case hold validation")
    output.mkdir(parents=True, exist_ok=True)
    data = {key: [] for key in ("qpos", "qvel", "history", "previous_targets", "case_id", "source_tick")}
    limits, checks, sources = [], [], {}
    for row in receipt["matrix"]:
        key = row["world"]
        mass, temperature = key.split("_")
        world = NativeWorld(mass, temperature == "hot")
        path, source = source_for(teacher_dir, key)
        source_hash = digest(path)
        sources[key] = source_hash
        limits.append(np.abs(np.diff(source["targets"], axis=0)).max(axis=0))
        spec = world.spec
        low, high = float_array(spec.command_ranges).T
        mapping = ActionMap(low, float_array(spec.neutral), high, stable_stance=True)
        step = row["index"]
        ids = np.arange(step - HISTORY + 1, step + 1)
        history = student_frame(
            float_array(source["qpos"][ids]), float_array(source["qvel"][ids]),
            mapping.encode(float_array(source["targets"][ids - 1])),
            torch.as_tensor(spec.qpos_adr, dtype=torch.long),
            torch.as_tensor(spec.qvel_adr, dtype=torch.long), mapping.neutral,
        ).numpy()
        world.reset(source["qpos"][step].astype(np.float32), source["qvel"][step].astype(np.float32))
        evidence = FoldEvidence(world)
        previous_target = source["targets"][step - 1]
        for _ in range(150):
            world.step(previous_target, evidence)
        native = np.array(evidence.rows)
        valid = int(hold_valid(native).sum())
        checks.append({"case": key, "tick": step, "valid_substeps": valid, "first_fault": first_fault(native)})
        if valid != 600:
            continue
        data["qpos"].append(source["qpos"][step])
        data["qvel"].append(source["qvel"][step])
        data["history"].append(history)
        data["previous_targets"].append(previous_target)
        data["case_id"].append(CASES.index(key))
        data["source_tick"].append(step)
    if len(data["case_id"]) != 16:
        raise RuntimeError(f"Fresh native hold admission refused rows: {checks}")
    bank = output / "reset_bank.npz"
    write_npz(bank, **data)
    manifest = {
        "profile": "squat", "reset_bank": str(bank.resolve()), "reset_bank_sha256": digest(bank),
        ACTION_FIELD: np.maximum(np.max(limits, axis=0) * 1.15, .002).tolist(),
        "source_sha256": sources, "receipt_sha256": digest(receipt_path), "native_float32_checks": checks,
        "scope": "verified low-position resets; rising behavior still requires training",
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def score_rise(actor_path, teacher_dir, output):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    actor = ort.InferenceSession(str(actor_path), options, providers=["CPUExecutionProvider"])
    report = []
    for key in CASES:
        mass, temperature = key.split("_")
        _, src = source_for(teacher_dir, key)
        world = NativeWorld(mass, temperature == "hot")
        qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
        vadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
        lower, upper = float_array(world.spec.command_ranges).T
        mapping = ActionMap(lower, float_array(world.spec.neutral), upper, stable_stance=True)
        # Tick 315 is a held-out deep-squat state, disjoint from training rows.
        ids = np.arange(312, 316)
        prior = float_array(src["targets"][ids - 1])
        history = student_frame(float_array(src["qpos"][ids]), float_array(src["qvel"][ids]),
                                mapping.encode(prior), qadr, vadr, mapping.neutral)[None]
        previous = prior[-1:]
        world.reset(src["qpos"][315], src["qvel"][315])
        evidence = FoldEvidence(world)
        times, poses, velocities, targets = [0.], [world.data.qpos.copy()], [world.data.qvel.copy()], []

        def observe(plant, before, record):
            evidence(plant, before, record)
            times.append(plant.data.time)
            poses.append(plant.data.qpos.copy())
            velocities.append(plant.data.qvel.copy())

        for tick in range(200):
            command = torch.zeros(1, 24)
            command[0, 0] = 1.0
            latest = student_frame(float_array(world.data.qpos[None]), float_array(world.data.qvel[None]),
                                   mapping.encode(previous), qadr, vadr, mapping.neutral)
            if tick:
                history = torch.cat((history[:, 1:], latest[:, None]), dim=1)
            proposal = actor.run(["targets"], {"obs": observation(history, command).numpy()})[0]
            world.step(proposal[0], observe)
            targets.append(proposal[0].copy())
            previous = torch.from_numpy(proposal)
        points = np.asarray(evidence.rows)
        stable = ((abs(points[:, 1]) <= .015) & (points[:, 9] >= .99)
                  & (points[:, 10] <= .015) & (points[:, 3] > 1.))
        windows = np.flatnonzero(np.convolve(stable, np.ones(200, dtype=int), mode="valid") == 200)
        fault = first_fault(points)
        report.append({
            "case": key, "matched_held_out_tick": 315, "valid_initial_hold": bool(hold_valid(points[:1])[0]),
            "pass": bool(len(windows) and windows[0] * PHYSICS_DT <= 3.0 and fault is None),
            "first_safety_fault": fault, "rise_to_stability_s": float(windows[0] * PHYSICS_DT) if len(windows) else None,
            "end_shell_drop_m": float(points[-1, 1]), "end_stable": bool(stable[-200:].all()),
        })
        write_npz(output / f"rise_{key}.npz", substeps=points, time=times, qpos=poses,
                  qvel=velocities, targets=targets)
    write_json(output / "rise_report.json", {"actor_sha256": digest(actor_path), "cases": report})
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, default=OUTPUT / "squat_quiet_teacher")
    p.add_argument("--receipt", type=Path, default=OUTPUT / "squat_hold_seed/receipt.json")
    p.add_argument("--output", type=Path, default=OUTPUT / "squat_hold_curriculum")
    p.add_argument("--rise-actor", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.rise_actor:
        print(score_rise(args.rise_actor, args.teacher, args.output), flush=True)
    else:
        result = make_bank(args.teacher, args.receipt, args.output)
        print(len(result["native_float32_checks"]), "native hold seeds admitted", flush=True)


if __name__ == "__main__":
    main()
