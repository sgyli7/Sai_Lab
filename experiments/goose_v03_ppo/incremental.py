"""Incremental gait actuation and native history-preserving curriculum inputs."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import torch
from torch import Tensor

from .evaluate import RawTrace, score_safety
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz
from .policy import (
    ActionMap, BEAK_AXIS, BEAK_GATE, COMMAND_DIM, FRAME_DIM, HISTORY, N_JOINTS,
    student_frame,
)

ACTION_FIELD = "incremental_target_rad_per_tick"
PREVIOUS_TARGET = slice(-COMMAND_DIM - N_JOINTS, -COMMAND_DIM)
CASES = ("light_cold", "light_hot", "heavy_cold", "heavy_hot")


class IncrementalActionMap(ActionMap):
    """A normalized action is a signed fraction of the per-tick delta limit."""

    def __init__(self, lower: Tensor, neutral: Tensor, upper: Tensor, limit: Tensor):
        super().__init__(lower, neutral, upper, stable_stance=True)
        if limit.shape != (N_JOINTS,) or not bool((limit.isfinite() & (limit > 0)).all()):
            raise ValueError("Expected one positive finite delta limit for each ordered axis")
        self.register_buffer("delta_limit", limit.clone())

    @classmethod
    def from_contract(cls, contract):
        if contract.get("beak_gate") != BEAK_GATE:
            raise ValueError("Incremental gait requires exact quiet beak")
        lower, upper = torch.as_tensor(contract["command_ranges"], dtype=torch.float32).T
        neutral = torch.as_tensor(contract["neutral"], dtype=torch.float32)
        limit = torch.as_tensor(contract[ACTION_FIELD], dtype=torch.float32)
        return cls(lower, neutral, upper, limit)

    def from_observation(self, actions: Tensor, obs: Tensor) -> Tensor:
        return self.apply_increment(actions, obs[..., PREVIOUS_TARGET], obs[..., -COMMAND_DIM:])

    def apply_increment(self, actions: Tensor, previous: Tensor, command: Tensor) -> Tensor:
        target = super().forward(previous)
        target = target + actions.clamp(-1.0, 1.0) * self.delta_limit
        return super().forward(self.encode(target), command)

    def encode_delta(self, targets: Tensor, previous: Tensor) -> Tensor:
        target_before = super().forward(previous)
        return ((targets - target_before) / self.delta_limit).clamp(-1.0, 1.0)


def float_array(values):
    return torch.as_tensor(np.array(values, copy=True), dtype=torch.float32)


def frame(world, mapping, previous, qadr, vadr):
    return student_frame(
        float_array(world.data.qpos[None]), float_array(world.data.qvel[None]),
        mapping.encode(float_array(previous[None])), qadr, vadr, mapping.neutral,
    )[0].numpy()


def touchdown(world, state, quiet_target, swing, foot_baseline, com_baseline):
    world.restore(state)
    trace = RawTrace(world)
    foot_x = []
    side = ("left", "right")[swing]
    site = world.model.site(f"{side}_foot_center").id

    def observe(w, pre, record):
        trace(w, pre, record)
        foot_x.append(float(w.data.site_xpos[site, 0]))

    for _ in range(150):
        world.step(quiet_target, observe)
    data = trace.arrays()
    forces = data["foot_force"]
    airborne = ((data["clearance"][:, swing] > .005) & (forces[:, swing] < .5)
                & (forces[:, 1 - swing] > 10.0))
    first = np.flatnonzero(airborne)
    touchdown_dx = None
    two_feet = (forces > 5.0).all(axis=1)
    if first.size:
        landed = np.flatnonzero(two_feet & (np.arange(len(two_feet)) > first[0]))
        if landed.size:
            touchdown_dx = float(foot_x[landed[0]] - foot_baseline)
    safety = score_safety(trace, world.spec)
    q = data["qpos"][-1, 3:7]
    upright = float(1. - 2. * (q[1] ** 2 + q[2] ** 2))
    displacement = float(data["com"][-1, 0] - com_baseline)
    final_support = float(two_feet[-100:].mean())
    return {
        "passed": bool(safety["pass"] and touchdown_dx is not None and touchdown_dx > 0
                       and displacement > 0 and final_support >= .99 and upright > .96),
        "safety": safety, "single_support_s": float(airborne.sum() * PHYSICS_DT),
        "touchdown_dx_m": touchdown_dx, "com_dx_m": displacement,
        "final_two_feet_fraction": final_support, "upright": upright,
    }


def replay_teacher(path, side, key, selected):
    mass, temperature = key.split("_")
    world = NativeWorld(mass, temperature == "hot")
    spec = world.spec
    lo, hi = float_array(spec.command_ranges).T
    mapping = ActionMap(lo, float_array(spec.neutral), hi, stable_stance=True)
    with np.load(path, allow_pickle=False) as source:
        targets = np.array(source["targets"], dtype=np.float64, copy=True)
        command = np.array(source["command"], dtype=np.float32, copy=True)
        if not np.allclose(np.diff(source["time"]), POLICY_DT, atol=1e-8, rtol=0):
            raise ValueError(f"Teacher clock differs from 50 Hz: {path}")
    if targets.shape != (len(command), N_JOINTS) or command.shape[-1] != COMMAND_DIM:
        raise ValueError(f"Unexpected teacher shape: {path}")
    targets[:, BEAK_AXIS] = 0.0
    qadr = torch.as_tensor(spec.qpos_adr, dtype=torch.long)
    vadr = torch.as_tensor(spec.qvel_adr, dtype=torch.long)
    previous = spec.neutral.copy()
    history = None
    steps = []
    trace = RawTrace(world)
    qpos, qvel = [world.data.qpos.copy()], [world.data.qvel.copy()]
    swing = ("left", "right").index(side)
    site = world.model.site(f"{side}_foot_center").id
    com_id = world.model.body("torso").id
    baseline_foot, baseline_com = [], []
    for tick, target in enumerate(targets):
        sample = frame(world, mapping, previous, qadr, vadr)
        if .60 <= tick * POLICY_DT <= .80:
            baseline_foot.append(float(world.data.site_xpos[site, 0]))
            baseline_com.append(float(world.data.subtree_com[com_id, 0]))
        history = (np.repeat(sample[None], HISTORY, axis=0) if history is None
                   else np.concatenate((history[1:], sample[None])))
        if tick in selected:
            steps.append((tick, world.snapshot(), history.copy(), previous.copy()))
        world.step(target, trace)
        qpos.append(world.data.qpos.copy())
        qvel.append(world.data.qvel.copy())
        previous = target
    safety = score_safety(trace, spec)

    rows = []
    for tick, state, history, previous in steps:
        # Training backends reset qpos/qvel and thermal class, then initialize
        # their own solver. Independently test this same restart surface.
        world.reset(qpos[tick], qvel[tick], hot=(temperature == "hot"))
        reset_state = world.snapshot()
        reset_result = touchdown(world, reset_state, previous, swing, np.mean(baseline_foot), np.mean(baseline_com))
        full = touchdown(world, state, previous, swing, np.mean(baseline_foot), np.mean(baseline_com))
        rows.append({
            "tick": tick, "case": key, "side": side, "source_sha256": digest(path),
            "qpos_reset": reset_result, "full_snapshot": full,
            "qpos": qpos[tick], "qvel": qvel[tick], "history": history, "previous_targets": previous,
        })
    source_data = {
        "qpos": np.asarray(qpos), "qvel": np.asarray(qvel), "targets": targets,
        "command": command, "time": np.arange(len(qpos)) * POLICY_DT,
    }
    return source_data, safety, rows


def build_bank(teacher_manifest, accepted_bank, directory, floor=.002, headroom=1.15):
    manifest = json.loads(teacher_manifest.read_text())
    accepted = json.loads(accepted_bank.read_text())
    directory.mkdir(parents=True, exist_ok=True)
    lookup = {}
    for row in accepted["cases"]:
        if not row["safety"]:
            continue
        tick = round(row["handoff_s"] / POLICY_DT)
        lookup.setdefault((row["case"], row["side"]), set()).add(tick)
    bank = {k: [] for k in ("qpos", "qvel", "history", "previous_targets", "case_id", "swing", "source_tick")}
    measured, receipts = [], []
    for row in manifest["cases"]:
        key, side = row["case"].rsplit("_", 1)
        if (key, side) not in lookup or not row["safety"]["pass"]:
            continue
        source = Path(row["BC"])
        arrays, safety, trials = replay_teacher(source, side, key, lookup[(key, side)])
        receipt = {"case": key, "side": side, "teacher": str(source), "source_sha256": digest(source),
                   "quiet_replay_safety": safety, "accepted": 0, "trials": []}
        if safety["pass"]:
            artifact = directory / f"quiet_{key}_{side}.npz"
            write_npz(artifact, **arrays)
            receipt["quiet_teacher"] = str(artifact)
            receipt["quiet_teacher_sha256"] = digest(artifact)
            measured.append(np.abs(np.diff(arrays["targets"], axis=0)).max(axis=0))
        for trial in trials:
            if safety["pass"] and trial["qpos_reset"]["passed"] and trial["full_snapshot"]["passed"]:
                for name in ("qpos", "qvel", "history", "previous_targets"):
                    bank[name].append(trial[name])
                bank["case_id"].append(CASES.index(key))
                bank["swing"].append(side)
                bank["source_tick"].append(trial["tick"])
                receipt["accepted"] += 1
            receipt["trials"].append({k: v for k, v in trial.items()
                                      if k not in ("qpos", "qvel", "history", "previous_targets")})
        receipts.append(receipt)
        print(key, side, "teacher", safety["pass"], "bank", receipt["accepted"], flush=True)
    report = {
        "accepted_count": len(bank["case_id"]), "cases": CASES, "sources": receipts,
        "history_order": "oldest_first", "clock_s": POLICY_DT,
        "teacher_manifest_sha256": digest(teacher_manifest), "accepted_bank_sha256": digest(accepted_bank),
        "movement_scope": "finite forward touchdown development initialization",
    }
    if measured:
        maxima = np.max(measured, axis=0)
        report["measured_maximum_rad_per_tick"] = maxima.tolist()
        report[ACTION_FIELD] = np.maximum(maxima * headroom, floor).tolist()
    if bank["case_id"]:
        artifact = directory / "reset_bank.npz"
        write_npz(artifact, **bank)
        report["reset_bank"] = str(artifact)
        report["reset_bank_sha256"] = digest(artifact)
    write_json(directory / "manifest.json", report)
    return report


class GaitResetBank:
    """Physical state and unchanged student history, sampled by mass and thermal class."""

    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as data:
            self.qpos = torch.as_tensor(data["qpos"], dtype=torch.float32, device=device)
            self.qvel = torch.as_tensor(data["qvel"], dtype=torch.float32, device=device)
            self.history = torch.as_tensor(data["history"], dtype=torch.float32, device=device)
            self.previous_targets = torch.as_tensor(data["previous_targets"], dtype=torch.float32, device=device)
            cases = torch.as_tensor(data["case_id"], dtype=torch.long, device=device)
        rows = len(self.qpos)
        if (self.qpos.shape != (rows, 27) or self.qvel.shape != (rows, 26)
            or self.history.shape != (rows, HISTORY, FRAME_DIM)
            or self.previous_targets.shape != (rows, N_JOINTS) or cases.shape != (rows,)
            or not all(bool(data.isfinite().all()) for data in (
                self.qpos, self.qvel, self.history, self.previous_targets))
            or not bool((self.previous_targets[:, BEAK_AXIS] == 0.0).all())):
            raise ValueError(f"Invalid exact-history R3 gait reset bank: {path}")
        self.indices = [(cases == i).nonzero().squeeze(1) for i in range(len(CASES))]
        if any(len(group) == 0 for group in self.indices):
            raise ValueError(f"Reset bank is missing official mass/thermal cases: {path}")

    def draw(self, case, generator):
        rows = torch.zeros_like(case)
        for label, indices in enumerate(self.indices):
            pick = torch.randint(len(indices), rows.shape, device=rows.device, generator=generator)
            rows = torch.where(case == label, indices[pick], rows)
        return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path,
                        default=OUTPUT / "locomotion_teacher_probe/confirmed/manifest.json")
    parser.add_argument("--accepted", type=Path,
                        default=OUTPUT / "walk_curriculum_probe/accepted_reset_bank.json")
    parser.add_argument("--output", type=Path, default=OUTPUT / "walk_incremental_bank")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = build_bank(args.teachers, args.accepted, args.output)
    print("Admitted reset histories:", report["accepted_count"], flush=True)


if __name__ == "__main__":
    main()
