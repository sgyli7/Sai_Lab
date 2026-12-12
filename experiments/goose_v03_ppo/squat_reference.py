"""Training-only quiet R3 squat reference scores."""

from argparse import ArgumentParser
from pathlib import Path
import json

import mujoco
import numpy as np
import torch

from .incremental import CASES
from .plant import NativeWorld, OUTPUT, POLICY_DT, digest, write_json
from .squat_hold_curriculum import source_for

FIRST_PHASE = -.8


class SquatReference:
    """Keep physical teacher positions out of the actor and action mapper."""

    def __init__(self, descriptor, device):
        root = Path(descriptor["directory"])
        report = root / "matrix.json"
        receipts = descriptor["sha256"]
        if digest(report) != receipts["matrix.json"]:
            raise ValueError("Reference matrix differs from its pinned receipt")
        matrix = json.loads(report.read_text())
        if matrix["passed"] != 4 or not all(item["pass"] for item in matrix["cases"]):
            raise ValueError("Reference matrix is missing a qualified native case")
        worlds = {}
        curves = []
        for key in CASES:
            path, arrays = source_for(root, key)
            if digest(path) != receipts[path.name]:
                raise ValueError(f"Reference trace differs from its pinned receipt: {path}")
            mass = key.split("_")[0]
            if mass not in worlds:
                worlds[mass] = NativeWorld(mass)
            world = worlds[mass]
            m = world.model
            com = []
            torso = m.body("torso").id
            for row in arrays["qpos"]:
                world.data.qpos[:] = row
                mujoco.mj_kinematics(m, world.data)
                mujoco.mj_comPos(m, world.data)
                com.append(world.data.subtree_com[torso, 2])
            phases = arrays["phase"]
            np.testing.assert_allclose(phases, FIRST_PHASE + np.arange(len(phases))*POLICY_DT, atol=1e-8, rtol=0)
            legs = arrays["qpos"][:, world.spec.qpos_adr[6:]]
            drop = world.spec.stand[2] - arrays["qpos"][:, 2]
            curves.append(np.column_stack((legs, com, drop)))
        self.curves = torch.tensor(np.stack(curves), dtype=torch.float32, device=device)

    def goals(self, case, mode, age, command_age, seeded):
        squat = mode == 2
        rise = (mode == 0) & (age > 80)
        local = command_age.float() * POLICY_DT
        phase = torch.where(squat, local * (6.6 / 6.0), FIRST_PHASE)
        phase = torch.where(squat & seeded, 5.55, phase)
        phase = torch.where(rise, 6.6 + local, phase)
        raw = ((phase - FIRST_PHASE) / POLICY_DT).clamp(0, self.curves.shape[1]-1)
        index = raw.floor().long()
        next_index = (index + 1).clamp_max(self.curves.shape[1]-1)
        return torch.lerp(self.curves[case, index], self.curves[case, next_index], (raw-index)[:, None]), rise

    def score(self, state, goal, rise):
        """State and target contain 12 leg radians, whole COM z and shell drop."""
        joint = (state[:, :12] - goal[:, :12]).square().mean(dim=1)
        height = (state[:, 12] - goal[:, 12]).abs()
        shell = (state[:, 13] - goal[:, 13]).abs()
        pose_score = torch.exp(-joint / .35**2)
        height_score = torch.exp(-(height / .075).square())
        depth_score = torch.exp(-(shell / .080).square())
        # A broad rise term retains a gradient well before the narrow stand reward.
        rise_credit = ((.195 - state[:, 13]) / .195).clamp(0., 1.) * rise
        reward = .55 * pose_score + .40 * height_score + .30 * depth_score + .25 * rise_credit
        return reward, joint.sqrt(), height, shell


def manifest_for(base, teacher):
    descriptor = {
        "directory": str(teacher.resolve(strict=True)),
        "sha256": {name: digest(teacher / name)
                   for name in ("matrix.json", *(f"{key}.npz" for key in CASES))},
    }
    data = json.loads(base.read_text())
    if data.get("profile") != "squat":
        raise ValueError("Expected a low-hold squat bank")
    return {**data, "tracked_reference": descriptor}


def reference_checks(reference):
    cases = torch.arange(4, dtype=torch.long)
    mode = torch.zeros_like(cases)
    age = torch.full_like(cases, 200)
    seeded = torch.ones_like(cases, dtype=torch.bool)
    hold, _ = reference.goals(cases, mode + 2, age, mode, seeded)
    step_scores = []
    for ticks in range(1, 151):
        goals, rise = reference.goals(cases, mode, age, mode + ticks, seeded)
        matched = reference.score(goals, goals, rise)[0]
        immobile = reference.score(hold, goals, rise)[0]
        step_scores.append(torch.stack((matched, immobile)))
    scores = torch.stack(step_scores)
    hold_score = reference.score(hold, hold, ~seeded)[0]
    stand, _ = reference.goals(cases, mode, mode, mode, ~seeded)
    stand_credit = reference.score(stand, stand, ~seeded)[0]
    assert bool((scores[:, 0] >= scores[:, 1] - 1e-6).all())
    assert bool((scores[-50:, 0].mean(dim=0) > scores[-50:, 1].mean(dim=0) + .50).all())
    return {
        "hold_score_per_case": hold_score.tolist(),
        "stand_score_per_case": stand_credit.tolist(),
        "matched_rise_second_3_score_per_case": scores[-50:, 0].mean(dim=0).tolist(),
        "immobile_low_second_3_score_per_case": scores[-50:, 1].mean(dim=0).tolist(),
        "max_reference_reward_per_tick": 1.5,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=OUTPUT / "squat_quiet_teacher")
    parser.add_argument("--base", type=Path, default=OUTPUT / "squat_hold_curriculum/manifest.json")
    parser.add_argument("--output", type=Path, default=OUTPUT / "squat_reference")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = manifest_for(args.base, args.teacher)
    reference = SquatReference(data["tracked_reference"], "cpu")
    checks = reference_checks(reference)
    write_json(args.output / "manifest.json", data)
    write_json(args.output / "score_checks.json", checks)
    print(checks, flush=True)


if __name__ == "__main__":
    main()
