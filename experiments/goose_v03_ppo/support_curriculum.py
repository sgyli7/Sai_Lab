"""Training-only support transfer reward calibrated from native R3 foot contacts."""

from argparse import ArgumentParser
from pathlib import Path
import json

import mujoco
import numpy as np
import torch

from .plant import NativeWorld, OUTPUT, POLICY_DT, digest, write_json


def read_references(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    references = []
    models = {}
    for item in manifest["cases"]:
        path = Path(item["force_trace"])
        if not item["safety"]["pass"] or digest(path) != item["source_sha"]:
            raise ValueError(f"Reference safety or source identity mismatch: {path}")
        mass, _, side = item["case"].split("_")
        swing = ("left", "right").index(side)
        if mass not in models:
            models[mass] = NativeWorld(mass).model
        model = models[mass]
        sites = [model.site(f"{leg}_foot_center").id for leg in ("left", "right")]
        data = mujoco.MjData(model)
        with np.load(path, allow_pickle=False) as arrays:
            # The CPU sampler exposes the final solve of each four-substep action.
            pose = arrays["pre_qpos"][3::4]
            force = arrays["force"][3::4]
            com = arrays["com"][3::4]
            clear = arrays["clearance"][3::4]
        feet = []
        for qpos in pose:
            data.qpos[:] = qpos
            mujoco.mj_kinematics(model, data)
            feet.append(data.site_xpos[sites].copy())
        feet = np.array(feet)
        airborne = (clear[:, swing] > .005) & (force[:, swing] < .5) & (force[:, 1 - swing] > 10)
        edges = np.flatnonzero(np.diff(np.r_[False, airborne, False].astype(int)))
        start, end = max(zip(edges[::2], edges[1::2], strict=True), key=lambda pair: pair[1] - pair[0])
        both = (force > 5).all(axis=1)
        touchdown = end + np.flatnonzero(both[end:])[0]
        baseline = slice(30, 40)
        origin = com[baseline].mean(axis=0)
        feet0 = feet[baseline].mean(axis=0)
        across = feet0[1 - swing, :2] - feet0[swing, :2]
        across /= np.linalg.norm(across)
        transfer = (com[:start + 1, :2] - origin[:2]) @ across
        raise_site = feet[start:end, swing, 2] - feet0[swing, 2]
        force_fraction = force[:, 1 - swing] / force.sum(axis=1).clip(min=1.0)
        trajectory = np.column_stack((transfer[40:start + 1], force_fraction[40:start + 1]))
        calibrated = {
            "case": item["case"], "source_sha256": digest(path),
            "transfer_at_lift_m": float(transfer[start]),
            "transfer_trajectory_10_samples": trajectory[np.linspace(0, len(trajectory) - 1, 10).astype(int)].tolist(),
            "peak_swing_site_raise_m": float(raise_site.max()),
            "peak_true_clearance_m": float(clear[start:end, swing].max()),
            "single_support_s": float((end - start) * POLICY_DT),
            "foot_touchdown_dx_m": float(feet[touchdown, swing, 0] - feet0[swing, 0]),
            "com_touchdown_dx_m": float(com[touchdown, 0] - origin[0]),
        }
        if min(calibrated[k] for k in ("transfer_at_lift_m", "peak_swing_site_raise_m",
                                      "foot_touchdown_dx_m", "com_touchdown_dx_m")) <= 0:
            raise ValueError(f"Reference lacks verified signed progress: {path}")
        references.append((calibrated, com, feet, force, swing))
    if len(references) != 8:
        raise ValueError("Required four physical cases and both swing sides")
    return references


def calibrate(references):
    rows = [row[0] for row in references]
    return {
        "transfer_m": float(np.median([r["transfer_at_lift_m"] for r in rows])),
        "site_raise_m": float(np.quantile([r["peak_swing_site_raise_m"] for r in rows], .25) * .4),
        "foot_forward_m": float(np.quantile([r["foot_touchdown_dx_m"] for r in rows], .25) * .5),
        "com_forward_m": float(np.quantile([r["com_touchdown_dx_m"] for r in rows], .25) * .5),
        "desired_contact_ticks": 2, "minimum_swing_ticks": 2, "command_minimum_m_s": .05,
    }


class SupportCurriculum:
    """Credit measured progress once and alternate only on a forward landed step."""

    state_fields = ("side", "origin", "feet", "high", "swing_ticks", "land_ticks", "lifted")

    def __init__(self, num_envs, device, calibration):
        self.cal = calibration
        self.device = device
        self.side = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.origin = torch.zeros(num_envs, 3, device=device)
        self.feet = torch.zeros(num_envs, 2, 3, device=device)
        self.high = torch.zeros(num_envs, 2, device=device)
        self.swing_ticks = torch.zeros_like(self.side)
        self.land_ticks = torch.zeros_like(self.side)
        self.lifted = torch.zeros_like(self.side, dtype=torch.bool)

    def snapshot(self):
        return {field: getattr(self, field).clone() for field in self.state_fields}

    def restore(self, state):
        if state.keys() != set(self.state_fields):
            raise ValueError("Incomplete support curriculum continuation state")
        for field in self.state_fields:
            destination = getattr(self, field)
            value = state[field]
            if value.shape != destination.shape or value.dtype != destination.dtype:
                raise ValueError(f"Invalid support curriculum field: {field}")
            destination.copy_(value)

    def reset(self, mask, com, feet, first_side):
        self.side = torch.where(mask, first_side, self.side)
        self.origin = torch.where(mask[:, None], com, self.origin)
        self.feet = torch.where(mask[:, None, None], feet, self.feet)
        self.high.masked_fill_(mask[:, None], 0)
        self.swing_ticks.masked_fill_(mask, 0)
        self.land_ticks.masked_fill_(mask, 0)
        self.lifted.masked_fill_(mask, False)

    def step(self, com, feet, force, heading, forward_command, healthy):
        """Inputs are solve-time CPU state. Returns dense increments and true touchdown events."""
        active = (forward_command >= self.cal["command_minimum_m_s"] - 1e-6) & healthy
        swing_id = self.side[:, None]
        stance_id = 1 - swing_id
        swing_force = force.gather(1, swing_id)[:, 0]
        stance_force = force.gather(1, stance_id)[:, 0]
        index = swing_id[:, :, None].expand(-1, -1, 3)
        live_swing = feet.gather(1, index)[:, 0]
        initial_swing = self.feet.gather(1, index)[:, 0]
        initial_stance = self.feet.gather(1, (1 - index))[:, 0]
        lateral = torch.stack((-heading[:, 1], heading[:, 0]), dim=1)
        side_sign = ((initial_stance[:, :2] - initial_swing[:, :2]) * lateral).sum(1).sign()
        across = lateral * side_sign[:, None]
        relative_com = com - self.origin
        transfer = (relative_com[:, :2] * across).sum(1)
        com_progress = (relative_com[:, :2] * heading).sum(1)
        foot_progress = ((live_swing - initial_swing)[:, :2] * heading).sum(1)
        raise_site = live_swing[:, 2] - initial_swing[:, 2]
        support_share = stance_force / (stance_force + swing_force).clamp_min(1.0)
        both = (stance_force > 5.0) & (swing_force > 5.0)
        supported = stance_force > 10.0
        unload = (swing_force < .5) & supported
        evidence = active & unload & (raise_site >= self.cal["site_raise_m"])
        self.swing_ticks = torch.where(evidence, self.swing_ticks + 1, 0)
        self.lifted |= self.swing_ticks >= self.cal["minimum_swing_ticks"]
        forward = (foot_progress >= self.cal["foot_forward_m"]) & (com_progress >= self.cal["com_forward_m"])
        landing = active & self.lifted & both & forward
        self.land_ticks = torch.where(landing, self.land_ticks + 1, 0)
        landed = self.land_ticks >= self.cal["desired_contact_ticks"]

        # Progress is credited once per side. A static pose cannot create a
        # continuing reward. The COM term must agree with solved support loading.
        weight_transfer = (transfer / self.cal["transfer_m"]).clamp(0.0, 1.0)
        weight_transfer *= ((support_share - .52) / .35).clamp(0.0, 1.0) * supported
        swing_score = ((raise_site / self.cal["site_raise_m"]).clamp(0.0, 1.0)
                       * (foot_progress.clamp_min(0.0) / self.cal["foot_forward_m"]).clamp(0.0, 1.0)
                       * unload * self.lifted)
        progress = torch.stack((weight_transfer, swing_score), dim=1)
        rising = (progress - self.high).clamp_min(0.0) * active[:, None]
        self.high = torch.maximum(self.high, progress * active[:, None])
        reward = .70 * rising[:, 0] + .90 * rising[:, 1] + 2.0 * landed
        self.reset(landed | ~active, com, feet, torch.where(landed, 1 - self.side, self.side))
        return reward, landed


def trial(cal, com, feet, force, swing):
    tracker = SupportCurriculum(1, "cpu", cal)
    initial = 35
    state = torch.as_tensor(com, dtype=torch.float32)
    points = torch.as_tensor(feet, dtype=torch.float32)
    loads = torch.as_tensor(force, dtype=torch.float32)
    tracker.reset(torch.tensor([True]), state[initial:initial + 1], points[initial:initial + 1], torch.tensor([swing]))
    heading = torch.tensor([[1., 0.]])
    forward = torch.tensor([.05])
    active = torch.tensor([True])
    rewards, finished = [], []
    for t in range(initial, len(state)):
        amount, step = tracker.step(state[t:t+1], points[t:t+1], loads[t:t+1], heading, forward, active)
        rewards.append(float(amount[0]))
        if step.item():
            finished.append(t * POLICY_DT)
    return {"sum_reward": sum(rewards), "early_reward_0_8_to_2_4": sum(rewards[5:85]),
            "completion_times_s": finished, "final_side": int(tracker.side[0]),
            "last_50_tick_reward": sum(rewards[-50:])}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=OUTPUT / "locomotion_teacher_probe/confirmed/manifest.json")
    parser.add_argument("--out", type=Path, default=OUTPUT / "support_curriculum/report.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    references = read_references(args.manifest)
    cal = calibrate(references)
    valid = []
    controls = []
    for meta, com, feet, force, side in references:
        valid.append({**meta, "reference_replay": trial(cal, com, feet, force, side)})
        n = len(com)
        # Freeze genuinely measured stand and near-lift poses for the two
        # controls. Even a preloaded lateral tilt cannot qualify a touchdown.
        near_lift = 40 + int(np.argmax(force[40:, 1 - side] / force[40:].sum(1).clip(min=1)))
        just_shift = np.repeat(com[35:36], n, 0)
        just_shift[40:, 1] = com[near_lift, 1]
        static_feet = np.repeat(feet[35:36], n, 0)
        biased_load = np.repeat(force[35:36], n, 0)
        biased_load[40:, side] = 8.0
        biased_load[40:, 1 - side] = 100.0
        controls.append({
            "case": meta["case"],
            "neutral": trial(cal, np.repeat(com[35:36], n, 0), np.repeat(feet[35:36], n, 0),
                             np.repeat(force[35:36], n, 0), side),
            "shift_then_hold_without_swing": trial(cal, just_shift, static_feet, biased_load, side),
            "static_weighted_tilt": trial(cal, np.repeat(com[near_lift:near_lift+1], n, 0),
                                         np.repeat(feet[near_lift:near_lift+1], n, 0),
                                         np.repeat(force[near_lift:near_lift+1], n, 0), side),
        })
    assert all(r["reference_replay"]["completion_times_s"] for r in valid)
    assert all(r["reference_replay"]["early_reward_0_8_to_2_4"] > 0 for r in valid)
    assert all(x[k]["sum_reward"] == 0 and not x[k]["completion_times_s"]
               for x in controls for k in ("neutral", "static_weighted_tilt"))
    assert all(x["shift_then_hold_without_swing"]["sum_reward"] <= .700001
               and x["shift_then_hold_without_swing"]["last_50_tick_reward"] == 0
               and not x["shift_then_hold_without_swing"]["completion_times_s"] for x in controls)
    write_json(args.out, {"manifest_sha256": digest(args.manifest), "calibration": cal,
                         "references": valid, "static_controls": controls})
    print("Reference forward touchdown and early progress: 8/8; stationary neutral/tilt: 0/16", flush=True)


if __name__ == "__main__":
    main()
