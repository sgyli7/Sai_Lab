"""Opt-in rhythm curriculum seeded only by physical, matching-scene momentum."""

from pathlib import Path
import json

import numpy as np
import torch
from torch import nn

from .gait_rhythm import CMD, STAND_TICKS, RhythmTask
from .plant import digest
from .policy import COMMAND_DIM, FRAME_DIM, HISTORY, N_JOINTS, OBS_DIM, ActionMap

SPEEDS = (.12, .18, .24)
STARTUP_TICKS = 15


class MomentumBank:
    def __init__(self, manifest):
        manifest = Path(manifest)
        data = json.loads(manifest.read_text())
        if data["clock_hz"] != [200, 50]:
            raise ValueError("Momentum bank clock differs from native rhythm timing")
        self.rows = {}
        self.identity = {"manifest_sha256": digest(manifest), "cases": []}
        for item in data["cases"]:
            case = tuple(item["case"])
            path = Path(item["file"])
            if digest(path) != item["file_sha256"]:
                raise ValueError(f"Momentum snapshot file differs from its receipt: {path}")
            fields = ("integration", "snapshot", "history", "previous_targets", "swing",
                      "foot_force", "clearance", "com_velocity", "world_com", "upright")
            with np.load(path, allow_pickle=False) as data_file:
                record = {field: data_file[field] for field in fields}
            n = item["count"]
            shapes = ((n, 257), (n,), (n, HISTORY, FRAME_DIM), (n, N_JOINTS), (n,),
                      (n, 2), (n, 2), (n, 3), (n, 3), (n,))
            if any(record[field].shape != shape for field, shape in zip(fields, shapes, strict=True)):
                raise ValueError(f"Wrong physical momentum snapshot schema: {path}")
            if not all(np.isfinite(record[field]).all() for field in fields if field != "snapshot"):
                raise ValueError(f"Nonfinite momentum state: {path}")
            side = record["swing"]
            if not np.isin(side, (0, 1)).all():
                raise ValueError(f"Invalid swing label: {path}")
            ids = np.arange(n)
            if (np.any(record["com_velocity"][:, 0] <= .055)
                or np.any(record["foot_force"][ids, side] >= .5)
                or np.any(record["foot_force"][ids, 1-side] <= 10.)
                or np.any(record["clearance"][ids, side] <= 0.)):
                raise ValueError(f"Momentum snapshot does not meet supported forward-start criteria: {path}")
            eligible = record["previous_targets"][:, 5] == 0.
            record = {name: value[eligible] for name, value in record.items()}
            record["snapshot"] = [json.loads(encoded) for encoded in record["snapshot"]]
            if any((native["mass"], native["hot"]) != case[:2] for native in record["snapshot"]):
                raise ValueError(f"Incorrect mass or thermal snapshot: {path}")
            self.identity["cases"].append(
                {"case": case, "rows": int(eligible.sum()), "source_rows": n,
                 "file_sha256": item["file_sha256"], "integration_width": 257}
            )
            if eligible.any():
                self.rows[case] = record
        if not self.rows:
            raise ValueError("No occupied momentum start cases")


class MomentumTargets(nn.Module):
    """Interpret normalized actor outputs as deltas around the last absolute target."""

    def __init__(self, spec, slew_limits=None):
        super().__init__()
        lo, hi = torch.as_tensor(spec.command_ranges.T, dtype=torch.float32)
        self.absolute = ActionMap(lo, torch.as_tensor(spec.neutral, dtype=torch.float32), hi, stable_stance=True)
        self.register_buffer("lower", lo)
        self.register_buffer("upper", hi)
        kind = {"hip_yaw": .040, "hip_roll": .040, "hip_pitch": .070, "knee_pitch": .070,
                "ankle_pitch": .048, "ankle_roll": .048}
        scale = [kind.get(name.split("_", 1)[1], .012) for name in spec.names]
        limits = torch.as_tensor(scale if slew_limits is None else slew_limits, dtype=torch.float32)
        self.register_buffer("scale", limits.clone())

    def forward(self, raw, obs):
        previous = obs[:, OBS_DIM - COMMAND_DIM - N_JOINTS:OBS_DIM - COMMAND_DIM]
        prior = self.absolute(previous)
        targets = (prior + raw.clamp(-1., 1.) * self.scale).maximum(self.lower).minimum(self.upper)
        return torch.cat((targets[:, :5], torch.zeros_like(targets[:, 5:6]), targets[:, 6:]), dim=1)


class MomentumTask(RhythmTask):
    fields = RhythmTask.fields + ("episode_age", "last_landed", "seeded")
    extra_stats = ("bank_resets", "neutral_resets")

    def __init__(self, world, seed, bank, slew_limits=None):
        self.bank = bank
        self.records = [bank.rows.get(tuple(case)) for case in world.cases]
        if not any(row is not None for row in self.records):
            raise ValueError("None of the requested training cases match an occupied momentum state")
        device = world.device
        self.episode_age = torch.zeros(world.num_envs, dtype=torch.long, device=device)
        self.last_landed = torch.full_like(self.episode_age, -1)
        self.seeded = torch.zeros(world.num_envs, dtype=torch.bool, device=device)
        self.momentum_speeds = torch.tensor(SPEEDS, device=device)
        self.reset_counts = torch.zeros(2, dtype=torch.long, device=device)
        super().__init__(world, seed)
        self.action_model = MomentumTargets(world.spec, slew_limits).to(device)

    def reset(self, mask):
        ids = mask.nonzero().flatten()
        if not len(ids):
            return
        use = torch.rand(len(ids), device=self.dev, generator=self.random) < .75
        pairs = [(i, self.records[i]) for i, take in zip(ids.tolist(), use.tolist(), strict=True)
                 if take and self.records[i] is not None]
        neutral = mask.clone()
        if pairs:
            neutral[[i for i, _ in pairs]] = False
        if bool(neutral.any()):
            # The existing neutral reset writes only its chosen physical rows.
            # Keep cached last native solves for every live row.
            world = self.world
            fields = world.readback_fields()
            saved = {field: getattr(world, field) for field in fields}
            super().reset(neutral)
            for field in fields:
                getattr(world, field)[~neutral] = saved[field][~neutral]
        self.reset_counts[0] += len(pairs)
        self.reset_counts[1] += len(ids) - len(pairs)
        self.seeded[mask] = False
        self.episode_age[mask] = 0
        self.last_landed[mask] = -1
        self.requested_speed[ids] = self.momentum_speeds[
            torch.randint(len(SPEEDS), (len(ids),), device=self.dev, generator=self.random)]
        selected = {}
        indices = {}
        for i, source in pairs:
            row = int(torch.randint(len(source["integration"]), (1,), generator=self.random, device=self.dev))
            selected[i] = {**source["snapshot"][row], "integration": source["integration"][row]}
            indices[i] = row
        self.world.restore_selected(selected)
        for i, source in pairs:
            self.seed_moving_row(i, source, indices[i])

    def seed_moving_row(self, i, source, row):
        w = self.world
        side = int(source["swing"][row])
        self.seeded[i] = True
        self.tick[i] = STAND_TICKS
        self.phase[i] = torch.pi / 2.
        self.phase_sign[i] = 1. if side == 1 else -1.
        self.history[i] = self.to(source["history"][row])
        self.previous[i] = self.previous_encode.encode(self.to(source["previous_targets"][row]))
        torch.testing.assert_close(self.history[i, -1, -N_JOINTS:], self.previous[i], atol=2e-7, rtol=1e-5)
        self.com[i] = self.to(source["world_com"][row])
        self.velocity[i] = self.to(source["com_velocity"][row, :2])
        self.stand_anchor[i] = self.com[i, :2]
        self.start_heading[i] = w.torso_rot[i, :2, 0]
        self.foot[i] = w.foot_pos[i]
        self.foot_origin_z[i] = self.foot[i, :, 2]
        self.foot_origin_z[i, side] -= float(source["clearance"][row, side])
        self.unload_x[i] = 0.
        self.air_count[i] = 0
        w.foot_force[i] = self.to(source["foot_force"][row])
        self.command[i] = 0.
        self.command[i, CMD["velocity"]] = 1.
        self.command[i, CMD["body_vx"]] = self.requested_speed[i]

    def step_credit(self, step, healthy, active, progress):
        self.episode_age += 1
        qualified = step & healthy[:, None] & active[:, None] & (progress[:, None] > .02)
        one = qualified.sum(1) == 1
        side = qualified[:, 1].long()
        alternating = one & (self.last_landed >= 0) & (self.last_landed != side)
        credit = alternating & (self.episode_age >= STARTUP_TICKS)
        self.recent_credit = credit
        self.last_landed = torch.where(one, side, self.last_landed)
        return credit.float(), credit.sum()

    def step(self, raw):
        self.reset_counts.zero_()
        obs, reward, done, stats = super().step(raw)
        stats.update(zip(MomentumTask.extra_stats, self.reset_counts.unbind(), strict=True))
        return obs, reward, done, stats
