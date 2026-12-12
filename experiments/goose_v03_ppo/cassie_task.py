"""The conditional running task shared by flat GPU and native CPU sampling."""
from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
from tensordict import TensorDict
from torch import nn

from .direct_locomotion import TARGET_SCALE, resting_center
from .fast_run_refine import imu_yaw_increment
from .fast_task import FORBIDDEN_N, ROM_FAILURE_RAD, ROM_STRICT_RAD, SELF_FAILURE_M, SELF_STRICT_M
from .plant import PHYSICS_DT, POLICY_DT, STATE, SUBSTEPS, load_model
from .policy import ActionMap, BEAK_AXIS, FRAME_DIM, N_JOINTS, student_frame

OBS_WIDTH = FRAME_DIM + 6
ACTIVE_AXES = tuple(i for i in range(N_JOINTS) if i != BEAK_AXIS)
ENTRY_TICKS = 30
BLEND_TICKS = 6
RAMP_TICKS = 10
MAX_STOP_TICKS = 26
GRAVITY = 9.81
FOOT_FORCE_N = .5


def smoothstep(fraction):
    return fraction * fraction * (3. - 2. * fraction)


def swing_ratio(frequency, hint_s):
    return (.5 + frequency * hint_s) / .9


def entry_phase(sole_height):
    left_minus_right = sole_height[..., 0] - sole_height[..., 1]
    return torch.where(left_minus_right < -.005, .30,
                       torch.where(left_minus_right > .005, .80, .05))


def swing_weight(phase, ratio):
    """Roadrunner linear clock with the exact 20% swing transition."""
    phase = phase.remainder(1.)
    edge = .1 * ratio
    return torch.minimum((phase - (1. - ratio)) / edge, (1. - phase) / edge).clamp(0., 1.)


def yaw(quaternion):
    w, x, y, z = quaternion.unbind(-1)
    return torch.atan2(2. * (w * z + x * y), 1. - 2. * (y.square() + z.square()))


class RunTargets(nn.Module):
    """Map the 17 Gaussian channels to the official 18 absolute targets."""

    def __init__(self, spec):
        super().__init__()
        lower, upper = torch.as_tensor(spec.command_ranges.T, dtype=torch.float32)
        neutral = torch.as_tensor(spec.neutral, dtype=torch.float32)
        self.previous_command = ActionMap(lower, neutral, upper)
        axes = torch.tensor(ACTIVE_AXES, dtype=torch.long)
        all_center = torch.as_tensor(resting_center(spec, .30), dtype=torch.float32)
        all_scale = torch.tensor(TARGET_SCALE, dtype=torch.float32)
        self.register_buffer("center", all_center[axes])
        self.register_buffer("scale", all_scale[axes])
        self.register_buffer("low", lower[axes])
        self.register_buffer("high", upper[axes])
        self.register_buffer("open_range", torch.tensor([
            spec.names[i].endswith(("hip_pitch", "knee_pitch", "ankle_pitch")) for i in ACTIVE_AXES
        ], dtype=torch.bool))

    def forward(self, raw, obs):
        scaled = torch.where(self.open_range, raw, raw.clamp(-1., 1.))
        desired = torch.maximum(torch.minimum(self.center + self.scale * scaled, self.high), self.low)
        previous = self.previous_command(obs[..., FRAME_DIM - N_JOINTS:FRAME_DIM])
        previous_active = torch.cat((previous[..., :BEAK_AXIS], previous[..., BEAK_AXIS + 1:]), dim=-1)
        filtered = previous_active + .55 * (desired - previous_active)
        return torch.cat((filtered[..., :BEAK_AXIS], torch.zeros_like(filtered[..., :1]),
                          filtered[..., BEAK_AXIS:]), dim=-1)


class EntryReservoir:
    """Sample CPU-verified entries uniformly within the requested support stratum."""

    def __init__(self, world, bank):
        self.dev = torch.device(world.device)
        self.world = world
        cases = tuple(dict.fromkeys(world.cases))
        rows = []
        groups = {}
        for key in cases:
            entries = bank[key]
            indices = []
            for side in (-1, 0, 1):
                matches = [entry for entry in entries if entry["side"] == side]
                if not matches:
                    raise ValueError(f"Missing recorded entry for {key}, support {side}")
                index = len(rows)
                rows.extend(matches)
                indices.append((index, len(matches)))
            groups[key] = indices
        self.sampler = torch.tensor([groups[c] for c in world.cases], device=self.dev)
        self.rows = rows
        for field in ("qpos", "qvel", "target", "speed"):
            setattr(self, field, torch.as_tensor(np.asarray([row[field] for row in rows]),
                                                 dtype=torch.float32, device=self.dev))
        if hasattr(world, "reset_from_bank"):
            self._pack_native_reset()

    def _pack_native_reset(self):
        keys = {"thermal": "thermal", "accumulator": "thermal_accumulator",
                "history": "hr_heat_history", "motor_v": "motor_v", "count": "thermal_count",
                "armed": "budget_armed", "reduced": "budget_reduced",
                "recover_count": "budget_recover_count"}
        self.drive = {name: torch.as_tensor(np.array([row["snapshot"]["drive"][native] for row in self.rows]),
                                             device=self.dev) for name, native in keys.items()}
        models = {mass: load_model(mass) for mass in ("light", "heavy")}
        data = {mass: mujoco.MjData(model) for mass, model in models.items()}
        values = {"time": [], "qacc_warmstart": [], "ctrl": []}
        for row in self.rows:
            state = row["snapshot"]
            mass = state["mass"]
            boundary = data[mass]
            mujoco.mj_setState(models[mass], boundary, state["integration"], STATE)
            values["time"].append(boundary.time)
            values["qacc_warmstart"].append(boundary.qacc_warmstart.copy())
            values["ctrl"].append(boundary.ctrl.copy())
        self.integration = {k: torch.as_tensor(np.asarray(v), device=self.dev) for k, v in values.items()}
        self.drive["sent"] = self.integration["ctrl"].float()
        self.current = torch.zeros(self.world.num_envs, dtype=torch.long, device=self.dev)

    def sample(self, indices, mask, draws):
        side = (draws[:, 0] >= .25).long() + (draws[:, 0] >= .625).long()
        ranges = self.sampler[indices, side]
        choice = ranges[:, 0] + (draws[:, 1] * ranges[:, 1]).long()
        if hasattr(self.world, "reset_from_bank"):
            self.current[indices] = choice
            c = self.current
            self.world.reset_from_bank(mask, self.qpos[c], self.qvel[c],
                                       {k: v[c] for k, v in self.drive.items()},
                                       {k: v[c] for k, v in self.integration.items()})
        else:
            snapshots = [self.rows[i]["snapshot"] for i in choice.cpu().tolist()]
            self.world.restore_selected(indices.cpu().tolist(), snapshots)
        return self.target[choice], self.speed[choice]


class CassieRunTask:
    """One episode is a running transition, steady forward motion, and a stop request."""

    state_fields = (
        "ticks", "run_ticks", "phase", "initial_speed", "desired_speed", "desired_frequency",
        "desired_ratio", "heading_error", "heading_quat", "forward", "lateral", "anchor",
        "last_target", "com_history", "last_lift", "lift_change",
    )

    def __init__(self, world, bank, seed=17, update=1):
        self.world = world
        self.dev = torch.device(world.device)
        self.num_envs = world.num_envs
        self.random = torch.Generator(device=self.dev).manual_seed(seed)
        self.update = update
        self.reservoir = EntryReservoir(world, bank)
        self.actions = RunTargets(world.spec).to(self.dev)
        self.qadr = torch.as_tensor(world.spec.qpos_adr, device=self.dev)
        self.vadr = torch.as_tensor(world.spec.qvel_adr, device=self.dev)
        self.neutral = self.actions.previous_command.neutral

        for field in ("ticks", "run_ticks"):
            setattr(self, field, self.zeros(dtype=torch.long))
        for field in ("phase", "initial_speed", "desired_speed", "desired_frequency", "desired_ratio",
                      "heading_error", "last_lift", "lift_change"):
            setattr(self, field, self.zeros())
        self.heading_quat = self.zeros(4)
        self.forward = self.zeros(2)
        self.lateral = self.zeros(2)
        self.anchor = self.zeros(N_JOINTS)
        self.last_target = self.zeros(N_JOINTS)
        self.com_history = self.zeros(round(.1 / PHYSICS_DT), 2)
        self.substep_offsets = torch.arange(SUBSTEPS, device=self.dev) * PHYSICS_DT
        self.mg = world.masses * GRAVITY
        self.force_scale = (75. / 31.) * world.masses
        self.reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.dev))

    def zeros(self, *dims, dtype=torch.float32):
        return torch.zeros((self.num_envs, *dims), dtype=dtype, device=self.dev)

    def reset(self, mask):
        indices = mask.nonzero(as_tuple=True)[0]
        if indices.numel() == 0:
            return
        draws = torch.rand(len(indices), 7, device=self.dev, generator=self.random)
        target, speed = self.reservoir.sample(indices, mask, draws)
        self.anchor[indices] = target
        self.last_target[indices] = target
        self.initial_speed[indices] = speed.clamp(0., 1.35)
        if self.update <= 250:
            desired = .4 + draws[:, 2] * .45
            frequency = 1.4 + draws[:, 4] * .4
            hint = .025 + draws[:, 5] * .025
        else:
            desired = torch.where(draws[:, 3] < .5, .65 + draws[:, 2] * .25, .40 + draws[:, 2] * .95)
            frequency = 1.2 + draws[:, 4] * 1.2
            hint = .025 + draws[:, 5] * .050
        self.desired_speed[indices] = desired
        self.desired_frequency[indices] = frequency
        self.desired_ratio[indices] = swing_ratio(frequency, hint)
        time = torch.where(draws[:, 6] < .25, 60, 12)
        self.run_ticks[indices] = time * round(1. / POLICY_DT)
        self.ticks[indices] = 0
        heights = self.world.sole_height[indices]
        self.phase[indices] = entry_phase(heights)
        head = yaw(self.world.qpos[indices, 3:7])
        self.heading_error[indices] = 0.
        self.heading_quat[indices] = torch.stack((torch.cos(head / 2.), torch.zeros_like(head),
                                                  torch.zeros_like(head), torch.sin(head / 2.)), dim=1)
        forward = torch.stack((head.cos(), head.sin()), dim=1)
        self.forward[indices] = forward
        self.lateral[indices] = torch.stack((-head.sin(), head.cos()), dim=1)
        com = self.world.torso_com[indices, :2]
        # The measured 100 ms entry speed initializes the causal displacement
        # window until 20 new physical samples have been collected.
        lag = PHYSICS_DT * torch.arange(self.com_history.shape[1], 0, -1, device=self.dev)
        heading_vel = forward * speed[:, None]
        self.com_history[indices] = com[:, None] - lag[None, :, None] * heading_vel[:, None]
        self.last_lift[indices] = (heights[:, 0] - heights[:, 1]).abs()
        self.lift_change[indices] = 0.

    def timing(self):
        up = smoothstep((self.ticks / ENTRY_TICKS).clamp(0., 1.))
        down = smoothstep(((self.ticks - self.run_ticks) / RAMP_TICKS).clamp(0., 1.))
        speed = (self.initial_speed + (self.desired_speed - self.initial_speed) * up) * (1. - down)
        frequency = 1.6 + (self.desired_frequency - 1.6) * up * (1. - down)
        ratio = .4 + (self.desired_ratio - .4) * up * (1. - down)
        return speed, frequency, ratio

    def observations(self):
        world = self.world
        prior = self.actions.previous_command.encode(self.last_target)
        frame = student_frame(world.qpos, world.qvel, prior, self.qadr, self.vadr, self.neutral)
        angle = math.tau * self.phase
        speed, frequency, ratio = self.timing()
        controls = torch.stack((speed, self.heading_error, angle.sin(), angle.cos(), frequency, ratio), dim=-1)
        actor = torch.cat((frame, controls), dim=-1)
        delta = (world.torso_com[:, :2] - self.com_history[:, 0]) / .1
        vx = (delta * self.forward).sum(-1)
        vy = (delta * self.lateral).sum(-1)
        priv = torch.cat((torch.stack((vx, vy), dim=1), world.foot_load[:, -1] / self.mg[:, None],
                          world.thermal), dim=-1)
        return TensorDict({"actor": actor, "privileged": priv}, batch_size=[self.num_envs])

    def reward(self, request, frequency, ratio, issued):
        w = self.world
        fz = w.foot_load.clamp_min(0.)
        foot_vel = torch.where(fz > FOOT_FORCE_N, w.slip_speed, w.foot_site_speed)
        phase = self.phase[:, None] + frequency[:, None] * self.substep_offsets
        weights = swing_weight(torch.stack((phase, phase + .5), dim=2), ratio[:, None, None])
        gait = torch.exp(-weights * fz / self.force_scale[:, None, None]
                         - (1. - weights) * foot_vel).mean(dim=2)
        static = torch.exp(-weights * (.5 * self.mg / self.force_scale)[:, None, None]).mean(dim=2)
        lateral_transfer = (weights[..., 1] - weights[..., 0]) * (
            (fz[..., 0] - fz[..., 1]) / self.mg[:, None]).clamp(-1., 1.)
        new_com = w.substep_com[..., :2]
        vxy = (new_com - self.com_history[:, :SUBSTEPS]) / .1
        vx = (vxy * self.forward[:, None]).sum(2)
        vy = (vxy * self.lateral[:, None]).sum(2)
        goal = request[:, None]
        alignment = (vx * goal / goal.square().clamp_min(.20**2)).clamp(-1., 1.)
        gaussian = torch.exp(-((vx-goal).square() + vy.square()) / .15**2)
        tracking = .5 * (alignment + gaussian - torch.exp(-goal.square() / .15**2))
        orient = (w.substep_quat * self.heading_quat[:, None]).sum(-1).square().clamp(0., 1.)
        upright = torch.exp(-30. * (1. - orient))
        smoothness = torch.exp(-8. * (issued - self.last_target).abs().sum(dim=1) / len(ACTIVE_AXES))
        electrical = torch.minimum(w.leg_gain.amin(2), w.pack_gain)
        rom = w.rom_excess.amax(1)
        penetration = w.self_pen.amin(1)
        soft = 1.5 * ((rom - ROM_STRICT_RAD) / (ROM_FAILURE_RAD - ROM_STRICT_RAD)).clamp(0., 1.)
        soft += .90 * ((-penetration + SELF_STRICT_M) / .00075).clamp(0., 1.)
        value = POLICY_DT * (.40 * (gait - static) + .30 * tracking
                             + .10 * alignment.clamp_min(0.) * lateral_transfer
                             + .10 * (upright - 1.) + .05 * (smoothness[:, None] - 1.)
                             + .05 * (electrical - 1.) - soft[:, None]).mean(1)
        self.com_history = torch.cat((self.com_history[:, SUBSTEPS:], new_com), dim=1)
        return value, vx.mean(1), (gait - static).mean(1)

    @torch.no_grad()
    def step(self, raw, obs):
        speed, frequency, ratio = self.timing()
        predicted = self.actions(raw, obs["actor"])
        blend = smoothstep(((self.ticks + 1) / BLEND_TICKS).clamp(0., 1.))
        issued = self.anchor + blend[:, None] * (predicted - self.anchor)
        self.world.advance(issued)
        w = self.world
        if torch.any(w.overflow != 0):
            raise RuntimeError("Incomplete GPU contact solve. Reduce no physics constraints.")
        reward, forward_speed, gait = self.reward(speed, frequency, ratio, issued)
        nonfinite = ~reward.isfinite() | ~issued.isfinite().all(1)
        if torch.any(nonfinite):
            raise RuntimeError("Nonfinite Cassie action or reward")
        fallen = (w.torso_rot[:, 2, 2] < .65) | (w.torso_com[:, 2] < .18)
        failed = (w.invalid | fallen | (w.rom_excess.amax(1) > ROM_FAILURE_RAD)
                  | (w.forbidden.amax(1) > FORBIDDEN_N) | (w.self_pen.amin(1) < SELF_FAILURE_M))
        reward = torch.where(failed, -5., reward)
        increment, _ = imu_yaw_increment(obs["actor"][:, :6])
        self.heading_error = (self.heading_error + increment + math.pi).remainder(math.tau) - math.pi
        self.phase = (self.phase + POLICY_DT * frequency).remainder(1.)
        self.last_target.copy_(issued)
        lift = (w.sole_height[:, 0] - w.sole_height[:, 1]).abs()
        change = lift - self.last_lift
        apex = (self.last_lift >= .005) & (self.lift_change > 0.) & (change <= 0.)
        self.last_lift.copy_(lift)
        self.lift_change.copy_(change)
        self.ticks.add_(1)
        stopping = self.ticks - self.run_ticks
        handoff = (stopping >= MAX_STOP_TICKS) | ((stopping >= RAMP_TICKS) & apex)
        done = failed | handoff
        stats = torch.stack((reward.mean(), forward_speed.mean(), gait.mean(),
                             failed.sum(), (handoff & ~failed).sum(), self.ticks.float().mean(),
                             raw.abs().amax()))
        self.reset(done)
        return self.observations(), reward, done, stats

    def snapshot(self):
        return {"world": self.world.snapshot(), "update": self.update, "rng": self.random.get_state(),
                "fields": {name: getattr(self, name).clone() for name in self.state_fields}}

    def restore(self, snapshot):
        self.world.restore(snapshot["world"])
        self.random.set_state(snapshot["rng"].cpu())
        self.update = snapshot["update"]
        for name in self.state_fields:
            getattr(self, name).copy_(snapshot["fields"][name])
