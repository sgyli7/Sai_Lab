"""PPO task for repeated phase-conditioned support on native R3 worlds."""

import math

import numpy as np
import torch
from tensordict import TensorDict
from torch import nn

from .plant import POLICY_DT, NativeWorld
from .policy import (COMMAND_DIM, COMMAND_NAMES, HISTORY, N_JOINTS, OBS_DIM,
                     ActionMap, observation, student_frame)


ACTOR_DIM = OBS_DIM + 2
TRAIN_SPEEDS = (0.12, 0.18, 0.24, 0.30)
STAND_TICKS = 50
WALK_TICKS = 300
EPISODE_TICKS = 450
CMD = {name: i for i, name in enumerate(COMMAND_NAMES)}


def gait_hz(speed):
    return .75 + 1.15 * speed


class RhythmTargets(nn.Module):
    """Map normalized updates around a slightly flexed standing pose."""

    def __init__(self, spec):
        super().__init__()
        center = np.asarray(spec.neutral).copy()
        scale = np.full(N_JOINTS, .10)
        limits = {"hip_yaw": .30, "hip_roll": .38, "hip_pitch": .60,
                  "knee_pitch": .60, "ankle_pitch": .44, "ankle_roll": .26}
        for i, name in enumerate(spec.names):
            side, joint = name.split("_", 1)
            if side not in ("left", "right"):
                continue
            scale[i] = limits[joint]
            sign = 1. if side == "right" else -1.
            center[i] += sign * {"hip_pitch": -.03, "knee_pitch": .06,
                                 "ankle_pitch": -.03}.get(joint, 0.)
        self.register_buffer("center", torch.tensor(center, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.register_buffer("neutral", torch.tensor(np.asarray(spec.neutral), dtype=torch.float32))
        self.register_buffer("lower", torch.tensor(np.asarray(spec.command_ranges)[:, 0], dtype=torch.float32))
        self.register_buffer("upper", torch.tensor(np.asarray(spec.command_ranges)[:, 1], dtype=torch.float32))

    def forward(self, raw, obs):
        command = obs[:, OBS_DIM - COMMAND_DIM:OBS_DIM]
        previous = obs[:, OBS_DIM - COMMAND_DIM - N_JOINTS:OBS_DIM - COMMAND_DIM]
        span = torch.where(previous < 0., self.neutral - self.lower, self.upper - self.neutral)
        prior_target = self.neutral + previous * span
        moving = command[:, CMD["velocity"]:CMD["velocity"] + 1] > .5
        amplitude = torch.where(moving, .85, .32)
        desired = (self.center + raw.clamp(-1., 1.) * self.scale * amplitude)
        desired = desired.maximum(self.lower).minimum(self.upper)
        # The engine sees temporally coherent positions even when PPO samples
        # independent exploration draws. This also exists in the export graph.
        limit = torch.where(moving, .035, .013)
        delta = .24 * (desired - prior_target)
        targets = prior_target + delta.maximum(-limit).minimum(limit)
        targets = targets.maximum(self.lower).minimum(self.upper)
        # This phase-based locomotion skill maintains a closed jaw throughout.
        return torch.cat((targets[:, :5], torch.zeros_like(targets[:, 5:6]), targets[:, 6:]), dim=1)


def terrain_starts(cases):
    """Pick actual heightfield starts with deformed ground under both shoes."""
    from .terrain import ground_heights, load_terrain_model

    offsets = {}
    for mass, _hot, *scene in cases:
        terrain = scene[0] if scene else "flat"
        key = mass, terrain
        if key in offsets:
            continue
        if terrain == "flat":
            offsets[key] = np.zeros(3)
            continue
        model = load_terrain_model(*key)
        reference = NativeWorld(mass, model=model)
        feet = np.stack([reference.data.site(f"{s}_foot_center").xpos[:2] for s in ("left", "right")])
        # Deterministic, spatially separated from the original flat spawn apron.
        grid = np.linspace(-1.4, 1.4, 21)
        x, y = np.meshgrid(grid, grid)
        xy = np.column_stack((x.ravel(), y.ravel()))
        xy = xy[(np.linalg.norm(xy, axis=1) > .64) & (np.linalg.norm(xy, axis=1) < 1.6)]
        floor = model.geom("ground").pos[2]
        height = ground_heights(model, xy[:, None, :] + feet) - floor
        eligible = (height.min(axis=1) > .0015) & (np.ptp(height, axis=1) < .0015)
        if not eligible.any():
            raise RuntimeError(f"No balanced two-sole heightfield start for {terrain}")
        ids = np.flatnonzero(eligible)
        best = ids[np.argmax(height[ids].mean(axis=1) - np.ptp(height[ids], axis=1))]
        offsets[key] = np.r_[xy[best], height[best].max() + .0008]
    return np.stack([offsets[(m, s[0] if s else "flat")] for m, _h, *s in cases])


class RhythmTask:
    """Actual support is training feedback. The actor gets a nominal clock and proprioception."""

    fields = ("tick", "requested_speed", "phase", "phase_sign", "history", "previous", "com", "velocity",
              "foot", "foot_origin_z", "unload_x", "air_count", "stand_anchor", "start_heading", "command")

    def __init__(self, world, seed):
        self.world = world
        self.dev = world.device
        n = world.num_envs
        spec = world.spec
        self.random = torch.Generator(device=self.dev).manual_seed(seed)
        self.action_model = RhythmTargets(spec).to(self.dev)
        self.qadr = self.to(spec.qpos_adr, torch.long)
        self.vadr = self.to(spec.qvel_adr, torch.long)
        self.stand = self.to(spec.stand)
        self.neutral = self.to(spec.neutral)
        self.bounds = self.to(spec.hard_ranges)
        self.spawn = self.to(terrain_starts(world.cases))
        self.previous_encode = ActionMap(self.to(spec.command_ranges[:, 0]), self.neutral,
                                         self.to(spec.command_ranges[:, 1])).to(self.dev)
        self.tick = torch.zeros(n, device=self.dev, dtype=torch.long)
        self.requested_speed = self.tick.float()
        self.phase = self.tick.float()
        self.phase_sign = torch.ones_like(self.phase)
        self.history = torch.zeros(n, HISTORY, (OBS_DIM - COMMAND_DIM) // HISTORY, device=self.dev)
        self.previous = torch.zeros(n, N_JOINTS, device=self.dev)
        self.com = torch.zeros_like(world.torso_com)
        self.velocity = torch.zeros(n, 2, device=self.dev)
        self.foot = torch.zeros_like(world.foot_pos)
        self.foot_origin_z = torch.zeros(n, 2, device=self.dev)
        self.unload_x = torch.zeros_like(self.foot_origin_z)
        self.air_count = torch.zeros(n, 2, device=self.dev, dtype=torch.long)
        self.stand_anchor = torch.zeros_like(self.velocity)
        self.start_heading = torch.zeros_like(self.velocity)
        self.command = torch.zeros(n, COMMAND_DIM, device=self.dev)
        self.speed_choices = self.to(TRAIN_SPEEDS)
        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev))

    def to(self, values, dtype=torch.float32):
        return torch.as_tensor(np.asarray(values).copy(), device=self.dev, dtype=dtype)

    def frame(self):
        w = self.world
        return student_frame(w.qpos, w.qvel, self.previous, self.qadr, self.vadr, self.neutral)

    def reset(self, mask):
        ids = mask.nonzero().squeeze(1)
        if not len(ids):
            return
        w = self.world
        perturbation = torch.rand(len(ids), 14, device=self.dev, generator=self.random) - .5
        q = self.stand.repeat(len(ids), 1)
        q[:, :3] += self.spawn[ids]
        yaw = perturbation[:, 0] * .10
        q[:, 3], q[:, 6] = torch.cos(yaw), torch.sin(yaw)
        legs = self.qadr[6:]
        q[:, legs] = (q[:, legs] + perturbation[:, 1:13] * .002).maximum(
            self.bounds[6:, 0]).minimum(self.bounds[6:, 1])
        qpos, qvel = w.qpos.clone(), w.qvel.clone()
        qpos[ids], qvel[ids] = q, 0.
        w.reset(mask, qpos=qpos, qvel=qvel)
        self.tick[ids] = 0
        self.requested_speed[ids] = self.speed_choices[(perturbation[:, 13] * 4 + 2.).long()]
        self.previous[ids] = 0.
        self.phase[ids] = 0.
        self.phase_sign[ids] = torch.where(perturbation[:, 0] > 0., 1., -1.)
        self.com[ids] = w.torso_com[ids]
        self.velocity[ids] = 0.
        self.stand_anchor[ids] = self.com[ids, :2]
        self.start_heading[ids] = w.torso_rot[ids, :2, 0]
        self.foot[ids] = w.foot_pos[ids]
        self.foot_origin_z[ids] = self.foot[ids, :, 2]
        self.unload_x[ids] = 0.
        self.air_count[ids] = 0
        self.command[ids] = 0.
        self.command[ids, CMD["stand"]] = 1.
        self.history[ids] = self.frame()[ids, None]

    def clock(self):
        active = self.command[:, CMD["velocity"]]
        angle = self.phase + torch.where(self.phase_sign > 0., 0., math.pi)
        return torch.stack((torch.sin(angle), torch.cos(angle)), dim=1) * active[:, None]

    def actor_obs(self):
        return torch.cat((observation(self.history, self.command), self.clock()), dim=1).nan_to_num()

    def observe(self):
        w = self.world
        feet = (w.foot_pos - w.torso_com[:, None, :]).flatten(1)
        privileged = torch.cat((w.torso_com[:, 2:3], self.velocity, feet,
                                w.foot_force / 100., w.support_metrics, w.thermal), dim=1).nan_to_num()
        return TensorDict({"actor": self.actor_obs(), "privileged": privileged}, batch_size=[w.num_envs])

    def step_credit(self, step, healthy, active, progress):
        return step.sum(1), (step & healthy[:, None] & active[:, None]).sum()

    def measured_gait(self, intended_clear, healthy, active):
        return None

    def step(self, raw):
        w = self.world
        targets = self.action_model(raw, self.actor_obs())
        previous = self.previous
        self.previous = self.previous_encode.encode(targets)
        w.advance(targets)
        speed = self.command[:, CMD["body_vx"]]
        active = self.command[:, CMD["velocity"]] > .5
        velocity = (w.torso_com[:, :2] - self.com[:, :2]) / POLICY_DT
        self.velocity.lerp_(velocity, .18)
        self.com.copy_(w.torso_com)
        progress = (self.velocity * self.start_heading).sum(1)
        drift = torch.abs((self.velocity[:, 0] * self.start_heading[:, 1]) -
                          (self.velocity[:, 1] * self.start_heading[:, 0]))
        phase = self.clock()[:, 0]
        intended_clear = torch.stack(((-phase).clamp_min(0), phase.clamp_min(0)), dim=1)
        foot_height = w.foot_pos[:, :, 2] - self.foot_origin_z
        loads = w.foot_force
        effective_air = (loads < .5) & (loads.flip(1) > 10.) & (foot_height > .006)
        forward_foot = (w.foot_pos[:, :, :2] * self.start_heading[:, None]).sum(2)
        self.unload_x = torch.where(effective_air & (self.air_count == 0), forward_foot, self.unload_x)
        step = ((self.air_count >= 2) & (loads > 5.) & (forward_foot - self.unload_x > .008))
        self.air_count = torch.where(effective_air, self.air_count + 1,
                                     torch.where(loads > 5., 0, self.air_count))
        self.foot_origin_z = torch.where(loads > 10., w.foot_pos[:, :, 2], self.foot_origin_z)
        actual_upright = w.torso_rot[:, 2, 2]
        measured = w.support_metrics
        healthy = ((measured[:, 5] <= .001) & (measured[:, 6] <= .5) & (measured[:, 7] >= -1.e-6)
                   & ~w.invalid & (actual_upright > .88))
        stance_speed = ((w.foot_pos[:, :, :2] - self.foot[:, :, :2]).norm(dim=2) / POLICY_DT)
        slip = torch.where(loads > 20., (stance_speed / .3).clamp(0., 2.), 0.).mean(1)
        self.foot.copy_(w.foot_pos)
        height_shape = torch.exp(-((foot_height - .025 * intended_clear) / .018).square())
        swing_score = (intended_clear * effective_air * height_shape).sum(1)
        contact_following = (intended_clear * (loads < 1.) * (loads.flip(1) > 10.)).sum(1)
        speed_error = (progress - speed).abs()
        velocity_reward = (1.3 * (-speed_error.square() / .10**2).exp()
                           + .65 * (progress / speed.clamp_min(.07)).clamp(-1., 1.))
        feedback = self.measured_gait(intended_clear, healthy, active)
        if feedback is not None:
            step, swing_score, contact_following, slip, velocity_ready = feedback
            velocity_reward *= velocity_ready
        credited_steps, reported_steps = self.step_credit(step, healthy, active, progress)
        travel_reward = (velocity_reward + 1.1 * swing_score + .30 * contact_following + .8 * credited_steps
                         - .15 * slip - .25 * (drift / .10).clamp(max=3.))
        departure = (w.torso_com[:, :2] - self.stand_anchor).norm(dim=1)
        stationary = (1.1 * (-(self.velocity.norm(dim=1) / .035).square()).exp()
                      + .50 * (loads.min(1).values > 10.)
                      + .15 * (-(departure / .050).square()).exp())
        reward = .4 * actual_upright + torch.where(active, travel_reward, stationary)
        reward -= .06 * (self.previous - previous).square().mean(1)
        reward = torch.where(healthy, reward, -5.)
        stats = {"reward": reward.sum(), "unsafe_ticks": (~healthy).sum(), "active_ticks": active.sum(),
                 "healthy_steps": reported_steps,
                 "active_forward_sum_m_s": torch.where(active & healthy, progress, 0.).sum()}
        self.tick += 1
        entering_stop = self.tick == WALK_TICKS
        self.stand_anchor[entering_stop] = w.torso_com[entering_stop, :2]
        self.phase = (self.phase + active * (2. * math.pi * POLICY_DT) * gait_hz(speed)) % (2. * math.pi)
        late = (self.tick >= STAND_TICKS) & (self.tick < WALK_TICKS)
        self.command[:, CMD["stand"]] = (~late).float()
        self.command[:, CMD["velocity"]] = late.float()
        self.command[:, CMD["body_vx"]] = late * self.requested_speed
        self.history = torch.cat((self.history[:, 1:], self.frame()[:, None]), dim=1)
        done = (~healthy) | (self.tick == EPISODE_TICKS)
        self.reset(done)
        return self.observe(), reward, done, stats

    def snapshot(self):
        return {"world": self.world.snapshot(), "rng": self.random.get_state(),
                **{field: getattr(self, field).clone() for field in self.fields}}

    def restore(self, state):
        self.world.restore(state["world"])
        self.random.set_state(state["rng"].cpu())
        for field in self.fields:
            setattr(self, field, state[field].to(self.dev))
