"""Synchronous sagittal hop task on the original R3 flat-ground plant."""

import math

from tensordict import TensorDict
import torch
from torch import nn

from .plant import PHYSICS_DT, POLICY_DT, SUBSTEPS

OBS = 63
CMD = 3
TICKS = 18
# The residual's raw scale is dimensionless. These limits apply in radians.
RESIDUAL = (.04, .07, .07, .05, .04, 0.) + (.11, .13, .24, .38, .34, .18) * 2


class HopTargets(nn.Module):
    """Shared-phase feed-forward posture with bounded native-radian residuals."""

    def __init__(self, spec):
        super().__init__()
        options = {"dtype": torch.float32}
        self.register_buffer("neutral", torch.tensor(spec.neutral, **options))
        self.register_buffer("limits", torch.tensor(spec.command_ranges.T, **options))
        self.register_buffer("scale", torch.tensor(RESIDUAL, **options))
        rows = torch.zeros(4, len(spec.names), **options)
        # Physical sagittal axes have opposite signs on the two sides.
        for side, sign in (("right", 1.), ("left", -1.)):
            hip, knee, ankle = [spec.names.index(f"{side}_{j}_pitch")
                                for j in ("hip", "knee", "ankle")]
            rows[0, [hip, knee, ankle]] = sign * torch.tensor([-.848, 1.131, -.288])
            rows[1, [hip, ankle]] = sign * torch.tensor([-1., 1.])
            rows[2, [hip, ankle]] = sign * torch.tensor([1., 0.])
            rows[3, [hip, ankle]] = sign * torch.tensor([0., 1.])
        self.register_buffer("directions", rows)
        centers = 2. * math.pi * torch.tensor([.22, .40, .62, .83])
        self.register_buffer("centers", torch.stack((centers.sin(), centers.cos())))
        self.register_buffer("widths", (2. * math.pi * torch.tensor([.22, .105, .16, .17])).cos())

    def forward(self, obs, command, raw):
        speed = command[:, :1].clamp(0., .65)
        moving = (speed / .10).clamp(0., 1.)
        # Lobe supports overlap smoothly: load, extension, retract, then absorb.
        lobes = ((command[:, 1:] @ self.centers - self.widths) / (1. - self.widths)).clamp(0., 1.)
        lobes = lobes.square() * (3. - 2. * lobes)
        load, extend, retract, land = lobes.split(1, dim=1)
        bend = moving * (.45 * load + .06 * extend + .23 * retract + .17 * land)
        forward = moving * (.035 * load + (.04 + .13 * speed) * extend
                            - .05 * retract - .025 * land)
        pitch = (.18 * obs[:, 0:1] + .016 * obs[:, 4:5]).clamp(-.09, .09)
        sole = (.065 * extend - .035 * land) * moving
        coeff = torch.cat((bend, forward, pitch, sole), dim=1)
        exploration = .09 + .91 * moving
        target = self.neutral + coeff @ self.directions + raw.tanh() * self.scale * exploration
        target = .70 * target + .30 * obs[:, 45:63]
        return torch.minimum(torch.maximum(target, self.limits[0]), self.limits[1])


class HopTask:
    """One full synchronous cycle spans the configurable period."""

    state_names = ("age", "start", "stop", "speed", "phase", "last_target", "heading",
                   "air", "one_contact", "launch_ready", "both_load_ticks", "launch_xy", "flight_count")

    def __init__(self, world, period, command_mps, seed):
        self.world = world
        self.dev = torch.device(world.device)
        self.period = period
        self.increment = math.tau * POLICY_DT / period
        self.command_mps = command_mps
        self.random = torch.Generator(device=self.dev).manual_seed(seed)
        self.targets = HopTargets(world.spec).to(self.dev)
        self.qadr = torch.as_tensor(world.spec.qpos_adr, device=self.dev)
        self.vadr = torch.as_tensor(world.spec.qvel_adr, device=self.dev)
        n = world.num_envs
        self.base_pose = torch.as_tensor(world.spec.stand, dtype=torch.float32, device=self.dev).repeat(n, 1)
        self.weight = world.masses * 9.81
        for name in ("age", "start", "stop", "air", "one_contact", "both_load_ticks", "flight_count"):
            setattr(self, name, torch.zeros(n, dtype=torch.long, device=self.dev))
        self.launch_ready = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.speed = torch.zeros(n, device=self.dev)
        self.phase = torch.zeros_like(self.speed)
        self.heading = torch.zeros(n, 2, device=self.dev)
        self.launch_xy = torch.zeros_like(self.heading)
        self.last_target = self.targets.neutral.repeat(n, 1)
        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev))

    def reset(self, mask):
        indices = mask.nonzero().flatten()
        if not len(indices):
            return
        self.world.reset(mask, qpos=self.base_pose)
        draw = torch.rand((len(indices), 3), device=self.dev, generator=self.random)
        self.age[indices] = 0
        self.start[indices] = (20 + 22 * draw[:, 0]).long()
        self.stop[indices] = self.start[indices] + ((4. + 2. * draw[:, 1]) / POLICY_DT).long()
        self.speed[indices] = self.command_mps * (.70 + .30 * draw[:, 2])
        self.phase[indices] = 0.
        self.last_target[indices] = self.targets.neutral
        self.heading[indices] = self.world.torso_rot[indices, :2, 0]
        self.launch_xy[indices] = self.world.qpos[indices, :2]
        self.air[indices] = 0
        self.one_contact[indices] = 0
        self.launch_ready[indices] = False
        self.both_load_ticks[indices] = 0
        self.flight_count[indices] = 0

    def command(self):
        moving = (self.age >= self.start) & (self.age < self.stop)
        return torch.stack((moving * self.speed, self.phase.sin(), self.phase.cos()), dim=1)

    def observe(self):
        world = self.world
        rotation = world.torso_rot
        body_velocity = torch.bmm(world.qvel[:, None, :3], rotation).squeeze(1)
        prop = torch.cat((rotation[:, 2, :], world.qvel[:, 3:6], body_velocity,
                          world.qpos.index_select(1, self.qadr), world.qvel.index_select(1, self.vadr),
                          self.last_target), dim=1)
        actor = torch.cat((prop, self.command()), dim=1).nan_to_num(0., 0., 0.)
        # Timing and flight history disambiguate otherwise identical critic observations.
        privileged = torch.stack(((self.age - self.start) * POLICY_DT, (self.stop - self.age) * POLICY_DT,
                                  self.weight / 200., self.air * PHYSICS_DT, self.one_contact * PHYSICS_DT,
                                  self.launch_ready.float(), self.flight_count / 10.), dim=1)
        return TensorDict({"actor": actor, "privileged": privileged},
                          batch_size=[world.num_envs], device=self.dev)

    def _contact_events(self, force, clearance, moving, heading_speed):
        world = self.world
        landed = torch.zeros_like(self.speed)
        takeoff = torch.zeros_like(self.speed)
        flight = torch.zeros_like(self.speed)
        bad_land = torch.zeros_like(self.speed)
        for slot in range(SUBSTEPS):
            loads = force[:, slot]
            contact = loads > 5.
            both = contact.all(1)
            one = contact.any(1) & ~both
            airborne = ~contact.any(1) & (clearance[:, slot] > .002).all(1)
            departure = moving & airborne & self.launch_ready & (self.air == 0) & (self.one_contact == 0)
            self.launch_xy = torch.where(departure[:, None], world.qpos[:, :2], self.launch_xy)
            live = (self.air > 0) | departure
            self.air = torch.where(live & airborne, self.air + 1, self.air)
            takeoff += departure * heading_speed.clamp(0., .5)
            flight += (live & airborne & moving) * heading_speed.clamp(0., .65)
            self.one_contact = torch.where(live & one, self.one_contact + 1, self.one_contact)
            travel = ((world.qpos[:, :2] - self.launch_xy) * self.heading).sum(1)
            touchdown = live & both
            qualifying = (self.air >= 4) & (travel >= .006)
            impact = (loads.sum(1) / self.weight - 1.7).clamp_min(0.)
            valid = touchdown & qualifying & (self.one_contact <= 2) & moving
            landed += valid * (1. + 4. * travel.clamp(0., .16)) / (1. + impact)
            self.flight_count += valid
            abort = live & (self.one_contact > 2)
            bad_land += ((touchdown & qualifying & (self.one_contact > 2)) | abort).float()
            end = touchdown | abort
            self.air = torch.where(end | ~moving, 0, self.air)
            self.one_contact = torch.where(end | ~moving, 0, self.one_contact)
            self.both_load_ticks = torch.where(both, self.both_load_ticks + 1, 0)
            self.launch_ready = ((self.launch_ready & ~live & ~one) | (self.both_load_ticks >= 2)) & moving
        return landed, takeoff, flight, bad_land

    def step(self, obs, raw):
        world = self.world
        actor = obs["actor"]
        cmd = actor[:, OBS:]
        moving = cmd[:, 0] > 0.
        target = self.targets(actor[:, :OBS], cmd, raw.nan_to_num(0., 0., 0.))
        delta = (target - self.last_target).square().mean(1)
        self.last_target = target
        world.advance(target)
        force = world.foot_load.nan_to_num(0., 0., 0.).clamp_min(0.)
        clearance = world.clearance.nan_to_num(0., 0., 0.)
        velocity = world.qvel.nan_to_num(0., 0., 0.)
        forward = (velocity[:, :2] * self.heading).sum(1)
        lateral = velocity[:, 1] * self.heading[:, 0] - velocity[:, 0] * self.heading[:, 1]
        heading = (world.torso_rot[:, :2, 0] * self.heading).sum(1)
        up = world.torso_rot[:, 2, 2]
        landed, launch, flight, bad_land = self._contact_events(force, clearance, moving, forward)
        force_ratio = force / self.weight[:, None, None]
        bilateral = (force > 5.).all(2)
        unilateral = ((force > 5.).sum(2) == 1).float().mean(1)
        impact = (force_ratio.sum(2).amax(1) - 2.).clamp(0., 5.)
        impulse = (force_ratio.min(2).values * 2. - 1.).clamp(0., 2.).mean(1)
        push_window = (cmd[:, 1] > 0.) & (cmd[:, 2] < 0.)
        slip = (force_ratio * world.slip_speed.nan_to_num(0., 0., 0.)).sum(2).mean(1)
        # Positive motion reward is gated by support symmetry and real contact events.
        track = 1.5 * (1. - ((forward - cmd[:, 0]) / .32).square()).clamp(-1., 1.)
        activity = (track * bilateral.float().mean(1) * .40
                    + 2.0 * impulse * push_window
                    + 9. * flight / SUBSTEPS + 2. * launch
                    - 2.2 * unilateral - 1.3 * slip)
        quiet = (.8 * bilateral.float().mean(1) - 5. * velocity[:, :2].square().sum(1)
                 - .18 * velocity[:, 3:6].square().sum(1))
        reward = POLICY_DT * (torch.where(moving, activity, quiet)
                              - 3.5 * lateral.square() - 4. * (1. - heading)
                              - 5. * (1. - up) - .05 * velocity[:, 3:6].square().sum(1)
                              - .75 * impact.square() - 2. * delta)
        reward += .55 * landed - .16 * bad_land
        healthy = (~world.invalid & raw.isfinite().all(1) & reward.isfinite()
                   & (up > .72) & (world.torso_com[:, 2] > .18)
                   & (world.rom_excess.amax(1) <= .012) & (world.forbidden.amax(1) <= .5)
                   & (world.self_pen.amin(1) >= -.002))
        reward = torch.where(healthy, reward, -2.)
        self.age += 1
        keep_clock = moving & (self.age < self.stop)
        self.phase = torch.where(keep_clock, (self.phase + self.increment).remainder(math.tau), 0.)
        complete = self.age >= self.stop + round(1.7 / POLICY_DT)
        still = (velocity[:, :2].norm(dim=1) < .06) & bilateral.all(1) & (up > .96) & (heading > .98)
        reward += (complete & healthy & still & (self.flight_count >= 2)) * .8
        done = ~healthy | complete
        stats = torch.stack((reward.sum(), moving.sum(), (moving * forward).sum(),
                             (landed > 0.).sum(), (launch > 0.).sum(), (bad_land > 0.).sum(),
                             (~healthy).sum(), complete.sum(),
                             (complete & healthy & still & (self.flight_count >= 2)).sum()))
        self.reset(done)
        return self.observe(), reward, done, stats

    def snapshot(self):
        return {"world": self.world.snapshot(), "random": self.random.get_state(),
                "states": {name: getattr(self, name).clone() for name in self.state_names}}

    def restore(self, checkpoint):
        self.world.restore(checkpoint["world"])
        self.random.set_state(checkpoint["random"].cpu())
        for name, value in checkpoint["states"].items():
            getattr(self, name).copy_(value)
