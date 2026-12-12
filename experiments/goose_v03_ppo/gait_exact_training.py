"""Training-only contact sequencing over all four native physical solves."""

import torch

from .gait_momentum import STARTUP_TICKS, MomentumTask
from .plant import SUBSTEPS


class ExactStepTracker:
    fields = ("air_count", "qualified_air", "unload_x", "seen_swing")

    def __init__(self, count, device):
        self.air_count = torch.zeros(count, 2, dtype=torch.long, device=device)
        self.qualified_air = self.air_count.bool()
        self.unload_x = self.air_count.float()
        self.seen_swing = torch.zeros(count, dtype=torch.bool, device=device)

    def reset(self, mask):
        for field in self.fields:
            getattr(self, field)[mask] = 0

    def snapshot(self):
        return {field: getattr(self, field).clone() for field in self.fields}

    def restore(self, state):
        for field in self.fields:
            target = getattr(self, field)
            value = state[field]
            if target.shape != value.shape or target.dtype != value.dtype:
                raise ValueError(f"Invalid exact-contact continuation state: {field}")
            target.copy_(value)

    def consume(self, contact, valid, heading, healthy):
        # Schema: normal and vertical loads, whole-shoe clearance, site xyz,
        # and normal-load-weighted tangential speed for each shoe.
        load = contact[..., 1]
        foot_forward = (contact[..., 3:5] * heading[:, None, None]).sum(-1)
        clear = contact[..., 2]
        air = ((load < .5) & (load.flip(-1) > 10.) & valid & (clear > .005)
               & healthy[:, None, None])
        events = torch.zeros_like(self.qualified_air)
        for i in range(SUBSTEPS):
            airborne = air[:, i]
            x = foot_forward[:, i]
            first = airborne & (self.air_count == 0) & ~self.qualified_air
            self.unload_x = torch.where(first, x, self.unload_x)
            self.air_count = torch.where(airborne, self.air_count + 1, 0)
            self.qualified_air |= self.air_count >= 4
            self.seen_swing |= self.qualified_air.any(1)
            loaded = load[:, i] > 5.
            events |= self.qualified_air & loaded & ((x-self.unload_x) > .008) & healthy[:, None]
            self.qualified_air &= ~loaded
        return events, air

    @staticmethod
    def scores(contact, intended, air):
        clear = contact[..., 2]
        tracking = torch.exp(-((clear - .025 * intended[:, None]) / .018).square())
        swing = ((.25 + .75*intended[:, None]) * air * tracking).sum(2).mean(1)
        contact_follow = (intended[:, None] * air).sum(2).mean(1)
        normal = contact[..., 0].clamp_min(0.)
        excess = (contact[..., 6] - .012).clamp_min(0.)
        slip = ((normal * excess).sum((1, 2)) / normal.sum((1, 2)).clamp_min(1.) / .05).clamp_max(2.)
        return swing, contact_follow, slip


class ExactMomentumTask(MomentumTask):
    extra_stats = MomentumTask.extra_stats + ("measured_air_solves", "velocity_eligible_ticks")

    def __init__(self, world, seed, bank, slew_limits):
        self.exact = ExactStepTracker(world.num_envs, world.device)
        super().__init__(world, seed, bank, slew_limits)

    def reset(self, mask):
        super().reset(mask)
        self.exact.reset(mask)

    def measured_gait(self, intended_clear, healthy, active):
        world = self.world
        step, air = self.exact.consume(world.exact_contact, world.exact_clearance_valid,
                                       self.start_heading, healthy & active)
        swing, following, slip = self.exact.scores(world.exact_contact, intended_clear, air)
        ready = (self.episode_age + 1 >= STARTUP_TICKS) & self.exact.seen_swing & healthy & active
        self.exact_stats = (air.sum(), ready.sum())
        return step, swing, following, slip, ready

    def step(self, raw):
        obs, reward, done, stats = super().step(raw)
        stats.update(measured_air_solves=self.exact_stats[0], velocity_eligible_ticks=self.exact_stats[1])
        return obs, reward, done, stats

    def snapshot(self):
        return {**super().snapshot(), "exact": self.exact.snapshot()}

    def restore(self, state):
        super().restore(state)
        self.exact.restore(state["exact"])
