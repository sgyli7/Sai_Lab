"""Optional startup close for a slightly displaced, mechanically feasible R3 beak."""
from __future__ import annotations

import numpy as np

from .plant import POLICY_DT
from .policy import BEAK_AXIS

DURATION_S = .20
DURATION_TICKS = round(DURATION_S / POLICY_DT)
MAX_DISPLACEMENT_RAD = .004
MAX_START_SPEED_RAD_S = .01


class BeakStartup:
    """Shape a quiet stand target from the first measured angle to neutral.

    The profile can run only on a fresh world. The caller disables it as soon
    as any other skill owns the command. Thermal and plant integration stay in
    the caller's official NativeWorld.
    """

    def __init__(self, world):
        if world.steps != 0:
            raise ValueError("A5 startup closure is only available on a fresh world")
        self.neutral = float(world.spec.neutral[BEAK_AXIS])
        self.measured = float(world.data.qpos[world.spec.qpos_adr[BEAK_AXIS]])
        lo, hi = world.spec.command_ranges[BEAK_AXIS]
        if not np.isfinite(self.measured) or not lo <= self.measured <= hi:
            raise ValueError("Initial A5 angle is outside the native position-command interval")
        self.active = self.measured != self.neutral
        if self.active:
            speed = float(world.data.qvel[world.spec.qvel_adr[BEAK_AXIS]])
            if (abs(self.measured-self.neutral) > MAX_DISPLACEMENT_RAD
                    or not np.isfinite(speed) or abs(speed) > MAX_START_SPEED_RAD_S):
                raise ValueError("Initial A5 angle or speed differs from the verified startup envelope")

    def target(self, target, tick, *, quiet_stand):
        if not self.active:
            return target
        if not quiet_stand or target[BEAK_AXIS] != self.neutral or tick >= DURATION_TICKS:
            self.active = False
            return target
        u = tick / DURATION_TICKS
        output = target.copy()
        output[BEAK_AXIS] = self.measured + (u*u*(3.-2.*u))*(self.neutral-self.measured)
        return output
