"""Deterministic 50 Hz command scheduler on a 5 ms physics clock."""
from dataclasses import dataclass

@dataclass
class Scheduler:
    physics_dt: float = .005
    command_dt: float = .02
    tick: int = 0

    def __post_init__(self):
        ratio = self.command_dt / self.physics_dt
        self.period = round(ratio)
        if self.period < 1 or abs(ratio - self.period) > 1e-10:
            raise ValueError('command period must be an integer number of physics steps')

    @property
    def command_due(self):
        return self.tick % self.period == 0

    @property
    def time(self):
        return self.tick * self.physics_dt

    def advance(self):
        self.tick += 1

    def reset(self):
        self.tick = 0
