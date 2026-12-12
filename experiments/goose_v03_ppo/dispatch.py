"""Nonblocking 50 Hz dispatch of timestamped, high-level Goose commands."""
from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum
from math import isfinite
from queue import Empty, SimpleQueue

import numpy as np

from .policy import COMMAND_DIM, COMMAND_NAMES


class Skill(StrEnum):
    STAND = "stand"
    STOP = "stop"
    WALK = "walk"
    RUN = "run"
    SQUAT = "squat"
    RECOVER = "recover"
    TRANSPORT = "transport"


@dataclass(frozen=True)
class Command:
    sequence: int
    issued_tick: int
    ttl_ticks: int
    skill: Skill
    vx: float = 0.
    vy: float = 0.
    yaw_rate: float = 0.
    look_yaw: float = 0.
    upper_targets: tuple[float, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.skill, Skill):
            raise ValueError("Expected a typed skill")
        for key in ("sequence", "issued_tick", "ttl_ticks"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if not self.ttl_ticks:
            raise ValueError("Command TTL is empty")
        for key in ("vx", "vy", "yaw_rate", "look_yaw"):
            value = getattr(self, key)
            if type(value) not in (float, int) or not isfinite(value):
                raise ValueError(f"{key} must be finite")
        if self.skill == Skill.WALK:
            if not (-.40 <= self.vx <= .40 and abs(self.vy) <= .20 and abs(self.yaw_rate) <= .60):
                raise ValueError("Walk command exceeds the R3 curriculum bounds")
        elif self.skill == Skill.RUN:
            if not (.55 <= self.vx <= 1.00 and abs(self.vy) <= .08 and abs(self.yaw_rate) <= .20):
                raise ValueError("Run command exceeds the R3 curriculum bounds")
        elif self.vx or self.vy or self.yaw_rate:
            raise ValueError("Body velocity is accepted only for walk and run")
        if abs(self.look_yaw) > .262 or (self.look_yaw and self.skill != Skill.SQUAT):
            raise ValueError("Look yaw is only supported within the squat curriculum bounds")
        if self.upper_targets is not None:
            if self.skill not in (Skill.STAND, Skill.WALK):
                raise ValueError("Upper targets are only accepted for stand and walk")
            if not isinstance(self.upper_targets, tuple) or len(self.upper_targets) != 6:
                raise ValueError("upper_targets must be a 6-element tuple")
            for idx, val in enumerate(self.upper_targets):
                if type(val) not in (float, int) or not isfinite(val):
                    raise ValueError("upper_targets entries must be finite numbers")
                if idx == 5 and not (-1.4983 <= val <= 0.0):
                    raise ValueError("beak upper target must lie within [-1.4983, 0.0]")

    @classmethod
    def from_json(cls, item):
        payload = dict(item)
        payload["skill"] = Skill(payload["skill"])
        if payload.get("upper_targets") is not None:
            payload["upper_targets"] = tuple(payload["upper_targets"])
        return cls(**payload)

    @property
    def expiry(self):
        return self.issued_tick + self.ttl_ticks


TRANSPORT_CHANNELS = ("object_x", "object_y", "object_z", "zone_x", "zone_y", "zone_z",
                      "object_present", "zone_present")
INDEX = {name: index for index, name in enumerate(COMMAND_NAMES)}


@dataclass(frozen=True)
class TransportContext:
    object_x: float
    object_y: float
    object_z: float
    zone_x: float
    zone_y: float
    zone_z: float
    object_present: bool
    zone_present: bool

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name.endswith("_present"):
                if type(value) is not bool:
                    raise ValueError("Presence indicators must be boolean")
            elif type(value) not in (float, int) or not isfinite(value):
                raise ValueError("Transport geometry must be finite")


def command_vector(skill, command=None, context=None):
    """Translate a selected skill at the existing actor ABI boundary."""
    vector = np.zeros(COMMAND_DIM, dtype=np.float32)
    mode = "velocity" if skill in (Skill.WALK, Skill.RUN) else skill.value
    if skill == Skill.STOP:
        raise ValueError("Stop must be resolved to a bound stand or recovery actor")
    vector[INDEX[mode]] = 1.
    if skill in (Skill.WALK, Skill.RUN):
        if command is None or command.skill != skill:
            raise ValueError("Velocity needs a matching command")
        for name, value in (("body_vx", command.vx), ("body_vy", command.vy),
                            ("body_yaw_rate", command.yaw_rate)):
            vector[INDEX[name]] = value
    if skill in (Skill.STAND, Skill.WALK) and command is not None and command.upper_targets is not None:
        vector[INDEX["neck_yaw"]:INDEX["beak"] + 1] = np.asarray(command.upper_targets, dtype=np.float32)
    if skill == Skill.SQUAT:
        vector[INDEX["crouch_depth"]] = .195
        vector[INDEX["look_yaw"]] = command.look_yaw if command else 0.
    if skill == Skill.TRANSPORT:
        if context is None or not (context.object_present and context.zone_present):
            raise ValueError("Transport requires visible object and zone in the current world")
        for channel in TRANSPORT_CHANNELS:
            vector[INDEX[channel]] = getattr(context, channel)
    return vector


@dataclass(frozen=True)
class Decision:
    skill: Skill | None
    reason: str
    sequence: int | None = None
    command: Command | None = None


class Dispatcher:
    """Consume addressed commands without waiting for the planning process."""

    def __init__(self, available, recovery_ticks=200, stable_ticks=25):
        self.available = frozenset(available)
        if type(recovery_ticks) is not int or not 1 <= stable_ticks <= recovery_ticks:
            raise ValueError("Recovery needs a positive timeout and stable period")
        self.inbox = SimpleQueue()
        self.events = []
        self.active = None
        self.last_sequence = -1
        self.last_tick = -1
        self.recovery_ticks = recovery_ticks
        self.stable_ticks = stable_ticks
        self.recovery_start = None
        self.stability = 0

    def submit(self, command):
        if not isinstance(command, Command):
            raise ValueError("Expected a validated Command")
        self.inbox.put(command)

    def _event(self, tick, sequence, outcome):
        self.events.append({"tick": tick, "sequence": sequence, "outcome": outcome})

    def _collect(self, tick):
        stop = False
        # Bound work even when a producer runs faster than the model.
        for _ in range(64):
            try:
                command = self.inbox.get_nowait()
            except Empty:
                break
            if command.issued_tick > tick:
                self._event(tick, command.sequence, "future issue tick")
                continue
            if command.sequence <= self.last_sequence:
                self._event(tick, command.sequence, "duplicate or out-of-order sequence")
                continue
            self.last_sequence = command.sequence
            if tick >= command.expiry:
                self._event(tick, command.sequence, "expired on arrival")
                continue
            if command.skill == Skill.STOP:
                self.active = None
                stop = True
                self._event(tick, command.sequence, "stop accepted")
                continue
            if stop or self.recovery_start is not None:
                self._event(tick, command.sequence, "inhibited during stop or recovery")
                continue
            if command.skill not in self.available:
                self.active = None
                self._event(tick, command.sequence, "skill unavailable")
                continue
            self.active = command
            self._event(tick, command.sequence, "accepted")
        if not self.inbox.empty():
            self.active = None
            self._event(tick, None, "inbox backlog; hold")
            return True
        return stop

    def _hold(self, reason):
        skill = Skill.STAND if Skill.STAND in self.available else None
        if skill is None:
            reason += "; stand actor unavailable"
        return Decision(skill, reason)

    def select(self, tick, fallen=False, recovered=False, context=None):
        if type(tick) is not int or tick != self.last_tick + 1:
            raise ValueError("Expected one selection per model command tick")
        self.last_tick = tick
        stop = self._collect(tick)
        command = self.active
        if command and tick >= command.expiry:
            self._event(tick, command.sequence, "lease expired")
            self.active = command = None
        if fallen or (command and command.skill == Skill.RECOVER):
            if self.recovery_start is None:
                self.recovery_start = tick
                self.stability = 0
            self.active = None
        if self.recovery_start is not None:
            if Skill.RECOVER not in self.available:
                return Decision(None, "recovery actor unavailable")
            self.stability = self.stability + 1 if recovered and not fallen else 0
            if self.stability >= self.stable_ticks:
                self.recovery_start = None
                return self._hold("local recovery stable")
            if tick - self.recovery_start >= self.recovery_ticks:
                return Decision(None, "local recovery timed out")
            return Decision(Skill.RECOVER, "local recovery")
        if stop:
            return self._hold("stop")
        if not command:
            return self._hold("no valid command lease")
        if command.skill == Skill.TRANSPORT and (context is None or not
                                                  (context.object_present and context.zone_present)):
            self.active = None
            self._event(tick, command.sequence, "transport context unavailable")
            return self._hold("transport context unavailable")
        return Decision(command.skill, "active command", command.sequence, command)
