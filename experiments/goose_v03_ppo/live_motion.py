"""Manifest-bound 266-input velocity actors and a shared 50 Hz phase."""

from dataclasses import dataclass
import json
from math import cos, pi, sin
from pathlib import Path

import numpy as np

from .dispatch import Skill
from .live_brake import BrakeActor
from .plant import PHYSICS_DT, POLICY_DT, digest, source_identity
from .policy import COMMAND_NAMES, N_JOINTS, OBS_DIM
from .qualification import onnx_session

WALK_HZ = 1.2
RUN_HZ = 1.5
BLEND_TICKS = 6
SETTLE_TICKS = 25
MOTION = frozenset((Skill.WALK, Skill.RUN))


@dataclass(frozen=True)
class MotionPublication:
    actor: Path
    receipt: Path


class MotionActor:
    def __init__(self, world, skill, publication):
        data = json.loads(publication.receipt.read_text())
        model = world.spec
        self.sha = digest(publication.actor)
        expected_hz = RUN_HZ if skill == Skill.RUN else WALK_HZ
        contract = data["actor_contract"]
        exact = ((contract["lower_rad"], model.command_ranges[:, 0]),
                 (contract["upper_rad"], model.command_ranges[:, 1]),
                 (contract["neutral_rad"], model.neutral))
        if (data["actor"] != publication.actor.name or data["actor_sha256"] != self.sha
                or data["actor_observation_count"] != OBS_DIM+2 or data["phase_frequency_hz"] != expected_hz
                or data["actor_period_s"] != POLICY_DT or data["physical_period_s"] != PHYSICS_DT
                or data["native_source"][world.mass] != source_identity(world.mass)
                or contract["observation_count"] != OBS_DIM or contract["action_count"] != N_JOINTS
                or contract["absolute_radians"] is not True
                or tuple(contract["joint_order"]) != tuple(model.names)
                or tuple(contract["command_order"]) != COMMAND_NAMES
                or any(not np.array_equal(np.asarray(a, dtype=np.float32), b.astype(np.float32)) for a, b in exact)
                or data["input"] != {"name": "obs", "size": OBS_DIM+2, "dtype": "float32",
                                      "tail": ["sin_nominal_phase", "cos_nominal_phase"]}
                or data["output"] != {"name": "targets", "shape": [N_JOINTS], "unit": "absolute radians"}):
            raise ValueError(f"{skill} publication does not match the native R3 contract")
        self.session = onnx_session(publication.actor, self.sha)
        for tensor, width in ((self.session.get_inputs()[0], OBS_DIM+2),
                              (self.session.get_outputs()[0], N_JOINTS)):
            if tensor.type != "tensor(float)" or len(tensor.shape) != 2 or tensor.shape[-1] != width:
                raise ValueError(f"{skill} graph does not match its published tensor interface")

    def __call__(self, observation, phase):
        clock = np.array([[sin(phase), cos(phase)]], dtype=np.float32)
        return self.session.run(["targets"], {"obs": np.concatenate((observation, clock), axis=1)})[0][0]


class MotionRuntime:
    def __init__(self, world, publications, last_target=None, *, brake_manifest=None):
        if not publications or not set(publications) <= MOTION:
            raise ValueError("Bind only a published walk or run actor")
        self.actors = {skill: MotionActor(world, skill, publication) for skill, publication in publications.items()}
        self.brake = BrakeActor(world, brake_manifest) if brake_manifest is not None else None
        self.brake_ticks = 0
        self.stance_ready_ticks = 0
        self.phase = 0.
        self.active = None
        self.last_target = (world.spec.neutral if last_target is None else last_target).copy()
        self.anchor = self.last_target
        self.blend_tick = BLEND_TICKS
        self.pending_stop = False
        self.settled = 0
        self.stop_sequence = None
        self.stop_evidence = None

    def target(self, observation, skill, fallback=None):
        goal = self.actors[skill](observation, self.phase) if skill in self.actors else fallback
        if skill == Skill.STOP:
            goal = self.brake(observation, self.brake_ticks)
        if self.active != skill:
            self.anchor = self.last_target.copy()
            self.blend_tick = 0
        if self.active is None:
            self.blend_tick = BLEND_TICKS
        self.active = skill
        if self.blend_tick < BLEND_TICKS:
            self.blend_tick += 1
            u = self.blend_tick / BLEND_TICKS
            alpha = u*u*(3.-2.*u)
            return self.anchor+alpha*(goal-self.anchor)
        return goal

    def commit(self, skill, targets):
        self.active = skill
        self.last_target = targets.copy()
        if skill == Skill.STOP:
            self.brake_ticks += 1
        hz = RUN_HZ if skill == Skill.RUN else WALK_HZ
        self.phase = (self.phase + 2*pi*hz*POLICY_DT) % (2*pi)
