"""The streamed skill cannot acknowledge cancellation before standing."""

from unittest.mock import patch

import numpy as np
import pytest

from . import basic_skill_runner as streamed
from .dispatch import Command, Skill
from .plant import NativeWorld, SUBSTEPS


class StubCycle:
    def __init__(self, manifest):
        self.phase_ticks = []

    def idle_targets(self, observation):
        return np.zeros(18, dtype=np.float32)

    def cycle_yaw(self, order):
        return np.array([order])

    def cycle_target(self, world, observation, tick, yaw, entry_target=None):
        self.phase_ticks.append(tick)
        if tick == 0 and entry_target is not None:
            return entry_target.copy()
        return np.full(18, 0., dtype=np.float32)

    @staticmethod
    def advance(world, observer, targets, measure):
        world.step(targets, measure)
        observer.set_previous(targets)


@pytest.mark.parametrize("cause", ["stop", "lease expired"])
def test_finishes_verified_cycle_before_cancellation(cause):
    with (patch.object(streamed, "BoundedSquat", StubCycle),
          patch.object(streamed, "TICKS", 4), patch.object(streamed, "EXIT_TICKS", 2),
          patch.object(streamed.BasicSkillRunner, "_standing", return_value=True),
          patch.object(streamed, "first_safety_fault", return_value=None)):
        world = NativeWorld()
        runner = streamed.BasicSkillRunner(world)
        runner.submit(Command(1, 0, 3 if cause == "lease expired" else 100, Skill.SQUAT))
        assert runner.tick().skill == Skill.STAND  # No real observer history at first request.
        assert runner.tick().state == "squatting"
        assert runner.tick().state == "squatting"
        if cause == "stop":
            runner.submit(Command(2, 3, 10, Skill.STOP))
        assert runner.tick().state == "finishing"
        assert runner.tick().skill == Skill.SQUAT
        assert runner.tick().skill == Skill.SQUAT
        assert runner.tick().state == "canceled"
        assert runner.tick().skill == Skill.STAND
        assert runner.controller.phase_ticks == list(range(6))
        assert world.steps == 8*SUBSTEPS
        assert [(r["tick"], r["state"], r["reason"]) for r in runner.events] == [
            (1, "squat started", None), (3, "finishing", cause), (6, "canceled", cause)]


def test_external_handoff_reuses_actual_first_action():
    with (patch.object(streamed, "BoundedSquat", StubCycle),
          patch.object(streamed.BasicSkillRunner, "_standing", return_value=True),
          patch.object(streamed, "first_safety_fault", return_value=None)):
        world = NativeWorld()
        observer = streamed.Observer(world.spec)
        previous = world.spec.neutral.copy()
        previous[0] = .014
        observer.observe(world, streamed.STAND_COMMAND)
        world.step(previous)
        observer.set_previous(previous)
        wrong = previous.copy()
        wrong[0] = .02
        with pytest.raises(ValueError, match="does not match"):
            streamed.BasicSkillRunner(world, observer=observer, last_sent_targets=wrong)
        runner = streamed.BasicSkillRunner(world, observer=observer, last_sent_targets=previous)
        runner.submit(Command(1, 0, 100, Skill.SQUAT))
        assert np.array_equal(runner.tick().targets, previous)
        assert world.steps == 2*SUBSTEPS
