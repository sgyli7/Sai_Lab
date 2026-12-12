"""A5 target shaping is confined to an explicitly selected quiet fresh start."""
from types import SimpleNamespace

import numpy as np
import pytest

from .beak_startup import BeakStartup, DURATION_TICKS
from .policy import BEAK_AXIS


def world(angle, speed=0., steps=0):
    n = 18
    q, v = np.zeros(n), np.zeros(n)
    q[BEAK_AXIS], v[BEAK_AXIS] = angle, speed
    ranges = np.tile([-1., 1.], (n, 1))
    ranges[BEAK_AXIS] = [-1.49, 0.]
    spec = SimpleNamespace(neutral=np.zeros(n), qpos_adr=np.arange(n), qvel_adr=np.arange(n),
                           command_ranges=ranges)
    return SimpleNamespace(steps=steps, spec=spec, data=SimpleNamespace(qpos=q, qvel=v))


def test_uses_measured_start_and_only_shapes_a5():
    startup = BeakStartup(world(-.0038, .005))
    target = np.linspace(-.1, .1, 18, dtype=np.float32)
    target[BEAK_AXIS] = 0.
    trajectory = np.stack([startup.target(target, i, quiet_stand=True) for i in range(DURATION_TICKS+1)])
    other = np.arange(18) != BEAK_AXIS
    np.testing.assert_array_equal(trajectory[:,other], np.broadcast_to(target[other], trajectory[:,other].shape))
    assert trajectory[0, BEAK_AXIS] == np.float32(-.0038)
    assert np.all(np.diff(trajectory[:,BEAK_AXIS]) > 0.)
    assert trajectory[-1,BEAK_AXIS] == 0.


def test_noop_for_neutral_and_no_override_of_active_beak():
    target = np.zeros(18)
    neutral = BeakStartup(world(0.))
    assert neutral.target(target, 0, quiet_stand=True) is target
    startup = BeakStartup(world(-.002))
    active = target.copy()
    active[BEAK_AXIS] = -.20
    assert startup.target(active, 0, quiet_stand=True) is active
    assert startup.target(target, 1, quiet_stand=True) is target
    resumed = BeakStartup(world(-.002))
    assert resumed.target(target, 0, quiet_stand=False) is target
    assert resumed.target(target, 1, quiet_stand=True) is target


@pytest.mark.parametrize("power_on", [world(-.005), world(-.003,.02), world(-.003,steps=1)])
def test_rejects_out_of_scope_or_stepped_world(power_on):
    with pytest.raises(ValueError):
        BeakStartup(power_on)
