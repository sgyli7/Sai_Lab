"""Acceptance protocol regression tests with deterministic body-frame trajectories."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .qualification import (Actor, CORNERS, CMD, DT, Trial, command, execute, initial, program,
                            pulse_score, stationary, tracking, trial_plan, yaw)
from .plant import NativeWorld


def trajectory(duration, velocity=(0., 0., 0.), heading=.5):
    t = np.arange(round(duration / DT)) * DT
    q = np.zeros((len(t), 27))
    a = heading + velocity[2] * t
    q[:, 3], q[:, 6] = np.cos(a/2.), np.sin(a/2.)
    xy = np.zeros((len(t), 2))
    mid = (a[1:] + a[:-1]) / 2.
    xy[1:, 0] = np.cumsum(DT*(np.cos(mid)*velocity[0] - np.sin(mid)*velocity[1]))
    xy[1:, 1] = np.cumsum(DT*(np.sin(mid)*velocity[0] + np.cos(mid)*velocity[1]))
    return {"time": t, "pre_qpos": q, "com": np.c_[xy, np.full(len(t), .4)],
            "foot_force": np.ones((len(t), 2)) * 10.}


def stepping(a):
    t = a["time"]
    a["clearance"] = np.zeros((len(t),2))
    a["sole_position"] = np.zeros((len(t),2,3))
    centers = np.array([[0.,.1,0.],[0.,-.1,0.]])
    while_loaded = a["foot_force"]
    for n, start in enumerate(np.arange(.1,t[-1]-.3,.35)):
        side = n % 2
        off, land = round(start/DT), round((start+.15)/DT)
        previous = centers[side].copy()
        centers[side,:2] = a["com"][land,:2] + [0., .1*(-1.)**side]
        a["sole_position"][off:] = centers
        a["sole_position"][off:land,side] = np.linspace(previous,centers[side],land-off)
        a["clearance"][off:land,side] = .018
        while_loaded[off:,side] = 95.
        while_loaded[off:,1-side] = 65.
        while_loaded[off:land,side] = 0.
        while_loaded[off:land,1-side] = 160.
    return a


class QualificationTests(unittest.TestCase):
    def test_fixed_unreplaced_cohorts(self):
        for task in ("stand", "walk", "run", "squat"):
            plan = trial_plan(task, "heldout")
            for mass, hot in CORNERS:
                corner = [trial for trial in plan if trial.cohort == "corner" and (trial.mass, trial.hot) == (mass, hot)]
                self.assertEqual([trial.index for trial in corner], list(range(20)))
            self.assertEqual(len(plan), 88 if task == "run" else 80)
            self.assertEqual(len({trial.id for trial in plan}), len(plan))

    def test_seed_cohorts_are_disjoint(self):
        world = NativeWorld()
        dev = [initial(world, Trial("run", "light", False, "dev", i)) for i in range(20)]
        held = [initial(world, trial) for trial in trial_plan("run", "heldout")
                if (trial.mass, trial.hot) == ("light", False)]
        self.assertFalse({seed for seed, _ in dev} & {seed for seed, _ in held})
        self.assertEqual(len({pose.tobytes() for _, pose in dev + held}), 48)

    def test_command_families(self):
        phases = program("walk", "corner")
        requested = {(0.4, 0., 0.), (-0.2, 0., 0.), (0., 0.2, 0.), (0., -0.2, 0.),
                     (0., 0., .6), (0., 0., -.6), (.4, 0., .6), (.4, 0., -.6)}
        self.assertTrue(requested <= {phase.velocity for phase in phases})
        self.assertEqual(phases[0].duration, 60.)
        self.assertEqual(phases[1].duration, 4.)
        upper = program("stand", "corner")[1]
        self.assertLess(command(upper, 1.)[CMD["beak"]], 0.)

    def test_arc_tracking_and_still_control(self):
        velocity = (.4, 0., -.6)
        ideal = stepping(trajectory(6., velocity))
        self.assertTrue(tracking(ideal, 0., 6., velocity)["pass"])
        self.assertFalse(tracking(ideal, 0., 6., (.4, 0., .6))["pass"])
        self.assertFalse(tracking(ideal, 0., 7., velocity)["pass"])
        self.assertTrue(stationary(trajectory(6.), 0., 6.)["pass"])
        self.assertFalse(stationary(ideal, 0., 6.)["pass"])
        np.testing.assert_allclose(yaw(ideal["pre_qpos"][:2]), [.5, .497])

    def test_correct_speed_on_two_sliding_feet_does_not_pass_walking(self):
        sliding = trajectory(60., (.4,0.,0.))
        sliding["sole_position"] = np.repeat(sliding["com"][:,None],2,axis=1)
        sliding["clearance"] = np.zeros((len(sliding["time"]),2))
        result = tracking(sliding, 0., 60., (.4,0.,0.))
        self.assertAlmostEqual(result["steady_body_xy_m_s"][0], .4)
        self.assertFalse(result["pass"])
        self.assertFalse(result["walking_support"]["events"])

    def test_eight_predecessor_runs_have_a_group_mean_gate(self):
        def individual(args):
            trial = args[0]
            speed = .710 if trial.index == 0 else .730
            return {"id":trial.id,"cohort":trial.cohort,"mass":trial.mass,"hot":trial.hot,
                    "pass":True,"physical_pass":True,"checks":{"run_60s":{"speed_m_s":speed}}}

        with TemporaryDirectory() as temporary:
            with patch(f"{execute.__module__}.trial_run",side_effect=individual):
                result = execute("run","heldout",Path(temporary)/"report")
        self.assertEqual(program("run","predecessor")[0].velocity,(.70,0.,0.))
        self.assertTrue(result["predecessor"]["pass"])
        self.assertAlmostEqual(result["predecessor"]["mean_fixed_heading_m_s"], .7275)

    def test_observation_agrees_with_shared_actor_abi(self):
        import torch
        from .policy import observation, student_frame

        class Session:
            def run(self, outputs, inputs):
                self.observed = inputs["obs"]
                return [world.spec.neutral.astype(np.float32)[None]]

        world = NativeWorld()
        start = world.spec.stand.copy()
        q = np.array([.80, .32, -.12, .04])
        start[3:7] = q / np.linalg.norm(q)
        world.reset(qpos=start)
        session = Session()
        import sys
        with patch.object(sys.modules[Actor.__module__], "onnx_session", return_value=session):
            actor = Actor(world, None, None)
        cmd = command(program("walk", "corner")[0], 0.)
        actor(cmd)
        s = world.spec
        frame = student_frame(torch.tensor(world.data.qpos[None], dtype=torch.float32),
                              torch.tensor(world.data.qvel[None], dtype=torch.float32),
                              torch.zeros(1, 18), torch.tensor(s.qpos_adr, dtype=torch.long),
                              torch.tensor(s.qvel_adr, dtype=torch.long),
                              torch.tensor(s.neutral, dtype=torch.float32))
        expected = observation(frame[:, None].repeat(1, 4, 1), torch.from_numpy(cmd[None]))
        np.testing.assert_allclose(session.observed, expected.numpy(), atol=2e-7, rtol=0.)

    def test_pulse_requires_twenty_solves(self):
        phase = program("walk", "corner")[-2]
        ideal = trajectory(phase.duration, phase.velocity)
        self.assertTrue(pulse_score(ideal, 0., phase, 20)["pass"])
        self.assertFalse(pulse_score(ideal, 0., phase, 19)["pass"])


if __name__ == "__main__":
    unittest.main()
