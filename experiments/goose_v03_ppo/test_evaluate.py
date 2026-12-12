"""Small deterministic checks of the physical scoring boundaries."""
import unittest
from types import SimpleNamespace
import numpy as np
from .evaluate import RawTrace, flight_episodes, score_run, score_safety, score_stop

class ScoreTests(unittest.TestCase):
    def test_later_flight_windows_are_diagnostic_not_a_gate(self):
        t = np.arange(0.,60.,.005)
        n = len(t)
        q = np.zeros((n,27))
        q[:,3] = 1.
        a = {'time':t,'pre_qpos':q,'com':np.c_[.71*t,np.zeros(n),np.full(n,.3)],
             'foot_force':np.full((n,2),80.),'clearance':np.zeros((n,2)),
             'forbidden_force':np.zeros(n),'self_penetration':np.zeros(n)}

        def flight(at):
            i = round(at/.005)
            a['foot_force'][i-1:i+2] = [[160.,0.],[0.,0.],[0.,160.]]
            a['clearance'][i] = .001

        for at in (3.,4.,5.):
            flight(at)
        first_only = score_run(a)
        self.assertEqual(len(first_only['flight_episodes']),3)
        self.assertTrue(first_only['pass'])
        self.assertFalse(first_only['sustained_flight'])
        for at in np.arange(8.5,60.,.5):
            flight(at)
        self.assertTrue(score_run(a)['pass'])

    def test_flight_requires_opposite_single_support_and_full_episode(self):
        t=np.arange(0,10,.005); n=len(t)
        a={'time':t,'foot_force':np.tile([20.,0.],(n,1)), 'clearance':np.full((n,2),-.001),
           'forbidden_force':np.zeros(n),'self_penetration':np.zeros(n)}
        lo=np.searchsorted(t,2.1); hi=lo+4
        a['foot_force'][lo:hi]=0.;a['clearance'][lo:hi]=.001
        a['foot_force'][hi:hi+5]=[0.,20.]
        self.assertEqual(len(flight_episodes(a)),1)
        a['foot_force'][hi:hi+5]=[20.,0.]
        self.assertEqual(len(flight_episodes(a)),0)
        a['foot_force'][hi:hi+5]=[0.,20.]
        self.assertEqual(len(flight_episodes(a,start=2.105)),0)
        a['forbidden_force'][lo]=1.
        self.assertEqual(len(flight_episodes(a)),0)

    def test_flight_counts_distinct_support_switches(self):
        t=np.arange(0,5,.005); n=len(t); i=np.searchsorted(t,2.1)
        a={'time':t,'foot_force':np.tile([20.,0.],(n,1)), 'clearance':np.full((n,2),-.001),
           'forbidden_force':np.zeros(n),'self_penetration':np.zeros(n)}
        a['foot_force'][i:i+6]=0.
        a['clearance'][i:i+6]=.001
        a['clearance'][i+2]=-.001
        a['foot_force'][i+6:]=[0.,20.]
        switches=flight_episodes(a)
        self.assertEqual(len(switches),1)
        self.assertEqual([part['samples'] for part in switches[0]['air_fragments']],[2,3])
        self.assertEqual(switches[0]['samples'],3)
        # The nearer support is already right. Looking further back to the
        # older left-support state must not count a new opposite transition.
        a['foot_force'][i+2]=[0.,20.]
        switches=flight_episodes(a)
        self.assertEqual(len(switches),1)
        self.assertEqual(switches[0]['samples'],2)

    def test_stop_uses_velocity_and_three_second_drift(self):
        t=np.arange(0,5.005,.005); c=np.zeros((len(t),3))
        a={'time':t,'com':c}
        self.assertTrue(score_stop(a,0)['pass'])
        c[:,0]=np.minimum(t,1)*.1
        self.assertFalse(score_stop(a,0)['pass'])
        c[:,0]=np.maximum(t-1,0)*.02
        self.assertFalse(score_stop(a,0)['pass'])
        self.assertFalse(score_stop({'time':t[:400],'com':c[:400]},0)['pass'])

    def test_safety_detects_input_pose_overshoot_even_if_solve_recovers(self):
        trace=RawTrace.__new__(RawTrace)
        trace.rows=[dict(pre_qpos=np.array([1.003]),qpos=np.array([.998]),
                         forbidden_force=0.,self_penetration=0.,actuator_force=np.zeros(1),
                         drive=dict(actual_joint_torque=np.zeros(1),positive_joint_power=np.zeros(1),
                                    thermal=np.zeros(1),available_peak=np.ones(1)))]
        spec=SimpleNamespace(qpos_adr=np.array([0]),hard_ranges=np.array([[0.,1.]]))
        result=score_safety(trace,spec)
        self.assertFalse(result['pass'])
        self.assertAlmostEqual(result['pre_solve_range_excess_rad'],.003)
        self.assertEqual(result['post_solve_range_excess_rad'],0.)

if __name__=='__main__': unittest.main()
