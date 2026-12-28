"""Regression checks for shared phase and operational limits."""
import unittest
from types import SimpleNamespace

import numpy as np

from custom_rl.plants.plate import PlatePlant
from custom_rl.plants.phase_simulator import PhaseSimulator
from scripts.MPC.phase_control import Controller, EconomicSettings, Model
from scripts.MPC.phase_study import run, summary

POINTS = ((.83, .2), (.83, .83), (.42, .2), (.42, .83))


class Consistency(unittest.TestCase):
    def plant(self, **kw):
        return PlatePlant(sensor_points=POINTS, randomize_y0=False, **kw)

    def test_shared_operating_bounds(self):
        b = self.plant()
        s = PhaseSimulator(b, depth_bounds=(1., 12.))
        s.reset()
        m = Model(s)
        self.assertEqual(s.event_count, 180000)
        self.assertEqual(m.last + 1, s.event_count)
        self.assertAlmostEqual(m.tail, s.event_width, places=10)
        self.assertAlmostEqual(s.xy(s.end)[0], 0.1)
        with self.assertRaises(ValueError):
            s.advance(b.omega_min, .9)
        with self.assertRaises(ValueError):
            Controller(m, [b.omega_min, 1.], 1)  # different floor
        c = Controller(m, [b.omega_min, 1.], 1, settings=EconomicSettings(min_depth=1., max_depth=12.))
        u, _ = c.command(0, np.zeros(m.n))
        y = s.advance(*u)
        self.assertEqual(tuple(u), y.applied)
        self.assertAlmostEqual(y.seconds * u[0], s.event_width)
        self.assertGreaterEqual(u[1], 1.)
        self.assertLessEqual(u[1], 12.)
        with self.assertRaises(ValueError):
            s.advance(b.omega_max, 12.1)

    def test_exact_and_partial_terminal_agreement(self):
        for distance, expected_events in ((0.000005, 1), (0.0000050000000000001, 1), (0.0000055, 2)):
            b = self.plant(x_pass_end_tol=1.-distance, control_ap=False, ap_fixed=.5)
            s = PhaseSimulator(b, depth_bounds=(.5,.5))
            s.reset()
            m = Model(s)
            self.assertEqual(s.event_count, expected_events)
            self.assertEqual(m.last + 1, s.event_count)
            self.assertAlmostEqual(m.last*m.h + m.tail, s.end)
            for k in range(s.event_count):
                y = s.advance(b.omega_max)
                self.assertEqual(y.reason, 'pass_complete' if k == m.last else None)
            self.assertEqual(y.theta, s.end)
            self.assertAlmostEqual(y.seconds, s.end/b.omega_max, places=13)

    def test_study_bounds_metadata_and_finishing(self):
        for mode, depth in [('roughing', 1.), ('finishing', .5)]:
            cfg = SimpleNamespace(mode=mode, points=POINTS, rpm=2000., depth=depth,
                                  count=3, horizon=4, steps=400, events=40, line=.2,
                                  seed=42, noise=[0.,0.], disturbance=0.,
                                  min_depth=1. if mode=='roughing' else None,
                                  max_depth=12. if mode=='roughing' else None,
                                  loop='paired')
            a, c = (run(cfg, closed) for closed in (False, True))
            self.assertEqual(a['plant_settings'], c['plant_settings'])
            self.assertEqual(summary(c)['status'], 'budget')
            expected = (1.,12.) if mode=='roughing' else (.5,.5)
            self.assertEqual(c['plant_settings']['enforced_depth_bounds_mm'], expected)
            self.assertTrue(np.all((c['intervals'][:,1]>=expected[0]) &
                                   (c['intervals'][:,1]<=expected[1])))
            if mode=='finishing':
                self.assertTrue(np.all(c['intervals'][:,1]==depth))


if __name__ == '__main__':
    unittest.main()
