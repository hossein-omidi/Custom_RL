import unittest
from types import SimpleNamespace

import numpy as np

from custom_rl.plants.plate import PlatePlant
from custom_rl.plants.phase_simulator import PhaseSimulator
from scripts.MPC.phase_control import Controller, EconomicSettings, Model, normalized_mrr
from scripts.MPC.phase_study import run, summary

POINTS = (0.83, 0.2, 0.83, 0.83, 0.42, 0.2, 0.42, 0.83)


class Economics(unittest.TestCase):
    def test_horizon_mrr(self):
        # A partial last interval and distinct commanded depths and speeds.
        widths = np.array([1.0, 1.0, 0.3])
        ap = np.array([1.0, 3.0, 2.0])
        omega = np.array([100.0, 250.0, 400.0])
        apmax, wmax = 4.0, 400.0
        coverage = np.array([0.5, 1.0, 1.0])
        volume = widths @ (coverage * ap / apmax)
        time = widths @ (wmax / omega)
        expected = np.sum(widths * coverage * ap) / np.sum(widths / omega) / (apmax * wmax)
        self.assertAlmostEqual(normalized_mrr(volume, time), expected)
        self.assertNotAlmostEqual(expected, np.average(ap * omega / (apmax * wmax), weights=widths))
        self.assertAlmostEqual(normalized_mrr(5 * 2.0 / 4, 5 * 400.0 / 200), 0.25)
        # A known finishing depth normalizes out, leaving angular-distance / time.
        self.assertAlmostEqual(
            normalized_mrr(widths.sum(), widths @ (wmax / omega)),
            widths.sum() / np.sum(widths / omega) / wmax,
        )

    def test_economic_move_and_finishing(self):
        for rough in [True, False]:
            b = PlatePlant(
                sensor_points=np.reshape(POINTS, (4, 2)),
                randomize_y0=False,
                control_ap=rough,
                ap_fixed=1.0,
            )
            s = PhaseSimulator(b)
            s.reset(y_cutter=0.2)
            m = Model(s)
            c = EconomicSettings.for_mode(rough)
            ctrl = Controller(m, [200.0, 1.0], 4, settings=c)
            u, _ = ctrl.command(0, np.zeros(m.n))
            # Independently rebuild the actual physical horizon average.
            omega, ap = ctrl.solution
            active = np.array([m.geometry(k)[-1, :].mean() for k in range(ctrl.n)])
            volume = b.ae_default * 1000 * s.feed * m.h * np.dot(active, ap)
            elapsed = (m.h / omega).sum()
            np.testing.assert_allclose(ctrl.economics[5], volume / elapsed, rtol=1e-10)
            np.testing.assert_allclose(ctrl.economics[:5].sum(), ctrl.diagnostics[0], atol=1e-10)
            self.assertGreater(u[0], 200.0)
            if rough:
                self.assertGreater(u[1], 1.0)
            else:
                self.assertEqual(u[1], 1.0)
            self.assertTrue(np.all(np.abs(u - [200.0, 1.0]) <= c.rates * m.h / 200.0 + 1e-7))

    def test_bounds_and_configuration(self):
        with self.assertRaises(ValueError):
            EconomicSettings(min_depth=0.0)
        with self.assertRaises(ValueError):
            EconomicSettings(speed_weight=float("nan"))
        b = PlatePlant(sensor_points=np.reshape(POINTS, (4, 2)), randomize_y0=False)
        s = PhaseSimulator(b)
        s.reset(y_cutter=0.2)
        m = Model(s)
        settings = EconomicSettings.for_mode(True, min_depth=0.3, max_depth=1.5, depth_rate=7.0)
        with self.assertRaises(ValueError):
            Controller(m, [200.0, 0.1], 4, settings=settings)
        ctrl = Controller(m, [200.0, 0.3], 4, settings=settings)
        u, _ = ctrl.command(0, np.zeros(m.n))
        self.assertGreaterEqual(u[1], 0.3)
        self.assertLessEqual(u[1], 0.3 + 7 * m.h / 200 + 1e-7)
        with self.assertRaises(ValueError):
            EconomicSettings(max_depth=20).bounds(b, 0.3)

    def test_study_metrics(self):
        c = SimpleNamespace(
            mode="roughing",
            points=POINTS,
            rpm=2000.0,
            depth=0.3,
            count=11,
            horizon=4,
            steps=400,
            events=40,
            line=0.2,
            seed=42,
            noise=[0.0, 0.0],
            disturbance=0.0,
            min_depth=0.3,
            max_depth=1.5,
            depth_rate=7.0,
        )
        r = run(c, True)
        out = summary(r)
        self.assertEqual(r["status"], "budget", r["error"])
        self.assertTrue(out["nominal_depth_floor_met"])
        self.assertFalse(out["nominal_productive_pass_complete"])
        self.assertGreater(out["travel_weighted_depth_mm"], 0.3)
        np.testing.assert_allclose(
            r["economics"][:, :5].sum(axis=1), r["decisions"][:, 0], atol=1e-10
        )
        self.assertTrue(np.all(r["economics"][:, 5] > 0))
        a, b = r["nodes"], r["intervals"]
        dv = 28.0 * (-1000 * np.diff(a[:, 2])) * b[:, 1]
        np.testing.assert_allclose(out["mean_mrr_mm3_s"], dv.sum() / np.diff(a[:, 1]).sum())
