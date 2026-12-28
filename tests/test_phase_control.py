import unittest
from types import SimpleNamespace

import numpy as np

from scripts.MPC.phase_control import transport
from scripts.MPC.phase_study import run, summary


class TestControl(unittest.TestCase):
    def test_history_band(self):
        # Constant-speed sinusoid through the discrete history alone.
        E = np.asarray(transport(26, 1 / 80))
        A, B = E[:, :26], E[:, 26:]
        self.assertLess(max(abs(np.linalg.eigvals(A))), 1)
        for cycles in np.linspace(0, 104 * 60 / (400 * 4), 501):
            z = np.exp(2j * np.pi * cycles / 80)
            out = np.linalg.solve(z * np.eye(26) - A, B @ [1, z - 1])[-1]
            self.assertLess(abs(out - z**-80), 0.009)

    def test_two_modes(self):
        for mode in ("roughing", "finishing"):
            cfg = SimpleNamespace(
                mode=mode,
                points=[0.83, 0.2, 0.83, 0.83, 0.42, 0.2, 0.42, 0.83],
                depth=0.1,
                rpm=2000.0,
                noise=(1e-7, 1e-5),
                disturbance=0.01,
                steps=400,
                events=40,
                count=11,
                seed=42,
                line=0.2,
                horizon=4,
            )
            r = run(cfg, True)
            a, b = r["nodes"], r["intervals"]
            self.assertEqual(r["status"], "budget", r["error"])
            self.assertEqual(summary(r)["mhe_updates"], 3)
            self.assertEqual(len(a), 12)
            np.testing.assert_allclose(np.diff(a[:, 1]) * b[:, 0], np.pi / 80)
            if mode == "finishing":
                np.testing.assert_allclose(b[:, 1], 0.1)
            u = np.vstack([r["initial"], b[:, :2]])
            change = np.abs(np.diff(u, axis=0))
            limit = (np.pi / 80 / u[:-1, 0, None]) * np.array([20000.0, 20.0])
            self.assertTrue((change <= limit + 1e-7).all())
            self.assertTrue(np.isfinite(summary(r)["w_rms_m"]))

    def test_reduced_transition_reference(self):
        from scripts.MPC.phase_control import Model
        from custom_rl.plants.plate import PlatePlant
        from custom_rl.plants.phase_simulator import PhaseSimulator

        b = PlatePlant(
            sensor_points=((0.83, 0.2), (0.83, 0.83), (0.42, 0.2), (0.42, 0.83)),
            randomize_y0=False,
            m_max=1,
            n_max=3,
        )
        sim = PhaseSimulator(b)
        errors = []
        for nsub in (2, 4):
            sim.reset(y_cutter=0.2)
            m = Model(sim, substeps=nsub)
            x = np.zeros(m.n)
            reduced, reference = [], []
            # Variable speed AND depth across the complete delayed window.
            for k in range(120):
                rpm = 400 if k < 40 else 4000 if k < 80 else 1100
                ap = 0.1 if k < 40 else 0.15 if k < 80 else 0.08
                u = [rpm * np.pi / 30, ap]
                x = np.asarray(m.F(x, u, m.geometry(k), np.zeros(3))).ravel()
                y = sim.advance(*u)
                self.assertIsNone(y.reason)
                reduced.append(np.asarray(m.observe(x)).ravel())
                reference.append(y.y)
            a, c = np.array(reduced), np.array(reference)
            errors.append(
                [
                    np.linalg.norm((a - c)[:, s]) / np.linalg.norm(c[:, s])
                    for s in (slice(4), slice(4, 8))
                ]
            )
        print("Relative reduced prediction error [w,v]:", errors)
        self.assertTrue(np.all(np.array(errors[0]) < 0.005))
        self.assertTrue(np.all(np.array(errors[1]) < errors[0]))

    def test_warmup_history_and_partial_tail(self):
        from scripts.MPC.phase_control import Model, Estimator, Controller
        from custom_rl.plants.plate import PlatePlant
        from custom_rl.plants.phase_simulator import PhaseSimulator

        points = ((0.83, 0.2), (0.83, 0.83), (0.42, 0.2), (0.42, 0.83))
        b = PlatePlant(sensor_points=points, randomize_y0=False)
        s = PhaseSimulator(b)
        initial = np.zeros(2 * b.K)
        initial[0] = 1e-5
        y = s.reset(x0=initial, y_cutter=0.2)
        m = Model(s)
        e = Estimator(m, y, n=8)
        self.assertGreater(np.linalg.norm(e.current[6:]), 0)
        state, timing = e.update(s.advance(100.0, 0.1))
        self.assertEqual(timing, 0.0)
        self.assertGreater(np.linalg.norm(state[6:]), 0)
        # Tail is shorter than one measurement increment.
        b = PlatePlant(
            sensor_points=points,
            randomize_y0=False,
            x_pass_end_tol=0.999997,
            control_ap=False,
            ap_fixed=0.1,
        )
        s = PhaseSimulator(b)
        y = s.reset(y_cutter=0.2)
        m = Model(s)
        self.assertLess(m.tail, m.h)
        e = Estimator(m, y)
        c = Controller(m, [100.0, 0.1], 1, terminal=True)
        u, _ = c.command(0, e.current)
        y = s.advance(u[0])
        self.assertEqual(y.reason, "pass_complete")
        self.assertAlmostEqual(y.theta, m.tail)

    def test_two_insert_engagement(self):
        from scripts.MPC.phase_control import Model
        from custom_rl.plants.plate import PlatePlant
        from custom_rl.plants.phase_simulator import PhaseSimulator

        b = PlatePlant(
            sensor_points=((0.83, 0.2), (0.83, 0.83), (0.42, 0.2), (0.42, 0.83)),
            randomize_y0=False,
            ae_default=50.0,
            theta0=0.8,
        )
        s = PhaseSimulator(b)
        s.reset(y_cutter=0.2)
        m = Model(s)
        self.assertGreaterEqual(m.arcs, 2)
        lo, hi = s.force.entry_exit_angles(b.ae_default)
        h = m.h / m.substeps
        for k in range(s.events):
            g = m.geometry(k)
            for i in range(m.substeps):
                a = (k + i / m.substeps) * m.h
                expected = np.zeros(2)
                for j in range(b.N):
                    start = a + s.force.theta0 + j * s.pitch
                    for shift in (-2 * np.pi, 0.0, 2 * np.pi):
                        l, r = max(lo, start + shift), min(hi, start + shift + h)
                        if r > l:
                            expected += [(r - l) / h, (np.cos(l) - np.cos(r)) / h]
                w = g[10 + 2 * m.arcs : -1, i]
                sine = g[10 : 10 + 2 * m.arcs, i]
                np.testing.assert_allclose([w.sum(), w @ sine], expected, atol=1e-9)
