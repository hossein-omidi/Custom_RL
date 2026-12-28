import unittest
from types import SimpleNamespace
import numpy as np
from scripts.MPC.phase_report import Moments, full_steps, scalar_stats
from scripts.MPC.phase_study import run, trial_seed


class PhaseReport(unittest.TestCase):
    def test_phase_support(self):
        self.assertEqual(full_steps(np.array([[0], [0.2], [0.3]]), 0.2), 1)
        with self.assertRaises(ValueError):
            full_steps(np.array([[0], [0.19], [0.4]]), 0.2)

    def test_statistics(self):
        a = Moments(4, 1)
        a.add(np.array([[1.0], [3.0], [8.0]]))
        a.add(np.array([[5.0], [3.0]]))
        m, s, n = a.result()
        np.testing.assert_equal(n, [2, 2, 1, 0])
        np.testing.assert_equal(m[:, 0], [3.0, 3.0, 8.0, np.nan])
        np.testing.assert_allclose(s[:, 0], [np.sqrt(8), 0, np.nan, np.nan])
        self.assertIsNone(scalar_stats([dict(peak_m=1.0)])["peak_m"]["sd"])
        with self.assertRaises(ValueError):
            a.add(np.array([[np.nan]]))

    def test_noise_sources(self):
        cfg = SimpleNamespace(
            mode="finishing",
            points=[0.83, 0.2, 0.83, 0.83, 0.42, 0.2, 0.42, 0.83],
            depth=0.1,
            rpm=2000.0,
            line=0.2,
            count=4,
            steps=400,
            events=40,
            disturbance=0.01,
            noise=[1e-7, 1e-5],
            seed=trial_seed(42, 1),
            initial_std=[1e-8, 1e-6],
        )
        first = run(cfg, False)["nodes"]
        cfg.noise = [0.0, 0.0]
        clean = run(cfg, False)["nodes"]
        np.testing.assert_equal(first[:, :11], clean[:, :11])
        self.assertFalse(np.array_equal(first[:, 11:], clean[:, 11:]))
        cfg.seed = trial_seed(42, 2)
        self.assertFalse(np.array_equal(run(cfg, False)["nodes"][0, 3:11], clean[0, 3:11]))

    def test_regeneration(self):
        cfg = SimpleNamespace(
            mode="roughing",
            points=[0.83, 0.2, 0.83, 0.83, 0.42, 0.2, 0.42, 0.83],
            depth=0.1,
            rpm=2000.0,
            line=0.2,
            count=44,
            steps=400,
            events=40,
            disturbance=0.0,
            noise=[0.0, 0.0],
            seed=42,
        )
        on = run(cfg, False)
        cfg.no_regeneration = True
        off = run(cfg, False)
        np.testing.assert_equal(on["nodes"][:41], off["nodes"][:41])
        np.testing.assert_equal(off["cutting"][:, 3:5], 0.0)
        np.testing.assert_allclose(on["cutting"][40:, 3], 60 / (4 * cfg.rpm))
        self.assertGreater(np.max(np.abs(on["cutting"][40:, 4])), 0)
        with self.assertRaises(ValueError):
            run(cfg, True)
