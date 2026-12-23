"""Open-loop driver acceptance tests (no training, controller, or lobe tests)."""
import unittest
import numpy as np

from custom_rl.eval.open_loop_diagnostics import force_snapshot, trailing_rms
from verification.open_loop_response_suite import (
    parser, schedule, run, action_for, make_env, paired_metrics, series,
)


def args(*extra):
    return parser().parse_args(["--duration", ".04", "--step-time", ".02", *extra])


class OpenLoop(unittest.TestCase):
    def test_command_clock(self):
        a = args()
        for name in ("speed-step", "speed-sine", "depth-step", "depth-sine", "combined"):
            c, n = schedule(name, a, a.dt)
            fine, m = schedule(name, a, a.dt/4)
            np.testing.assert_array_equal(c, fine)
            self.assertEqual(m, 4*n)
        c, _ = schedule("speed-step", a, a.dt)
        self.assertEqual(c[19, 0], a.rpm)
        self.assertEqual(c[20, 0], a.step_rpm)
        with self.assertRaises(ValueError):
            schedule("speed-step", args("--step-time", ".0205"), a.dt)
        with self.assertRaises(ValueError):
            schedule("constant", args("--duration", ".0405"), a.dt)

    def test_registered_parity(self):
        # Same physical-time commands, initial state and held-input grid as Gym.
        # The driver records substeps, Gym records command endpoints.
        for operation in ("roughing", "finishing"):
            a = args("--operation", operation)
            r = run("speed-step", a)
            p = r["plant"]
            env = make_env(a, a.dt, r["sub"], a.ap)
            try:
                for j, (rpm, ap) in enumerate(r["commands"]):
                    _, _, done, trunc, info = env.step(action_for(env.unwrapped.plant, rpm, ap))
                    k = (j+1)*r["sub"]
                    np.testing.assert_allclose(info["x_modal"], r["x"][k], rtol=1e-9, atol=1e-10)
                    np.testing.assert_allclose(info["w_sensor"], r["w"][k], rtol=1e-9, atol=1e-12)
                    d = force_snapshot(env.unwrapped.plant, info["t"])
                    np.testing.assert_allclose(d["Fz_total_N"], r["rows"][k]["Fz_total_N"], atol=1e-8)
                    self.assertAlmostEqual(d["spindle_phase_rad"], r["rows"][k]["spindle_phase_rad"], places=10)
                    self.assertFalse(done or trunc)
                self.assertEqual(p.action_dim, 2 if operation == "roughing" else 1)
            finally:
                env.close()

    def test_mode_and_bounds(self):
        a = args("--operation", "finishing")
        for name in ("depth-step", "depth-sine", "combined"):
            with self.assertRaises(ValueError):
                schedule(name, a, a.dt)
        with self.assertRaises(ValueError):
            run("constant", args("--operation", "finishing", "--ap", "3"))
        with self.assertRaises(ValueError):
            run("speed-step", args("--step-rpm", "4500"))
        r = run("speed-sine", a)
        np.testing.assert_allclose(series(r, "ap_mm"), a.ap, rtol=0, atol=1e-12)

    def test_zero_cut_and_decay(self):
        a = args()
        r = run("free", a)
        np.testing.assert_allclose(series(r, "F_total_norm_N"), 0)
        np.testing.assert_allclose(series(r, "max_abs_regen_chip_mm"), 0)
        p = r["plant"]
        w, z = p.omega_vec[0], p.zeta_vec[0]
        wd = w*np.sqrt(1-z*z)
        t = r["t"]
        linear = a.free_amplitude*np.exp(-z*w*t)*(np.cos(wd*t)+z*w/wd*np.sin(wd*t))
        np.testing.assert_allclose(r["x"][:, 0], linear, atol=2e-8, rtol=.002)
        self.assertLess(series(r, "modal_energy_J")[-1], series(r, "modal_energy_J")[0])
        self.assertEqual(r["reason"], "horizon")
        self.assertAlmostEqual(r["t"][-1], a.duration)

    def test_delay_and_chip(self):
        a = args("--duration", ".08", "--step-time", ".04")
        r = run("speed-step", a)
        t = r["t"]
        available = series(r, "delay_available")
        tau = series(r, "tau_s")
        instantaneous = series(r, "tau_instantaneous_s")
        self.assertTrue(np.isnan(tau[~available]).all())
        self.assertTrue(np.any(available))
        self.assertGreater(np.max(np.abs(tau[available]-instantaneous[available])), 1e-4)
        np.testing.assert_allclose(series(r, "phase_residual_rad")[available], 0, atol=1e-10)
        # independent phase inversion from exported commanded speed on each substep
        phase = np.r_[0, np.cumsum(series(r, "omega_rpm")[1:]*(2*np.pi/60)*a.dt)]
        target = phase[available]-2*np.pi/r["plant"].N
        td = np.interp(target, phase, t)
        np.testing.assert_allclose(series(r, "delay_time_s")[available], td, atol=1e-10)
        for j in range(1, r["plant"].N+1):
            col = f"tooth{j}_"
            h = series(r, col+"h_raw_mm")
            h0 = series(r, col+"h_nominal_mm")
            dh = series(r, col+"dh_regen_mm")
            np.testing.assert_allclose(h, h0+dh, atol=1e-14)
            np.testing.assert_allclose(series(r, col+"h_eff_mm"), np.maximum(h, 0), atol=1e-14)
            np.testing.assert_allclose(dh[~available], 0)
            # Axial-only centre approximation: tool minus workpiece displacement.
            expected = -series(r, "delta_rel_z_mm")*np.sin(r["plant"].gamma_L)
            np.testing.assert_allclose(dh, expected*series(r, col+"engaged"), atol=1e-12)
        np.testing.assert_allclose(
            sum(series(r, f"tooth{j}_Fz_N") for j in range(1, r["plant"].N+1)),
            series(r, "Fz_cut_N"), atol=1e-12)
        self.assertGreater(np.max(series(r, "max_abs_regen_chip_mm")), 0)
        self.assertLessEqual(np.max(series(r, "state_history_len")),
                             int(np.ceil(r["plant"].force_module.window/a.dt))+3)

    def test_ablation_and_pair(self):
        a = args("--duration", ".08")
        base = run("low-load", a)
        pair = run("low-load", a, perturbation=a.perturbation)
        no_regen = run("low-load", a, regeneration=False)
        np.testing.assert_allclose(series(no_regen, "max_abs_regen_chip_mm"), 0, atol=1e-14)
        self.assertGreater(np.max(series(base, "max_abs_regen_chip_mm")), 0)
        self.assertGreater(np.max(np.abs(base["w"]-no_regen["w"])), 0)
        self.assertAlmostEqual(paired_metrics(base, pair)[1][0], a.perturbation)
        # Ablation must not alter another plant, or a subsequent fresh run.
        np.testing.assert_array_equal(base["x"], run("low-load", a)["x"])

    def test_chatter_example(self):
        a = parser().parse_args([])
        base = run("chatter", a)
        pert = run("chatter", a, perturbation=a.perturbation)
        no_regen = run("chatter", a, regeneration=False)
        self.assertEqual(base["reason"], "excessive_sensor_displacement")
        self.assertEqual(no_regen["reason"], "horizon")
        self.assertGreater(paired_metrics(base, pert)[2]["growth_ratio"], 1)
        n = min(len(base["w"]), len(no_regen["w"]))
        self.assertGreater(np.max(np.abs(base["w"][:n])), 1.5*np.max(np.abs(no_regen["w"][:n])))

    def test_checker(self):
        from scripts.check_plate_random_policy_new import run_rollout
        a = args()
        env = make_env(a, a.dt, 10, a.ap)
        try:
            p = env.unwrapped.plant
            r = run_rollout(env, 25, a.seed, action_for(p, 1000, .4))
            self.assertEqual(len(r["force_diagnostics"]), 25)
            self.assertTrue(r["force_diagnostics"][-1]["delay_available"])
            self.assertGreater(r["force_diagnostics"][-1]["max_abs_regen_chip_mm"], 0)
        finally:
            env.close()

    def test_point_insert_and_rms(self):
        r = run("reference", args("--contact-model", "point_insert", "--x-start", ".95"))
        self.assertGreater(np.max(series(r, "positive_chip_teeth")), 0)
        self.assertGreater(np.max(series(r, "max_abs_regen_chip_mm")), 0)
        np.testing.assert_allclose(trailing_rms([3., 4., 0.], 2),
                                   [3., np.sqrt(12.5), np.sqrt(8.)])


if __name__ == "__main__":
    unittest.main()
