"""Run from repository root: python -m unittest discover -s tests -p test_phase_simulator.py"""
import unittest
import numpy as np

from custom_rl.plants.plate import PlatePlant
from custom_rl.plants.phase_simulator import PhaseSimulator
from custom_rl.integration.rk4 import integrate

# Illustrative positions, not an experimentally identified layout.
POINTS = ((.83, .2), (.83, .83), (.42, .2), (.42, .83))


def plate(**kw):
    return PlatePlant(sensor_points=POINTS, randomize_y0=False, **kw)


def commands(b):
    return [(w, a) for w, a in [(b.omega_min, .05), (b.omega_max, .1),
                                 (110., .08), (75., .06)] for _ in range(20)]


def trace(n):
    b = plate()
    s = PhaseSimulator(b, steps=n)
    s.reset(4)
    out = []
    t = 0.
    for i, (w, a) in enumerate(commands(b), 1):
        y = s.advance(w, a)
        t += s.pitch / (40*w)
        assert y.reason is None
        np.testing.assert_allclose([y.theta, y.seconds], [i*s.pitch/40, t], atol=1e-13)
        out.append(y.y)
    assert len(s.history) == s.history.maxlen
    return np.array(out)


def time_reference():
    b = plate()
    x, _ = b.reset(np.random.default_rng(4))
    t, out = 0., []
    for w, a in commands(b):
        u = 2*(np.array([w, a])-b._ctrl_low)/(b._ctrl_high-b._ctrl_low)-1
        dt = (2*np.pi/b.N)/(40*w)
        b.begin_step(t, u)
        x = integrate(b.dynamics, t, x, u, dt/40, n_steps=40,
                      history_module=b.history_module)
        t += dt
        b.end_step(t, u)
        out.append(np.concatenate(b.modal_to_physical(x)))
    return np.array(out)


class PhaseTest(unittest.TestCase):
    def test_grid_and_reference(self):
        coarse, base, fine = map(trace, (200, 400, 800))
        ref = time_reference()
        for sl in (slice(4), slice(4, 8)):
            def error(a, b):
                return np.linalg.norm((a-b)[:, sl])/np.linalg.norm(b[:, sl])
            print('relative L2: 200/800, 400/800, 400/time',
                  error(coarse, fine), error(base, fine), error(base, ref))
            self.assertLess(error(base, fine), error(coarse, fine))
            self.assertLess(error(base, fine), .001)
            self.assertLess(error(base, ref), .02)

    def test_finishing_noise_and_channels(self):
        def run(noise):
            s = PhaseSimulator(plate(control_ap=False, ap_fixed=.1,
                                     dynamics_uncertainty_std=.01), noise=noise)
            s.reset(6)
            with self.assertRaises(ValueError):
                s.advance(100, .2)
            y = s.advance(100)
            self.assertEqual(y.applied, (100, .1))
            self.assertEqual(y.y.shape, (8,))
            if not any(noise):
                np.testing.assert_allclose(y.y[4:], s.plant.Phi @ s.x[1::2])
            return s.x, y.y
        x, y = run((0., 0.))
        xx, yy = run((1e-7, 1e-5))
        np.testing.assert_array_equal(x, xx)
        self.assertFalse(np.array_equal(y, yy))

    def test_force(self):
        s = PhaseSimulator(plate())
        s.reset()
        f = s.force
        angle = np.mean(f.entry_exit_angles(s.plant.ae_default))
        xy = s.xy(angle+s.pitch)
        prev = s.xy(angle)
        phi = f.mode_vector(*xy)
        for delta in (1e-5, -1e-3):
            x = np.zeros_like(s.x)
            x[::2] = delta*phi/(phi@phi)
            for depth in (.1, .2):
                force, load, _ = f.compute_face_milling_force(
                    0., x, 0*x, 100., depth, s.plant.ae_default,
                    phase_geometry=(angle, xy, prev, angle))
                h = f.cf*np.sin(angle)+1000*np.sin(f.gamma_L)*delta
                expected = depth*(f.Ka*h+f.Kae) if h > 0 else 0.
                self.assertAlmostEqual(force[2], expected)
                np.testing.assert_allclose(load, phi*expected/f.M_modal, atol=1e-12)

    def test_limits(self):
        with self.assertRaises(ValueError):
            PhaseSimulator(PlatePlant())
        s = PhaseSimulator(plate(x_pass_end_tol=.999997))
        s.reset()
        with self.assertRaises(ValueError):
            s.advance(np.nan, 1.)
        self.assertEqual(s.advance(100., .1).reason, 'pass_complete')
        self.assertAlmostEqual(s.theta, s.end)
        with self.assertRaises(RuntimeError):
            s.advance(100., .1)

    def test_nonlinear_free_vibration(self):
        from scipy.integrate import solve_ivp
        b = plate()
        s = PhaseSimulator(b)
        initial = np.zeros(b.state_dim)
        initial[::2] = np.linspace(1e-4, -1e-4, b.K)
        s.reset(x0=initial)
        times, states = [], []
        for w in [b.omega_min]*20+[b.omega_max]*20:
            times.append(s.advance(w, 0.).seconds)
            states.append(s.x)
        def rhs(t, x):
            return b.force_module.modal_rhs(x, np.zeros(b.K))
        ref = solve_ivp(rhs, (0., times[-1]), initial, t_eval=times,
                        method='DOP853', rtol=1e-11, atol=1e-14)
        self.assertTrue(ref.success)
        for sl in (slice(0, None, 2), slice(1, None, 2)):
            target = ref.y.T[:, sl]
            err = np.linalg.norm(np.array(states)[:, sl]-target)/np.linalg.norm(target)
            print('free vibration relative L2', err)
            self.assertLess(err, .001)

    def test_interior_limit(self):
        b = plate()
        s = PhaseSimulator(b)
        x = np.zeros(b.state_dim)
        x[1] = 3*b.w_limit*b.omega_min*s.events/(s.pitch*np.max(abs(b.Phi[:, 0])))
        s.reset(x0=x)
        sample = s.advance(b.omega_min, 0.)
        self.assertEqual(sample.reason, 'displacement_limit')
        self.assertLess(sample.theta, s.pitch/s.events)
        self.assertGreaterEqual(sample.peak_m, b.w_limit)
