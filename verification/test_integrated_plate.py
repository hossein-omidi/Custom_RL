import unittest
import numpy as np
import gymnasium as gym
from scipy.integrate import solve_ivp
from custom_rl import register_envs
from custom_rl.plants.plate import PlatePlant
from custom_rl.plants.ritz_plate import eigenpairs, membrane, restoring
from custom_rl.integration.rk4 import integrate

register_envs()


def make(finish=False, **kw):
    e = gym.make("CustomODEPlateFinish-v0" if finish else "CustomODEPlate-v0", randomize_y0=False, **kw)
    e.reset(seed=92, options={"ap": 0.4})
    return e


class Integrated(unittest.TestCase):
    def test_ritz(self):
        p = PlatePlant()
        args = (p.E, p.nu, p.h, p.L1, p.L2, p.rho_areal, 6)
        om, V, M, K = eigenpairs(*args)
        w, U, _, _ = eigenpairs(*args, n=12)
        B = V.reshape(-1, 6)
        np.testing.assert_allclose(B.T @ M @ B, np.diag(p.M_modal), atol=1e-10)
        scales = np.sqrt(p.M_modal) * om
        np.testing.assert_allclose((B.T @ K @ B) / np.outer(scales, scales), np.eye(6), atol=1e-8)
        np.testing.assert_allclose(w, om, rtol=1e-4)
        # Compare the same physical trial functions. The first 12x12 shifted-
        # Jacobi functions are identical in the 14x14 basis, so zero-pad the
        # 12x12 coefficient vectors before computing the normalized MAC.
        U_pad = np.zeros_like(V)
        U_pad[:12, :12, :] = U
        U_flat = U_pad.reshape(-1, 6)
        V_flat = V.reshape(-1, 6)
        mac_matrix = (U_flat.T @ V_flat) ** 2 / np.outer(
            np.sum(U_flat**2, axis=0), np.sum(V_flat**2, axis=0)
        )
        matching = np.argmax(mac_matrix, axis=1)
        mac = mac_matrix[np.arange(6), matching]
        print("rad/s", om, "MAC", mac, "matching", matching)
        self.assertEqual(len(set(matching.tolist())), 6)
        self.assertGreater(min(mac), 0.999)
        np.testing.assert_allclose(p.mode_vector(0, 0.3), 0)
        self.assertLess(max(abs(p.mode_vector(1e-8, 0.3) / 1e-8)), 1e-5)
        np.testing.assert_allclose(p.Phi, np.array([p.mode_vector(x, y) for x, y in p.sensor_points]))

    def test_membrane(self):
        p = PlatePlant()
        q = np.arange(1.0, 7) * 1e-4
        H = p.membrane_H

        def energy(x):
            z = np.outer(x, x).ravel()
            return 0.5 * z @ H @ z

        h = 1e-9
        g = np.array([(energy(q + h * e) - energy(q - h * e)) / (2 * h) for e in np.eye(6)])
        np.testing.assert_allclose(g, restoring(H, q), rtol=1e-6)
        self.assertAlmostEqual(q @ g, 4 * energy(q), places=9)
        args = (p.E, p.nu, p.h, p.L1, p.L2)
        V = eigenpairs(*args, p.rho_areal, 6)[1]
        Hr = membrane(*args, V, r=16)
        rel = np.linalg.norm(H - Hr) / np.linalg.norm(Hr)
        print("membrane relative matrix change", rel)
        self.assertLess(rel, 0.01)

    def test_free(self):
        for damping in (0.0, 0.02):
            p = PlatePlant(modal_damping_ratio=damping)
            x = p.reset(None)[0]
            x[::2] = np.arange(1.0, 7) * 1e-5
            u = np.array([0.0, -1.0])

            def rhs(t, z):
                q, v = z[::2], z[1::2]
                a = (
                    -(p.omega_vec**2) * q
                    - 2 * damping * p.omega_vec * v
                    - restoring(p.membrane_H, q) / p.M_modal
                )
                return np.column_stack((v, a)).ravel()

            def energy(x):
                q, v = x[::2], x[1::2]
                z = np.outer(q, q).ravel()
                return (p.M_modal @ (v * v + (p.omega_vec * q) ** 2) + z @ p.membrane_H @ z) / 2

            ref = solve_ivp(rhs, (0, 0.02), x, method="DOP853", rtol=1e-11, atol=1e-14).y[:, -1]
            p.begin_step(0, u)
            y = integrate(p.dynamics, 0, x, u, 1e-4, 200, history_module=p.history_module)
            p.end_step(0.02, u)
            error = np.linalg.norm(y - ref) / np.linalg.norm(ref)
            ratio = energy(y) / energy(x)
            print("free", damping, error, ratio)
            self.assertLess(error, 0.001)
            if damping:
                self.assertLess(ratio, 1)
            else:
                self.assertAlmostEqual(ratio, 1, delta=0.0002)

    def test_force(self):
        p = PlatePlant()
        p.reset(None)
        f = p.force_module
        z = np.zeros(12)

        def force(ap, ae=28, x=z):
            return f.compute_face_milling_force(0.002, x, z, 200, ap, ae, t_delay_s=0)

        F, Q, a = force(1.0)
        self.assertGreater(np.linalg.norm(F), 0)
        np.testing.assert_allclose(a.chip_eff_mm[0], 0.2 * np.sin(0.4))
        np.testing.assert_allclose(F[2], p.Ka * 0.2 * np.sin(0.4) + p.Kae)
        np.testing.assert_allclose(
            np.linalg.norm(a.tooth_forces_local_N, axis=1), np.linalg.norm(a.tooth_forces_global_N, axis=1)
        )
        phi = p.mode_vector(*a.cutter_xy_m)
        dq = np.arange(6) * 1e-6
        self.assertAlmostEqual((p.M_modal * Q) @ dq, F[2] * (phi @ dq))
        np.testing.assert_allclose(force(2.0)[0], 2 * F)
        np.testing.assert_array_equal(force(0)[0], 0)
        np.testing.assert_array_equal(force(1, 0)[0], 0)
        x = z.copy()
        x[::2] = -phi * 0.001 / (phi @ phi)
        lost = force(1, x=x)[2]
        self.assertTrue(lost.engagement[0])  # geometry remains engaged
        self.assertLess(lost.chip_raw_mm[0], 0)
        self.assertEqual(lost.chip_eff_mm[0], 0)
        np.testing.assert_array_equal(force(1, x=x)[0], 0)
        f.theta0 = np.pi / 2 - 0.4 - 0.01
        np.testing.assert_array_equal(force(1)[0], 0)

    def test_point_insert(self):
        e = make(contact_model="point_insert", x0_cutter=0.2)
        p = e.unwrapped.plant
        f = p.force_module
        x = np.arange(12) * 1e-6
        w = 200.0
        td = 0.002
        t = td + np.pi / (2 * w)
        F, Q, a = f.compute_face_milling_force(t, x, -x, w, 1.0, 28.0, t_delay_s=td)
        i = np.flatnonzero(a.engagement).item()
        px, py = a.tooth_xy_m[i]
        W = p.mode_vector(px, py)
        Wd = p.mode_vector(px + 0.0002, py)
        self.assertAlmostEqual(a.regenerative_mm[i], 1000 * (W + Wd) @ x[::2])
        np.testing.assert_allclose(Q * p.M_modal, W * F[2])
        self.assertGreater(abs(F[2]), 0)
        e = make(contact_model="point_insert")
        f = e.unwrapped.plant.force_module
        np.testing.assert_array_equal(
            f.compute_face_milling_force(0.002, x, x, w, 1.0, 28.0, delay_available=False)[0], 0
        )

    def test_delay(self):
        e = make()
        f = e.unwrapped.plant.force_module
        for rpm in [1500] * 5 + [3000] * 3:
            info = e.step([(rpm - 2200) / 1800, -0.95])[4]
        np.testing.assert_allclose(f.regenerative_delay_time(0.008, 100 * np.pi), (0.001, 0.007))
        self.assertEqual(len(f._state_history), 81)
        self.assertIsNone(f.regenerative_delay_time(0, 100 * np.pi)[0])
        f._state_history.clear()
        with self.assertRaises(RuntimeError):
            f.force_at(0.008, info["x_modal"], [100 * np.pi, 0.3])
        f._kinematic_history.clear()
        with self.assertRaises(RuntimeError):
            f.regenerative_delay_time(0.008, 100 * np.pi)

    def test_isolation_and_wrap(self):
        a = make(process_noise_std=1e-9)
        b = make(True, y_cutter=0.8)
        ref = make(process_noise_std=1e-9)
        f = a.unwrapped.plant.force_module
        for j in range(85):
            u = [0.45 if j % 10 else -0.95, -0.98]
            out = a.step(u)[4]
            other = b.step([-0.7])[4]
            self.assertAlmostEqual(other["ap_mm"], 0.4)
            np.testing.assert_array_equal(out["x_modal"], ref.step(u)[4]["x_modal"])
            np.testing.assert_array_equal(f._state_history[-1][1], out["x_modal"])
            self.assertEqual(out["force_time_s"], out["t"])
            _, endpoint = f.force_at(out["t"], out["x_modal"], [out["omega_rad_s"], out["ap_mm"]])
            np.testing.assert_array_equal(endpoint.F_total_N, out["F_total_N"])
        self.assertLess(len(f._state_history), 380)
        np.testing.assert_allclose(np.diff([t for t, x in f._state_history]), 1e-4)
        a.reset(seed=92)
        self.assertFalse(f._state_history)
        self.assertIsNone(f.last_force_info)

    def test_errors(self):
        with self.assertRaises(ValueError):
            make(dt=0.004)
        with self.assertRaises(ValueError):
            make(auto_history_module=False)
        a = make()
        with self.assertRaises(ValueError):
            a.step([np.inf, 0])
        p = a.unwrapped.plant
        with self.assertRaises(FloatingPointError):
            p.dynamics(0, np.full(12, np.nan), [0, 0])
        with self.assertRaises(FloatingPointError):
            p.dynamics(0, np.full(12, 1e3), [0, 0])
        self.assertFalse(p.history_module._state_history)


if __name__ == "__main__":
    unittest.main(verbosity=2)
