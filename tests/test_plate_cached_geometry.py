"""Regression checks for reuse of geometry across passes and environments."""
import numpy as np
from scipy.special import eval_jacobi

from custom_rl.plants.f_nonlinear2_face_milling import FaceMilling
from custom_rl.plants.ritz_plate import shapes


def test_shapes_match_uncached_basis():
    rng = np.random.default_rng(7)
    for n in (6, 14, 6):
        V = rng.normal(size=(n, n, 3))
        i = np.arange(n)

        def reference(t, p):
            t = np.asarray(t)[..., None]
            return t**p * eval_jacobi(i, 0, 2 * p, 2 * t - 1) * np.sqrt(2 * i + 2 * p + 1)

        for B in (1.0, 1.2):
            for y in (0.2, np.float64(0.2), 0.95, np.linspace(0, B, 41), 0.2):
                x = np.linspace(0, 1, 41)
                expected = np.einsum("...i,ijk,...j->...k", reference(x, 2), V, reference(y / B, 0))
                np.testing.assert_array_equal(shapes(V, 1.0, B, x, y), expected)


def test_immersion_changes_and_invalid_inputs():
    f = FaceMilling(40, 420, 4)
    for f.D_mm in (63.0, 80.0, 63.0):
        for f.milling_mode in ("up", "down", "up"):
            for ae in (0.0, 28.0, f.D_mm, 28.0):
                r = ae / f.D_mm
                expected = (0., np.arccos(1 - 2*r)) if f.milling_mode == "up" else (np.arccos(2*r - 1), np.pi)
                np.testing.assert_array_equal(f.entry_exit_angles(ae), expected)
    f.milling_mode = "invalid"
    with np.testing.assert_raises(ValueError):
        f.entry_exit_angles(28.)
    for value in (np.nan, np.inf, -np.inf):
        for index in range(3):
            u = np.array([220., 2., 28.])
            u[index] = value
            with np.testing.assert_raises(ValueError):
                f._safe_action(u)
