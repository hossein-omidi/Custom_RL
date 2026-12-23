"""Conditional footprint sensitivity, not identification of insert geometry.
Assume the radial unit vector (sin theta, cos theta), matching Fr in the
repository. At one pitch the preceding edge has the same angle and a
centre one feed increment farther along +x. Interior points only.
"""

import numpy as np
from custom_rl.plants.plate import PlatePlant

p = PlatePlant(randomize_y0=False)
f = p.force_module
lo, hi = f.entry_exit_angles(p.ae_default)
theta = np.linspace(lo, hi, 258)[1:-1]
q = np.array([30, -15, 10, 8, 4, 2]) * 1e-6
qd = -0.5 * q


def response(x, y, r):
    a = x + r * np.sin(theta)
    b = y + r * np.cos(theta)
    ad = a + p.feed_per_tooth_mm * 1e-3
    assert np.all((a >= 0) & (ad <= p.L1) & (b >= 0) & (b <= p.L2))
    W = p.mode_vector(a, b)
    h = p.feed_per_tooth_mm * np.sin(theta) + 1e3 * np.sin(p.gamma_L) * (W @ q - p.mode_vector(ad, b) @ qd)
    F = np.where(h > 0, p.Ka * h + p.Kae, 0.0)
    return h, W * F[:, None]


for x in (0.1, 0.5, 0.95):
    h, Q = response(x, 0.2, 0)
    hh, QQ = response(x, 0.2, p.D_mm / 2000)
    print(
        "x",
        x,
        "relative chip and modal load changes",
        np.linalg.norm(hh - h) / np.linalg.norm(h),
        np.linalg.norm(QQ - Q) / np.linalg.norm(Q),
    )
