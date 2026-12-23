"""Accelerated history regression, 200,501 accepted state and phase pairs.
A manufactured affine trajectory separates interpolation error from RK error.
"""

from custom_rl.plants.plate import PlatePlant
import numpy as np

p = PlatePlant()
f = p.history_module
phase = 0
dt = 1e-4
pitch = 2 * np.pi / p.N
err = 0
for j in range(200501):
    om = p.omega_min if j // 1500 % 2 else p.omega_max
    if j:
        phase += om * dt
    t = j * dt
    feed = phase * p.feed_per_tooth_mm * 0.001 / pitch
    f.set_accepted_kinematic_state(t, feed, phase)
    f._append_state_history(t, np.full(12, t))
    if phase > pitch:
        td, _ = f.regenerative_delay_time(t, om)
        err = max(err, abs(phase - f.spindle_phase(td, om) - pitch))
        assert abs(f._get_state_at_time(td)[0] - td) < 1e-10
assert len(f._state_history) <= 380 and len(f._kinematic_history) <= 380 and err < 1e-9
print(j + 1, "commits, retained states", len(f._state_history), "max phase residual", err)
