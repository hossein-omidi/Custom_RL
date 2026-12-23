"""Full registered, deterministic, variable-speed pass beyond old history limit."""

import gymnasium as gym
import numpy as np
from custom_rl import register_envs

register_envs()
env = gym.make("CustomODEPlate-v0", randomize_y0=False, initial_eta_std=0.0, episode_step_limit=30000)
env.reset(seed=42)
p = env.unwrapped.plant
f = p.history_module
peak = err = 0.0
for j in range(30000):
    rpm = 2500 if j // 500 % 2 == 0 else 3200
    ap = 0.05 if j // 300 % 2 == 0 else 0.08
    _, _, done, trunc, info = env.step(np.array([(rpm - 2200) / 1800, ap / 6 - 1]))
    t = info["t"]
    peak = max(peak, max(abs(info["w_sensor"])))
    td, _ = f.regenerative_delay_time(t, info["omega_rad_s"])
    if td is not None:
        err = max(
            err,
            abs(
                f.spindle_phase(t, info["omega_rad_s"])
                - f.spindle_phase(td, info["omega_rad_s"])
                - np.pi / 2
            ),
        )
        assert f._get_state_at_time(td) is not None
    assert len(f._state_history) <= 380 and len(f._kinematic_history) <= 41
    if j % 2000 == 0:
        print(j, t, peak, err, flush=True)
    if done or trunc:
        break
print("End", t, info["feed_progress"], peak, err, done, trunc)
assert t > 20 and info.get("pass_completed") and err < 1e-9
