"""Finite-time vibration growth for paired perturbations, same tooth phase and forcing."""

import gymnasium as gym
import numpy as np
from custom_rl import register_envs

register_envs()


def response(rpm, depth, sub):
    env = gym.make(
        "CustomODEPlateFinish-v0", randomize_y0=False, initial_eta_std=0.0, dt=0.001 / sub, n_substeps=sub
    )
    p = env.unwrapped.plant
    traces = []
    for perturb in (0.0, 1e-8):
        env.reset(seed=1, options={"ap": depth})
        env.unwrapped._state[0] = perturb
        row = []
        for j in range(160):
            _, _, done, trunc, info = env.step(np.array([(rpm - 2200) / 1800]))
            x = info["x_modal"]
            row.append(np.r_[x[::2], x[1::2] / p.omega_vec])
            if done or trunc:
                break
        traces.append(np.array(row))
    n = min(map(len, traces))
    e = np.linalg.norm(traces[0][:n] - traces[1][:n], axis=1)
    ratio = np.linalg.norm(e[-20:]) / np.linalg.norm(e[:20])
    print(rpm, depth, sub, n, ratio, info.get("termination_reason", "horizon"), flush=True)
    return ratio, n


for rpm, depth in [(3000, 0.05), (400, 1.0)]:
    results = [response(rpm, depth, s) for s in (10, 20)]
    assert abs(results[0][1] - results[1][1]) <= 3
    assert (results[0][0] > 1) == (results[1][0] > 1)
    assert all((ratio > 1) == (rpm == 400) for ratio, n in results)
    assert all((n == 160) == (rpm == 3000) for ratio, n in results)
