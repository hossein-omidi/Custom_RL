"""Build the actual prediction model and compare symbolic and physical accelerations."""

import gymnasium as gym
import numpy as np
from custom_rl import register_envs
from scripts.MPC.mpc_face_milling_chatgpt_V3 import PhasePlant, build_model, _force_sample

register_envs()
rng = np.random.default_rng(34)
for name in ("CustomODEPlate-v0", "CustomODEPlateFinish-v0"):
    env = gym.make(name, randomize_y0=False)
    env.reset(seed=19)
    for count in (3, 6):
        pp = PhasePlant(env, count)
        p = pp.plant
        pp._vsharp = 0.0
        pp._veps = 1e-7
        for _ in range(60):
            a, b, _, lost = _force_sample(pp, rng, 2e-4, p.y_cutter)
            np.testing.assert_allclose(a, b, atol=1e-9)
        model, _ = build_model(pp, 8, 1e-6, 2)
        x = model.x(0)
        u = model.u(0)
        u["omega"] = 200.0
        q = rng.normal(size=count) * 0.001
        v = rng.normal(size=count)
        x["eta"] = q
        x["v"] = v
        result = model._rhs_fun(x, u, model.z(0), model.tvp(0), model.p(0), model.w(0))
        sym = np.array(result).ravel()[count : 2 * count] * 200.0
        full = np.zeros(12)
        full[2 * pp.sel] = q
        full[2 * pp.sel + 1] = v
        expected = p.force_module.f_nonlinear2(0, full, [200.0, 0])[1::2][pp.sel]
        np.testing.assert_allclose(pp.structural_accel(q, v), expected, rtol=1e-11)
        np.testing.assert_allclose(sym, expected, rtol=1e-11)
        print(name, count, "max acceleration difference", max(abs(sym - expected)))
