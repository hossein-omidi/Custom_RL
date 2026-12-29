"""Real Gymnasium / SB3 contracts, including replay and early termination."""
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from custom_rl.envs.registration import gym_make_plate
from custom_rl.ppo_history import DecisionHistory, WindowGRU

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_ppo_unified import (make_registered_plate_env, _parse_args,
                               _resolve_mode_defaults, _build_env_kwargs)

ROUGH = "CustomODEPlate-v0"
FINISH = "CustomODEPlateFinish-v0"


def settings(monkeypatch, mode):
    monkeypatch.setattr(sys, "argv", ["train_ppo_unified.py", "--env-id", mode])
    args = _parse_args()
    _resolve_mode_defaults(args)
    return _build_env_kwargs(args)


@pytest.mark.parametrize("mode", [ROUGH, FINISH])
def test_paired_history_and_hold(mode):
    common = dict(max_episode_steps=6, obs_noise_std=.002, dynamics_uncertainty_std=.001)
    train = make_registered_plate_env(mode, _controller_hold_env_steps=2, _history_steps=4, **common)
    replay = DecisionHistory(gym_make_plate(mode, **common), 4, stride=2)
    try:
        x = train.reset(seed=31)[0]
        np.testing.assert_array_equal(x, replay.reset(seed=31)[0])
        assert (x[:-1] == 0).all() and x[-1,-1] == 1
        u = np.array([.4, -.87] if mode == ROUGH else [.4])
        for i in range(3):
            y, r, d, trunc, info = train.step(u)
            _, r1, *_ = replay.step(u)
            z, r2, _, cap, _ = replay.step(u)
            np.testing.assert_array_equal(y, z)
            np.testing.assert_allclose(y[-1, -len(u)-1:-1], u)
            assert not d and trunc == cap == (i == 2)
            assert r == pytest.approx(r1 + r2)
        assert not train.reset(seed=32)[0][:-1].any()
    finally:
        train.close()
        replay.close()


@pytest.mark.parametrize("mode", [ROUGH, FINISH])
def test_reward_units_and_qualified_rate(monkeypatch, mode):
    kw = settings(monkeypatch, mode)
    kw.update(x_pass_end_tol=.99997, initial_eta_std=0., dynamics_uncertainty_std=0.,
              w_weight=0., wdot_weight=0., productivity_gate_enabled=False)
    env = gym_make_plate(mode, **kw)
    try:
        env.reset(seed=2, options={"ap": 1.0} if mode == FINISH else None)
        u = [1., 0.] if mode == ROUGH else [1.]
        _, reward, done, cap, info = env.step(u)
        assert done and not cap and info["pass_completed"]
        depth = 6 if mode == ROUGH else 1
        fraction = .5 if mode == ROUGH else 1.
        volume = 28 * .03 * depth
        qmax = 28 * (12 if mode == ROUGH else 1) * 4 * .2 * 4000/60
        assert info["nominal_removed_volume_mm3"] == pytest.approx(volume)
        bonus = kw["pass_rate_weight"] * volume / (.001*qmax)
        assert info["reward_terms"]["pass_rate_credit"] == pytest.approx(bonus)
        expected = 1 + bonus + fraction*kw["productivity_weight"] - kw["omega_cost_weight"]
        assert reward == pytest.approx(expected)
        if mode == ROUGH:
            env.reset(seed=2)
            _, r, d, cap, info = env.step([1., -1.])
            assert d and not cap and info["termination_reason"] == "unproductive_pass"
            assert r < -5 and info["reward_terms"]["pass_rate_credit"] == 0
    finally:
        env.close()


def test_free_mode_rk4_guard():
    with pytest.raises(ValueError, match="unstable"):
        gym_make_plate(ROUGH, dt=.002, n_substeps=1)


def test_gru_timeout_and_reload(tmp_path):
    env = DummyVecEnv([lambda: make_registered_plate_env(FINISH, _history_steps=4, max_episode_steps=2)])
    try:
        model = PPO("MlpPolicy", env, n_steps=4, batch_size=4, n_epochs=1, seed=9,
                    policy_kwargs=dict(features_extractor_class=WindowGRU))
        obs = env.reset()
        a = np.zeros((1,1))
        env.step(a)
        obs, _, done, infos = env.step(a)
        assert done[0] and infos[0]["TimeLimit.truncated"]
        assert infos[0]["terminal_observation"][:, -1].sum() == 3
        assert obs[0,:, -1].sum() == 1
        before = model.policy.features_extractor.gru.weight_ih_l0.detach().clone()
        model.learn(8)
        assert not torch.equal(before, model.policy.features_extractor.gru.weight_ih_l0)
        model.save(tmp_path / "policy")
        copy = PPO.load(tmp_path / "policy")
        np.testing.assert_allclose(model.predict(obs, deterministic=True)[0],
                                   copy.predict(obs, deterministic=True)[0])
    finally:
        env.close()


@pytest.mark.parametrize("mode", [ROUGH, FINISH])
def test_ideal_pass_return_increases_with_rate(monkeypatch, mode):
    """Isolate economics from the separate nonlinear stability tests."""
    env = gym_make_plate(mode, **settings(monkeypatch, mode))
    try:
        env.reset(seed=1)
        f = env.unwrapped.reward_fn
        x = env.unwrapped._state

        def score(rpm, depth):
            n = 67500000 // rpm
            ratio = depth / 12 if mode == ROUGH else 1.
            info = dict(omega_rad_s=rpm*np.pi/30, ap_mm=depth, ae_mm=28.,
                        w_sensor=np.zeros(2), wdot_sensor=np.zeros(2),
                        pass_step_progress=1/n, pass_step_volume_fraction=ratio/n,
                        pass_mrr_fraction=ratio*rpm/4000)
            u = np.array([(rpm-2200)/1800] + ([depth/6-1] if mode == ROUGH else []))
            dense = f(0., x, u, x, False, False, info)
            info.update(pass_completed=True, pass_progress=1., termination_reason="pass_completed")
            last = f(0., x, u, x, True, False, info)
            return (n-1)*dense + last

        assert score(4000, 1) > score(2000, 1) > score(400, 1)
        if mode == ROUGH:
            assert score(4000, 12) > score(4000, 6) > score(4000, 1)
    finally:
        env.close()
