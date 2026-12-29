"""Automated env compliance tests using Gymnasium check_env."""

from __future__ import annotations

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env

from custom_rl import register_envs
from custom_rl.envs.registration import gym_make_plate

ENV_ID = "CustomODEPlate-v0"
# dt=1e-4 with n_substeps=10 gives the same 1e-3 s control step as dt=1e-3,
# n_substeps=1, but keeps the RK4 substep below the minimum one-tooth
# regenerative delay at omega_max (tau_min ~= 3.75e-4 s for N=4, 40000 rpm).
# dt=1e-3 alone violates that invariant and check_env's random high-speed
# actions then raise RuntimeError inside f_nonlinear2.
ENV_KWARGS = {
    "dt": 0.0001,
    "n_substeps": 10,
    "max_episode_steps": 500,
    "randomize_y0": False,
    "dynamics_uncertainty_std": 0.0,
}


@pytest.fixture(scope="module")
def registered():
    register_envs()


def test_check_env_dense(registered) -> None:
    env = gym.make(ENV_ID, reward_id="dense", **ENV_KWARGS)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


def test_check_env_sparse(registered) -> None:
    env = gym.make(ENV_ID, reward_id="sparse", **ENV_KWARGS)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


def test_rollout_finite(registered) -> None:
    env = gym.make(ENV_ID, reward_id="dense", **ENV_KWARGS)
    obs, _ = env.reset(seed=42)
    for _ in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.dtype.kind == "f"
        assert (obs == obs).all()
        assert (abs(obs) != float("inf")).all()
        assert (reward == reward) and abs(reward) != float("inf")
        if terminated or truncated:
            obs, _ = env.reset(seed=43)
    env.close()


def test_deterministic_reset(registered) -> None:
    env = gym.make(ENV_ID, reward_id="dense", **ENV_KWARGS)
    o1, _ = env.reset(seed=99)
    o2, _ = env.reset(seed=99)
    assert (o1 == o2).all()
    env.close()


@pytest.mark.parametrize("depth, limit, reason", [
    (0.0, 0.003, "unproductive_pass"),
    (0.5, 0.003, "pass_completed"),
    (0.5, 1e-12, "excessive_sensor_displacement"),
])
def test_roughing_pass_qualification(registered, depth, limit, reason):
    env = gym_make_plate(ENV_ID, **ENV_KWARGS, reward_id="productive", x_pass_end_tol=0.99999,
                         w_limit=limit, ap_productive_target=0.5, running_reward_scale=1.0,
                         initial_eta_std=1e-7, pass_completion_bonus=130, termination_penalty=330,
                         pass_rate_weight=0.0)
    try:
        obs, _ = env.reset(seed=42)
        assert obs[-1] == 0.0
        obs, _, terminated, truncated, info = env.step(np.array([0.0, 2 * depth / 12 - 1]))
        completed = reason == "pass_completed"
        assert terminated and not truncated
        assert info["pass_progress"] == 1.0
        assert info["termination_reason"] == reason
        assert bool(info.get("pass_completed", False)) == completed
        assert info["nominal_removed_volume_mm3"] == pytest.approx(0.01 * 28 * depth)
        assert obs[-1] == pytest.approx(depth / 0.5)
        assert info["reward_terms"]["terminal_adjustment"] == pytest.approx(130 if completed else -330)
        if depth == 0.0:
            assert info["reward_terms"]["productivity_scaled"] == 0.0
    finally:
        env.close()


def test_finishing_fixed_depth_is_normalized_out_of_productivity(registered):
    productivity = []
    for depth in (0.4, 1.7):
        env = gym_make_plate("CustomODEPlateFinish-v0", **ENV_KWARGS, ap_fixed=depth,
                             initial_eta_std=0.0, productivity_gate_enabled=False,
                             x_pass_end_tol=0.99999)
        try:
            assert env.action_space.shape == (1,)
            for seed in (41, 42):
                _, reset_info = env.reset(seed=seed)
                _, _, terminated, truncated, info = env.step(np.array([0.0]))
                assert reset_info["ap_fixed_mm"] == info["ap_mm"] == depth
                assert terminated and not truncated and info["pass_completed"]
                assert info["nominal_removed_volume_mm3"] == pytest.approx(0.01 * 28 * depth)
                productivity.append(info["reward_terms"]["productivity_scaled"])
        finally:
            env.close()
    assert productivity[0] > 0.0
    assert productivity == pytest.approx([productivity[0]] * len(productivity))


def test_finishing_rejects_zero_fixed_or_episode_depth(registered):
    with pytest.raises(ValueError, match="Fixed axial depth must be positive"):
        gym_make_plate("CustomODEPlateFinish-v0", **ENV_KWARGS, ap_fixed=0.0)

    env = gym_make_plate("CustomODEPlateFinish-v0", **ENV_KWARGS, ap_fixed=0.4)
    try:
        with pytest.raises(ValueError, match="Episode axial depth must be positive"):
            env.reset(seed=42, options={"ap": 0.0})
    finally:
        env.close()


def test_episode_cap_reaches_reward(registered):
    env = gym_make_plate(ENV_ID, **{**ENV_KWARGS, "max_episode_steps": 1},
                         truncation_penalty=123, failure_progress_penalty_weight=0.0)
    try:
        env.reset(seed=42)
        _, _, terminated, truncated, info = env.step(np.array([0.0, -1.0]))
        assert truncated and not terminated
        assert info["termination_reason"] == "time_limit_truncated"
        assert info["reward_terms"]["terminal_adjustment"] == 0
    finally:
        env.close()


def test_interval_reward_clipping_keeps_physical_gate(registered):
    env = gym_make_plate(ENV_ID, **ENV_KWARGS, path_reward=False, w_clip=1e-5, wdot_clip=1e-3)
    try:
        env.reset(seed=42)
        _, _, _, _, info = env.step(np.array([0.0, -0.5]))
        raw = info['interval_sensor_mean_square']
        cost = info['interval_cost_mean_square']
        terms = info['reward_terms']
        assert terms['vibration_signal_source'] == 'physical_interval'
        assert np.all(cost <= raw + 1e-20)
        assert cost[0] <= 1e-10 * (1 + 1e-12)
        assert terms['w_rms_m'] == pytest.approx(np.sqrt(raw[0]))
        assert terms['vibration_w_cost'] == pytest.approx(0.5 * cost[0] / (3e-3)**2)
    finally:
        env.close()


def test_interval_peak_precedes_pass_success(registered):
    env = gym_make_plate(ENV_ID, **ENV_KWARGS, x_pass_end_tol=0.99999)
    try:
        env.reset(seed=42)
        _, _, _, _, info = env.step(np.array([0.0, -0.8]))
        plant = env.unwrapped.plant
        terminated, truncated, diagnostic = plant.termination_with_interval_peak(
            info['t'], info['x_modal'], 2 * plant.w_limit)
        assert terminated and not truncated
        assert diagnostic['termination_reason'] == 'excessive_sensor_displacement'
        assert not diagnostic.get('pass_completed', False)
    finally:
        env.close()


def test_invalid_reward_configuration_rejected(registered):
    with pytest.raises(ValueError, match='Nonfinite reward coefficient'):
        gym_make_plate(ENV_ID, **ENV_KWARGS, w_weight=float('nan'))


def test_interval_quadrature_and_intermediate_failure(registered, monkeypatch):
    from custom_rl.envs import ode_control_env as module
    real = module.integrate
    samples = []

    def recording(*args, accepted_callback, **kwargs):
        def observe(t, x):
            samples.append(plant.modal_to_physical(x, clip=False)[0])
            accepted_callback(t, x)
        return real(*args, accepted_callback=observe, **kwargs)

    monkeypatch.setattr(module, "integrate", recording)
    env = gym_make_plate(ENV_ID, **ENV_KWARGS)
    try:
        plant = env.unwrapped.plant
        _, initial = env.reset(seed=5)
        samples.append(initial["w_sensor"])
        _, _, _, _, info = env.step(np.array([0., -.8]))
        assert len(samples) == 11
        ms = np.mean(np.square(samples), axis=1)
        assert info["interval_sensor_mean_square"][0] == pytest.approx(
            np.mean((ms[1:] + ms[:-1]) / 2), abs=1e-22)
        assert info["max_displacement_m"] == pytest.approx(np.max(np.abs(samples)))

        def spike(*args, accepted_callback, **kwargs):
            result = real(*args, **kwargs)
            for i in range(10):
                accepted_callback((i+1)*1e-4, result * (1e8 if i == 4 else 1))
            return result
        monkeypatch.setattr(module, "integrate", spike)
        env.reset(seed=5)
        _, _, end, cap, info = env.step(np.array([0., -.8]))
        assert end and not cap and np.max(np.abs(info["w_sensor"])) < plant.w_limit
        assert info["termination_reason"] == "excessive_sensor_displacement"
    finally:
        env.close()


def test_sensor_noise_does_not_change_open_loop_truth(registered):
    def trajectory(noise):
        env = gym_make_plate(ENV_ID, obs_noise_std=noise, dynamics_uncertainty_std=.001)
        try:
            env.reset(seed=42)
            return [env.step(np.array([0., -.8]))[-1]["x_modal"] for _ in range(3)]
        finally:
            env.close()
    np.testing.assert_array_equal(trajectory(0.), trajectory(.05))


@pytest.mark.parametrize("env_id,action,production", [
    (ENV_ID, [1., -5/6], 1/12),
    ("CustomODEPlateFinish-v0", [1.], 0.25),
])
def test_ideal_pass_speed_ablation(registered, env_id, action, production):
    for weight in (0., .005, 2.):
        env = gym_make_plate(env_id, **ENV_KWARGS, omega_cost_weight=weight)
        try:
            env.reset(seed=42)
            _, _, _, _, info = env.step(np.array(action))
            fn = env.unwrapped.reward_fn
            x = info["x_modal"]
            info.update(w_sensor=np.zeros(4), wdot_sensor=np.zeros(4))
            reward = fn(0., x, np.array(action), x, False, False, info)
            assert reward * 16875 == pytest.approx(production - weight)
            info["w_sensor"][0] = np.nan
            with pytest.raises(FloatingPointError):
                fn(0., x, np.array(action), x, False, False, info)
            assert fn.last_reward_terms == {}
        finally:
            env.close()


@pytest.mark.parametrize("physical_end", [False, True])
def test_sb3_bootstraps_only_administrative_timeout(registered, physical_end):
    from stable_baselines3 import PPO
    from gymnasium.wrappers import RecordEpisodeStatistics
    env = gym_make_plate(ENV_ID, max_episode_steps=1, **({"w_limit": 1e-12} if physical_end else {}))
    rewards = []
    class Capture(RecordEpisodeStatistics):
        def step(self, action):
            obs, r, end, cap, info = super().step(action)
            assert end == physical_end and cap != physical_end
            rewards.append(r)
            return obs, r, end, cap, info
    try:
        model = PPO("MlpPolicy", Capture(env), n_steps=2, batch_size=2, n_epochs=1,
                    gamma=.9, learning_rate=0., seed=42, device="cpu")
        model.policy.value_net.weight.data.zero_()
        model.policy.value_net.bias.data.fill_(2.)
        model.learn(2)
        np.testing.assert_allclose(model.rollout_buffer.rewards.ravel(),
                                   np.asarray(rewards) + (0 if physical_end else 1.8), rtol=1e-6)
    finally:
        env.close()
