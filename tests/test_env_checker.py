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
                         w_limit=limit, ap_productive_target=0.5, running_reward_scale=0.1,
                         initial_eta_std=1e-7, pass_completion_bonus=130, termination_penalty=330)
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
        assert info["reward_terms"]["terminal_adjustment"] == -123
    finally:
        env.close()
