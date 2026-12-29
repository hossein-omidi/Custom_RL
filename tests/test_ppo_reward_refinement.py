"""Reward accounting and episode-constant finishing depth (no PPO training)."""
from pathlib import Path
import sys
import unittest

import numpy as np

from custom_rl.envs.registration import gym_make_plate
from custom_rl.rewards.plate_rewards import DenseProductivePlateReward

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment import _load_experiment_config
from experiment_contract import resolve_env_options


class RewardRefinement(unittest.TestCase):
    def make(self, mode, **kwargs):
        config = _load_experiment_config(ROOT / "configs" / f"{mode}.yaml")
        options = resolve_env_options(config)
        options.update(kwargs)
        return gym_make_plate(config["env_id"], **options)

    def test_config_and_factory_reward_defaults_agree(self):
        for mode, env_id in (("roughing", "CustomODEPlate-v0"),
                             ("finishing", "CustomODEPlateFinish-v0")):
            config = _load_experiment_config(ROOT / "configs" / f"{mode}.yaml")
            env = gym_make_plate(env_id)
            try:
                for key, value in config["reward"].items():
                    self.assertEqual(value, getattr(env.unwrapped.reward_fn, key), key)
            finally:
                env.close()

    def test_sampled_depth_held_and_independent_of_initial_state(self):
        env = self.make("finishing", max_episode_steps=4, initial_eta_std=1e-7)
        try:
            self.assertEqual(env.action_space.shape, (1,))
            self.assertEqual(env.observation_space.shape,
                             (2 * env.unwrapped.plant.n_sensors + 2,))
            depths = [env.reset(seed=i)[1]["ap_fixed_mm"] for i in range(12)]
            self.assertTrue(all(1 <= d <= 3 for d in depths))
            self.assertGreater(len(set(depths)), 1)
            _, sampled = env.reset(seed=7)
            _, pinned = env.reset(seed=7, options={"ap": 1.0})
            np.testing.assert_array_equal(sampled["x_modal"], pinned["x_modal"])
            obs, reset = env.reset(seed=7)
            self.assertEqual(reset["ap_fixed_mm"], sampled["ap_fixed_mm"])
            for _ in range(3):
                _, _, end, cap, info = env.step(np.array([-0.8]))
                self.assertEqual(info["ap_mm"], reset["ap_fixed_mm"])
                self.assertFalse(end or cap)
        finally:
            env.close()

    def test_applied_moves_and_reset(self):
        for mode, a, b, cost in (("roughing", [-1., -1.], [1., 1.], .1),
                                 ("finishing", [-1.], [1.], .05)):
            env = self.make(mode)
            try:
                for seed in (2, 3):
                    env.reset(seed=seed)
                    for action, expected in ((a, 0.), (b, cost), (b, 0.)):
                        info = env.step(np.array(action))[-1]
                        terms = info["reward_terms"]
                        self.assertEqual(terms["vibration_signal_source"], "physical_info")
                        self.assertAlmostEqual(terms["move_cost_scaled"]/info["pass_step_progress"], expected)
            finally:
                env.close()

    def test_path_utility_and_length(self):
        for mode, depth, gain, cost in (("roughing", .5, 1., .015), ("finishing", 1., .25, .05)):
            for end in (.99994, .99990):
                env = self.make(mode, x_pass_end_tol=end, w_weight=0., wdot_weight=0.)
                try:
                    env.reset(seed=9)
                    total = progress = 0.
                    for _ in range(12):
                        _, r, done, cap, info = env.step([0., 0.] if mode == "roughing" else [0.])
                        total += r
                        progress += info["pass_step_progress"]
                        self.assertEqual(info["reward_terms"]["pass_rate_credit"], 0.)
                        if done or cap:
                            break
                    self.assertTrue(info["pass_completed"])
                    self.assertAlmostEqual(progress, 1.)
                    self.assertAlmostEqual(total, 1 + gain * depth * .55 - cost * .55**2)
                finally:
                    env.close()

    def test_time_partition_and_terminal_accounting(self):
        # Identical prescribed mean-square vibration and pass progress under
        # two subdivisions. This proves accounting invariance, not DDE convergence.
        x = np.zeros(2)
        u = np.zeros(2)
        totals = []
        for n in (1, 4):
            reward = DenseProductivePlateReward(
                w_scale=.0015, wdot_scale=1., w_weight=.15, wdot_weight=.02,
                productivity_weight=3., pass_rate_weight=2.5,
                omega_cost_weight=.005, alive_bonus=-.012,
                running_reward_scale=.001 / (4.8*n),
                productivity_gate_enabled=False, negative_ap_weight=0.,
                termination_penalty=5., truncation_penalty=0.,
                failure_progress_penalty_weight=0., pass_completion_bonus=1.,
                ap_max=12.)
            info = dict(
                omega_rad_s=reward.omega_max, ap_mm=6., ae_mm=28.,
                w_sensor=np.array([.00075]), wdot_sensor=np.array([.5]),
                interval_sensor_mean_square=[.00075**2, .5**2],
                interval_cost_mean_square=[.00075**2, .5**2],
                pass_step_progress=.01/n, pass_step_volume_fraction=.005/n)
            running = reward(0., x, u, x, False, False, info)
            self.assertAlmostEqual(reward.last_reward_terms["productivity_scaled"], 3*.005/n)
            self.assertEqual(reward.last_reward_terms["productivity_gate"], 1.)
            timeout = reward(0., x, u, x, False, True,
                             dict(info, termination_reason="time_limit_truncated"))
            self.assertEqual(timeout, running)
            fail = reward(0., x, u, x, True, False,
                          dict(info, termination_reason="excessive_sensor_displacement"))
            self.assertAlmostEqual(fail - running, -5.)
            completed = reward(0., x, u, x, True, False,
                               dict(info, pass_completed=True, pass_mrr_fraction=.5))
            self.assertAlmostEqual(completed - running, 1 + 2.5*.5)
            totals.append(running*n)
        expected = 3*.005 - .001/4.8*(.012+.15*.25+.02*.25+.005)
        np.testing.assert_allclose(totals, expected)

    def test_finishing_nominal_rate_normalizes_realized_depth(self):
        env = self.make("finishing", x_pass_end_tol=.99999, initial_eta_std=0.,
                        w_weight=0., wdot_weight=0.)
        try:
            results = []
            for depth in (1., 3.):
                env.reset(seed=2, options={"ap": depth})
                _, r, end, cap, info = env.step(np.array([1.]))
                self.assertTrue(end and not cap and info["pass_completed"])
                self.assertAlmostEqual(info["nominal_removed_volume_mm3"], .01*28*depth)
                results.append(r)
            self.assertAlmostEqual(*results)
        finally:
            env.close()

    def test_no_cut_does_not_qualify(self):
        env = self.make("roughing", x_pass_end_tol=.99999, initial_eta_std=0.)
        try:
            env.reset(seed=2)
            _, r, end, cap, info = env.step(np.array([1., -1.]))
            self.assertTrue(end and not cap)
            self.assertEqual(info["termination_reason"], "unproductive_pass")
            self.assertEqual(info["reward_terms"]["productivity_scaled"], 0.)
            self.assertEqual(info["reward_terms"]["terminal_adjustment"], -5.)
            self.assertLess(r, 0.)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
