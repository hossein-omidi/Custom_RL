"""Causal, fixed-window encoders for ordinary SB3 PPO. One row per decision."""
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class DecisionHistory(gym.Wrapper):
    """Stack [current observation, preceding applied action, valid row].

    Training wraps the controller. Offline replay steps the raw environment,
    so only commits a row every stride steps (or at an early episode end).
    """

    def __init__(self, env, length, stride=1):
        super().__init__(env)
        if length < 2 or stride < 1:
            raise ValueError("Invalid history length or decision stride")
        self.stride = stride
        obs, act = env.observation_space, env.action_space
        lo = np.minimum(np.r_[obs.low, act.low, 0], 0).astype(np.float32)
        hi = np.maximum(np.r_[obs.high, act.high, 1], 0).astype(np.float32)
        self.observation_space = gym.spaces.Box(
            np.tile(lo, (length, 1)), np.tile(hi, (length, 1)), dtype=np.float32)
        self.window = np.zeros(self.observation_space.shape, np.float32)

    def reset(self, **kwargs):
        self.raw_obs, info = self.env.reset(**kwargs)
        self.count = 0
        self.window.fill(0)
        self.window[-1, :len(self.raw_obs)] = self.raw_obs
        self.window[-1, -1] = 1
        return self.window.copy(), info

    def step(self, action):
        self.raw_obs, reward, done, cap, info = self.env.step(action)
        self.count += 1
        # Intermediate samples are visible for diagnostics but never enter memory.
        out = np.roll(self.window, -1, axis=0)
        out[-1] = np.r_[self.raw_obs, np.clip(action, self.action_space.low, self.action_space.high), 1]
        if self.count % self.stride == 0 or done or cap:
            self.window[:] = out
        return out, reward, done, cap, info


class WindowGRU(BaseFeaturesExtractor):
    """Shared actor/value features. Every minibatch item contains its own past."""

    def __init__(self, observation_space, hidden_size=32):
        width = observation_space.shape[-1]
        super().__init__(observation_space, features_dim=width + hidden_size)
        # Bias-free recurrence keeps the hidden state exactly zero on left padding.
        self.gru = torch.nn.GRU(width, hidden_size, batch_first=True, bias=False)

    def forward(self, observations):
        _, hidden = self.gru(observations)
        return torch.cat((observations[:, -1], hidden[-1]), dim=-1)
