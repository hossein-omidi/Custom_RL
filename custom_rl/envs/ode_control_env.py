"""Gymnasium ODE and accepted-history face milling environment."""

from __future__ import annotations

from typing import Any, Callable, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from custom_rl.integration.rk4 import integrate
from custom_rl.plants.base import ODEPlant


def default_reward(
    t: float,
    x: np.ndarray,
    u: np.ndarray,
    x_next: np.ndarray,
    terminated: bool,
    truncated: bool,
    info: dict[str, Any],
) -> float:
    """Placeholder reward. Override via reward_fn."""
    return 0.0


class ODEControlEnv(gym.Env):
    """Gymnasium environment wrapping an ODE plant with a pluggable reward."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        plant: ODEPlant,
        reward_fn: Optional[
            Callable[
                [float, np.ndarray, np.ndarray, np.ndarray, bool, bool, dict],
                float,
            ]
        ] = None,
        dt: float = 0.001,
        n_substeps: int = 1,
        max_episode_steps: int = 500,
        process_noise_std: float = 0.0,
        obs_noise_std: float = 0.0,
        *,
        history_module: Any | None = None,
        auto_history_module: bool = True,
    ):
        """
        Parameters
        ----------
        plant:
            ODE plant with dynamics, reset, termination, and Gym spaces.
        reward_fn:
            Callable ``reward_fn(t, x, u, x_next, terminated, truncated, info)``.
        dt:
            RK4 substep size [s].
        n_substeps:
            Number of RK4 substeps per environment step.
        max_episode_steps:
            Gymnasium time-limit truncation in environment steps.
        process_noise_std:
            Standard deviation of additive state noise after integration.
        obs_noise_std:
            Standard deviation of noise on normalized sensor channels; cutter-path coordinates remain noise-free.
        history_module:
            Use plant.history_module or leave unset for automatic discovery.
        auto_history_module:
            Resolve the history from the plant instance.
        """
        super().__init__()
        self.plant = plant
        self.reward_fn = reward_fn if reward_fn is not None else default_reward
        self.dt = float(dt)
        self.n_substeps = int(n_substeps)
        self.max_episode_steps = int(max_episode_steps)
        self._step_dt = self.dt * self.n_substeps
        self.process_noise_std = float(process_noise_std)
        self.obs_noise_std = float(obs_noise_std)
        self.history_module = history_module
        self.auto_history_module = bool(auto_history_module)
        owned = getattr(self.plant, "history_module", None)
        if owned is not None and hasattr(owned, "min_delay"):
            if self._get_history_module() is not owned:
                raise ValueError("Face milling requires its own history")
            if not 0 < self.dt < owned.min_delay:
                raise ValueError("Invalid timestep for regenerative delay")

        if owned is not None and hasattr(plant, "omega_vec"):
            # Necessary free-mode check only. Nonlinear cutting still needs refinement.
            zeta = np.asarray(plant.zeta_vec)
            z = self.dt * plant.omega_vec * (-zeta + np.sqrt(zeta**2 - 1 + 0j))
            z2 = -2 * self.dt * plant.omega_vec * zeta - z
            poles = np.r_[z, z2]
            amp = np.abs(np.polynomial.polynomial.polyval(poles, [1, 1, .5, 1/6, 1/24]))
            if not np.isfinite(amp).all() or np.max(amp) > 1 + 1e-12:
                raise ValueError("RK4 unstable for retained free modes. Reduce dt.")

        if not np.isfinite(self.process_noise_std) or self.process_noise_std < 0.0:
            raise ValueError("process_noise_std must be finite and non-negative.")
        if not np.isfinite(self.obs_noise_std) or self.obs_noise_std < 0.0:
            raise ValueError("obs_noise_std must be finite and non-negative.")

        if self.dt <= 0.0:
            raise ValueError("dt must be positive.")
        if self.n_substeps <= 0:
            raise ValueError("n_substeps must be positive.")
        if self.max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive.")

        self.observation_space = plant.get_observation_space()
        self.action_space = plant.get_action_space()

        self._state: np.ndarray = np.zeros(0, dtype=np.float64)
        self._t: float = 0.0
        self._step_count: int = 0

    # ------------------------------------------------------------------
    # Regenerative-history support
    # ------------------------------------------------------------------
    def _get_history_module(self):
        """Return the regenerative-history module if the active plant uses one."""
        if self.history_module is not None:
            return self.history_module
        if not self.auto_history_module:
            return None

        # Preferred explicit plant attributes, if future plants define them.
        for attr in (
            "history_module",
            "dynamics_history_module",
            "force_module",
            "face_milling_force_module",
        ):
            module = getattr(self.plant, attr, None)
            if self._looks_like_face_milling_history_module(module):
                return module

        return None

    @staticmethod
    def _looks_like_face_milling_history_module(module: Any) -> bool:
        """Check for the specific face-milling regenerative-history interface."""
        return bool(
            module is not None
            and hasattr(module, "_state_history")
            and hasattr(module, "_append_state_history")
            and hasattr(module, "compute_face_milling_force")
        )

    @staticmethod
    def _replace_last_history_state(history_module: Any | None, t: float, x: np.ndarray) -> None:
        """Keep history consistent if process noise changes the accepted state."""
        if history_module is None or not hasattr(history_module, "_state_history"):
            return
        hist = getattr(history_module, "_state_history")
        if not isinstance(hist, list) or len(hist) == 0:
            raise RuntimeError("Missing endpoint for process disturbance")
        t_last = float(hist[-1][0])
        if abs(t_last - float(t)) >= 1e-10:
            raise RuntimeError("Disturbance history time mismatch")
        else:
            hist[-1] = (t_last, np.asarray(x, dtype=np.float64).reshape(-1).copy())

    # ------------------------------------------------------------------
    # Info / reset / step
    # ------------------------------------------------------------------
    def _build_step_info(
        self,
        term_info: dict[str, Any],
        truncated_time: bool,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {
            "t": float(self._t),
            "x_modal": self._state.copy(),
            **term_info,
        }

        if hasattr(self.plant, "modal_to_physical"):
            w_sensor, wdot_sensor = self.plant.modal_to_physical(self._state, clip=False)
            info["w_sensor"] = w_sensor
            info["wdot_sensor"] = wdot_sensor

        if truncated_time:
            info["TimeLimit.truncated"] = True
            info.setdefault("termination_reason", "time_limit_truncated")

        return info

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        # A fixed number of draws per episode keeps later episodes independent
        # of duration and prevents sensor noise from changing the forcing.
        root = np.random.SeedSequence(self.np_random.integers(2**32, size=4))
        operating, initial, self._forcing, self._process, self._measurement, depth_rng = (
            np.random.default_rng(child) for child in root.spawn(6)
        )
        if hasattr(self.plant, "bind_rng"):
            self.plant.bind_rng(self._forcing)
        reset_options = dict(options or {})
        if getattr(self.plant, "randomize_y0", False) and not {"y0", "y_cutter"} & reset_options.keys():
            reset_options["y0"] = operating.uniform(self.plant.y0_min, self.plant.y0_max)
        if (not getattr(self.plant, "control_ap", True)
                and getattr(self.plant, "randomize_ap", False) and "ap" not in reset_options):
            reset_options["ap"] = float(depth_rng.uniform(self.plant.ap_min, self.plant.ap_max))
        if reset_options:
            self._state, info = self.plant.reset(initial, options=reset_options)
        else:
            self._state, info = self.plant.reset(initial)

        self._state = np.asarray(self._state, dtype=np.float64).reshape(-1)
        self._t = 0.0
        self._step_count = 0

        obs = self.plant.state_to_obs(self._state)
        obs = self._add_obs_noise(obs)
        obs = self._clip_obs(obs)

        self._previous_cut_command = None
        info = dict(info)
        info["x_modal"] = self._state.copy()
        if hasattr(self.plant, "modal_to_physical"):
            w_sensor, wdot_sensor = self.plant.modal_to_physical(self._state, clip=False)
            info["w_sensor"] = w_sensor
            info["wdot_sensor"] = wdot_sensor

        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if isinstance(self.action_space, spaces.Box) and action.shape != self.action_space.shape:
            raise ValueError("Wrong action dimension")
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite action")
        action = self._clamp_action(action)

        if hasattr(self.plant, "bind_rng"):
            self.plant.bind_rng(self._forcing)

        history_module = self._get_history_module()

        x_prev = self._state.copy()
        t_prev = float(self._t)

        # Optional plant hook for accepted-step kinematics. Face-milling PlatePlant
        # uses this to keep cutter feed distance and spindle phase continuous when
        # omega changes between environment steps.
        if hasattr(self.plant, "begin_step"):
            self.plant.begin_step(t_prev, action)

        # Streaming trapezoidal quadrature over accepted states only.
        sums = np.zeros(4)
        peak = 0.0
        previous = None
        def sample(t, state):
            nonlocal previous, peak
            w, v = self.plant.modal_to_physical(state, clip=False)
            wc = getattr(self.reward_fn, "w_clip", None)
            vc = getattr(self.reward_fn, "wdot_clip", None)
            w_cost = w if wc is None else np.clip(w, -wc, wc)
            v_cost = v if vc is None else np.clip(v, -vc, vc)
            w2, v2 = np.dot(w, w) / w.size, np.dot(v, v) / v.size
            values = np.array([w2, v2, w2 if wc is None else np.mean(w_cost**2),
                               v2 if vc is None else np.mean(v_cost**2)])
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite accepted sensor statistics")
            peak = max(peak, float(np.max(np.abs(w))))
            if previous is not None:
                sums[:] += 0.5 * (previous + values) * self.dt
            previous = values

        callback = sample if hasattr(self.plant, "termination_with_interval_peak") else None
        if callback is not None:
            callback(t_prev, x_prev)
        self._state = integrate(
            self.plant.dynamics,
            self._t,
            self._state,
            action,
            self.dt,
            n_steps=self.n_substeps,
            history_module=history_module,
            accepted_callback=callback,
        )

        self._t = (self._step_count + 1) * self._step_dt

        # Optional process noise. If used, synchronize the last accepted history
        # state so the regenerative model sees the same state as the environment.
        if self.process_noise_std > 0.0:
            self._state = self._state + self.process_noise_std * self._process.standard_normal(
                self._state.shape
            )
            if not np.isfinite(self._state).all():
                raise FloatingPointError("Invalid disturbed state")
            self._replace_last_history_state(history_module, self._t, self._state)

        if hasattr(self.plant, "end_step"):
            self.plant.end_step(self._t, action)

        self._step_count += 1

        if callback is not None:
            w_end, _ = self.plant.modal_to_physical(self._state, clip=False)
            peak = max(peak, float(np.max(np.abs(w_end))))
        check_interval = getattr(self.plant, "termination_with_interval_peak", None)
        if callback is not None and check_interval is not None:
            terminated, truncated_term, term_info = check_interval(self._t, self._state, peak)
        else:
            terminated, truncated_term, term_info = self.plant.termination(self._t, self._state)
        truncated_time = not terminated and self._step_count >= self.max_episode_steps
        truncated = not terminated and bool(truncated_term or truncated_time)

        info = self._build_step_info(term_info, truncated_time)
        if callback is not None:
            info["interval_sensor_mean_square"] = sums[:2] / self._step_dt
            info["interval_cost_mean_square"] = sums[2:] / self._step_dt
            info["max_displacement_m"] = max(peak, float(np.max(np.abs(info["w_sensor"]))))

        if getattr(self.reward_fn, "move_weight", 0):
            info["previous_cut_command"] = self._previous_cut_command
            self._previous_cut_command = (float(info["omega_rad_s"]), float(info["ap_mm"]))

        reward = self.reward_fn(
            t_prev,
            x_prev,
            action,
            self._state,
            terminated,
            truncated,
            info,
        )

        if not np.isfinite(reward):
            raise FloatingPointError("Nonfinite environment reward")

        if hasattr(self.reward_fn, "last_reward_terms"):
            info["reward_terms"] = dict(self.reward_fn.last_reward_terms)

        obs = self.plant.state_to_obs(self._state)
        obs = self._add_obs_noise(obs)
        obs = self._clip_obs(obs)

        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------
    def _clamp_action(self, action: np.ndarray) -> np.ndarray:
        if isinstance(self.action_space, spaces.Box):
            low = np.asarray(self.action_space.low, dtype=np.float64)
            high = np.asarray(self.action_space.high, dtype=np.float64)
            return np.clip(action, low, high)
        return action

    def _clip_obs(self, obs: np.ndarray) -> np.ndarray:
        """Clip observation to observation_space bounds for Gymnasium compliance."""
        obs = np.asarray(obs, dtype=np.float64)
        if not np.isfinite(obs).all():
            raise FloatingPointError("Invalid observation")
        if isinstance(self.observation_space, spaces.Box):
            low = np.asarray(self.observation_space.low, dtype=np.float64)
            high = np.asarray(self.observation_space.high, dtype=np.float64)
            return np.clip(obs, low, high)
        return obs

    def _add_obs_noise(self, obs: np.ndarray) -> np.ndarray:
        """Noise measured sensor channels; leave known cutter-path coordinates exact."""
        obs = np.asarray(obs, dtype=np.float64)
        if self.obs_noise_std <= 0.0:
            return obs

        if hasattr(self.plant, "n_sensors"):
            # Plate observations are [all sensor displacements, all sensor
            # velocities, then deterministic path/production features].
            sensor_channels = 2 * int(self.plant.n_sensors)
        else:
            # Generic ODE plants without an explicit sensor count retain the
            # previous behavior: treat their complete observation as measured.
            sensor_channels = obs.size
        sensor_channels = min(max(sensor_channels, 0), obs.size)

        noisy_obs = obs.copy()
        if sensor_channels:
            noisy_obs[:sensor_channels] += self.obs_noise_std * self._measurement.standard_normal(
                sensor_channels
            )
        return noisy_obs
