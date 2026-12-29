"""Strict config -> registered face-milling environment contract.

This module has no training/solver imports.  Configuration mistakes fail before
an expensive PPO or MPC run.  All output values use the plant's native units.
"""
from __future__ import annotations

import math
from typing import Any

PLANT_KEYS = frozenset({
    "N", "L1", "L2", "h", "E", "nu", "rho", "rho_type", "m_max", "n_max",
    "mode_clamped_axis", "omega_min", "omega_max", "ap_min", "ap_max", "ae_min",
    "ae_max", "ae_default", "control_ae", "control_ap", "randomize_ap", "ap_fixed",
    "D_mm", "feed_per_tooth_mm", "gamma_L_deg", "gamma_r_deg", "gamma_a_deg",
    "eta_c_deg", "Kt", "Kr", "Ka", "Kte", "Kre", "Kae", "milling_mode",
    "use_process_damping", "Ksp", "mu", "VB", "lambda_L_deg",
    "force_projection_mode", "sensor_points", "w_limit", "w_limit_grace_steps",
    "w_obs_scale", "wdot_limit", "wdot_obs_scale", "eta_limit", "y_cutter",
    "x0_cutter", "x_pass_end_tol", "y0_min", "y0_max",
    "modal_damping_ratio", "initial_eta_std", "initial_etad_std",
})
NOISE_KEYS = frozenset({
    "dynamics_uncertainty_std", "process_noise_std", "obs_noise_std",
    "initial_eta_std", "initial_etad_std", "randomize_y0",
})
REWARD_KEYS = frozenset({
    "path_reward", "move_weight", "pass_rate_weight",
    "w_weight", "wdot_weight", "w_scale", "wdot_scale", "action_weight",
    "negative_ap_weight", "ap_action_weight", "alive_bonus", "require_physical_info",
    "w_clip", "wdot_clip", "ap_productive_target", "include_ae_in_productivity",
    "productivity_weight", "omega_cost_weight", "termination_penalty",
    "truncation_penalty", "pass_completion_bonus", "failure_progress_penalty_weight",
    "productivity_gate_enabled", "productivity_w_gate", "productivity_wdot_gate",
    "productivity_wdot_gate_weight", "productivity_gate_power", "productivity_gate_min",
    "running_reward_scale",
})


def _mapping(cfg: dict[str, Any], key: str) -> dict[str, Any]:
    val = cfg.get(key, {})
    if not isinstance(val, dict):
        raise ValueError(f"Config section '{key}' must be a mapping, not {type(val).__name__}.")
    return dict(val)


def _finite_positive(value: Any, name: str, *, zero_ok: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite numeric value")
    x = float(value)
    if not math.isfinite(x) or (x < 0 if zero_ok else x <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero_ok else 'positive'}")


def resolve_env_options(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return additional environment kwargs from YAML, never trainer flags.

    Dynamics disturbance/randomization remain explicit trainer CLI parameters;
    caller uses resolve_noise_flags() to set those separately.  Unknown or
    contradictory fields fail rather than being silently ignored.
    """
    plant = _mapping(cfg, "plant")
    noise = _mapping(cfg, "noise")
    reward = _mapping(cfg, "reward")
    for name, values, allowed in (
        ("plant", plant, PLANT_KEYS | {"rpm_min", "rpm_max"}),
        ("noise", noise, NOISE_KEYS),
        ("reward", reward, REWARD_KEYS),
    ):
        extra = set(values) - allowed
        if extra:
            raise ValueError(f"Unknown {name} config setting(s): {sorted(extra)}")

    result = dict(plant)
    for short, long_name in (("rpm_min", "omega_min"), ("rpm_max", "omega_max")):
        if short in result:
            if long_name in result:
                raise ValueError(f"Use either {short} or {long_name}, not both")
            _finite_positive(result.pop(short), "plant." + short)
            result[long_name] = float(plant[short]) * (2 * math.pi / 60)
    if result.get("omega_max") is not None and result.get("omega_min") is not None:
        if result["omega_max"] <= result["omega_min"]:
            raise ValueError("plant rpm_max/omega_max must exceed minimum")
    for name in ("process_noise_std", "obs_noise_std", "initial_eta_std", "initial_etad_std"):
        if name in noise:
            if name in result and result[name] != noise[name]:
                raise ValueError(f"Conflicting plant.{name} and noise.{name}")
            result[name] = noise[name]
            _finite_positive(result[name], "noise." + name, zero_ok=True)
    if "dynamics_uncertainty_std" in noise:
        _finite_positive(noise["dynamics_uncertainty_std"], "noise.dynamics_uncertainty_std", zero_ok=True)
    if "randomize_y0" in noise and not isinstance(noise["randomize_y0"], bool):
        raise ValueError("noise.randomize_y0 must be a YAML boolean")
    for key in ("w_limit", "w_obs_scale", "wdot_obs_scale", "feed_per_tooth_mm"):
        if key in result:
            _finite_positive(result[key], "plant." + key)
    for key in ("ap_min", "ap_max", "ae_default", "modal_damping_ratio"):
        if key in result:
            _finite_positive(result[key], "plant." + key, zero_ok=True)
    if "ap_max" in result and "ap_min" in result and result["ap_max"] <= result["ap_min"]:
        raise ValueError("plant.ap_max must exceed plant.ap_min")
    for key in ("control_ap", "control_ae", "randomize_ap"):
        if key in result and type(result[key]) is not bool:
            raise ValueError(f"plant.{key} must be a YAML boolean")
    if result.get("randomize_ap", False) and result.get("ap_min", 0) <= 0:
        raise ValueError("Randomized finishing requires strictly positive plant.ap_min")
    if "control_ae" in result and bool(result["control_ae"]):
        raise ValueError("Current NMPC V4 cannot control radial immersion; control_ae must be false")
    result.update(reward)
    return result


def resolve_noise_flags(cfg: dict[str, Any]) -> dict[str, Any]:
    noise = _mapping(cfg, "noise")
    return {key: noise[key] for key in ("dynamics_uncertainty_std", "randomize_y0") if key in noise}


# NMPC/MHE parameters are intentionally independent of the PPO optimizer.
# Values are handed to the active V4 CLI without changing its mathematics.
MPC_SECTION_KEYS = {
    "model": {
        "n_modes", "n_delay", "delay_tol", "dtheta_frac", "sharp", "n_quad",
        "chip_eps", "coll_deg", "coll_ni", "omega_sampling_cap",
    },
    "controller": {
        "mpc_horizon", "vibration_weight", "prod_weight", "terminal_weight",
        "omega_rate", "ap_rate", "mhe_history_policy",
    },
    "estimator": {
        "mhe_horizon", "meas_w", "meas_wd", "proc_v", "proc_dF",
        "arr_eta", "arr_v", "arr_qh", "arr_dF",
    },
    "safety": {
        "hard_w_margin", "limit_cutter_w", "safety_guard", "safety_guard_margin",
        "safety_guard_gain", "guard_release_margin", "minimum_cut_depth",
    },
    "solver": {"max_iter", "max_wall_time_s", "progress_every", "compile_nlp"},
}
MPC_BOOL_KEYS = frozenset({"omega_sampling_cap", "limit_cutter_w", "safety_guard", "compile_nlp"})
MPC_CHOICES = {"mhe_history_policy": {"estimated", "pinv", "modal-history"}}
MPC_INT_KEYS = frozenset({
    "n_modes", "n_delay", "n_quad", "coll_deg", "coll_ni", "mpc_horizon",
    "mhe_horizon", "max_iter", "progress_every",
})
MPC_NONNEG_KEYS = frozenset({
    "sharp", "vibration_weight", "prod_weight", "terminal_weight", "minimum_cut_depth",
    "safety_guard_gain", "progress_every",
})
MPC_FINITE_POS_KEYS = frozenset({
    "delay_tol", "dtheta_frac", "chip_eps", "omega_rate", "ap_rate", "hard_w_margin",
    "meas_w", "meas_wd", "proc_v", "proc_dF", "arr_eta", "arr_v", "arr_qh", "arr_dF",
    "max_wall_time_s", "safety_guard_margin",
})


def resolve_mpc_config_argv(config: dict[str, Any] | None) -> list[str]:
    """Strictly validate and forward selected active V4 parameters from YAML."""
    if config is None:
        return []
    if not isinstance(config, dict):
        raise ValueError("mpc configuration must be a mapping")
    unknown = set(config) - set(MPC_SECTION_KEYS)
    if unknown:
        raise ValueError(f"Unknown mpc section(s): {sorted(unknown)}")
    args: list[str] = []
    for section, keys in MPC_SECTION_KEYS.items():
        values = config.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"mpc.{section} must be a mapping")
        extra = set(values) - keys
        if extra:
            raise ValueError(f"Unknown mpc.{section} setting(s): {sorted(extra)}")
        for name, value in values.items():
            if value is None:
                continue  # preserve V4 automatic sizing (e.g. n_delay=None)
            flag = "--" + name.replace("_", "-")
            if name in MPC_BOOL_KEYS:
                if not isinstance(value, bool):
                    raise ValueError(f"mpc.{section}.{name} must be boolean")
                args.append(flag if value else "--no-" + name.replace("_", "-"))
                continue
            if name in MPC_CHOICES:
                if value not in MPC_CHOICES[name]:
                    raise ValueError(f"Invalid mpc.{section}.{name}: {value!r}")
            elif name in MPC_INT_KEYS:
                if isinstance(value, bool) or not isinstance(value, int) or value < (0 if name == "progress_every" else 1):
                    raise ValueError(f"mpc.{section}.{name} must be a valid integer")
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise ValueError(f"mpc.{section}.{name} must be a finite number")
                if name in MPC_NONNEG_KEYS and float(value) < 0:
                    raise ValueError(f"mpc.{section}.{name} must be nonnegative")
                if name in MPC_FINITE_POS_KEYS and float(value) <= 0:
                    raise ValueError(f"mpc.{section}.{name} must be positive")
                if name in {"hard_w_margin", "safety_guard_margin", "guard_release_margin"} and float(value) > 1:
                    raise ValueError(f"mpc.{section}.{name} cannot exceed 1")
            args.extend((flag, str(value)))
    return args


MPC_PROTECTED_FLAGS = frozenset({
    "--env-id", "--reward", "--out-dir", "--seeds", "--n-episodes",
    "--dt", "--n-substeps", "--max-env-steps", "--max-episode-steps",
    "--randomize-y0", "--no-randomize-y0", "--dynamics-uncertainty-std",
    "--plant-override", "--scenario-manifest", "--reset-seed-offset", "--y0", "--ap",
})


def validate_mpc_passthrough_args(extra: list[str]) -> None:
    """Prevent '--extra' from replacing authoritative pairing/plant settings."""
    for item in extra:
        if not item.startswith("--"):
            continue
        flag = item.split("=", 1)[0]
        if flag in MPC_PROTECTED_FLAGS:
            raise ValueError(f"Cannot override paired simulation parameter {flag} via --extra")
