#!/usr/bin/env python3
"""Apply audited critical fixes to Custom_RL's *exact* PostProcessing revision.

Use --check first. --apply creates timestamped backups and a unified diff.
Unknown revisions fail closed unless --allow-diverged, which still checks every
source anchor. Nothing is downloaded, no physics coefficients are retuned.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import shutil
from pathlib import Path
from datetime import datetime

THIS = Path(__file__).resolve().parent
# Git blob SHA-1 values obtained from GitHub PostProcessing branch on 2026-11-21.
EXPECTED_GIT_BLOBS = {
    "scripts/experiment.py": "1771c744b6b4d067ae3bf0e887efe3537ce6d360",
    "scripts/train_ppo_unified.py": "2a18741354c75ef3ab629a23ae1018571382bd33",
    "scripts/eval_policy.py": "688008667f576ac457c66e49454f8290aac3c099",
    "scripts/compare_mpc_rl.py": "dde3c099afbc835c8c0a3f4fad76f60fe250dc3f",
    "scripts/MPC/mpc_face_milling_chatgpt_V4.py": "732280c9969371dd8725c2cfc3520be658dbff99",
    "configs/base.yaml": "1fafaad97863233429c06fcd83b09698ce195b2c",
    "configs/roughing.yaml": "9a4e5f03a616f55dcab27babbf21eb704213d7aa",
    "configs/finishing.yaml": "c5b732c3543801a4be6f589f2c6d0b35b08bc695",
}


def blob_sha(text: str) -> str:
    b = text.encode("utf-8")
    return hashlib.sha1(b"blob " + str(len(b)).encode("ascii") + b"\0" + b).hexdigest()


def once(s: str, needle: str, replacement: str, path: str) -> str:
    n = s.count(needle)
    if n != 1:
        raise ValueError(f"{path}: expected one unique source anchor, found {n}: {needle[:115]!r}")
    return s.replace(needle, replacement, 1)


def update_experiment(s: str) -> str:
    p = "scripts/experiment.py"
    s = once(s, "import argparse\nimport subprocess", "import argparse\nimport json\nimport subprocess", p)
    s = once(s, "from run_paths import (  # noqa: E402", "from experiment_contract import resolve_env_options, resolve_noise_flags, resolve_mpc_config_argv, validate_mpc_passthrough_args\n\nfrom run_paths import (  # noqa: E402", p)
    s = once(s, 'for section in ("timing", "train", "noise"):', 'for section in ("timing", "train"):', p)
    s = once(s, "    merged = dict(cfg)\n    evaluation = merged.pop(\"evaluation\", None)",
'''    merged = dict(cfg)
    # Resolve plant/noise/reward into actual Gym kwargs. Never let a reward map
    # accidentally reach --reward (which expects an ID string).
    extras = resolve_env_options(merged)
    for k, v in resolve_noise_flags(merged).items():
        merged.setdefault(k, v)
    reward_cfg = merged.get("reward")
    if isinstance(reward_cfg, str):  # compatibility with older YAML
        merged.setdefault("reward_id", reward_cfg)
    elif reward_cfg is not None and not isinstance(reward_cfg, dict):
        raise ValueError("reward must be a mapping or a legacy ID string")
    if not merged.get("reward_id"):
        raise ValueError("Set reward_id: productive/dense/etc in the YAML")
    evaluation = merged.pop("evaluation", None)''', p)
    s = once(s, '        "env_id",\n        "reward",\n        "ap_max",', '        "env_id",\n        "ap_max",', p)
    s = once(s, '    if getattr(overrides, "randomize_y0", None) is not None:',
'''    if getattr(overrides, "reward", None) is not None:
        merged["reward_id"] = overrides.reward
    if getattr(overrides, "randomize_y0", None) is not None:''', p)
    s = once(s, '    add_opt("--reward", "reward")',
'''    add_opt("--reward", "reward_id")
    # The trainer validates and stores the exact forwarded environment settings.
    argv.extend(["--env-kwargs-json", json.dumps(extras, allow_nan=False)])''', p)
    s = once(s, '    frozen["_source_config"] = str(config_path)',
'''    # Training_config.json remains authoritative; this records the actual CLI
    # for precise replay when command-line overrides modified inherited YAML.
    frozen["_train_argv_executed"] = train_argv[2:]
    frozen["_effective_env_extra_kwargs"] = resolve_env_options(cfg)
    frozen["_source_config"] = str(config_path)''', p)
    s = once(s, '        "randomize_y0": env.get("randomize_y0", kwargs.get("randomize_y0", True)),',
'''        "randomize_y0": env.get("randomize_y0", kwargs.get("randomize_y0", True)),
        "env_kwargs": dict(kwargs),''', p)
    s = once(s, '    if args.extra:\n        argv.extend(args.extra)\n    _run_subprocess(argv)',
'''    # Pair against the actual PPO MC protocol, never infer seeds by guessing
    # an MPC-specific arithmetic offset.
    scenario_csv = evaluation_dir(run_dir) / "physical_outcomes_replicas.csv"
    if not scenario_csv.is_file():
        raise SystemExit(f"Missing {scenario_csv}; run experiment.py eval first")
    argv.extend(["--scenario-manifest", str(scenario_csv)])
    argv.extend(["--plant-override", json.dumps(settings["env_kwargs"], allow_nan=False)])
    # Do not bypass NMPC's safety/actuator constraints to force an artificial
    # fair-comparison label. Load independently documented NMPC/MHE parameters.
    # The comparator reports unequal controller constraints as NON-CERTIFIED.
    config_file = run_dir / "config.yaml"
    frozen_mpc = (_load_yaml(config_file).get("mpc", {})
                  if config_file.is_file() else {})
    argv.extend(resolve_mpc_config_argv(frozen_mpc))
    if settings["max_episode_steps"] is not None:
        argv.extend(["--max-env-steps", str(int(settings["max_episode_steps"]))])
    if args.extra:
        extra_cli = list(args.extra)
        if extra_cli and extra_cli[0] == "--":
            extra_cli.pop(0)
        validate_mpc_passthrough_args(extra_cli)
        argv.extend(extra_cli)
    _run_subprocess(argv)''', p)
    s = once(s, '    _add_run_select_args(p_compare)',
'''    _add_run_select_args(p_compare)
    p_compare.add_argument("--study-design", choices=("equal-authority", "as-designed"),
                           default="equal-authority",
                           help="Equal-authority algorithm study or explicitly as-designed controller-system study")''', p)
    s = once(s, '    if args.allow_mismatch:\n        argv.append("--allow-mismatch")',
'''    argv.extend(["--study-design", args.study_design])
    if args.allow_mismatch:
        argv.append("--allow-mismatch")''', p)
    return s


def update_trainer(s: str) -> str:
    p = "scripts/train_ppo_unified.py"
    s = once(s, '    parser.add_argument("--dt", type=float, default=DEFAULT_DT, help="RK4 integration substep [s].")',
'''    parser.add_argument("--env-kwargs-json", default=None,
                        help="Validated JSON map of physical plant/reward/noise kwargs from experiment YAML.")
    parser.add_argument("--dt", type=float, default=DEFAULT_DT, help="RK4 integration substep [s].")''', p)
    s = once(s, '''    if args.env_id == ENV_ID_FINISHING:
        kwargs["ap_max"] = float(args.ap_max)
        # REWARD_KWARGS above''',
'''    if args.env_kwargs_json is not None:
        extra = json.loads(args.env_kwargs_json)
        if not isinstance(extra, dict):
            raise ValueError("--env-kwargs-json must decode to an object")
        forbidden = {"dt", "n_substeps", "max_episode_steps", "episode_step_limit",
                     "reward_id", "randomize_y0", "dynamics_uncertainty_std"}
        if set(extra) & forbidden:
            raise ValueError(f"Environment JSON may not override trainer-controlled keys: {sorted(set(extra) & forbidden)}")
        from experiment_contract import PLANT_KEYS, REWARD_KEYS
        allowed = PLANT_KEYS | REWARD_KEYS | {"process_noise_std", "obs_noise_std"}
        if set(extra) - allowed:
            raise ValueError(f"Unknown environment JSON keys: {sorted(set(extra) - allowed)}")
        kwargs.update(extra)
    if args.env_id == ENV_ID_FINISHING:
        kwargs["ap_max"] = float(args.ap_max)
        # REWARD_KWARGS above''', p)
    s = once(s, '''        kwargs["productivity_weight"] = DEFAULT_FINISH_PRODUCTIVITY_WEIGHT
    return kwargs''',
'''        if args.env_kwargs_json is None or "productivity_weight" not in extra:
            kwargs["productivity_weight"] = DEFAULT_FINISH_PRODUCTIVITY_WEIGHT
    return kwargs''', p)
    s = once(s, '    if args.gamma is None:\n        args.gamma = PPO_GAMMA_PER_ENV_STEP ** args.controller_hold_env_steps\n    if args.gae_lambda is None:\n        args.gae_lambda = PPO_GAE_LAMBDA_PER_ENV_STEP ** args.controller_hold_env_steps', '    # Gamma/GAE constants describe 1 ms of physical time, not one env step.\n    physical_exponent = args.dt * args.n_substeps * args.controller_hold_env_steps / 1.0e-3\n    if args.gamma is None:\n        args.gamma = PPO_GAMMA_PER_ENV_STEP ** physical_exponent\n    if args.gae_lambda is None:\n        args.gae_lambda = PPO_GAE_LAMBDA_PER_ENV_STEP ** physical_exponent', p)
    s = once(s, '        if args.env_kwargs_json is None or "productivity_weight" not in extra:\n            kwargs["productivity_weight"] = DEFAULT_FINISH_PRODUCTIVITY_WEIGHT\n    return kwargs', '        if args.env_kwargs_json is None or "productivity_weight" not in extra:\n            kwargs["productivity_weight"] = DEFAULT_FINISH_PRODUCTIVITY_WEIGHT\n    # Scale running per-step reward so terminal/running trade-off is invariant\n    # to changing the physical integration/observation environment timestep.\n    if "running_reward_scale" in kwargs:\n        kwargs["running_reward_scale"] = (float(kwargs["running_reward_scale"])\n                                          * (args.dt * args.n_substeps / 1.0e-3))\n    return kwargs', p)
    s = once(s, "    probe = gym.make(args.env_id, **env_kwargs)",
             "    probe = gym_make_plate(args.env_id, **env_kwargs)", p)
    return s


def update_eval(s: str) -> str:
    p = "scripts/eval_policy.py"
    s = once(s, "                obs, reset_info = env.reset(seed=run_seed, options=reset_options)",
'''                obs, reset_info = env.reset(seed=run_seed, options=reset_options)
                # OFFLINE pairing only: read the physical initial modal state
                # after reset. The policy still receives only its observation.
                reset_info = dict(reset_info)
                x_initial = np.asarray(env.unwrapped._state, dtype=np.float64).reshape(-1)
                if not x_initial.size or not np.all(np.isfinite(x_initial)):
                    raise RuntimeError("Invalid initial modal state in PPO evaluation")
                reset_info["x_modal"] = x_initial.tolist()''', p)
    s = once(s, "                omega_total_variation_rpm = 0.0\n                ap_total_variation_mm = 0.0",
'''                omega_total_variation_rpm = 0.0
                ap_total_variation_mm = 0.0
                nominal_volume_mm3 = 0.0''', p)
    s = once(s, '''                        raise RuntimeError("Environment-step duration differs from the configured RK4 dt*n_substeps.")

                    # Preserve the last sample''',
'''                        raise RuntimeError("Environment-step duration differs from the configured RK4 dt*n_substeps.")
                    # Integrate physical nominal removed volume on EVERY accepted
                    # environment step; plotting record_every must never affect it.
                    ae = float(info.get("ae_mm", env.unwrapped.plant.ae_default))
                    if not np.isfinite(ae) or ae < 0:
                        raise RuntimeError("Invalid radial immersion in volume integration")
                    nominal_mrr = (float(env.unwrapped.plant.feed_per_tooth_mm)
                                   * int(env.unwrapped.plant.N) / (2.0 * np.pi)
                                   * float(physical_command[0])
                                   * max(float(physical_command[1]), 0.0)
                                   * ae)
                    nominal_volume_mm3 += nominal_mrr * (sim_time - action_times[-1])

                    # Preserve the last sample''', p)
    s = once(s, '''                run["summary"]["duration_s"] = float(sim_time - _safe_float(reset_info.get("t", 0.0), 0.0))''',
'''                run["summary"]["duration_s"] = float(sim_time - _safe_float(reset_info.get("t", 0.0), 0.0))
                run["summary"]["nominal_removed_volume_mm3"] = float(nominal_volume_mm3)
                run["summary"]["mean_nominal_mrr_mm3_s"] = float(
                    nominal_volume_mm3 / run["summary"]["duration_s"])
'''.rstrip(), p)
    s = once(s, '''                    "feed_progress": summ["final_feed_progress"],''',
'''                    "feed_progress": summ["final_feed_progress"],
                    "nominal_removed_volume_mm3": summ["nominal_removed_volume_mm3"],
                    "mean_nominal_mrr_mm3_s": summ["mean_nominal_mrr_mm3_s"],''', p)
    s = once(s, '''            for name in ("return", "duration_s", "rms_w_m", "max_abs_w_m",''',
'''            for name in ("return", "duration_s", "nominal_removed_volume_mm3",
                         "mean_nominal_mrr_mm3_s", "rms_w_m", "max_abs_w_m",''', p)
    return s


MPC_MANIFEST_HELPER = '''\n\ndef _paired_manifest(path: Path) -> dict[int, dict[int, list[dict]]]:
    """Read PPO's authoritative full-step MC scenario manifest.

    Fail closed for duplicate keys, missing numeric conditions or nonrectangular
    scenario/replica sets. No random scenario generation happens in MPC.
    """
    import csv
    if not path.is_file():
        raise FileNotFoundError(path)
    result: dict[int, dict[int, list[dict]]] = {}
    seen: set[tuple[int, int, int]] = set()
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            try:
                seed = int(row["training_seed"])
                ep = int(row["scenario_index"])
                mc = int(row["mc_index"])
                reset_seed = int(row["reset_seed"])
                y = float(row["y_line_m"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid PPO pairing CSV row: {row}") from error
            if any(v < 0 for v in (seed, ep, mc, reset_seed)) or not np.isfinite(y):
                raise ValueError(f"Non-finite or negative paired scenario: {row}")
            ap_text = row.get("ap_fixed_mm")
            ap = float(ap_text) if ap_text not in (None, "") else None
            if ap is not None and not np.isfinite(ap):
                raise ValueError(f"Invalid finishing ap in paired scenario: {row}")
            k = (seed, ep, mc)
            if k in seen:
                raise ValueError(f"Duplicate paired scenario key: {k}")
            seen.add(k)
            result.setdefault(seed, {}).setdefault(ep, []).append(
                {"mc_index": mc, "reset_seed": reset_seed, "y_line_m": y, "ap_fixed_mm": ap})
    if not seen:
        raise ValueError("Empty pairing CSV")
    for seed, scenarios in result.items():
        reference = None
        for ep, replicas in scenarios.items():
            replicas.sort(key=lambda r: r["mc_index"])
            indices = [r["mc_index"] for r in replicas]
            if indices != list(range(len(indices))):
                raise ValueError(f"seed {seed} ep {ep}: noncontiguous MC indices {indices}")
            if reference is None:
                reference = indices
            elif indices != reference:
                raise ValueError(f"seed {seed}: inconsistent MC replication between scenarios")
    return result
'''


def update_mpc(s: str) -> str:
    p = "scripts/MPC/mpc_face_milling_chatgpt_V4.py"
    s = once(s, '    P.add_argument("--verify-only", action="store_true")',
'''    P.add_argument("--verify-only", action="store_true")
    P.add_argument("--preflight-only", action="store_true",
                   help="Validate scenario, physical plant and phase sampling without solving NLPs")''', p)
    s = once(s, '    if a.verify_delay or a.verify_only:',
'''    if a.preflight_only:
        env.close()
        print("NMPC/MHE paired preflight PASS; no NLP or trajectory was run")
        return 0
    if a.verify_delay or a.verify_only:''', p)
    s = once(s, '        self.plant = plant\n        self.base = base',
'''        self.plant = plant
        self.base = base
        # V4 is validated only for the axial (z) force projection, fixed ae,
        # and no extra process-damping force. Silent model mismatch is forbidden.
        unsupported = []
        if getattr(plant, "control_ae", False): unsupported.append("control_ae")
        if getattr(plant, "use_process_damping", False): unsupported.append("use_process_damping")
        if getattr(plant, "force_projection_mode", "z") != "z": unsupported.append("force_projection_mode")
        if unsupported:
            raise ValueError(f"V4 model does not support plant features: {unsupported}")''', p)
    s = once(s, '\ndef main() -> int:\n    P = argparse.ArgumentParser(',
             MPC_MANIFEST_HELPER + '\n\ndef main() -> int:\n    P = argparse.ArgumentParser(', p)
    s = once(s, '    P.add_argument("--hard-w-margin", type=float, default=0.80,',
'    P.add_argument("--limit-cutter-w", action=argparse.BooleanOptionalAction, default=True,\n                   help="Include predicted cutter-point hard displacement constraint")\n    P.add_argument("--hard-w-margin", type=float, default=0.80,', p)
    s = once(s, '    for nm, ex in (("w_hard_up", w), ("w_hard_dn", -w),\n                   ("wc_hard_up", wc), ("wc_hard_dn", -wc)):\n        mpc.set_nl_cons(nm, ex, ub=hard_marg, soft_constraint=False)', '    hard_constraints = [("w_hard_up", w), ("w_hard_dn", -w)]\n    if a.limit_cutter_w:\n        hard_constraints.extend([("wc_hard_up", wc), ("wc_hard_dn", -wc)])\n    for nm, ex in hard_constraints:\n        mpc.set_nl_cons(nm, ex, ub=hard_marg, soft_constraint=False)', p)
    s = once(s, '    obs, rinfo = env.reset(seed=seed, options=reset_options)',
'''    obs, rinfo = env.reset(seed=seed, options=reset_options)
    # Evaluation-only initial state needed for an actual paired reset contract.
    # This information is never supplied to the optimizer or state estimator.
    rinfo = dict(rinfo)
    initial_modal = np.asarray(env.unwrapped._state, dtype=np.float64).reshape(-1)
    if not initial_modal.size or not np.all(np.isfinite(initial_modal)):
        raise RuntimeError("Invalid initial modal state in NMPC simulation")
    rinfo["x_modal"] = initial_modal.tolist()''', p)
    s = once(s, '    P.add_argument("--n-episodes", type=int, default=1)',
'''    P.add_argument("--n-episodes", type=int, default=1)
    P.add_argument("--scenario-manifest", type=str, default=None,
                   help="physical_outcomes_replicas.csv from the patched PPO evaluation")
    P.add_argument("--allow-undersampled-mhe", action="store_true",
                   help="EXPLORATORY ONLY: bypass >=4 samples/cycle estimator sampling gate")
    P.add_argument("--allow-restricted-mpc-speed", action="store_true",
                   help="EXPLORATORY ONLY: allow MPC speed cap below physical action bound")''', p)
    s = once(s, '    a = P.parse_args()\n\n    if a.mpc_omega_floor_rpm',
'''    a = P.parse_args()
    scenario_plan = _paired_manifest(Path(a.scenario_manifest)) if a.scenario_manifest else None
    if scenario_plan is not None:
        if a.y0 is not None or a.ap is not None:
            P.error("--scenario-manifest cannot be mixed with manually overridden --y0/--ap")
        explicit_seed_filter = set(a.seeds) if "--seeds" in sys.argv[1:] else set(scenario_plan)
        missing_seeds = explicit_seed_filter - set(scenario_plan)
        if missing_seeds:
            P.error(f"Requested seeds not present in PPO scenario manifest: {sorted(missing_seeds)}")
        a.seeds = sorted(explicit_seed_filter)
    for covariance_scale in ("meas_w", "meas_wd", "proc_v", "proc_dF",
                             "arr_eta", "arr_v", "arr_qh", "arr_dF"):
        value = float(getattr(a, covariance_scale))
        if not np.isfinite(value) or value <= 0:
            P.error(f"MHE covariance scale --{covariance_scale.replace('_', '-')} must be positive finite")
    if not np.isfinite(a.dtheta_frac) or a.dtheta_frac <= 0:
        P.error("--dtheta-frac must be finite and positive")
    if scenario_plan is not None and not a.omega_sampling_cap:
        P.error("Paired MPC evaluation requires --omega-sampling-cap; disabling it breaks phase-grid realizability")

    if a.mpc_omega_floor_rpm''', p)
    s = once(s, '    omega_hi = min(pp.omega_max, omega_cap)\n\n    print(f"Phase-domain pseudospectral NMPC + MHE")',
'''    omega_hi = min(pp.omega_max, omega_cap)

    # MHE observes the system only once per control interval, not once per RK4
    # substep. Check its actual information sampling rate at the slowest spindle.
    f_fast = float(np.max(pp.wn) / (2.0*np.pi))
    f_sample_slowest = float(pp.omega_min / dtheta)
    samples_per_cycle = f_sample_slowest / max(f_fast, 1e-30)
    if samples_per_cycle < 4.0:
        print(f"WARNING: MHE samples/cycle={samples_per_cycle:.3f} < 4 at minimum speed")
        if scenario_plan is not None and not a.allow_undersampled_mhe:
            raise ValueError("MHE undersampling in paired research experiment: "
                             "a smaller dtheta-frac AND common finer environment step are required. "
                             "Use --allow-undersampled-mhe only for labelled exploratory runs.")
    if scenario_plan is not None and omega_hi < pp.omega_max * (1.0 - 1e-9) and not a.allow_restricted_mpc_speed:
        raise ValueError("MPC effective speed range is narrower than PPO plant's action range. "
                         "Use a common finer environment step and retrain PPO; "
                         "--allow-restricted-mpc-speed is EXPLORATORY ONLY.")

    print(f"Phase-domain pseudospectral NMPC + MHE")''', p)
    s = once(s, '''    meta["mpc"] = {"framework": "do-mpc phase-domain pseudospectral",''',
'''    meta["mpc"] = {"framework": "do-mpc phase-domain pseudospectral",
                   "effective_omega_max_rad_s": float(omega_hi),
                   "limit_cutter_w": bool(a.limit_cutter_w),
                   "hard_w_margin": float(a.hard_w_margin),
                   "omega_rate_limit_rad_s2": float(a.omega_rate),
                   "ap_rate_limit_mm_s": float(a.ap_rate),
                   "safety_guard_enabled": bool(a.safety_guard),
                   "controller_dtheta_rad": float(dtheta),
                   "mhe_samples_per_fastest_cycle_at_min_rpm": float(samples_per_cycle),
                   "undersampled_mhe_exploratory": bool(samples_per_cycle < 4.0),
                   "omega_sampling_cap_enabled": bool(a.omega_sampling_cap),
                   "mhe_sampling_bypass_requested": bool(a.allow_undersampled_mhe),
                   "restricted_speed_bypass_requested": bool(a.allow_restricted_mpc_speed),''', p)
    s = once(s, '    oms = np.asarray([pa[0] for pa in logs["physical_actions"]], dtype=np.float64)',
'''    # Full-step physical outcome integration. V4 logs every accepted env step.
    force_values = np.asarray(logs["process"]["F_mag_N"], dtype=np.float64)
    valid_force = force_values[np.isfinite(force_values)]
    ae_vals = np.asarray(logs["process"].get("ae_mm", []), dtype=np.float64)
    if ae_vals.size and not np.all(np.isfinite(ae_vals)):
        ae_vals = np.where(np.isfinite(ae_vals), ae_vals, pp.ae)
    feed_vals = np.asarray(logs["process"].get("feed_progress", []), dtype=np.float64)
    if feed_vals.size and np.isfinite(feed_vals[-1]):
        final_feed_progress = float(feed_vals[-1])
    elif logs["observations"]:
        final_feed_progress = float(1.0 - logs["observations"][-1][-2])
    else:
        final_feed_progress = float("nan")
    oms = np.asarray([pa[0] for pa in logs["physical_actions"]], dtype=np.float64)''', p)
    s = once(s, '    aps = np.asarray([pa[1] for pa in logs["physical_actions"]], dtype=np.float64)',
'''    aps = np.asarray([pa[1] for pa in logs["physical_actions"]], dtype=np.float64)
    if ae_vals.size != aps.size:
        ae_vals = np.full(aps.size, float(pp.ae))
    nominal_volume = float(np.sum(
        (pp.ft * pp.N / (2.0 * np.pi)) * oms * np.maximum(aps, 0.0)
        * np.maximum(ae_vals, 0.0) * pp.env_dt))
    physical_duration = float(logs["times"][-1]) if logs["times"] else float("nan")''', p)
    s = once(s, '''            "rms_w_m": float(np.sqrt(np.mean(warr**2))) if warr.size else float("nan"),''',
'''            "rms_w_m": float(np.sqrt(np.mean(warr**2))) if warr.size else float("nan"),
            "duration_s": physical_duration,
            "nominal_removed_volume_mm3": nominal_volume,
            "mean_nominal_mrr_mm3_s": float(nominal_volume / physical_duration) if physical_duration > 0 else float("nan"),
            "rms_force_N": float(np.sqrt(np.mean(valid_force**2))) if valid_force.size else None,
            "peak_force_N": float(np.max(np.abs(valid_force))) if valid_force.size else None,
            "spindle_speed_total_variation_rpm": float(np.sum(np.abs(np.diff(oms)))*60/(2*np.pi)),
            "depth_total_variation_mm": float(np.sum(np.abs(np.diff(aps)))) if pp.control_ap else None,
            "final_feed_progress": float(final_feed_progress),''', p)
    s = once(s, '''        for seed in a.seeds:
            trajs = []
            for ep in range(a.n_episodes):''',
'''        for seed in a.seeds:
            trajs = []
            episodes = (sorted(scenario_plan[seed]) if scenario_plan is not None
                        else list(range(a.n_episodes)))
            for ep in episodes:
                if scenario_plan is not None:
                    rows = scenario_plan[seed][ep]
                    mc_runs = []
                    for case in rows:
                        ro = {"y0": float(case["y_line_m"])}
                        if not pp.control_ap:
                            if case["ap_fixed_mm"] is None:
                                raise ValueError("Finishing scenario manifest missing fixed axial depth")
                            ro["ap"] = float(case["ap_fixed_mm"])
                        actual_seed = int(case["reset_seed"])
                        r = run_episode(env, pp, model, M, a, seed=actual_seed,
                                        reset_options=ro, metadata=meta)
                        r["mc_index"] = int(case["mc_index"])
                        r["seed"] = actual_seed  # physical reset seed, not training seed
                        r["episode"] = int(ep)
                        mc_runs.append(r)
                    trajs.append({"episode": int(ep), "seed": int(seed),
                                  "metadata": meta, "runs": mc_runs, "n_mc": len(mc_runs),
                                  "y_line_m": mc_runs[0]["y_line_m"],
                                  "summary": mc_runs[0]["summary"]})
                    continue''', p)
    return s


def update_base_config(s: str) -> str:
    p="configs/base.yaml"
    s=once(s,'output_root: runs/ppo\nrun_name: null',
           'output_root: runs/ppo\nreward_id: productive   # string ID; reward below is a coefficient map\nrun_name: null',p)
    s=once(s,'# Reward gains / weights (plate_rewards / train REWARD_KWARGS)','# Reward gains / weights (propagated into trainer AND MPC)',p)
    # Install the real MPC/MHE config section, not merely a packaged example.
    # The project installer transforms existing base.yaml rather than replacing
    # it with the included copy, so without this append the section never lands.
    if "\nmpc:\n" in s:
        raise ValueError("Existing base.yaml already defines an MPC section; refusing to overwrite it")
    template = (THIS / "configs/base.yaml").read_text(encoding="utf-8")
    section_marker = "# V4 phase-domain NMPC/MHE settings."
    if template.count(section_marker) != 1:
        raise ValueError("MPC config template marker is absent or ambiguous")
    s += "\n" + template[template.index(section_marker):]
    return s


def update_roughing(s: str) -> str:
    return once(s, 'reward: productive', 'reward_id: productive', 'configs/roughing.yaml')


def update_finishing(s: str) -> str:
    p='configs/finishing.yaml'
    s=once(s,'reward: dense', 'reward_id: dense',p)
    s=once(s,'# Effective reward override is defined in base.yaml: reward_params_finishing.',
'''# The finishing policy controls speed only; depth is per-episode fixed.
# Keep a physically meaningful finishing productivity coefficient.
reward:
  productivity_weight: 40.0''',p)
    return s

UPDATERS = {
    "scripts/experiment.py": update_experiment,
    "scripts/train_ppo_unified.py": update_trainer,
    "scripts/eval_policy.py": update_eval,
    "scripts/MPC/mpc_face_milling_chatgpt_V4.py": update_mpc,
    "configs/base.yaml": update_base_config,
    "configs/roughing.yaml": update_roughing,
    "configs/finishing.yaml": update_finishing,
}
REPLACEMENTS = {
    "scripts/experiment_contract.py": THIS / "scripts/experiment_contract.py",
    "scripts/compare_mpc_rl.py": THIS / "scripts/compare_mpc_rl.py",
    "tests/test_critical_fixes.py": THIS / "tests/test_critical_fixes.py",
    "scripts/plot_chatter_spectrum.py": THIS / "scripts/plot_chatter_spectrum.py",
}


def create(root: Path, *, apply: bool = False, allow_diverged: bool = False) -> dict:
    proposed: dict[str, str] = {}
    versions = {}
    for name, action in UPDATERS.items():
        file = root / name
        if not file.is_file():
            raise FileNotFoundError(f"Required source missing: {file}")
        raw = file.read_text(encoding="utf-8")
        sha = blob_sha(raw)
        versions[name] = sha
        if sha != EXPECTED_GIT_BLOBS[name] and not allow_diverged:
            raise ValueError(f"{name}: source Git blob {sha}, expected {EXPECTED_GIT_BLOBS[name]}. "
                             "Patch targets 2026-11-21 PostProcessing. Use --allow-diverged only after reviewing changes.")
        amended = action(raw)
        if amended == raw:
            raise ValueError(f"No changes made to {name}")
        compile(amended, str(file), "exec") if name.endswith(".py") else None
        proposed[name] = amended
    # Current comparator must be verified because it is intentionally replaced.
    existing = root / "scripts/compare_mpc_rl.py"
    if existing.is_file() and blob_sha(existing.read_text(encoding="utf-8")) != EXPECTED_GIT_BLOBS["scripts/compare_mpc_rl.py"] and not allow_diverged:
        raise ValueError("Comparator source differs; refusing replacement")
    for name, source in REPLACEMENTS.items():
        content = source.read_text(encoding="utf-8")
        compile(content, name, "exec")
        proposed[name] = content
    diff = []
    for name, new in proposed.items():
        source = root/name
        old = source.read_text(encoding="utf-8") if source.exists() else ""
        diff.extend(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                         fromfile=f"a/{name}", tofile=f"b/{name}"))
    output = {"status": "ready", "files": sorted(proposed), "source_git_blobs": versions,
              "diff_lines": len(diff)}
    if apply:
        import os
        import tempfile
        backup = root / ("critical_fixes_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        backup.mkdir(parents=True, exist_ok=False)
        original_existing = {name: (root/name).exists() for name in proposed}
        for name in proposed:
            source = root / name
            if source.exists():
                dest = backup / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)
        # Staging on the same filesystem allows atomic os.replace per file.
        # A multi-file install is never globally atomic, so rollback restores
        # every file already replaced if a write or rename fails.
        installed = []
        try:
            with tempfile.TemporaryDirectory(prefix=".critical_fixes_stage_", dir=root) as staging:
                for name, content in proposed.items():
                    dest = Path(staging) / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(content, encoding="utf-8", newline="\n")
                for name in proposed:
                    dest = root/name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(Path(staging)/name, dest)
                    installed.append(name)
            patch_file = root / "postprocessing_critical_fixes.patch"
            patch_file.write_text("".join(diff), encoding="utf-8")
            (backup/"original_git_blobs.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
        except Exception:
            for name in reversed(installed):
                dest = root/name
                if original_existing[name]:
                    shutil.copy2(backup/name, dest)
                else:
                    dest.unlink(missing_ok=True)
            raise
        output.update(status="applied", backup=str(backup), patch=str(patch_file))
    return output


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validate patch anchors without modifying files")
    mode.add_argument("--apply", action="store_true", help="Back up and modify the project in place")
    p.add_argument("--allow-diverged", action="store_true", help="Bypass exact Git hash, NOT source-anchor validation")
    args = p.parse_args()
    try:
        result=create(args.root.resolve(), apply=args.apply, allow_diverged=args.allow_diverged)
    except (ValueError, FileNotFoundError, SyntaxError) as exc:
        print(f"ERROR: {exc}")
        return 2
    print(json.dumps(result, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
