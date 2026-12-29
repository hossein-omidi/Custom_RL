#!/usr/bin/env python
"""Config-driven experiment workflow: adjust settings → train → eval → plot.

Everyday usage (from repository root)::

    # Edit configs/roughing.yaml, then run the full cycle:
    python scripts/experiment.py run --config configs/roughing.yaml

    # Or stage by stage against the latest auto-created run directory:
    python scripts/experiment.py train --config configs/roughing.yaml
    python scripts/experiment.py eval  --run latest
    python scripts/experiment.py plot  --run latest
    python scripts/experiment.py list

All artifacts land under ``runs/ppo/<mode>_<timestamp>/`` (models, TensorBoard
logs, evaluation trajectories, plots). You do not pass output directories by hand.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from experiment_contract import resolve_env_options, resolve_noise_flags, resolve_mpc_config_argv, validate_mpc_passthrough_args

from run_paths import (  # noqa: E402
    DEFAULT_OUTPUT_ROOT,
    comparison_dir,
    evaluation_dir,
    list_runs,
    load_run_manifest,
    load_training_config,
    logs_dir,
    models_dir,
    mpc_dir,
    plots_dir,
    resolve_run_dir,
    write_latest_pointer,
)


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "PyYAML is required for experiment configs. "
            "Install with: pip install pyyaml"
        ) from exc
    class StrictLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            result = super().construct_mapping(node, deep)
            if len(result) != len(node.value):
                raise ValueError(f"Duplicate YAML key in {path} near line {node.start_mark.line + 1}")
            return result
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=StrictLoader)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SystemExit(f"Config must be a mapping: {path}")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override onto a copy of base (dicts only)."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_experiment_config(path: Path, *, _stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load YAML and resolve ``extends:`` relative to the config file."""
    path = path.resolve()
    if path in _stack:
        chain = " -> ".join(str(p) for p in _stack + (path,))
        raise SystemExit(f"Config extends cycle: {chain}")
    raw = _load_yaml(path)
    extends = raw.pop("extends", None)
    if not extends:
        return raw
    parent = Path(str(extends)).expanduser()
    if not parent.is_absolute():
        parent = (path.parent / parent).resolve()
    return _deep_merge(_load_experiment_config(parent, _stack=_stack + (path,)), raw)


_TIMING = set("dt n_substeps controller_hold_env_steps max_episode_steps".split())
_TRAIN = set(("total_timesteps n_envs vec_env start_method device progress_bar learning_rate "
              "final_learning_rate n_steps batch_size n_epochs gamma gae_lambda clip_range "
              "encoder history_steps target_kl log_std_init final_clip_range n_eval_episodes eval_freq checkpoint_freq callback_eval_seed").split())


def _check_eval(values):
    if not isinstance(values, dict):
        raise ValueError("evaluation must be a mapping")
    for key, value in values.items():
        if key in {"overwrite", "prefer_final"}:
            if type(value) is not bool:
                raise ValueError(f"Expected boolean evaluation.{key}")
        elif key == "trace_scenarios":
            if type(value) is not int or value < 0:
                raise ValueError("evaluation.trace_scenarios must be a nonnegative integer")
        elif key not in {"n_episodes", "n_mc", "evaluation_seed"} or type(value) is not int or value < int(key != "evaluation_seed"):
            raise ValueError(f"Unknown or invalid evaluation.{key}")


def _flatten_train_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Lift nested timing/train/noise keys to the flat trainer CLI namespace."""
    flat = dict(cfg)
    for section, allowed in (("timing", _TIMING), ("train", _TRAIN)):
        block = flat.pop(section, {})
        if not isinstance(block, dict) or set(block) - allowed or set(block) & flat.keys():
            raise ValueError(f"Invalid, unknown or duplicate {section} settings: {block}")
        flat.update(block)
    # Keep the noise map for environment validation and expose the two CLI flags.
    for key, value in resolve_noise_flags(flat).items():
        if key in flat:
            raise ValueError(f"Duplicate noise setting {key}")
        flat[key] = value
    # Plant ap_max also drives finishing CLI --ap-max when present.
    plant = flat.get("plant")
    if isinstance(plant, dict) and flat.get("ap_max") is None and plant.get("ap_max") is not None:
        flat["ap_max"] = plant["ap_max"]
    return flat


def _dump_yaml(path: Path, data: dict[str, Any]) -> None:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "PyYAML is required for experiment configs. "
            "Install with: pip install pyyaml"
        ) from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )


def _python() -> str:
    return sys.executable


def _resolve_output_root(value: str | Path | None) -> Path:
    root = Path(value or DEFAULT_OUTPUT_ROOT).expanduser()
    if not root.is_absolute():
        root = (_REPO_ROOT / root).resolve()
    else:
        root = root.resolve()
    return root


def _run_subprocess(cmd: list[str], *, cwd: Path | None = None) -> None:
    print("\n>> " + " ".join(cmd))
    completed = subprocess.run(cmd, cwd=str(cwd or _REPO_ROOT))
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def _bool_flag(name: str, value: bool) -> list[str]:
    return [name if value else name.replace("--", "--no-", 1)]


def _config_to_train_argv(cfg: dict[str, Any], overrides: argparse.Namespace) -> list[str]:
    """Translate YAML + CLI overrides into train_ppo_unified.py argv."""
    allowed = _TRAIN | _TIMING | set(("seeds env_id reward_id reward output_root run_name plant noise "
                                      "evaluation mpc ap_max ap_fixed randomize_y0 dynamics_uncertainty_std").split())
    if set(cfg) - allowed:
        raise ValueError(f"Unknown PPO options: {sorted(set(cfg) - allowed)}")
    _check_eval(cfg.get("evaluation", {}))
    for key in ("progress_bar", "randomize_y0"):
        if key in cfg and type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    merged = dict(cfg)
    # Resolve plant/noise/reward into actual Gym kwargs. Never let a reward map
    # accidentally reach --reward (which expects an ID string).
    extras = resolve_env_options(merged)
    reward_cfg = merged.get("reward")
    if isinstance(reward_cfg, str):  # compatibility with older YAML
        merged.setdefault("reward_id", reward_cfg)
    elif reward_cfg is not None and not isinstance(reward_cfg, dict):
        raise ValueError("reward must be a mapping or a legacy ID string")
    if merged.get("env_id") not in {"CustomODEPlate-v0", "CustomODEPlateFinish-v0"}:
        raise ValueError("Specify a registered PPO milling env_id")
    if not merged.get("reward_id"):
        raise ValueError("Set reward_id: productive/dense/etc in the YAML")
    evaluation = merged.pop("evaluation", None)
    if evaluation is not None and not isinstance(evaluation, dict):
        raise SystemExit("'evaluation' in the config must be a mapping.")

    # Explicit CLI overrides win over YAML.
    for key in (
        "seeds",
        "env_id",
        "ap_max",
        "ap_fixed",
        "output_root",
        "run_name",
        "encoder", "history_steps", "target_kl", "log_std_init",
        "total_timesteps",
        "n_envs",
        "vec_env",
        "start_method",
        "dt",
        "n_substeps",
        "controller_hold_env_steps",
        "max_episode_steps",
        "dynamics_uncertainty_std",
        "learning_rate",
        "final_learning_rate",
        "n_steps",
        "batch_size",
        "n_epochs",
        "gamma",
        "gae_lambda",
        "clip_range",
        "final_clip_range",
        "n_eval_episodes",
        "callback_eval_seed",
        "eval_freq",
        "checkpoint_freq",
        "device",
        "preflight_only",
    ):
        value = getattr(overrides, key, None)
        if value is not None:
            merged[key] = value

    if merged["env_id"] != cfg["env_id"]:
        raise ValueError("Use the YAML for the requested milling mode")
    if getattr(overrides, "reward", None) is not None:
        merged["reward_id"] = overrides.reward
    if getattr(overrides, "randomize_y0", None) is not None:
        merged["randomize_y0"] = bool(overrides.randomize_y0)
    if getattr(overrides, "progress_bar", None) is not None:
        merged["progress_bar"] = bool(overrides.progress_bar)

    argv: list[str] = [_python(), str(_SCRIPTS_DIR / "train_ppo_unified.py")]

    seeds = merged.get("seeds", [0])
    if isinstance(seeds, int):
        seeds = [seeds]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds):
        raise ValueError("Expected integer training seeds")
    argv.extend(["--seeds", *[str(s) for s in seeds]])

    def add_opt(flag: str, key: str, *, as_bool: bool = False, condition: bool = True) -> None:
        if not condition:
            return
        if key not in merged or merged[key] is None:
            return
        
        value = merged[key]
        if as_bool:
            argv.extend(_bool_flag(flag, bool(value)))
        else:
            argv.extend([flag, str(value)])

    is_finishing = str(merged.get("env_id", "") or "") == "CustomODEPlateFinish-v0"
    if not is_finishing:
        if "ap_fixed" in merged or "ap_fixed" in extras or getattr(overrides, "ap_max", None) is not None:
            raise ValueError("Use plant.ap_max for roughing and omit ap_fixed")
        if "ap_max" in merged and merged["ap_max"] != extras.get("ap_max"):
            raise ValueError("Set roughing depth bounds in plant.ap_max")
    add_opt("--env-id", "env_id")
    add_opt("--reward", "reward_id")
    # The trainer validates and stores the exact forwarded environment settings.
    argv.extend(["--env-kwargs-json", json.dumps(extras, allow_nan=False)])
    add_opt("--ap-max", "ap_max", condition=is_finishing)
    add_opt("--ap-fixed", "ap_fixed", condition=is_finishing)
    add_opt("--output-root", "output_root")
    add_opt("--run-name", "run_name")
    for name in ("encoder", "history_steps", "target_kl", "log_std_init"):
        add_opt("--" + name.replace("_", "-"), name)
    add_opt("--total-timesteps", "total_timesteps")
    add_opt("--n-envs", "n_envs")
    add_opt("--vec-env", "vec_env")
    add_opt("--start-method", "start_method")
    add_opt("--dt", "dt")
    add_opt("--n-substeps", "n_substeps")
    add_opt("--controller-hold-env-steps", "controller_hold_env_steps")
    add_opt("--max-episode-steps", "max_episode_steps")
    add_opt("--dynamics-uncertainty-std", "dynamics_uncertainty_std")
    add_opt("--randomize-y0", "randomize_y0", as_bool=True)
    add_opt("--learning-rate", "learning_rate")
    add_opt("--final-learning-rate", "final_learning_rate")
    add_opt("--n-steps", "n_steps")
    add_opt("--batch-size", "batch_size")
    add_opt("--n-epochs", "n_epochs")
    add_opt("--gamma", "gamma")
    add_opt("--gae-lambda", "gae_lambda")
    add_opt("--clip-range", "clip_range")
    add_opt("--final-clip-range", "final_clip_range")
    add_opt("--n-eval-episodes", "n_eval_episodes")
    add_opt("--callback-eval-seed", "callback_eval_seed")
    add_opt("--eval-freq", "eval_freq")
    add_opt("--checkpoint-freq", "checkpoint_freq")
    add_opt("--device", "device")
    add_opt("--progress-bar", "progress_bar", as_bool=True)

    if merged.get("preflight_only"):
        argv.append("--preflight-only")

    return argv


def _find_new_run_dir(output_root: Path, before: set[Path]) -> Path:
    after = {p.resolve() for p in list_runs(output_root)}
    created = sorted(after - before, key=lambda p: p.stat().st_mtime, reverse=True)
    if len(created) > 1:
        raise RuntimeError("Ambiguous simultaneous runs. Use a dedicated output root.")
    if created:
        return created[0]
    # Fallback: LATEST pointer written by the trainer
    from run_paths import read_latest_pointer

    pointed = read_latest_pointer(output_root)
    if pointed is not None and pointed.resolve() not in before:
        return pointed
    raise FileNotFoundError(
        f"Training finished but no new run directory was found under {output_root}."
    )


def cmd_train(args: argparse.Namespace) -> int:
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = (_REPO_ROOT / config_path).resolve()
    else:
        config_path = config_path.resolve()
    if not config_path.is_file():
        raise SystemExit(f"Config not found: {config_path}")
    cfg = _load_experiment_config(config_path)
    if "env_id" not in cfg and args.env_id is not None:
        raw = _load_yaml(config_path)
        parent = raw.pop("extends", None)
        if parent is None or (config_path.parent / parent).resolve() != (_REPO_ROOT / "configs/base.yaml").resolve():
            raise ValueError("Mode-neutral training presets must extend configs/base.yaml.")
        mode = "finishing" if args.env_id == "CustomODEPlateFinish-v0" else "roughing"
        cfg = _deep_merge(_load_experiment_config(_REPO_ROOT / "configs" / f"{mode}.yaml"), raw)
    cfg = _flatten_train_cfg(cfg)
    output_root = _resolve_output_root(args.output_root or cfg.get("output_root"))

    before = {p.resolve() for p in list_runs(output_root)}
    # Force absolute output-root in overrides so the trainer LATEST pointer is stable.
    args.output_root = str(output_root)
    train_argv = _config_to_train_argv(cfg, args)
    _run_subprocess(train_argv)

    if args.preflight_only:
        return 0

    run_dir = _find_new_run_dir(output_root, before)
    args.trained_run_dir = run_dir
    write_latest_pointer(run_dir, output_root)
    frozen = dict(cfg)
    # Training_config.json remains authoritative; this records the actual CLI
    # for precise replay when command-line overrides modified inherited YAML.
    frozen["_train_argv_executed"] = train_argv[2:]
    frozen["_effective_env_extra_kwargs"] = resolve_env_options(cfg)
    frozen["_source_config"] = str(config_path)
    frozen["_run_dir"] = str(run_dir)
    _dump_yaml(run_dir / "config.yaml", frozen)
    print(f"\nFrozen config written to: {run_dir / 'config.yaml'}")
    print(f"LATEST -> {run_dir}")
    return 0


def _eval_settings_from_run(run_dir: Path, cfg_eval: dict[str, Any]) -> list[str]:
    """Build eval_policy argv that only needs --run-dir (settings from training)."""
    argv = [
        _python(),
        str(_SCRIPTS_DIR / "eval_policy.py"),
        "--run-dir",
        str(run_dir),
        "--n-episodes",
        str(int(cfg_eval.get("n_episodes", 5))),
        "--n-mc",
        str(int(cfg_eval.get("n_mc", 5))),
    ]
    _check_eval(cfg_eval)
    if "trace_scenarios" in cfg_eval:
        argv.extend(["--trace-scenarios", str(cfg_eval["trace_scenarios"])])
    if "evaluation_seed" in cfg_eval:
        argv.extend(["--evaluation-seed", str(cfg_eval["evaluation_seed"])])
    if cfg_eval.get("overwrite", True):
        argv.append("--overwrite")
    if cfg_eval.get("prefer_final", False):
        argv.append("--prefer-final")

    # Seeds from manifest / training config when present
    try:
        manifest = load_run_manifest(run_dir)
        seeds = manifest.get("arguments", {}).get("seeds")
        if seeds:
            argv.extend(["--seeds", *[str(int(s)) for s in seeds]])
    except FileNotFoundError:
        pass
    return argv


def cmd_eval(args: argparse.Namespace) -> int:
    output_root = _resolve_output_root(getattr(args, "output_root", None))
    run_dir = resolve_run_dir(
        run=None if args.run_dir else args.run,
        run_dir=args.run_dir,
        output_root=output_root,
    )
    write_latest_pointer(run_dir, run_dir.parent)

    cfg_eval: dict[str, Any] = {}
    frozen = run_dir / "config.yaml"
    if frozen.is_file():
        cfg_eval = dict(_load_yaml(frozen).get("evaluation") or {})
    if args.config:
        cfg_eval.update(_load_experiment_config(Path(args.config).expanduser().resolve()).get("evaluation") or {})

    # CLI overrides for eval intensity
    if args.n_episodes is not None:
        cfg_eval["n_episodes"] = args.n_episodes
    if args.n_mc is not None:
        cfg_eval["n_mc"] = args.n_mc
    if args.overwrite:
        cfg_eval["overwrite"] = True
    if args.prefer_final:
        cfg_eval["prefer_final"] = True

    argv = _eval_settings_from_run(run_dir, cfg_eval)
    if args.ap is not None:
        argv.extend(["--ap", str(args.ap)])
    _run_subprocess(argv)
    print(f"\nEvaluation artifacts: {evaluation_dir(run_dir)}")
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    output_root = _resolve_output_root(getattr(args, "output_root", None))
    run_dir = resolve_run_dir(
        run=None if args.run_dir else args.run,
        run_dir=args.run_dir,
        output_root=output_root,
    )
    argv = [
        _python(),
        str(_SCRIPTS_DIR / "plot_results.py"),
        "--run-dir",
        str(run_dir),
    ]
    if args.seeds:
        argv.extend(["--seeds", *[str(int(s)) for s in args.seeds]])
    _run_subprocess(argv)
    print(f"\nPlots written under: {plots_dir(run_dir)}")
    return 0


def _training_settings_for_mpc(run_dir: Path) -> dict[str, Any]:
    """Pull plant/timing settings from the run so NMPC matches RL evaluation."""
    cfg = load_training_config(run_dir)
    if cfg is None:
        raise SystemExit(
            f"No training_config.json under {run_dir / 'logs'}. "
            "Train/eval this run first so MPC can inherit matching settings."
        )
    env = cfg.get("environment", {})
    if not isinstance(env, dict):
        env = {}
    kwargs = env.get("kwargs", {})
    if not isinstance(kwargs, dict):
        kwargs = {}
    probe = env.get("probe", {})
    if not isinstance(probe, dict):
        probe = {}
    max_steps = probe.get("max_episode_steps_env", env.get("max_episode_steps", kwargs.get("max_episode_steps")))
    return {
        "env_id": env.get("env_id", "CustomODEPlate-v0"),
        "reward": env.get("reward_id", "productive"),
        "dt": env.get("dt_s", kwargs.get("dt")),
        "n_substeps": env.get("n_substeps", kwargs.get("n_substeps")),
        "max_episode_steps": max_steps,
        "dynamics_uncertainty_std": env.get(
            "dynamics_uncertainty_std", kwargs.get("dynamics_uncertainty_std", 0.0)
        ),
        "randomize_y0": env.get("randomize_y0", kwargs.get("randomize_y0", True)),
        "env_kwargs": dict(kwargs),
    }


def cmd_mpc(args: argparse.Namespace) -> int:
    """Run phase-domain NMPC into ``<run-dir>/mpc`` with RL-matched settings."""
    output_root = _resolve_output_root(getattr(args, "output_root", None))
    run_dir = resolve_run_dir(
        run=None if args.run_dir else args.run,
        run_dir=args.run_dir,
        output_root=output_root,
    )
    settings = _training_settings_for_mpc(run_dir)
    out = mpc_dir(run_dir)
    argv = [
        _python(),
        str(_SCRIPTS_DIR / "MPC" / "mpc_face_milling_chatgpt_V4.py"),
        "--env-id",
        str(settings["env_id"]),
        "--reward",
        str(settings["reward"]),
        "--out-dir",
        str(out),
        "--n-episodes",
        str(int(args.n_episodes or 1)),
    ]
    if settings["dt"] is not None:
        argv.extend(["--dt", str(settings["dt"])])
    if settings["n_substeps"] is not None:
        argv.extend(["--n-substeps", str(int(settings["n_substeps"]))])
    if settings["max_episode_steps"] is not None:
        argv.extend(["--max-episode-steps", str(int(settings["max_episode_steps"]))])
    if settings["dynamics_uncertainty_std"] is not None:
        argv.extend(["--dynamics-uncertainty-std", str(settings["dynamics_uncertainty_std"])])
    argv.extend(
        ["--randomize-y0"] if settings["randomize_y0"] else ["--no-randomize-y0"]
    )
    if args.seeds:
        argv.extend(["--seeds", *[str(int(s)) for s in args.seeds]])
    else:
        try:
            manifest = load_run_manifest(run_dir)
            seeds = manifest.get("arguments", {}).get("seeds")
            if seeds:
                argv.extend(["--seeds", *[str(int(s)) for s in seeds]])
        except FileNotFoundError:
            pass
    # Pair against the actual PPO MC protocol, never infer seeds by guessing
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
    _run_subprocess(argv)
    print(f"\nMPC artifacts: {out}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare RL evaluation vs NMPC under ``<run-dir>/comparison``."""
    output_root = _resolve_output_root(getattr(args, "output_root", None))
    run_dir = resolve_run_dir(
        run=None if args.run_dir else args.run,
        run_dir=args.run_dir,
        output_root=output_root,
    )
    argv = [
        _python(),
        str(_SCRIPTS_DIR / "compare_mpc_rl.py"),
        "--run-dir",
        str(run_dir),
    ]
    argv.extend(["--study-design", args.study_design])
    if args.allow_mismatch:
        argv.append("--allow-mismatch")
    if args.seeds:
        argv.extend(["--seeds", *[str(int(s)) for s in args.seeds]])
    _run_subprocess(argv)
    print(f"\nComparison artifacts: {comparison_dir(run_dir)}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Full cycle: train → eval → plot into one auto-created run directory."""
    rc = cmd_train(args)
    if rc != 0 or args.preflight_only:
        return rc

    output_root = _resolve_output_root(args.output_root)
    run_dir = args.trained_run_dir

    # Re-bind eval/plot to this run
    eval_args = argparse.Namespace(
        run="latest",
        run_dir=str(run_dir),
        output_root=str(run_dir.parent),
        config=args.config,
        n_episodes=args.n_episodes,
        n_mc=args.n_mc,
        overwrite=True,
        prefer_final=bool(getattr(args, "prefer_final", False)),
        ap=getattr(args, "ap", None),
    )
    cmd_eval(eval_args)

    plot_args = argparse.Namespace(
        run=None,
        run_dir=str(run_dir),
        output_root=str(run_dir.parent),
        seeds=getattr(args, "seeds", None),
    )
    cmd_plot(plot_args)

    print("\n========== EXPERIMENT COMPLETE ==========")
    print(f"Run directory : {run_dir}")
    print(f"  models      : {models_dir(run_dir)}")
    print(f"  logs / TB   : {logs_dir(run_dir)}")
    print(f"  evaluation  : {evaluation_dir(run_dir)}")
    print(f"  plots       : {plots_dir(run_dir)}")
    print(f"TensorBoard   : tensorboard --logdir \"{logs_dir(run_dir)}\"")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    root = _resolve_output_root(args.output_root)
    runs = list_runs(root)
    if not runs:
        print(f"No runs under {root}")
        return 0
    print(f"Runs under {root} (newest first):\n")
    for path in runs:
        status = "?"
        created = ""
        try:
            manifest = load_run_manifest(path)
            status = str(manifest.get("status", "?"))
            created = str(manifest.get("created_at", ""))
        except Exception:
            pass
        marker = ""
        from run_paths import read_latest_pointer

        latest = read_latest_pointer(root)
        if latest is not None and latest.resolve() == path.resolve():
            marker = "  [LATEST]"
        print(f"  {path.name:40s}  status={status:10s}  {created}{marker}")
        print(f"    {path}")
    return 0


def _add_train_override_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="YAML experiment config")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--env-id", default=None,
                        choices=["CustomODEPlate-v0", "CustomODEPlateFinish-v0"])
    parser.add_argument("--reward", default=None,
                        choices=["dense", "productive"])
    parser.add_argument("--ap-max", type=float, default=None)
    parser.add_argument("--ap-fixed", type=float, default=None, help="Finishing-only: constant training depth [mm].")
    parser.add_argument("--encoder", choices=("mlp", "stack", "gru"))
    parser.add_argument("--history-steps", type=int)
    parser.add_argument("--target-kl", type=float)
    parser.add_argument("--log-std-init", type=float)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--vec-env", choices=["subproc", "dummy"], default=None)
    parser.add_argument("--start-method", choices=["spawn", "forkserver", "fork"], default=None)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--n-substeps", type=int, default=None)
    parser.add_argument("--controller-hold-env-steps", type=int, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--dynamics-uncertainty-std", type=float, default=None)
    parser.add_argument("--randomize-y0", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--final-learning-rate", type=float, default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--n-epochs", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--gae-lambda", type=float, default=None)
    parser.add_argument("--clip-range", type=float, default=None)
    parser.add_argument("--final-clip-range", type=float, default=None)
    parser.add_argument("--n-eval-episodes", type=int, default=None)
    parser.add_argument("--callback-eval-seed", type=int, default=None)
    parser.add_argument("--eval-freq", type=int, default=None)
    parser.add_argument("--checkpoint-freq", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default=None)
    parser.add_argument("--progress-bar", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--preflight-only", action="store_true")
    # Eval intensity when used with `run`
    parser.add_argument("--n-episodes", type=int, default=None,
                        help="Post-training eval outer episodes (run/eval).")
    parser.add_argument("--n-mc", type=int, default=None,
                        help="Post-training eval MC replicas (run/eval).")
    parser.add_argument("--prefer-final", action="store_true",
                        help="Eval final_<seed>.zip instead of best checkpoint.")
    parser.add_argument("--ap", type=float, default=None,
                        help="Finishing-only: fixed ap [mm] for evaluation.")


def _add_run_select_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run", default="latest",
                        help="Run name under output-root, absolute path, or 'latest'.")
    parser.add_argument("--run-dir", default=None,
                        help="Explicit run directory (overrides --run).")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Organized PPO experiment workflow (config → train → eval → plot).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Train, then evaluate and plot into the new run dir.")
    _add_train_override_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_train = sub.add_parser("train", help="Train only; creates an auto-named run directory.")
    _add_train_override_args(p_train)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval", help="Evaluate policies for a run (default: latest).")
    _add_run_select_args(p_eval)
    p_eval.add_argument("--config", default=None,
                        help="Optional YAML whose 'evaluation' block sets n_episodes/n_mc.")
    p_eval.add_argument("--n-episodes", type=int, default=None)
    p_eval.add_argument("--n-mc", type=int, default=None)
    p_eval.add_argument("--overwrite", action="store_true")
    p_eval.add_argument("--prefer-final", action="store_true")
    p_eval.add_argument("--ap", type=float, default=None)
    p_eval.set_defaults(func=cmd_eval)

    p_plot = sub.add_parser("plot", help="Plot training + evaluation for a run (default: latest).")
    _add_run_select_args(p_plot)
    p_plot.add_argument("--seeds", nargs="*", type=int, default=None)
    p_plot.set_defaults(func=cmd_plot)

    p_mpc = sub.add_parser(
        "mpc",
        help="Run NMPC (V4) into <run-dir>/mpc using this run's plant/timing settings.",
    )
    _add_run_select_args(p_mpc)
    p_mpc.add_argument("--seeds", nargs="*", type=int, default=None)
    p_mpc.add_argument("--n-episodes", type=int, default=1)
    p_mpc.add_argument(
        "--extra",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra args forwarded to mpc_face_milling_chatgpt_V4.py after --.",
    )
    p_mpc.set_defaults(func=cmd_mpc)

    p_compare = sub.add_parser(
        "compare",
        help="Compare RL evaluation vs NMPC under <run-dir>/comparison.",
    )
    _add_run_select_args(p_compare)
    p_compare.add_argument("--study-design", choices=("equal-authority", "as-designed"),
                           default="equal-authority",
                           help="Equal-authority algorithm study or explicitly as-designed controller-system study")
    p_compare.add_argument("--seeds", nargs="*", type=int, default=None)
    p_compare.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Exploratory plots even when scenario metadata do not match.",
    )
    p_compare.set_defaults(func=cmd_compare)

    p_list = sub.add_parser("list", help="List organized runs under runs/ppo/.")
    p_list.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    p_list.set_defaults(func=cmd_list)

    return parser


def main() -> int:
    # Ensure we resolve relative paths from the repo root
    if Path.cwd().resolve() != _REPO_ROOT.resolve():
        # Still allow running from elsewhere; subprocess cwd is repo root.
        pass
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
