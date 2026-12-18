"""Strict paired evaluation of PPO vs phase-domain NMPC+MHE.

Scientific contract:
* An outer scenario is the unit of scenario-level inference. MC replicas are
  repeated stochastic realizations within the same scenario.
* Compare reset seed, sampled y/ap, initial modal state, physical plant metadata,
  and the MPC effective actuation range. Never call seed equality alone pairing.
* Metrics are taken from full-environment-step *summaries*, not decimated JSON
  plotting trajectories. Missing full-resolution summaries are an ERROR.
* Reward sums are not used to rank physically different control objectives.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PASS_REASONS = {"pass_completed", "pass_completed_90percent"}
META_KEYS = (
    "env_id", "dt", "n_substeps", "step_dt", "w_limit_m", "sensor_points_m",
    "L1_m", "L2_m", "h_m", "E_Pa", "nu", "rho_areal_kg_m2",
    "modal_damping_ratio", "n_teeth", "feed_per_tooth_mm", "ae_default_mm",
    "D_mm", "gamma_L_deg", "gamma_r_deg", "gamma_a_deg", "Kt_N_mm2",
    "Kr_N_mm2", "Ka_N_mm2", "Kte_N_mm", "Kre_N_mm", "Kae_N_mm",
    "mode_clamped_axis", "milling_mode", "use_process_damping",
    "force_projection_mode", "dynamics_uncertainty_std", "physical_action_low",
    "physical_action_high", "initial_eta_std", "initial_etad_std",
    "process_noise_std", "obs_noise_std",
)
# All scalar metrics must come from a full-physics-step summary. Never infer
# unobserved transient maxima from every-Nth plotting samples.
SCALARS = (
    "duration_s", "rms_w_m", "max_abs_w_m", "rms_force_N", "peak_force_N",
    "nominal_removed_volume_mm3", "mean_nominal_mrr_mm3_s",
    "spindle_speed_total_variation_rpm", "depth_total_variation_mm",
    "final_feed_progress", "pass_completed",
)


def _numeric(x: Any) -> float:
    if x is None or isinstance(x, bool):
        return float("nan")
    try:
        out = float(x)
        return out if math.isfinite(out) else float("nan")
    except (ValueError, TypeError):
        return float("nan")


def _same(a: Any, b: Any) -> bool:
    try:
        aa, bb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if aa.shape == bb.shape and aa.size and np.isfinite(aa).all() and np.isfinite(bb).all():
            return bool(np.allclose(aa, bb, rtol=1e-9, atol=1e-12))
    except (ValueError, TypeError):
        pass
    return a == b


def _primary(ep: dict) -> dict:
    runs = ep.get("runs")
    return runs[0] if isinstance(runs, list) and runs else ep


def _runs(ep: dict) -> dict[int, dict]:
    runs = ep.get("runs")
    if not isinstance(runs, list):
        runs = [ep]
    out: dict[int, dict] = {}
    for i, run in enumerate(runs):
        mc = int(run.get("mc_index", i))
        if mc in out:
            raise ValueError(f"Duplicate mc_index={mc}")
        out[mc] = run
    if not out:
        raise ValueError("Empty scenario runs list")
    if sorted(out) != list(range(len(out))):
        raise ValueError(f"Missing or noncontiguous MC replicas: {sorted(out)}")
    return out


def _episodes(p: Path) -> dict[int, dict[int, dict]]:
    if not p.is_dir():
        raise FileNotFoundError(p)
    output: dict[int, dict[int, dict]] = {}
    for f in sorted(p.glob("trajectories_seed*.json")):
        try:
            seed = int(f.stem.removeprefix("trajectories_seed"))
        except ValueError:
            continue
        val = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(val, dict):
            val = [val]
        if not isinstance(val, list):
            raise ValueError(f"{f} must contain an episode list")
        output[seed] = {}
        for i, ep in enumerate(val):
            eidx = int(ep.get("episode", i))
            if eidx in output[seed]:
                raise ValueError(f"{f}: duplicate episode {eidx}")
            output[seed][eidx] = ep
        if sorted(output[seed]) != list(range(len(output[seed]))):
            raise ValueError(f"{f}: scenarios missing or noncontiguous: {sorted(output[seed])}")
    return output


def _meta(episode: dict, run: dict) -> dict:
    return run.get("metadata") or episode.get("metadata") or {}


def _scenario(episode: dict, run: dict, meta: dict) -> dict:
    reset = run.get("reset_info") or {}
    opts = run.get("reset_options") or {}
    reward_id = meta.get("reward_id")
    return {
        "milling_line_y_m": run.get("y_line_m", reset.get("y_cutter", episode.get("y_line_m"))),
        "reset_seed": run.get("scenario_seed", run.get("seed")),
        "ap_fixed_mm": reset.get("ap_fixed_mm", opts.get("ap", run.get("ap_fixed_mm", run.get("ap_mm")))),
        "initial_modal_state": reset.get("x_modal"),
        "reward_id": reward_id,
    }


def compare_scenarios(rl_episode: dict, mpc_episode: dict,
                      rl_run: dict | None = None, mpc_run: dict | None = None) -> dict:
    er = rl_run or _primary(rl_episode)
    em = mpc_run or _primary(mpc_episode)
    rmeta, mmeta = _meta(rl_episode, er), _meta(mpc_episode, em)
    rs, ms = _scenario(rl_episode, er, rmeta), _scenario(mpc_episode, em, mmeta)
    differences: list[dict] = []
    unknown: list[str] = []

    def check(field: str, rv: Any, mv: Any, *, required: bool = True) -> None:
        if rv is None or mv is None:
            if required:
                unknown.append(field)
            return
        if not _same(rv, mv):
            differences.append({"field": field, "rl": rv, "mpc": mv})

    for key in META_KEYS:
        check("metadata." + key, rmeta.get(key), mmeta.get(key))
    check("reset_seed", rs["reset_seed"], ms["reset_seed"])
    check("milling_line_y_m", rs["milling_line_y_m"], ms["milling_line_y_m"])
    finishing = rmeta.get("env_id") == "CustomODEPlateFinish-v0"
    if finishing:
        check("ap_fixed_mm", rs["ap_fixed_mm"], ms["ap_fixed_mm"])
    # When the reset state is saved on both systems it must agree. The baseline
    # reset() records x_modal in info; absent legacy fields cannot certify identity.
    check("initial_modal_state", rs["initial_modal_state"], ms["initial_modal_state"])
    # Comparing physically matched scenarios does not require the *rewards* to
    # be identical, but record any different objective for interpretation.
    objective_match = (rs["reward_id"] == ms["reward_id"])
    if not objective_match:
        differences.append({"field": "reward_id", "rl": rs["reward_id"], "mpc": ms["reward_id"]})
    mpc_config = mmeta.get("mpc", {}) or {}
    cap = _numeric(mpc_config.get("effective_omega_max_rad_s"))
    hi = mmeta.get("physical_action_high", [])
    if math.isfinite(cap) and isinstance(hi, (tuple, list)) and hi:
        max_plant = _numeric(hi[0])
        if math.isfinite(max_plant) and cap < max_plant - 1e-7:
            differences.append({"field": "mpc_effective_omega_max_rad_s", "rl": max_plant, "mpc": cap})
    elif "effective_omega_max_rad_s" not in mpc_config:
        unknown.append("mpc.effective_omega_max_rad_s")
    # Sampling/authority bypasses are exploratory only and cannot certify a
    # rigorous paired experiment, even when the nominal physical bounds match.
    for flag in ("undersampled_mhe_exploratory", "mhe_sampling_bypass_requested",
                 "restricted_speed_bypass_requested"):
        val = mpc_config.get(flag)
        if val is None:
            unknown.append("mpc." + flag)
        elif bool(val):
            differences.append({"field": "mpc." + flag, "rl": False, "mpc": val})
    if mpc_config.get("omega_sampling_cap_enabled") is not True:
        differences.append({"field": "mpc.omega_sampling_cap_enabled",
                            "rl": True, "mpc": mpc_config.get("omega_sampling_cap_enabled")})
    # This audit compares algorithms under the same physical ACTION AUTHORITY.
    # An MPC-specific cutter constraint, tighter displacement margin, or
    # restrictive sampled-command slew limit changes the admissible controls.
    for flag, expected in (("limit_cutter_w", False), ("safety_guard_enabled", False)):
        val = mpc_config.get(flag)
        if val is None:
            unknown.append("mpc." + flag)
        elif bool(val) != expected:
            differences.append({"field": "mpc." + flag, "rl": expected, "mpc": val})
    margin = _numeric(mpc_config.get("hard_w_margin"))
    if not math.isfinite(margin):
        unknown.append("mpc.hard_w_margin")
    elif not math.isclose(margin, 1.0, rel_tol=0, abs_tol=1e-10):
        differences.append({"field": "mpc.hard_w_margin", "rl": 1.0, "mpc": margin})
    bounds_lo = mmeta.get("physical_action_low")
    bounds_hi = mmeta.get("physical_action_high")
    dtheta = _numeric(mpc_config.get("controller_dtheta_rad"))
    cap_use = cap if math.isfinite(cap) else float("nan")
    if not (isinstance(bounds_lo, (list, tuple)) and isinstance(bounds_hi, (list, tuple))
            and len(bounds_lo) >= 2 and len(bounds_hi) >= 2 and math.isfinite(cap_use)
            and math.isfinite(dtheta) and dtheta > 0):
        unknown.append("mpc.slew_authority_audit")
    else:
        min_ctrl_dt = dtheta / cap_use
        for field, low, high, rate_field in (
            ("omega", float(bounds_lo[0]), float(bounds_hi[0]), "omega_rate_limit_rad_s2"),
            ("ap", float(bounds_lo[1]), float(bounds_hi[1]), "ap_rate_limit_mm_s"),
        ):
            rate = _numeric(mpc_config.get(rate_field))
            if not math.isfinite(rate):
                unknown.append("mpc." + rate_field)
            elif rate * min_ctrl_dt + 1e-9 < high - low:
                differences.append({"field": "mpc." + rate_field,
                                    "rl": "nonbinding across physical action span",
                                    "mpc": rate})
    # Controller rate/guard/cutter constraints are part of each controller's
    # DESIGN. They must be equal for an algorithm-only benchmark, but may differ
    # in an explicitly declared 'as-designed' controller-system comparison.
    # This never excuses an invalid solver sampling mode or mismatched plant.
    def is_controller_constraint(field: str) -> bool:
        return field in {
            "mpc_effective_omega_max_rad_s", "mpc.limit_cutter_w",
            "mpc.safety_guard_enabled", "mpc.hard_w_margin",
            "mpc.omega_rate_limit_rad_s2", "mpc.ap_rate_limit_mm_s",
        }
    numerical_fields = {
        "mpc.undersampled_mhe_exploratory", "mpc.mhe_sampling_bypass_requested",
        "mpc.restricted_speed_bypass_requested", "mpc.omega_sampling_cap_enabled",
    }
    physical_differences = [d for d in differences
                            if not is_controller_constraint(d["field"])
                            and d["field"] not in numerical_fields]
    physical_unknown = [u for u in unknown
                        if not is_controller_constraint(u) and u not in numerical_fields]
    numerical_valid = not any(d["field"] in numerical_fields for d in differences) and not any(
        u in numerical_fields for u in unknown)
    physical_conditions_matched = not physical_differences and not physical_unknown
    controller_constraints_equal = not any(is_controller_constraint(d["field"]) for d in differences) and not any(
        is_controller_constraint(u) for u in unknown)
    return {
        "comparable": physical_conditions_matched and numerical_valid and controller_constraints_equal,
        "physical_conditions_matched": physical_conditions_matched,
        "numerical_checks_passed": numerical_valid,
        "controller_constraints_equal": controller_constraints_equal,
        "mismatches": differences,
        "unknown_metadata": unknown,
        "rl_scenario": rs,
        "mpc_scenario": ms,
        "note": "Matched reset conditions do not prove identical disturbance paths if RNG consumption differs.",
    }


def _full_step_metrics(run: dict, meta: dict) -> dict[str, Any]:
    summary = run.get("summary") or {}
    required = (
        "rms_w_m", "max_abs_w_m", "rms_force_N", "peak_force_N",
        "duration_s", "nominal_removed_volume_mm3", "mean_nominal_mrr_mm3_s",
        "spindle_speed_total_variation_rpm", "final_feed_progress", "pass_completed",
    )
    if meta.get("env_id") != "CustomODEPlateFinish-v0":
        required += ("depth_total_variation_mm",)
    # Explicitly refuse to extrapolate full-step physics from a stored every-Nth
    # trajectory. The updated evaluator / MPC supplies validated summaries.
    for name in required:
        if name not in summary or summary[name] is None:
            raise ValueError(f"Missing full-resolution summary.{name}; rerun with the patched evaluator")
    data = {}
    for key in SCALARS:
        v = summary.get(key)
        if key == "pass_completed":
            data[key] = bool(v)
        elif key == "depth_total_variation_mm" and meta.get("env_id") == "CustomODEPlateFinish-v0":
            data[key] = None  # fixed process parameter, not a control action
        elif v is None:
            data[key] = None
        else:
            n = _numeric(v)
            if not math.isfinite(n):
                raise ValueError(f"Non-finite full-resolution summary.{key}")
            data[key] = n
    data["termination_reason"] = run.get("termination_reason", summary.get("termination_reason"))
    data["controller"] = run.get("controller", meta.get("controller"))
    return data


def _clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        return _clean(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_clean(rows))


def _summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["training_seed"], row["episode"])].append(row)
    out = []
    for (seed, ep), items in sorted(groups.items()):
        entry = {"training_seed": seed, "episode": ep, "n_mc": len(items)}
        for name in SCALARS:
            for ctrl in ("rl", "mpc"):
                vals = [row.get(f"{ctrl}_{name}") for row in items]
                nums = np.asarray([float(v) for v in vals if v is not None], dtype=float)
                entry[f"{ctrl}_{name}_mean"] = float(np.mean(nums)) if nums.size else None
                entry[f"{ctrl}_{name}_sd"] = float(np.std(nums, ddof=1)) if nums.size > 1 else None
            differences = [row.get(f"delta_mpc_minus_rl_{name}") for row in items]
            nums = np.asarray([float(v) for v in differences if v is not None], dtype=float)
            entry[f"delta_{name}_mean"] = float(np.mean(nums)) if nums.size else None
            entry[f"delta_{name}_sd"] = float(np.std(nums, ddof=1)) if nums.size > 1 else None
        out.append(entry)
    return out


def _plot_examples(rl: dict, mpc: dict, out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def get(run, key):
        times = np.asarray(run.get("times", []), dtype=float).reshape(-1)
        if key == "maxw":
            w = np.asarray(run.get("w_sensor", []), dtype=float)
            data = np.max(np.abs(w), axis=1) * 1e6 if w.ndim == 2 else np.asarray([])
        elif key == "omega":
            a = np.asarray(run.get("physical_actions", []), dtype=float)
            data = a[:, 0] * 60/(2*np.pi) if a.ndim == 2 and a.shape[1] >= 2 else np.asarray([])
        elif key == "ap":
            a = np.asarray(run.get("physical_actions", []), dtype=float)
            data = a[:, 1] if a.ndim == 2 and a.shape[1] >= 2 else np.asarray([])
        else:
            data = np.asarray((run.get("process") or {}).get(key, []), dtype=float)
        if len(data) != len(times):
            return np.asarray([]), np.asarray([])
        stride = max(1, math.ceil(len(times) / 25000))  # display ONLY, never statistics
        return times[::stride], data[::stride]

    specs = (("maxw", "Max |sensor displacement| [µm]"),
             ("omega", "Spindle speed [rpm]"), ("ap", "Axial depth [mm]"),
             ("Fz_N", "Axial force [N]"), ("feed_progress", "Feed progress"),
             ("F_mag_N", "Force magnitude [N]"))
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 9.5))
    for ax, (key, label) in zip(axes.ravel(), specs):
        for name, run, style in (("PPO", rl, "-"), ("NMPC+MHE", mpc, "--")):
            x, y = get(run, key)
            if x.size:
                ax.plot(x, y, style, label=name, lw=0.9)
        ax.set(xlabel="Physical time [s]", ylabel=label)
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.suptitle(title + " (representative MC replica; all MCs in CSV)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def _plot_paired_summary(rows: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    specs = (("rms_w_m", 1e6, "RMS displacement [µm]"),
             ("max_abs_w_m", 1e6, "Peak displacement [µm]"),
             ("nominal_removed_volume_mm3", 1, "Nominal removed volume [mm³]"),
             ("final_feed_progress", 100, "Final feed progress [%]"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (metric, factor, label) in zip(axes.ravel(), specs):
        for i, row in enumerate(rows):
            a = row.get("rl_" + metric + "_mean")
            b = row.get("mpc_" + metric + "_mean")
            if a is None or b is None:
                continue
            ax.plot([0, 1], [a*factor, b*factor], "-o", lw=0.8, markersize=3, alpha=.55)
        ax.set_xticks([0, 1], ["PPO", "NMPC+MHE"])
        ax.set_ylabel(label)
        ax.grid(alpha=.25)
    fig.suptitle("Paired scenario means (each line = one scenario, MC-averaged)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir")
    p.add_argument("--rl-dir")
    p.add_argument("--mpc-dir")
    p.add_argument("--out-dir")
    p.add_argument("--seeds", nargs="*", type=int)
    p.add_argument("--strict", dest="strict", action="store_true", default=True)
    p.add_argument("--allow-mismatch", dest="strict", action="store_false")
    p.add_argument("--study-design", choices=("equal-authority", "as-designed"),
                   default="equal-authority", help="Strict equal-authority algorithm benchmark (default) or explicitly declared as-designed controller-system comparison")
    args = p.parse_args(argv)
    root = Path(args.run_dir).resolve() if args.run_dir else None
    rl_path = Path(args.rl_dir) if args.rl_dir else (root / "evaluation" if root else Path("eval_trajectories"))
    mpc_path = Path(args.mpc_dir) if args.mpc_dir else (root / "mpc" if root else Path("mpc_phase_trajectories"))
    out = Path(args.out_dir) if args.out_dir else (root / "comparison" if root else Path("plots/mpc_vs_rl"))
    out.mkdir(parents=True, exist_ok=True)
    rl, mpc = _episodes(rl_path), _episodes(mpc_path)
    seeds = sorted(set(rl) | set(mpc)) if not args.seeds else sorted(set(args.seeds))
    report: dict[str, Any] = {"protocol": "All MC replicas, matching physical conditions, full-step summaries", "episodes": [],
                             "study_design": args.study_design}
    # The RL evaluation manifest is authoritative for counts and required seeds.
    # Otherwise both controllers could omit the same MC/episode/seed and appear
    # perfectly matched merely because their incomplete output lists agree.
    manifest_path = rl_path / "evaluation_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_seeds = set(int(x) for x in manifest.get("training_seeds", []))
        expected_episodes = int(manifest.get("n_episodes", 0))
        expected_mc = int(manifest.get("n_mc", 0))
        if not expected_seeds or expected_episodes <= 0 or expected_mc <= 0:
            raise ValueError("Invalid PPO evaluation manifest seed/scenario/MC counts")
        requested = set(seeds)
        if args.seeds:
            if requested - expected_seeds:
                raise ValueError("Requested seeds absent from PPO evaluation manifest")
        else:
            seeds = sorted(expected_seeds | requested)
        for seed in seeds:
            epmap = rl.get(seed, {})
            if set(epmap) != set(range(expected_episodes)):
                raise ValueError(f"PPO seed {seed} has missing scenarios relative to evaluation manifest")
            for ep, case in epmap.items():
                if set(_runs(case)) != set(range(expected_mc)):
                    raise ValueError(f"PPO seed {seed} scenario {ep} MC count mismatches evaluation manifest")
        report["evaluation_manifest_checked"] = True
    else:
        report["evaluation_manifest_checked"] = False
        # Strict certification requires a manifest, not an assumption that
        # whatever files happen to exist form the complete experiment.
        if args.strict:
            raise ValueError(f"Missing authoritative PPO evaluation manifest: {manifest_path}")
    paired_rows: list[dict] = []
    failed = False
    for seed in seeds:
        re, me = rl.get(seed, {}), mpc.get(seed, {})
        for ep in sorted(set(re) | set(me)):
            entry: dict = {"training_seed": seed, "episode": ep}
            if ep not in re or ep not in me:
                entry["status"] = "MISSING_SCENARIO"
                failed = True
                report["episodes"].append(entry)
                continue
            try:
                rr, mm = _runs(re[ep]), _runs(me[ep])
                if set(rr) != set(mm):
                    raise ValueError(f"MC replicas missing or extra: RL={sorted(rr)}, MPC={sorted(mm)}")
                entry["n_mc"] = len(rr)
                entry["runs"] = []
                for mc in sorted(rr):
                    valid = compare_scenarios(re[ep], me[ep], rr[mc], mm[mc])
                    rmetric = _full_step_metrics(rr[mc], _meta(re[ep], rr[mc]))
                    mmetric = _full_step_metrics(mm[mc], _meta(me[ep], mm[mc]))
                    eligible = (valid["comparable"] or
                                (args.study_design == "as-designed" and
                                 valid["physical_conditions_matched"] and
                                 valid["numerical_checks_passed"]))
                    label = ("MATCHED" if valid["comparable"] else
                             "MATCHED_AS_DESIGNED" if eligible else "UNMATCHED")
                    record = {"training_seed": seed, "episode": ep, "mc_index": mc,
                              "status": label,
                              "same_controller_constraints": bool(valid["controller_constraints_equal"]),
                              **{f"rl_{k}": v for k, v in rmetric.items()},
                              **{f"mpc_{k}": v for k, v in mmetric.items()}}
                    for name in SCALARS:
                        va, vb = rmetric[name], mmetric[name]
                        record[f"delta_mpc_minus_rl_{name}"] = (float(vb) - float(va)) if va is not None and vb is not None else None
                    if not eligible:
                        failed = True
                    paired_rows.append(record)
                    entry["runs"].append({"mc_index": mc, "eligible": eligible, **valid})
                entry["status"] = (
                    "MATCHED" if all(r["comparable"] for r in entry["runs"]) else
                    "MATCHED_AS_DESIGNED" if all(r["eligible"] for r in entry["runs"]) else
                    "UNMATCHED")
                if not args.strict or entry["status"] in {"MATCHED", "MATCHED_AS_DESIGNED"}:
                    _plot_examples(rr[min(rr)], mm[min(mm)], out / f"compare_seed{seed}_ep{ep}.png",
                                   f"Seed {seed} / scenario {ep}: {entry['status']}")
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                failed = True
                entry["status"] = "INVALID_DATA"
                entry["error"] = str(exc)
            report["episodes"].append(entry)
    # NEVER aggregate unmatched conditions as if they were paired scientific
    # observations. --allow-mismatch permits exploratory trajectory *figures*
    # only; it does not relax the statistical inclusion criteria.
    valid_rows = [r for r in paired_rows if r["status"] in {"MATCHED", "MATCHED_AS_DESIGNED"}]
    _write_csv(out / "paired_mc_replicas.csv", paired_rows)
    scenario_rows = _summarize(valid_rows)
    scenario_file = out / "paired_scenario_summary.csv"
    if scenario_rows:
        _write_csv(scenario_file, scenario_rows)
        _plot_paired_summary(scenario_rows, out / "paired_physical_outcomes.png")
    else:
        scenario_file.unlink(missing_ok=True)
        for stale in ("paired_physical_outcomes.png", "paired_physical_outcomes.pdf"):
            (out / stale).unlink(missing_ok=True)
    report["n_matched_mc"] = sum(r["status"] in {"MATCHED", "MATCHED_AS_DESIGNED"} for r in paired_rows)
    report["n_equal_authority_mc"] = sum(r["status"] == "MATCHED" for r in paired_rows)
    report["n_as_designed_mc"] = sum(r["status"] == "MATCHED_AS_DESIGNED" for r in paired_rows)
    report["n_unmatched_mc"] = sum(r["status"] == "UNMATCHED" for r in paired_rows)
    report["exploratory_requested"] = bool(not args.strict)
    report["status"] = ("EXPLORATORY_UNMATCHED" if failed and not args.strict
                         else "UNPAIRED_OR_INVALID" if failed
                         else "PHYSICALLY_PAIRED_AS_DESIGNED" if report["n_as_designed_mc"] else "MATCHED_EQUAL_AUTHORITY")
    (out / "paired_comparison_report.json").write_text(json.dumps(_clean(report), indent=2, allow_nan=False), encoding="utf-8")
    print(f"Comparison {report['status']}: {report['n_matched_mc']} matched MC runs; {report['n_unmatched_mc']} unmatched. Report: {out}")
    return 2 if failed and args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
