"""Paired held-out PPO results. One independent summary per training seed."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METRICS = {
    "pass_completion_fraction": "Pass completion fraction",
    "safety_fraction": "Safety stop fraction",
    "qualified_mrr_mm3_s": "MRR, incomplete = 0 (mm³/s)",
    "final_pass_progress": "Final pass fraction",
    "rms_w_m": "Observed sensor RMS (m)",
    "inference_mean_wall_ms": "Mean predict latency (ms)",
}


def read_run(root):
    path = root / "evaluation"
    manifest = json.loads((path / "evaluation_manifest.json").read_text(encoding="utf8"))
    keys = ("env_id", "evaluation_env_kwargs", "controller_sample_time_s",
            "evaluation_seed_base", "n_episodes", "n_mc")
    setup = {k: manifest[k] for k in keys}
    setup["final"] = manifest["arguments"]["prefer_final"]
    seeds = sorted(manifest["training_seeds"])
    with (path / "physical_outcomes_replicas.csv").open(newline="") as stream:
        pairs = [(int(r["training_seed"]), int(r["scenario_index"]), int(r["mc_index"]),
                  int(r["reset_seed"]), float(r["y_line_m"]), r["ap_fixed_mm"])
                 for r in csv.DictReader(stream)]
    expected = [(s, i, j) for s in seeds for i in range(setup["n_episodes"])
                for j in range(setup["n_mc"])]
    if not expected or sorted(p[:3] for p in pairs) != expected:
        raise ValueError(f"Incomplete or duplicate evaluations in {path}")
    setup["replicas"] = sorted(pairs)
    for s in seeds:
        logs = root / "logs" / f"seed_{s}"
        cfg = json.loads((logs / "training_config.json").read_text(encoding="utf8"))
        summary = json.loads((logs / "training_summary.json").read_text(encoding="utf8"))
        setup[s] = (cfg["environment"]["kwargs"], cfg["evaluation_callback"],
                    {k:v for k,v in cfg["ppo"].items() if k not in {"encoder","history_steps","history_span_s"}},
                    summary["controller_transitions_reported"])
    with (path / "physical_outcomes_policies.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = {}
    for key in METRICS:
        column = sorted((int(r["training_seed"]), float(r["mean"])) for r in rows if r["metric"] == key)
        if [s for s,_ in column] != seeds or not np.isfinite([x for _,x in column]).all():
            raise ValueError(f"Missing or invalid {key} in {path}")
        values[key] = np.array([x for _,x in column])
    return setup, seeds, manifest["encoder"], manifest["history_steps"], values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Baseline first, then one or more alternatives")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = [read_run(root) for root in args.runs]
    if len(runs) < 2 or any(r[0] != runs[0][0] for r in runs[1:]):
        raise ValueError("Need matched conditions, seeds, training budgets and evaluation cases")
    labels = [name if n == 1 else f"{name} ({n})" for _,_,name,n,_ in runs]
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate encoder and history length")
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    with (args.out / "paired_ppo.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric","encoder","n_seeds","mean","seed_sd","mean_difference","paired_sd"])
        for ax, (key, title) in zip(axes.flat, METRICS.items()):
            for i, (_, seeds, _, _, data) in enumerate(runs):
                x = data[key]
                diff = x - runs[0][-1][key]
                sd = x.std(ddof=1) if len(x) > 1 else None
                writer.writerow([key,labels[i],len(x),x.mean(),sd,diff.mean(),
                                 diff.std(ddof=1) if len(x)>1 else None])
                ax.scatter(np.full(len(x), i), x, color="0.6", s=18)
                ax.errorbar(i, x.mean(), yerr=sd, fmt="o", capsize=4, color="C0")
            ax.set_xticks(range(len(labels)), labels)
            if key.endswith("_fraction") or key == "final_pass_progress":
                ax.set_ylim(-.05, 1.05)
            ax.set_title(title, fontsize=10)
            ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"{runs[0][0]['env_id']} · {len(runs[0][1])} training seed(s) · mean ± sample SD when defined")
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"paired_ppo.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
