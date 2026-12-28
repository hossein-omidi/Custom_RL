"""Render saved encoder studies, or reduce independent phase-aligned trials."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import periodogram


def read(path):
    report = json.loads((path / "summary.json").read_text())
    runs = {}
    for name in ("open", "closed"):
        if name not in report:
            continue
        with np.load(path / (name + ".npz"), allow_pickle=False) as archive:
            r = {**report[name], **dict(archive)}
        a, b = r["nodes"], r["intervals"]
        if a.shape != (len(b) + 1, 19) or b.shape[1] != 11:
            raise ValueError("Expected V2 nodes and interval schema")
        if not np.isfinite(a).all() or not np.isfinite(b[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10]]).all():
            raise ValueError("Invalid plant record")
        if not np.all(np.diff(a[:, :2], axis=0) > 0) or np.any(b[:, 7:] < 0):
            raise ValueError("Invalid quadrature or chronology")
        if "estimates" not in r:
            if name == "closed":
                raise ValueError("Missing V2 estimates")
            r["estimates"] = np.full((len(a), 9), np.nan)
        if r["estimates"].shape != (len(a), 9):
            raise ValueError("Misaligned estimates")
        runs[name] = r
    if not runs:
        raise ValueError("No saved trials")
    return report, runs


def save(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def panels(title, labels):
    fig, axes = plt.subplots(
        len(labels), 1, figsize=(10, 2 * len(labels) + 0.6), sharex=True, layout="constrained"
    )
    fig.suptitle(title)
    for ax, label in zip(axes, labels):
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Spindle phase [rad]")
    return fig, axes


def full_steps(a, h):
    matches = np.isclose(a[:, 0], np.arange(len(a)) * h, rtol=0, atol=1e-9)
    if not matches[:-1].all() or (not matches[-1] and not 0 < a[-1, 0] - a[-2, 0] < h):
        raise ValueError("Nonuniform encoder grid")
    return len(a) - 1 - int(not matches[-1])


def diagnostics(path, name, r, events):
    a, b = r["nodes"], r["intervals"]
    if not len(b):
        print(name, "no completed intervals", r["status"])
        return
    t = a[:, 0]
    title = f"{name} | {r['status']} | regeneration {r.get('regeneration',True)}"
    pitch = 2 * np.pi / r.get("teeth", 4)
    n = full_steps(a, pitch / events)
    fig, ax = panels(
        title,
        ["Phase RMS [µm]", "Pitch difference\nRMS [µm]", "Feed travel [mm]", "Swept volume [mm³]"],
    )
    end = np.arange(events, n + 1, events)
    if len(end):

        def window(x):
            return x[: end[-1]].reshape(-1, events).sum(axis=1)

        ax[0].plot(t[end], 1e6 * np.sqrt(window(b[:, 9]) / pitch), ".-")
        # One pitch apart at identical tooth phase, using right endpoint samples.
        z = a[events + 1 : n + 1, 3:7] - a[1 : n + 1 - events, 3:7]
        if len(end) > 1:
            rms = np.sqrt(np.mean(z[: end[-1] - events].reshape(-1, events, 4) ** 2, axis=(1, 2)))
            ax[1].plot(t[end[1:]], 1e6 * rms, ".-")
    for i in range(2):
        if len(end) <= i:
            ax[i].text(
                0.5, 0.5, "Insufficient complete pitches", transform=ax[i].transAxes, ha="center"
            )
    travel = 1000 * (a[0, 2] - a[:, 2])
    ax[2].plot(t, travel)
    ax[3].plot(t, np.r_[0, np.cumsum(np.diff(travel) * b[:, 1] * r["ae"])])
    save(fig, path / f"{name}_growth.png")
    fig, ax = panels(
        title,
        [
            "Nominal MRR [mm³/s]",
            "Cumulative MRR [mm³/s]",
            "Applied depth [mm]",
            "Travel-weighted depth [mm]",
        ],
    )
    dv = np.diff(travel) * b[:, 1] * r["ae"]
    dt = np.diff(a[:, 1])
    ax[0].stairs(dv / dt, t, baseline=None)
    ax[1].plot(t[1:], np.cumsum(dv) / np.cumsum(dt))
    ax[2].stairs(b[:, 1], t, baseline=None)
    distance = travel[1:]
    ax[3].plot(
        t[1:],
        np.divide(
            np.cumsum(dv), r["ae"] * distance, out=np.full(len(b), np.nan), where=distance > 0
        ),
    )
    if r.get("productive_depth_floor_mm") is not None:
        for panel in ax[2:]:
            panel.axhline(
                r["productive_depth_floor_mm"], color="k", ls="--", label="Configured depth floor"
            )
        ax[2].legend()
    save(fig, path / f"{name}_productivity.png")
    if n >= 8 * events:
        # Exclude startup tooth and incomplete terminal pitch.
        w = a[events : end[-1], 3:7] * 1e6
        order, power = periodogram(
            w, fs=events * r.get("teeth", 4), window="hann", axis=0, scaling="density"
        )
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
        for j, ax in enumerate(axes.flat):
            ax.plot(order[1:], power[1:, j])
            ax.axvline(r.get("teeth", 4), ls="--", color="grey", label="Tooth passing")
            ax.set(xlabel="Cycles / spindle revolution", ylabel=f"S{j+1}  µm² / order")
        axes[0, 0].legend()
        fig.suptitle(title + " | Hann order spectrum")
        save(fig, path / f"{name}_orders.png")
    if "cutting" in r:
        c = r["cutting"]
        z = r["teeth"]
        if c.shape != (len(b), 5 + 3 * z) or not np.isfinite(c).all():
            raise ValueError("Invalid force record")
        fig, ax = panels(
            title + " | encoder samples",
            [
                "Force [N]",
                "Delay [ms]",
                "w − delayed w\n[µm]",
                "Engaged inserts",
                "Raw chip [mm]",
                "Effective chip [mm]",
            ],
        )
        for j, label in enumerate("xyz"):
            ax[0].plot(t[:-1], c[:, j], label=label)
        ax[0].legend(ncol=3)
        ax[1].plot(t[:-1], np.where(c[:, 3] > 0, 1000 * c[:, 3], np.nan))
        ax[1].set_ylim(bottom=0)
        if not np.any(c[:, 3] > 0):
            ax[1].text(0.5, 0.5, "No active history", transform=ax[1].transAxes, ha="center")
        ax[2].plot(t[:-1], c[:, 4] * 1000)
        ax[3].plot(t[:-1], c[:, -z:].sum(1), ".")
        for j in range(z):
            for i in range(2):
                ax[4 + i].plot(
                    t[:-1],
                    np.where(c[:, -z + j] > 0, c[:, 5 + i * z + j], np.nan),
                    ".-",
                    ms=2,
                    label=f"T{j+1}",
                )
        ax[4].legend(ncol=z)
        save(fig, path / f"{name}_cutting.png")
    if name != "closed":
        return
    e = r["estimates"]
    mask = e[:, 8] == 1
    fig, ax = panels(
        title,
        ["w error [µm]", "v error [mm/s]", "Decision / budget", "Δ speed [rpm]", "Δ depth [mm]"],
    )
    for i, scale in enumerate((1e6, 1e3)):
        j = 4 * i
        for ref, label in [(3, "Against truth"), (11, "Against measurement")]:
            err = e[:, j : j + 4] - a[:, ref + j : ref + j + 4]
            ax[i].plot(
                t, np.where(mask, np.sqrt(np.mean(err**2, axis=1)) * scale, np.nan), label=label
            )
        if mask.any():
            ax[i].legend()
        else:
            ax[i].text(0.5, 0.5, "No completed MHE updates", transform=ax[i].transAxes, ha="center")
    ax[2].plot(t[:-1], b[:, 5] / np.diff(a[:, 1]))
    ax[2].axhline(1, color="k", ls="--")
    delta = np.diff(np.vstack([r["initial"], b[:, :2]]), axis=0)
    ax[3].plot(t[:-1], delta[:, 0] * 30 / np.pi)
    ax[4].plot(t[:-1], delta[:, 1])
    save(fig, path / "feedback.png")
    if "decisions" in r:
        d = r["decisions"]
        if d.shape != (len(b), 11) or not np.isfinite(d[:, :10]).all():
            raise ValueError("Invalid optimizer diagnostics")
        fig, ax = panels(
            title,
            [
                "NMPC cost",
                "Max horizon slack",
                "MHE cost",
                "Prediction w\nRMSE [µm]",
                "Prediction v\nRMSE [mm/s]",
            ],
        )
        for j, col in enumerate([0, 1, 10]):
            ax[j].plot(t[:-1], d[:, col])
        # A safety stop inside a scheduled interval has no matching prediction.
        upto = len(b) if r["status"] == "pass_complete" else n
        for j, scale in enumerate([1e6, 1e3]):
            i = 4 * j
            err = d[:upto, 2 + i : 6 + i] - a[1 : upto + 1, 3 + i : 7 + i]
            ax[j + 3].plot(t[1 : upto + 1], np.sqrt(np.mean(err**2, axis=1)) * scale)
        save(fig, path / "optimizer.png")
    if "economics" in r:
        econ = r["economics"]
        if econ.shape != (len(b), 6) or not np.isfinite(econ).all():
            raise ValueError("Invalid economic cost diagnostics")
        np.testing.assert_allclose(econ[:, :5].sum(axis=1), r["decisions"][:, 0], atol=1e-9)
        fig, ax = panels(
            title,
            [
                "Predicted horizon\nMRR [mm³/s]",
                "MRR contribution",
                "Vibration contribution",
                "Speed contribution",
                "Move contribution",
                "Slack contribution",
            ],
        )
        for panel, column in zip(ax, (5, 0, 1, 2, 3, 4)):
            panel.plot(t[:-1], econ[:, column])
        save(fig, path / "objective_components.png")


def render(path):
    from .phase_study import figures

    report, runs = read(path)
    figures(runs, path)
    for name, r in runs.items():
        diagnostics(path, name, r, report["configuration"]["events"])
        if "cutting" not in r:
            print("Legacy data: no force or NLP traces for", name)
    gallery(path)


def gallery(path):
    images = sorted(path.glob("*.png"))
    page = path / "index.html"
    links = "".join(
        f'<p><a href="{f}">{f}</a></p>'
        for f in ("summary.json", "ensemble.json", "trial_0000/index.html")
        if (path / f).exists()
    )
    page.write_text(
        '<meta charset="utf-8"><title>Phase study</title><main style="max-width:1100px;margin:auto;font:16px system-ui">'
        + links
        + "".join(
            f'<h2>{p.stem}</h2><a href="{p.name}"><img width="100%" src="{p.name}"></a>'
            for p in images
        )
        + "</main>"
    )
    print("Open", page.resolve().as_uri(), flush=True)


class Moments:
    """Independent trials along a common angular grid. Memory independent of trial count."""

    def __init__(self, n, width):
        self.count = np.zeros(n, dtype=int)
        self.mean = np.zeros((n, width))
        self.m2 = np.zeros_like(self.mean)

    def add(self, x, where=None):
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite ensemble sample")
        i = slice(0, len(x)) if where is None else where
        self.count[i] += 1
        delta = x - self.mean[i]
        self.mean[i] += delta / self.count[i, None]
        self.m2[i] += delta * (x - self.mean[i])

    def result(self):
        n = self.count[:, None]
        return (
            np.where(n > 0, self.mean, np.nan),
            np.sqrt(np.divide(self.m2, n - 1, out=np.full_like(self.mean, np.nan), where=n > 1)),
            self.count,
        )


def scalar_stats(rows):
    if not rows:
        return {}
    out = {}
    for key in (
        "w_rms_m",
        "v_rms_m_s",
        "phase_w_rms_m",
        "phase_v_rms_m_s",
        "peak_m",
        "mean_mrr_mm3_s",
        "nominal_volume_mm3",
        "travel_weighted_depth_mm",
        "min_applied_depth_mm",
        "seconds",
        "mhe_true_w_rmse_m",
        "mhe_true_v_rmse_m_s",
        "over_interval_fraction",
        "speed_tv_rad_s",
        "depth_tv_mm",
    ):
        x = [r[key] for r in rows if key in r]
        if x:
            out[key] = dict(
                n=len(x),
                mean=float(np.mean(x)),
                sd=float(np.std(x, ddof=1)) if len(x) > 1 else None,
            )
    return out


def band(ax, x, mean, sd, label):
    line = ax.plot(x, mean, label=label)[0]
    if np.any(sd > 0):
        ax.fill_between(x, mean - sd, mean + sd, color=line.get_color(), alpha=0.18)


def aggregate(path):
    from collections import Counter

    folders = sorted(p for p in path.glob("trial_*") if p.is_dir())
    if not folders:
        raise ValueError("Missing trial folders")
    stats, records, ids, complete, paired = {}, {}, set(), {}, []
    reference = None
    endpoint = None
    for folder in folders:
        rep, runs = read(folder)
        cfg = rep["configuration"]
        common = {k: v for k, v in cfg.items() if k not in ("seed", "output", "replica")}
        if reference is None:
            reference = common
            names = ("open", "closed") if cfg["loop"] == "paired" else (cfg["loop"],)
            total = cfg["count"]
            teeth = runs[names[0]]["teeth"]
            h = 2 * np.pi / (teeth * cfg["events"])
            for name in names:
                stats[name] = {"sensors": Moments(total + 1, 8), "intervals": Moments(total, 5)}
                if name == "closed":
                    stats[name]["mhe"] = Moments(total + 1, 2)
                complete[name] = []
        if common != reference or set(names) != set(runs) or cfg["seed"] in ids:
            raise ValueError("Mixed configurations, missing loop or duplicate seed")
        ids.add(cfg["seed"])
        if cfg["replica"] in records:
            raise ValueError("Duplicate replica")
        row = records[cfg["replica"]] = {"seed": cfg["seed"]}
        good = {}
        for name, r in runs.items():
            a, b = r["nodes"], r["intervals"]
            if r["teeth"] != teeth or len(b) > total:
                raise ValueError("Inconsistent trial extent")
            n = full_steps(a, h)
            stats[name]["sensors"].add(a[: n + 1, 3:11])
            if any(cfg["noise"]):
                if "measured" not in stats[name]:
                    stats[name]["measured"] = Moments(total + 1, 8)
                stats[name]["measured"].add(a[: n + 1, 11:19])
            x = b[:n]
            stats[name]["intervals"].add(
                np.column_stack(
                    [
                        x[:, 0] * 30 / np.pi,
                        x[:, 1],
                        x[:, 2],
                        np.sqrt(x[:, 9] / h),
                        np.sqrt(x[:, 10] / h),
                    ]
                )
            )
            if name == "closed":
                e = r["estimates"]
                i = np.flatnonzero(e[: n + 1, 8] == 1)
                err = (e[i, :8] - a[i, 3:11]).reshape(-1, 2, 4)
                stats[name]["mhe"].add(np.sqrt(np.mean(err**2, axis=2)), i)
            row[name] = {
                k: rep[name][k]
                for k in ("status", "intervals", "phase_rad", "error", "failure_phase")
            }
            if r["status"] in ("budget", "pass_complete") and len(b):
                if r["status"] == "budget" and n != total:
                    raise ValueError("Short budget run")
                if endpoint is None:
                    endpoint = a[-1, 0]
                if abs(a[-1, 0] - endpoint) > 1e-9:
                    raise ValueError("Mixed completed supports")
                metrics = rep[name].copy()
                metrics["speed_tv_rad_s"], metrics["depth_tv_mm"] = metrics[
                    "total_variation_rad_s_mm"
                ]
                complete[name].append(metrics)
                good[name] = metrics
        if len(good) == 2:
            paired.append(
                {
                    k: v - good["open"][k]
                    for k, v in good["closed"].items()
                    if k in good["open"] and type(v) is float and type(good["open"][k]) is float
                }
            )
    if set(records) != set(range(reference["replicas"])):
        raise ValueError("Missing trial folders")
    summary = {
        "configuration": reference,
        "trials": records,
        "complete_phase_rad": endpoint,
        "status_counts": {
            k: dict(Counter(r[k]["status"] for r in records.values())) for k in names
        },
        "completed_only": {k: scalar_stats(v) for k, v in complete.items()},
        "complete_pairs": len(paired),
        "closed_minus_open": scalar_stats(paired),
    }
    (path / "ensemble.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    phase = np.arange(total + 1) * h
    for name, groups in stats.items():
        arrays = {"phase_rad": phase}
        for key, m in groups.items():
            mean, sd, count = m.result()
            for field, val in zip(("mean", "sd", "n"), (mean, sd, count)):
                arrays[key + "_" + field] = val
        np.savez_compressed(path / f"{name}_statistics.npz", **arrays)
        title = f"{name} | available trials, mean ± sample SD"
        for signal in ("sensors", "measured"):
            if signal not in groups:
                continue
            fig, axes = plt.subplots(4, 2, figsize=(11, 9), sharex=True, layout="constrained")
            fig.suptitle(
                title + " | " + ("clean response" if signal == "sensors" else "measured response")
            )
            for j in range(8):
                ax = axes[j % 4, j // 4]
                scale = 1e6 if j < 4 else 1e3
                band(
                    ax,
                    phase,
                    arrays[signal + "_mean"][:, j] * scale,
                    arrays[signal + "_sd"][:, j] * scale,
                    name,
                )
                ax.set_ylabel(f"S{j%4+1} " + ("µm" if j < 4 else "mm/s"))
            for ax in axes[-1]:
                ax.set_xlabel("Spindle phase [rad]")
            save(fig, path / f"{name}_ensemble_{signal}.png")
        fig, axes = panels(
            title,
            [
                "Speed [rpm]",
                "Depth [mm]",
                "Peak [µm]",
                "Phase RMS [µm]",
                "Phase RMS [mm/s]",
                "Trial count",
            ],
        )
        for j, scale in enumerate([1, 1, 1e6, 1e6, 1e3]):
            mean = arrays["intervals_mean"][:, j] * scale
            sd = arrays["intervals_sd"][:, j] * scale
            axes[j].stairs(mean, phase, baseline=None)
            if np.any(sd > 0):
                axes[j].stairs(
                    mean + sd, phase, baseline=mean - sd, fill=True, alpha=0.18, color="C0"
                )
        axes[-1].step(phase, arrays["sensors_n"], where="post", label="Sensors")
        axes[-1].stairs(
            arrays["intervals_n"], phase, baseline=None, label="Full intervals", ls="--"
        )
        axes[-1].set_ylim(0, len(records) + 0.5)
        axes[-1].yaxis.get_major_locator().set_params(integer=True)
        axes[-1].legend()
        save(fig, path / f"{name}_ensemble_response.png")
        if name == "closed":
            fig, axes = panels(title, ["MHE w RMSE [µm]", "MHE v RMSE [mm/s]", "MHE count"])
            for j, scale in enumerate([1e6, 1e3]):
                band(
                    axes[j],
                    phase,
                    arrays["mhe_mean"][:, j] * scale,
                    arrays["mhe_sd"][:, j] * scale,
                    name,
                )
            axes[-1].step(phase, arrays["mhe_n"], where="post")
            axes[-1].set_ylim(0, len(records) + 0.5)
            axes[-1].yaxis.get_major_locator().set_params(integer=True)
            save(fig, path / "ensemble_mhe.png")
    gallery(path)


def compare_regeneration(path, baseline):
    """Compare two open-loop trials with only the regenerative term switched."""
    rep, on = read(path)
    ref, off = read(baseline)
    a, b = on["open"], off["open"]

    def design(d):
        return {
            k: v for k, v in d["configuration"].items() if k not in ("output", "no_regeneration")
        }

    if not a["regeneration"] or b["regeneration"] or design(rep) != design(ref):
        raise ValueError("Expected matched open-loop feedback-on and feedback-off records")
    events = rep["configuration"]["events"]
    h = 2 * np.pi / (events * a["teeth"])
    n = min(full_steps(r["nodes"], h) for r in (a, b))
    if n < events:
        raise ValueError("Need at least one shared complete pitch")
    np.testing.assert_allclose(a["intervals"][:n, :2], b["intervals"][:n, :2])
    fig, ax = panels(
        "Open loop | common complete intervals",
        ["S1 w [µm]", "Interval peak [µm]", "Pitch RMS [µm]", "Axial load [N]"],
    )
    for r, label in [(a, "Regeneration on"), (b, "Regeneration off")]:
        t = r["nodes"][: n + 1, 0]
        ax[0].plot(t, r["nodes"][: n + 1, 3] * 1e6, label=label)
        ax[1].stairs(r["intervals"][:n, 2] * 1e6, t, baseline=None)
        stop = n // events * events
        energy = r["intervals"][:stop, 9].reshape(-1, events).sum(1)
        ax[2].plot(t[events::events], 1e6 * np.sqrt(energy / (events * h)), ".-")
        ax[3].plot(t[:-1], r["cutting"][:n, 2])
    ax[0].legend()
    save(fig, path / "regeneration_comparison.png")
    gallery(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--baseline", type=Path, help="Matching open loop with regeneration disabled"
    )
    args = parser.parse_args()
    path = args.folder.resolve()
    if args.baseline:
        compare_regeneration(path, args.baseline)
    elif (path / "summary.json").exists():
        render(path)
    else:
        aggregate(path)
