"""Paired encoder-domain benchmark. Run with python -m scripts.MPC.phase_study."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from custom_rl.plants.plate import PlatePlant
from custom_rl.plants.phase_simulator import PhaseSimulator
from .phase_control import Model, Estimator, Controller, EconomicSettings


class StudyPlant(PhaseSimulator):
    """Integrate true four-location mean squares at every accepted RK node."""

    def power(self):
        w, v = self.plant.modal_to_physical(self.x)
        return np.array([w @ w, v @ v]) / 4

    def _segment(self, *args):
        t, phase, start = self.seconds, self.theta, self.power()
        super()._segment(*args)
        mean = (start + self.power()) / 2
        self.energy += (self.seconds - t) * mean
        self.phase_energy += (self.theta - phase) * mean


def settings_from_config(cfg):
    return EconomicSettings.for_mode(
        cfg.mode == "roughing",
        **{k: getattr(cfg, k, None) for k in EconomicSettings.__dataclass_fields__},
    )


def run(cfg, closed):
    rough = cfg.mode == "roughing"
    initial_sd = getattr(cfg, "initial_std", (0.0, 0.0))
    scales = np.r_[initial_sd, cfg.disturbance, cfg.noise]
    if not np.all(np.isfinite(scales) & (scales >= 0)):
        raise ValueError("Invalid standard deviation")
    regen = not getattr(cfg, "no_regeneration", False)
    if closed and not regen:
        raise ValueError("Use regeneration for closed-loop runs")
    b = PlatePlant(
        initial_eta_std=initial_sd[0],
        initial_etad_std=initial_sd[1],
        sensor_points=np.reshape(cfg.points, (4, 2)),
        randomize_y0=False,
        control_ap=rough,
        ap_fixed=cfg.depth,
        randomize_ap=False,
        dynamics_uncertainty_std=cfg.disturbance,
    )
    settings = settings_from_config(cfg)
    depth_range = settings.bounds(b, cfg.depth)
    # A standalone open-loop baseline may intentionally use a depth outside
    # the controller's productive range. Paired runs share operational limits.
    enforce = (closed or not rough or getattr(cfg, "loop", None) == "paired"
               or getattr(cfg, "min_depth", None) is not None
               or getattr(cfg, "max_depth", None) is not None)
    s = StudyPlant(b, steps=cfg.steps, events=cfg.events, noise=cfg.noise,
                   regeneration=regen, depth_bounds=depth_range if enforce else None)
    y = s.reset(cfg.seed, y_cutter=cfg.line)
    u = np.array([cfg.rpm * np.pi / 30, cfg.depth])
    if not (b.omega_min <= u[0] <= b.omega_max and 0 < u[1] and b.ap_min <= u[1] <= b.ap_max):
        raise ValueError("Invalid starting command")
    initial = u.copy()
    if enforce and not depth_range[0] <= cfg.depth <= depth_range[1]:
        raise ValueError("Start roughing within --min-depth and --max-depth")
    m = None
    if closed and not y.reason:
        m = Model(s, substeps=getattr(cfg, "prediction_substeps", 2))
        mhe = Estimator(m, y, getattr(cfg, "estimation_horizon", 8))
        mpc = Controller(
            m,
            u,
            min(cfg.horizon, m.last + 1),
            getattr(cfg, "block", 1),
            cfg.horizon >= m.last + 1,
            settings,
        )
        x = mhe.current
    samples, intervals, estimates = [], [], []
    cutting, decisions, economics = [], [], []
    failed_decision_s = None
    failure_phase = None
    status = "budget"
    error = None
    for k in range(cfg.count + 1):
        # True outputs are confined to evaluation.
        clean = np.concatenate(b.modal_to_physical(s.x))
        samples.append(np.r_[y.theta, y.seconds, y.xy_m[0], clean, y.y])
        estimates.append(np.r_[np.full(8, np.nan), 0.0])
        if y.reason:
            status = y.reason
            break
        if k == cfg.count:
            break
        elapsed = tm = te = 0.0
        residual = np.nan
        if closed:
            t0 = perf_counter()
            try:
                if k:
                    x, te = mhe.update(y)
                    mpc.prev = np.asarray(y.applied)
                estimate = np.asarray(m.observe(x)).ravel()
                estimates[-1] = np.r_[estimate, float(te > 0)]
                if te:
                    residual = np.sqrt(np.mean((estimate[:4] - y.y[:4]) ** 2))
                remaining = m.last - k + 1
                n = min(cfg.horizon, remaining)
                terminal = remaining <= cfg.horizon
                if n != mpc.n or terminal != mpc.terminal:
                    mpc = Controller(m, mpc.prev, n, getattr(cfg, "block", 1), terminal, settings)
                u, tm = mpc.command(k, x)
            except (RuntimeError, FloatingPointError) as exc:
                failed_decision_s = perf_counter() - t0
                failure_phase = y.theta
                status, error = "solver_failure", str(exc)
                break
            elapsed = perf_counter() - t0
        s.energy = np.zeros(2)
        s.phase_energy = np.zeros(2)
        try:
            y = s.advance(*u) if rough else s.advance(u[0])
        except (RuntimeError, ArithmeticError, ValueError) as exc:
            # Retain all complete records. A failed partial interval is
            # explicitly excluded from performance integrals.
            status, error = "numerical_failure", str(exc)
            failure_phase = s.theta
            break
        np.testing.assert_allclose(y.applied, u, rtol=1e-10, atol=1e-12)
        f = s.event_force
        cutting.append(
            np.r_[
                f.F_total_N, f.tau, -f.delta_rel_mm[2], f.chip_raw_mm, f.chip_eff_mm, f.engagement
            ]
        )
        if closed:
            decisions.append(np.r_[mpc.diagnostics, mhe.objective if te else np.nan])
            economics.append(mpc.economics.copy())
        intervals.append(
            [*y.applied, y.peak_m, tm, te, elapsed, residual, *s.energy, *s.phase_energy]
        )
    return dict(
        economic_settings=vars(settings) if closed else None,
        plant_settings=dict(
            length_m=b.L1, width_m=b.L2, thickness_m=b.h,
            feed_per_tooth_mm=b.feed_per_tooth_mm, radial_width_mm=b.ae_default,
            speed_bounds_rad_s=[b.omega_min, b.omega_max],
            physical_depth_bounds_mm=[b.ap_min, b.ap_max],
            enforced_depth_bounds_mm=s.depth_bounds,
            sensor_points_m=np.asarray(b.sensor_points).tolist(),
            cutter_line_m=b.y_cutter,
            pass_travel_m=b._pass_length_m,
            pass_phase_rad=s.end,
            pass_events=s.event_count,
            event_width_rad=s.event_width,
            plant_modal_frequencies_hz=(b.omega_vec / (2 * np.pi)).tolist(),
        ),
        productive_depth_floor_mm=depth_range[0],
        productive_depth_cap_mm=depth_range[1],
        teeth=int(b.N),
        regeneration=regen,
        cutting=np.array(cutting).reshape(-1, 5 + 3 * b.N),
        decisions=np.array(decisions).reshape(-1, 11),
        economics=np.array(economics).reshape(-1, 6),
        nodes=np.array(samples),
        intervals=np.array(intervals).reshape(-1, 11),
        estimates=np.array(estimates),
        failed_decision_s=failed_decision_s,
        failure_phase=failure_phase,
        initial=initial.tolist(),
        status=status,
        error=error,
        limit=b.w_limit,
        ae=b.ae_default,
        modes=m.sel.tolist() if m is not None else [],
        retained_hz=(b.omega_vec[m.sel] / (2 * np.pi)).tolist() if m is not None else [],
        delay_error=m.delay_error if m is not None else None,
    )


ARRAYS = ("nodes", "intervals", "estimates", "cutting", "decisions", "economics")


def summary(r):
    a, b = r["nodes"], r["intervals"]
    out = {k: v for k, v in r.items() if k not in ARRAYS}
    out.update(intervals=len(b), seconds=float(a[-1, 1]), phase_rad=float(a[-1, 0]))
    if not len(b):
        return out
    if len(a) != len(b) + 1:
        raise ValueError("Inconsistent interval record")
    dt = np.diff(a[:, 1])
    if not (np.all(dt > 0) and np.all(np.diff(a[:, 0]) > 0)):
        raise ValueError("Nonmonotone record")
    for name in ("w_rms_m", "v_rms_m_s"):
        col = 7 if name.startswith("w") else 8
        out[name] = float(np.sqrt(b[:, col].sum() / dt.sum()))
    out["phase_w_rms_m"] = float(np.sqrt(b[:, 9].sum() / np.diff(a[:, 0]).sum()))
    out["phase_v_rms_m_s"] = float(np.sqrt(b[:, 10].sum() / np.diff(a[:, 0]).sum()))
    out["peak_m"] = float(max(b[:, 2].max(), np.max(abs(a[0, 3:7]))))
    out["nominal_volume_mm3"] = float(-1000 * r["ae"] * (np.diff(a[:, 2]) @ b[:, 1]))
    out["mean_mrr_mm3_s"] = out["nominal_volume_mm3"] / dt.sum()
    travel_mm = -1000 * np.diff(a[:, 2])
    if travel_mm.sum() > 0:
        out["travel_weighted_depth_mm"] = float(travel_mm @ b[:, 1] / travel_mm.sum())
    floor = r.get("productive_depth_floor_mm")
    if floor is not None:
        out["min_applied_depth_mm"] = float(b[:, 1].min())
        out["nominal_depth_floor_met"] = bool(np.all(b[:, 1] >= floor - 1e-9))
        out["nominal_productive_pass_complete"] = bool(
            r["status"] == "pass_complete" and out["nominal_depth_floor_met"]
        )
    out["total_variation_rad_s_mm"] = (
        np.abs(np.diff(np.vstack([r["initial"], b[:, :2]]), axis=0)).sum(0).tolist()
    )
    if r["modes"]:
        out["mhe_updates"] = int((b[:, 4] > 0).sum())
        out["decision_p95_s"] = float(np.percentile(b[:, 5], 95))
        out["over_interval_fraction"] = float(np.mean(b[:, 5] > dt))
        valid = r["estimates"][:, 8].astype(bool)
        if valid.any():
            e = r["estimates"][valid, :8] - a[valid, 3:11]
            out["mhe_true_w_rmse_m"] = float(np.sqrt(np.mean(e[:, :4] ** 2)))
            out["mhe_true_v_rmse_m_s"] = float(np.sqrt(np.mean(e[:, 4:] ** 2)))
    return out


def figures(runs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True, layout="constrained")
    for name, r in runs.items():
        a, b = r["nodes"], r["intervals"]
        for j in range(8):
            ax = axes[j % 4, j // 4]
            ax.plot(a[:, 0], a[:, 3 + j] * (1e6 if j < 4 else 1), label=name, lw=1.2)
            ax.set_ylabel(f"S{j%4+1} " + ("w [µm]" if j < 4 else "v [m/s]"))
    fig.suptitle(" | ".join(f"{name}: {r['status']}" for name, r in runs.items()))
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("Spindle phase [rad]")
    fig.savefig(path / "sensors.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(
        3 if "closed" in runs else 2, 2, figsize=(12, 8), sharex=True, layout="constrained"
    )
    for name, r in runs.items():
        a, b = r["nodes"], r["intervals"]
        if not len(b):
            continue
        t = a[:, 0]
        for ax, val in zip(
            axes.flat,
            [b[:, 0] * 30 / np.pi, b[:, 1], b[:, 2] / r["limit"], np.diff(a[:, 1]) * 1000],
        ):
            ax.stairs(val, t, baseline=None, label=name)
        if r["modes"]:
            axes[2, 0].plot(t[:-1], b[:, 6] * 1e6)
            for j, label in [(3, "NMPC"), (4, "MHE"), (5, "Decision")]:
                axes[2, 1].plot(t[:-1], np.where(b[:, j] > 0, b[:, j] * 1000, np.nan), label=label)
            axes[2, 1].legend()
    axes[1, 0].axhline(1, ls="--", color="k")
    if axes[0, 0].has_data():
        axes[0, 0].legend()
    for ax, label in zip(
        axes.flat,
        [
            "Spindle [rpm]",
            "Depth [mm]",
            "Interval peak / limit",
            "Interval [ms]",
            "MHE sensor residual RMS [µm]",
            "Wall time [ms]",
        ],
    ):
        ax.set_ylabel(label)
    for ax in axes[-1]:
        ax.set_xlabel("Spindle phase [rad]")
    fig.suptitle(" | ".join(f"{name}: {r['status']}" for name, r in runs.items()))
    fig.savefig(path / "operation.png", dpi=160)
    plt.close(fig)

    if "closed" not in runs:
        return
    r = runs["closed"]
    a, e = r["nodes"], r["estimates"]
    mask = e[:, 8] > 0
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True, layout="constrained")
    for j in range(8):
        ax = axes[j % 4, j // 4]
        scale = 1e6 if j < 4 else 1.0
        ax.plot(a[:, 0], a[:, 3 + j] * scale, label="clean")
        ax.plot(a[:, 0], a[:, 11 + j] * scale, label="measured", alpha=0.55)
        ax.plot(a[:, 0], np.where(mask, e[:, j] * scale, np.nan), label="MHE", ls="--")
        ax.set_ylabel(f"S{j%4+1} " + ("w [µm]" if j < 4 else "v [m/s]"))
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("Spindle phase [rad]")
    fig.savefig(path / "estimation.png", dpi=160)
    plt.close(fig)


def trial_seed(root, index):
    """Stable when extending a campaign. Replica zero replays the single trial."""
    if index == 0:
        return root
    stream = np.random.SeedSequence(root, spawn_key=(index,))
    return int.from_bytes(stream.generate_state(4).astype("<u4").tobytes(), "little")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["roughing", "finishing"])
    p.add_argument("output", type=Path)
    p.add_argument("--points", type=float, nargs=8, required=True)
    for key, default in dict(
        seed=42,
        steps=400,
        events=40,
        count=85,
        horizon=8,
        block=1,
        estimation_horizon=8,
        prediction_substeps=2,
        rpm=2000.0,
        depth=0.1,
        line=0.2,
        disturbance=0.0,
    ).items():
        p.add_argument("--" + key, type=type(default), default=default)
    p.add_argument("--noise", type=float, nargs=2, default=[0.0, 0.0])
    p.add_argument("--loop", choices=["open", "closed", "paired"], default="paired")
    p.add_argument("--initial-std", type=float, nargs=2, default=[0.0, 0.0])
    p.add_argument("--no-regeneration", action="store_true", help="Open-loop ablation only")
    p.add_argument("--replicas", type=int, default=1)
    tunings = p.add_argument_group("Economic NMPC overrides (mode-specific defaults)")
    for field in EconomicSettings.__dataclass_fields__:
        tunings.add_argument("--" + field.replace("_", "-"), type=float, default=None)
    cfg = p.parse_args()
    if cfg.mode == "finishing" and (cfg.min_depth is not None or cfg.max_depth is not None):
        p.error("Finishing depth is fixed by --depth")
    try:
        settings = settings_from_config(cfg)
    except ValueError as exc:
        p.error(str(exc))
    if cfg.loop != "open" and cfg.mode == "roughing":
        floor = settings.min_depth
        if cfg.depth < floor or (cfg.max_depth is not None and cfg.depth > cfg.max_depth):
            p.error("Initial depth must be within the roughing depth range")
    if cfg.no_regeneration and cfg.loop != "open":
        p.error("--no-regeneration requires --loop open")
    if cfg.replicas < 1 or cfg.seed < 0:
        p.error("Use a nonnegative seed and positive replica count")
    if cfg.replicas > 1 and not any([*cfg.noise, *cfg.initial_std, cfg.disturbance]):
        p.error("Monte Carlo requires a nonzero uncertainty source")
    if min(cfg.count, cfg.horizon, cfg.block, cfg.estimation_horizon, cfg.prediction_substeps) < 1:
        p.error("Positive count and horizon required")
    from .phase_report import render

    path = cfg.output.resolve()
    path.mkdir(parents=True, exist_ok=False)
    print("Results directory", path, flush=True)
    valid = True
    for i in range(cfg.replicas):
        trial = argparse.Namespace(**vars(cfg))
        trial.root_seed, trial.replica = cfg.seed, i
        trial.seed = trial_seed(cfg.seed, i)
        if cfg.replicas > 1:
            trial.output = path / f"trial_{i:04d}"
            trial.output.mkdir()
        print("Trial", i, "seed", trial.seed, flush=True)
        report = {"configuration": vars(trial)}
        names = ("open", "closed") if cfg.loop == "paired" else (cfg.loop,)
        for name in names:
            folder = trial.output
            print("Running", name, folder.resolve(), flush=True)
            r = run(trial, name == "closed")
            np.savez_compressed(folder / (name + ".npz"), **{k: r[k] for k in ARRAYS})
            report[name] = summary(r)
            valid &= r["status"] in ("budget", "pass_complete")
            if "open" in report and "closed" in report:
                a, b = report["open"], report["closed"]
                report["comparable_complete_phase_support"] = bool(
                    all(z["status"] in ("budget", "pass_complete") for z in (a, b))
                    and np.isclose(a["phase_rad"], b["phase_rad"], rtol=0, atol=1e-9)
                )
            (folder / "summary.json").write_text(
                json.dumps(report, indent=2, default=str, allow_nan=False)
            )
            print(name, r["status"], r["error"] or "", flush=True)
            if i == 0:
                render(folder)
    if cfg.replicas > 1:
        from .phase_report import aggregate

        aggregate(path)
    if not valid:
        raise SystemExit("Incomplete trial(s): inspect saved summaries")


if __name__ == "__main__":
    main()
