"""Paired encoder-domain benchmark. Run with python -m scripts.MPC.phase_study."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from custom_rl.plants.plate import PlatePlant
from custom_rl.plants.phase_simulator import PhaseSimulator
from .phase_control import Model, Estimator, Controller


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


def run(cfg, closed):
    rough = cfg.mode == "roughing"
    b = PlatePlant(
        sensor_points=np.reshape(cfg.points, (4, 2)),
        randomize_y0=False,
        control_ap=rough,
        ap_fixed=cfg.depth,
        randomize_ap=False,
        dynamics_uncertainty_std=cfg.disturbance,
    )
    s = StudyPlant(b, steps=cfg.steps, events=cfg.events, noise=cfg.noise)
    y = s.reset(cfg.seed, y_cutter=cfg.line)
    u = np.array([cfg.rpm * np.pi / 30, cfg.depth])
    if not (b.omega_min <= u[0] <= b.omega_max and max(0.01, b.ap_min) <= u[1] <= b.ap_max):
        raise ValueError("Invalid starting command")
    initial = u.copy()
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
        )
        x = mhe.current
    samples, intervals, estimates = [], [], []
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
                    mpc = Controller(m, mpc.prev, n, getattr(cfg, "block", 1), terminal)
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
        intervals.append(
            [*y.applied, y.peak_m, tm, te, elapsed, residual, *s.energy, *s.phase_energy]
        )
    return dict(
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


def summary(r):
    a, b = r["nodes"], r["intervals"]
    out = {k: v for k, v in r.items() if k not in ("nodes", "intervals", "estimates")}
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
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True, layout="constrained")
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
                axes[2, 1].plot(
                    t[:-1], np.where(b[:, j] > 0, b[:, j] * 1000, np.nan), label=label
                )
            axes[2, 1].legend()
    axes[1, 0].axhline(1, ls="--", color="k")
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
    fig.savefig(path / "operation.png", dpi=160)
    plt.close(fig)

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
    cfg = p.parse_args()
    if (
        min(cfg.count, cfg.horizon, cfg.block, cfg.estimation_horizon, cfg.prediction_substeps)
        < 1
    ):
        p.error("Positive count and horizon required")
    path = cfg.output
    path.mkdir(parents=True, exist_ok=False)
    runs = {}
    report = {"configuration": vars(cfg)}
    for name in ("open", "closed"):
        r = runs[name] = run(cfg, name == "closed")
        np.savez_compressed(
            path / (name + ".npz"),
            nodes=r["nodes"],
            intervals=r["intervals"],
            estimates=r["estimates"],
        )
        report[name] = summary(r)
        (path / "summary.json").write_text(
            json.dumps(report, indent=2, default=str, allow_nan=False)
        )
    valid = all(r["status"] in ("budget", "pass_complete") for r in runs.values())
    same_support = np.isclose(
        runs["open"]["nodes"][-1, 0], runs["closed"]["nodes"][-1, 0], rtol=0, atol=1e-9
    )
    report["comparable_complete_phase_support"] = bool(valid and same_support)
    (path / "summary.json").write_text(json.dumps(report, indent=2, default=str, allow_nan=False))
    figures(runs, path)
    if not valid:
        raise SystemExit("Incomplete run: inspect summary.json")


if __name__ == "__main__":
    main()
