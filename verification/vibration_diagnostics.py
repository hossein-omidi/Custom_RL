"""No-controller free/forced vibration diagnostics for the face-milling plant.

Run from the repository root:
    python -m verification.vibration_diagnostics --outdir results/vibration

The script uses PlatePlant directly (no Gym wrapper, reward, policy, or MPC).
It integrates at accepted RK4 substeps and records endpoint cutting-force diagnostics,
sensor signals, a sampled plate-deflection envelope, modal energy, and Welch spectra.
The forced case is a prescribed constant-speed/constant-depth cutting pass.
The free case sets axial engagement to zero and excites the first retained mode.

This is a plant-response diagnostic, not an experimental validation or a
stability-lobe calculation. Use the same plant parameters as the study when
producing report figures.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, welch

from custom_rl.plants.plate import PlatePlant, rpm_to_omega
from custom_rl.integration.rk4 import integrate


def normalized_action(plant: PlatePlant, omega: float, ap: float) -> np.ndarray:
    """Map prescribed physical [omega, ap] to the plant's normalized action."""
    physical = np.array([omega, ap], dtype=np.float64)
    if plant.control_ap:
        controlled = physical
    else:
        controlled = physical[:1]
    return 2.0 * (controlled - plant._ctrl_low) / (plant._ctrl_high - plant._ctrl_low) - 1.0


def modal_energy(plant: PlatePlant, state: np.ndarray) -> float:
    q = state[0::2]
    v = state[1::2]
    z = np.outer(q, q).reshape(-1)
    return float(0.5 * (np.sum(plant.M_modal * (v * v + (plant.omega_vec * q) ** 2))
                        + z @ plant.membrane_H @ z))


def plate_grid_matrix(plant: PlatePlant, grid_n: int = 25) -> np.ndarray:
    """Precompute transverse mode shapes on a diagnostic spatial grid."""
    xs = np.linspace(0.0, plant.L1, grid_n)
    ys = np.linspace(0.0, plant.L2, grid_n)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return plant.mode_vector(X, Y).reshape(-1, plant.K)


def plate_deflection_max(W_grid: np.ndarray, state: np.ndarray) -> float:
    """Maximum absolute transverse displacement on a precomputed grid [m]."""
    return float(np.max(np.abs(W_grid @ state[0::2])))


def spectrum(x: np.ndarray, fs: float, n_peaks: int = 8):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    nperseg = min(8192, x.size)
    f, pxx = welch(x, fs=fs, window="hann", nperseg=nperseg,
                   noverlap=nperseg // 2, detrend="constant", scaling="density")
    if f.size > 1:
        peak_idx, _ = find_peaks(pxx[1:])
        peak_idx = peak_idx + 1
        peak_idx = peak_idx[np.argsort(pxx[peak_idx])[::-1]][:n_peaks]
        peaks = [{"frequency_hz": float(f[i]), "psd": float(pxx[i])}
                 for i in peak_idx]
    else:
        peaks = []
    return f, pxx, peaks


def run_case(*, name: str, duration: float, dt: float, n_substeps: int, rpm: float, ap: float,
             initial_mode1_m: float, plant_kwargs: dict, max_abs_w_m: float):
    plant_kwargs = dict(plant_kwargs)
    if not plant_kwargs.get("control_ap", True):
        plant_kwargs["ap_fixed"] = float(ap)
        plant_kwargs["randomize_ap"] = False
    plant = PlatePlant(**plant_kwargs)
    omega = float(rpm_to_omega(rpm))
    if not (plant.omega_min <= omega <= plant.omega_max):
        raise ValueError(f"{rpm:g} rpm is outside plant spindle limits.")
    if not (plant.ap_min <= ap <= plant.ap_max):
        raise ValueError(f"{ap:g} mm is outside plant axial-depth limits.")
    if not (0.0 < dt < plant.history_module.min_delay):
        raise ValueError("dt must be positive and strictly below the minimum tooth delay.")

    action = normalized_action(plant, omega, ap)
    W_grid = plate_grid_matrix(plant)
    state, _ = plant.reset(np.random.default_rng(20261223))
    state[0] = float(initial_mode1_m)

    control_dt = dt * int(n_substeps)
    n_steps = int(np.ceil(duration / control_dt))
    rows = []
    t = 0.0
    stop_reason = "duration_reached"

    for _ in range(n_steps):
        plant.begin_step(t, action)
        state = integrate(plant.dynamics, t, state, action, dt, n_steps=n_substeps,
                          history_module=plant.history_module)
        t += control_dt
        plant.end_step(t, action)

        force = plant.force_module.last_force_info
        w_sensor, wd_sensor = plant.modal_to_physical(state, clip=False)
        w_max = plate_deflection_max(W_grid, state)
        row = {
            "time_s": t,
            "sensor0_displacement_m": float(w_sensor[0]),
            "sensor1_displacement_m": float(w_sensor[1]),
            "sensor0_velocity_m_s": float(wd_sensor[0]),
            "sensor1_velocity_m_s": float(wd_sensor[1]),
            "max_abs_plate_displacement_m": w_max,
            "F_cut_x_N": float(force.F_cut_N[0]),
            "F_cut_y_N": float(force.F_cut_N[1]),
            "F_cut_z_N": float(force.F_cut_N[2]),
            "F_total_z_N": float(force.F_total_N[2]),
            "F_modal_accel_mode1_m_s2": float(force.F_modal_N_per_kg[0]),
            "max_chip_mm": float(np.max(force.chip_eff_mm)),
            "n_engaged_teeth": int(np.count_nonzero(force.engagement)),
            "spindle_phase_rad": float(plant._spindle_phase_rad),
            "cutter_x_m": float(force.cutter_xy_m[0]),
            "delay_s": float(force.tau),
            "modal_energy_J": modal_energy(plant, state),
        }
        for k in range(plant.K):
            row[f"eta_{k+1}_m"] = float(state[2 * k])
            row[f"eta_dot_{k+1}_m_s"] = float(state[2 * k + 1])
            row[f"modal_force_accel_{k+1}_m_s2"] = float(force.F_modal_N_per_kg[k])
            row[f"modal_generalized_force_{k+1}_N"] = float(
                plant.M_modal[k] * force.F_modal_N_per_kg[k]
            )
        for tooth in range(plant.N):
            row[f"tooth_{tooth+1}_chip_raw_mm"] = float(force.chip_raw_mm[tooth])
            row[f"tooth_{tooth+1}_chip_mm"] = float(force.chip_eff_mm[tooth])
            row[f"tooth_{tooth+1}_Fz_N"] = float(force.tooth_forces_global_N[tooth, 2])
            row[f"tooth_{tooth+1}_engaged"] = int(force.engagement[tooth])
        rows.append(row)

        if not np.isfinite(state).all():
            stop_reason = "nonfinite_state"
            break
        if w_max >= max_abs_w_m:
            stop_reason = "diagnostic_displacement_limit"
            break

    if not rows:
        raise RuntimeError(f"No samples generated for {name}.")

    return plant, rows, stop_reason


def save_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyse_case(name: str, rows: list[dict], sample_dt: float, rpm: float, plant: PlatePlant):
    t = np.array([r["time_s"] for r in rows])
    w = np.array([r["sensor0_displacement_m"] for r in rows])
    v = np.array([r["sensor0_velocity_m_s"] for r in rows])
    fz = np.array([r["F_total_z_N"] for r in rows])
    e = np.array([r["modal_energy_J"] for r in rows])
    fs = 1.0 / sample_dt

    # Discard the first 20% for the forced steady-response spectrum. Free decay
    # retains the full record because its transient is the signal of interest.
    start = int(0.2 * len(rows)) if name == "forced" else 0
    f_w, p_w, peaks_w = spectrum(w[start:], fs)
    f_f, p_f, peaks_f = spectrum(fz[start:], fs)

    summary = {
        "case": name,
        "samples": len(rows),
        "duration_s": float(t[-1]),
        "sample_rate_hz": fs,
        "sensor0_peak_abs_um": float(np.max(np.abs(w)) * 1e6),
        "sensor0_rms_um": float(np.sqrt(np.mean(w * w)) * 1e6),
        "sensor0_velocity_peak_m_s": float(np.max(np.abs(v))),
        "plate_grid_peak_abs_um": float(max(r["max_abs_plate_displacement_m"] for r in rows) * 1e6),
        "Fz_peak_abs_N": float(np.max(np.abs(fz))),
        "Fz_rms_N": float(np.sqrt(np.mean(fz * fz))),
        "modal_energy_initial_J": float(e[0]),
        "modal_energy_final_J": float(e[-1]),
        "modal_energy_final_over_initial": (float(e[-1] / max(e[0], 1e-300))
                                            if name == "free" else None),
        "natural_frequencies_hz": (plant.omega_vec / (2 * np.pi)).tolist(),
        "sensor_points_m": [list(p) for p in plant.sensor_points],
        "tooth_passing_frequency_hz": float(plant.N * rpm / 60.0),
        "sensor0_displacement_spectral_peaks": peaks_w,
        "Fz_spectral_peaks": peaks_f,
    }
    return summary, (f_w, p_w), (f_f, p_f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("results/vibration_diagnostics"))
    parser.add_argument("--dt", type=float, default=1e-4, help="Physical-time RK4 substep [s].")
    parser.add_argument("--substeps-per-control", type=int, default=10,
                        help="Accepted RK4 substeps per fixed-control/recording interval.")
    parser.add_argument("--rpm", type=float, default=3000.0, help="Fixed spindle speed for forced case (default regression point).")
    parser.add_argument("--operation", choices=("roughing", "finishing"), default="roughing",
                        help="Roughing controls ap; finishing holds ap fixed for the episode.")
    parser.add_argument("--ap", type=float, default=0.05, help="Fixed axial depth for forced case [mm] (default regression point).")
    parser.add_argument("--free-duration", type=float, default=0.30)
    parser.add_argument("--forced-duration", type=float, default=0.15)
    parser.add_argument("--initial-mode1-um", type=float, default=10.0)
    parser.add_argument("--max-abs-w-mm", type=float, default=10.0,
                        help="Diagnostic stop threshold on sampled plate deflection [mm].")
    parser.add_argument("--damping-ratio", type=float, default=0.02)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "randomize_y0": False,
        "y_cutter": 0.20,
        "control_ap": True,
        "ap_min": 0.0,
        "ap_max": 12.0,
        "ae_default": 28.0,
        "feed_per_tooth_mm": 0.20,
        "modal_damping_ratio": args.damping_ratio,
        "initial_eta_std": 0.0,
        "initial_etad_std": 0.0,
        "dynamics_uncertainty_std": 0.0,
        "contact_model": "centre",
        "use_process_damping": False,
    }

    if args.substeps_per_control <= 0:
        raise ValueError("--substeps-per-control must be positive")
    sample_dt = args.dt * args.substeps_per_control
    operation = str(args.operation).lower()
    if operation not in {"roughing", "finishing"}:
        raise ValueError("--operation must be roughing or finishing")
    kwargs["control_ap"] = operation == "roughing"
    if operation == "finishing":
        kwargs["ap_max"] = 2.0
        kwargs["ap_fixed"] = args.ap
        kwargs["randomize_ap"] = False

    summaries = {}
    outputs = {}
    for name, duration, depth, initial_um in (
        ("free", args.free_duration, 0.0, args.initial_mode1_um),
        ("forced", args.forced_duration, args.ap, 0.0),
    ):
        plant, rows, stop_reason = run_case(
            name=name,
            duration=duration,
            dt=args.dt,
            n_substeps=args.substeps_per_control,
            rpm=args.rpm,
            ap=depth,
            initial_mode1_m=initial_um * 1e-6,
            plant_kwargs=kwargs,
            max_abs_w_m=args.max_abs_w_mm * 1e-3,
        )
        csv_path = args.outdir / f"{name}_response.csv"
        save_csv(csv_path, rows)
        summary, spec_w, spec_f = analyse_case(name, rows, sample_dt, args.rpm, plant)
        summary["stop_reason"] = stop_reason
        summary["rpm"] = args.rpm
        summary["ap_mm"] = depth
        summary["operation"] = operation
        summaries[name] = summary
        outputs[name] = (rows, spec_w, spec_f, plant)

    # Time-domain response and force integration diagnostics.
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    for name, (rows, _, _, _) in outputs.items():
        t = np.array([r["time_s"] for r in rows])
        axes[0].plot(t, 1e6 * np.array([r["sensor0_displacement_m"] for r in rows]), label=name)
        axes[1].plot(t, np.array([r["F_total_z_N"] for r in rows]), label=name)
        axes[2].plot(t, np.array([r["max_chip_mm"] for r in rows]), label=name)
        axes[3].semilogy(t, np.maximum(np.array([r["modal_energy_J"] for r in rows]), 1e-30), label=name)
    axes[0].set_ylabel("Sensor 1 displacement [µm]")
    axes[1].set_ylabel("Transverse cutting force Fz [N]")
    axes[2].set_ylabel("Maximum effective chip thickness [mm]")
    axes[3].set_ylabel("Total modal energy [J]")
    axes[3].set_xlabel("Physical time [s]")
    for ax in axes:
        ax.grid(True)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.outdir / "vibration_time_histories.png", dpi=160)
    plt.close(fig)

    # Displacement and force spectra. Free-case force is expected to be zero.
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for name, (_, spec_w, spec_f, _) in outputs.items():
        axes[0].semilogy(spec_w[0], np.maximum(spec_w[1], 1e-30), label=name)
        axes[1].semilogy(spec_f[0], np.maximum(spec_f[1], 1e-30), label=name)
    axes[0].set_ylabel("Displacement PSD [m²/Hz]")
    axes[1].set_ylabel("Fz PSD [N²/Hz]")
    axes[1].set_xlabel("Frequency [Hz]")
    for ax in axes:
        ax.grid(True)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.outdir / "vibration_spectra.png", dpi=160)
    plt.close(fig)

    (args.outdir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))
    print(f"Saved CSV, plots and summary under: {args.outdir}")


if __name__ == "__main__":
    main()
