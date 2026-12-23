#!/usr/bin/env python3
"""Deterministic, physical-time open-loop tests of the registered milling plant.

No policy, optimizer, reward, stability map, or lobe computation.
Run from the repository root: python -m verification.open_loop_response_suite --help
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

from custom_rl.envs.registration import (
    gym_make_plate, DEFAULT_ENV_DT, DEFAULT_ENV_N_SUBSTEPS,
    DEFAULT_ENV_Y_CUTTER, DEFAULT_ENV_MODAL_DAMPING_RATIO,
)
from custom_rl.plants.plate import rpm_to_omega
from custom_rl.integration.rk4 import rk4_step
from custom_rl.eval.open_loop_diagnostics import force_snapshot, trailing_rms
from scripts.plot_chatter_spectrum import welch_displacement

PROFILES = ("free", "low-load", "chatter", "reference", "constant", "speed-step",
            "speed-sine", "depth-step", "depth-sine", "combined")
DEPTH_PROFILES = ("depth-step", "depth-sine", "combined")


def integer_ratio(a, b, name):
    if not np.isfinite([a, b]).all() or min(a, b) <= 0:
        raise ValueError(f"{name}: positive finite values required")
    n = round(a/b)
    if n < 1 or not np.isclose(a/b, n, rtol=0, atol=1e-8):
        raise ValueError(f"{name} must be an integer multiple")
    return n


def command(name, t, a):
    """Prescribed commands, sampled only on the fixed command clock."""
    rpm, ap = a.rpm, a.ap
    if name == "free":
        return rpm, 0.0
    if name == "low-load":
        return a.low_rpm, a.low_ap
    if name == "chatter":
        return a.chatter_rpm, a.chatter_ap
    if name == "reference":
        return a.reference_rpm, a.reference_ap
    weight = 0.5*(1-np.cos(2*np.pi*a.modulation_hz*t))
    if name in ("speed-step", "combined") and round(t/a.command_dt) >= round(a.step_time/a.command_dt):
        rpm = a.step_rpm
    if name == "speed-sine":
        rpm += (a.step_rpm-rpm)*weight
    if name == "depth-step" and round(t/a.command_dt) >= round(a.step_time/a.command_dt):
        ap = a.step_ap
    if name in ("depth-sine", "combined"):
        ap += (a.step_ap-ap)*weight
    return rpm, ap


def schedule(name, a, dt):
    if name in DEPTH_PROFILES and a.operation == "finishing":
        raise ValueError("Finishing has fixed depth; choose a speed-only profile")
    sub = integer_ratio(a.command_dt, dt, "command_dt / dt")
    n = integer_ratio(a.duration, a.command_dt, "duration / command_dt")
    if name in ("speed-step", "depth-step", "combined"):
        integer_ratio(a.step_time, a.command_dt, "step_time / command_dt")
        if a.step_time >= a.duration:
            raise ValueError("Step must occur before horizon")
    if not np.isfinite(a.modulation_hz) or a.modulation_hz <= 0:
        raise ValueError("Positive modulation frequency required")
    return np.array([command(name, j*a.command_dt, a) for j in range(n)]), sub


def make_env(a, dt, sub, ap):
    env_id = "CustomODEPlate-v0" if a.operation == "roughing" else "CustomODEPlateFinish-v0"
    kwargs = dict(dt=dt, n_substeps=sub, randomize_y0=False, y_cutter=a.y,
                  initial_eta_std=0.0, initial_etad_std=0.0,
                  dynamics_uncertainty_std=0.0, process_noise_std=0.0,
                  obs_noise_std=0.0, modal_damping_ratio=a.damping,
                  contact_model=a.contact_model)
    # Read actual registered geometry before converting an absolute start.
    env = gym_make_plate(env_id, **kwargs)
    if a.x_start is not None:
        p = env.unwrapped.plant
        if not p.x_pass_end_m < a.x_start <= p.L1:
            env.close()
            raise ValueError("x-start must be inside the milling pass")
        kwargs["x0_cutter"] = p.L1-a.x_start
        env.close()
        env = gym_make_plate(env_id, **kwargs)
    p = env.unwrapped.plant
    if not 0 <= a.y <= p.L2:
        env.close()
        raise ValueError("Milling y must be within the plate")
    if not p.ap_min <= ap <= p.ap_max:
        env.close()
        raise ValueError(f"Depth {ap} outside registered [{p.ap_min}, {p.ap_max}] mm")
    env.reset(seed=a.seed, options={"ap": float(ap)})
    return env


def action_for(p, rpm, ap):
    if not np.isfinite([rpm, ap]).all() or not p.ap_min <= ap <= p.ap_max:
        raise ValueError(f"Invalid process command: {rpm} rpm, {ap} mm")
    if not p.control_ap and not np.isclose(ap, p._episode_ap, rtol=0, atol=1e-12):
        raise ValueError("Depth command cannot change in finishing")
    phys = np.array([float(rpm_to_omega(rpm)), ap] if p.control_ap else [float(rpm_to_omega(rpm))])
    lo, hi = p._ctrl_low, p._ctrl_high
    if np.any(phys < lo-1e-12) or np.any(phys > hi+1e-12):
        raise ValueError(f"Command outside registered action bounds: {phys}")
    u = np.clip(2*(phys-lo)/(hi-lo)-1, -1, 1)
    if not np.allclose(p._scale_action(u)[:2], [float(rpm_to_omega(rpm)), ap], rtol=0, atol=1e-10):
        raise RuntimeError("Normalized action does not reproduce requested physical action")
    return u


def energy(p, x):
    q, v = x[::2], x[1::2]
    z = np.outer(q, q).ravel()
    return 0.5*(np.sum(p.M_modal*(v*v+(p.omega_vec*q)**2))+z@p.membrane_H@z)


def disable_regeneration(p):
    """Diagnostic counterfactual only: keep same force law, remove delayed chip term."""
    original = p.force_module.compute_face_milling_force
    def without_regen(*args, **kwargs):
        kwargs["delay_available"] = False
        return original(*args, **kwargs)
    p.force_module.compute_face_milling_force = without_regen


def run(name, a, *, dt=None, perturbation=0.0, regeneration=True):
    dt = a.dt if dt is None else dt
    commands, sub = schedule(name, a, dt)
    env = make_env(a, dt, sub, commands[0, 1])
    p = env.unwrapped.plant
    try:
        if dt >= p.force_module.min_delay:
            raise ValueError("RK4 step must be below minimum tooth delay")
        if not 1 <= a.mode <= p.K:
            raise ValueError("Initial perturbation mode outside retained modes")
        # Validate full schedule before simulating even if an early stop occurs.
        actions = [action_for(p, *c) for c in commands]
        x = env.unwrapped._state.copy()
        x[2*(a.mode-1)] += (a.free_amplitude if name == "free" else 0)+perturbation
        if not np.isfinite(x).all():
            raise ValueError("Invalid initial condition")
        if not regeneration:
            disable_regeneration(p)
        rows, states, sensors, velocities = [], [], [], []
        fm = p.force_module

        def record(t, state, command_start, initial=False):
            row = force_snapshot(p, t, initial=initial)
            w, v = p.modal_to_physical(state)
            row.update(t_s=t, command_start_s=command_start,
                       modal_energy_J=float(energy(p, state)),
                       regeneration_enabled=regeneration)
            for i, (wi, vi) in enumerate(zip(w, v), 1):
                row[f"sensor{i}_w_m"], row[f"sensor{i}_v_m_s"] = wi, vi
            for i, (qi, vi) in enumerate(zip(state[::2], state[1::2]), 1):
                row[f"mode{i}_q_m"], row[f"mode{i}_v_m_s"] = qi, vi
            rows.append(row)
            states.append(state.copy())
            sensors.append(w)
            velocities.append(v)

        p.begin_step(0.0, actions[0])
        fm.last_force_info = fm.force_at(0.0, x, p._scale_action(actions[0]))[1]
        record(0.0, x, 0.0, initial=True)
        if np.max(np.abs(sensors[0])) > p.w_limit:
            raise ValueError("Initial condition exceeds sensor displacement limit")
        reason = "horizon"
        for k in range(len(commands)*sub):
            j = k//sub
            t, end = k*dt, (k+1)*dt
            u = actions[j]
            p.begin_step(t, u)
            x = rk4_step(p.dynamics, t, x, u, dt, history_module=p.history_module)
            p.end_step(end, u)
            record(end, x, j*a.command_dt)
            done, _, info = p.termination(end, x)
            if done:
                reason = info["termination_reason"]
                break
        return dict(rows=rows, t=np.array([r["t_s"] for r in rows]), x=np.array(states),
                    w=np.array(sensors), v=np.array(velocities), plant=p, dt=dt,
                    reason=reason, commands=commands, sub=sub)
    finally:
        env.close()


def series(r, key):
    return np.array([row[key] for row in r["rows"]])


def paired_metrics(base, paired):
    n = min(len(base["t"]), len(paired["t"]))
    if not np.allclose(base["t"][:n], paired["t"][:n], rtol=0, atol=1e-12):
        raise RuntimeError("Perturbation trajectories are not time-aligned")
    d = paired["x"][:n]-base["x"][:n]
    d[:, 1::2] /= base["plant"].omega_vec
    e = np.linalg.norm(d, axis=1)
    t = base["t"][:n]
    # Exclude startup from scoring; still plot and export the complete difference.
    available = series(base, "delay_available")[:n]
    mask = available if np.any(available) else np.ones(n, dtype=bool)
    z, tz = e[mask], t[mask]
    m = len(z)//5
    out = {"common_end_s": float(t[-1]), "paired_stop": paired["reason"],
           "growth_start_s": float(tz[0]), "growth_ratio": None, "growth_rate_per_s": None}
    if m >= 5:
        early, late = (np.linalg.norm(s)/np.sqrt(m) for s in (z[:m], z[-m:]))
        out.update(early_rms_m=float(early), late_rms_m=float(late))
        # Explicit resolution floor for the reported ratio, not for the trace.
        if min(early, late) > 1e-15:
            out["growth_ratio"] = float(late/early)
            out["growth_rate_per_s"] = float(np.log(late/early)/(tz[-m:].mean()-tz[:m].mean()))
    return t, e, out


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def decorate(axes):
    for ax in np.ravel(axes):
        ax.grid(alpha=.22)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="best", fontsize=8)


def plot_response(r, out, title, a, pair=None, ablation=None):
    t, w, p = r["t"], r["w"]*1e6, r["plant"]
    fig, ax = plt.subplots(6, 1, figsize=(10, 14), sharex=True)
    for i in range(w.shape[1]):
        color = f"C{i%10}"
        ax[0].plot(t, w[:, i], lw=.8, color=color, label=f"Sensor {i+1}")
        ax[1].plot(t, trailing_rms(w[:, i], round(a.rms_window/r["dt"])), color=color, label=f"Sensor {i+1}")
        if ablation is not None:
            ax[1].plot(ablation["t"], trailing_rms(ablation["w"][:, i]*1e6,
                       round(a.rms_window/r["dt"])), "--", color=color, label=f"Sensor {i+1}, no regen.")
        ax[2].plot(t, r["v"][:, i], color=color, lw=.8, label=f"Sensor {i+1}")
    if np.max(np.abs(w)) > .2*p.w_limit*1e6:
        ax[0].axhline(p.w_limit*1e6, color="grey", ls=":", label="Sensor limit")
        ax[0].axhline(-p.w_limit*1e6, color="grey", ls=":")
    ax[0].set_ylabel("Displacement [µm]")
    ax[1].set_ylabel(f"{a.rms_window*1000:g} ms RMS [µm]")
    ax[2].set_ylabel("Velocity [m/s]")
    for i in range(p.K):
        ax[3].plot(t, r["x"][:, 2*i]*1e6, lw=.8, label=f"Mode {i+1}")
    ax[3].set_ylabel("Modal q [µm]")
    ax[4].step(t, series(r, "omega_rpm"), where="pre", color="tab:blue")
    ax[4].set_ylabel("Speed [rpm]", color="tab:blue")
    twin = ax[4].twinx()
    twin.step(t, series(r, "ap_mm"), where="pre", color="tab:orange", ls="--")
    twin.set_ylabel("Depth [mm]", color="tab:orange")
    for axis in "xyz":
        ax[5].plot(t, series(r, f"F{axis}_total_N"), label=f"F{axis}", lw=.9)
    ax[5].set(xlabel="Time [s]", ylabel="Force [N]")
    decorate(ax)
    fig.suptitle(f"{title} | {r['reason'].replace('_', ' ')}")
    save_plot(fig, out/"response.png")

    fig, ax = plt.subplots(6, 1, figsize=(10, 14), sharex=True)
    ax[0].plot(t, series(r, "tau_s")*1e3, label="One-pitch delay (available)")
    ax[0].plot(t, series(r, "tau_instantaneous_s")*1e3, "--", label="60/(N rpm)")
    ax[0].set_ylabel("Delay [ms]")
    ax[1].plot(t, series(r, "phase_residual_rad"), label="Phase residual")
    ax[1].set_ylabel("Phase error [rad]")
    for j in range(1, p.N+1):
        ax[2].plot(t, series(r, f"tooth{j}_h_raw_mm"), lw=.8, label=f"Tooth {j} raw")
        ax[3].plot(t, series(r, f"tooth{j}_dh_regen_mm"), lw=.8, label=f"Tooth {j}")
        ax[4].plot(t, series(r, f"tooth{j}_Fz_N"), lw=.8, label=f"Tooth {j}")
    ax[2].axhline(0, color="grey", lw=.6)
    ax[2].set_ylabel("Raw chip [mm]")
    ax[3].set_ylabel("Regenerative chip [mm]")
    ax[4].set_ylabel("Tooth axial force [N]")
    ax[5].step(t, series(r, "engaged_teeth"), where="post", label="Geometric contact")
    ax[5].step(t, series(r, "positive_chip_teeth"), where="post", ls="--", label="Positive chip")
    ax[5].set(xlabel="Time [s]", ylabel="Tooth count")
    decorate(ax)
    fig.suptitle(title+" | regenerative history")
    save_plot(fig, out/"regeneration.png")

    fig, ax = plt.subplots(3 if pair is not None else 2, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, series(r, "modal_energy_J"), label="Structural energy")
    ax[0].set_ylabel("Energy [J]")
    if pair is not None:
        tp, e, _ = pair
        ax[1].semilogy(tp, np.where(e>0, e*1e6, np.nan), label="Paired difference")
        ax[1].set_ylabel("Modal distance [µm]")
    ax[-1].plot(t, series(r, "state_history_len"), label="Accepted states")
    ax[-1].plot(t, series(r, "kinematic_history_len"), "--", label="Kinematic points")
    ax[-1].set(xlabel="Time [s]", ylabel="Buffer entries")
    decorate(ax)
    fig.suptitle(title+" | growth and numerical diagnostics")
    save_plot(fig, out/"growth_history.png")


def spectral_plots(r, out, title, a):
    """Use the existing full-rate Welch helper; do not mix command transients."""
    t, p = r["t"], r["plant"]
    dt = r["dt"]
    if len(t)<256 or not np.allclose(np.diff(t), dt, rtol=1e-8, atol=1e-12):
        return {"status": "insufficient uniform samples (need 256)"}
    speed, depth = series(r, "omega_rpm"), series(r, "ap_mm")
    starts = np.r_[0, np.flatnonzero((np.abs(np.diff(speed))>1e-8) |
                                   (np.abs(np.diff(depth))>1e-10))+1, len(t)]
    fmax = min(0.5/dt, max(1.4*max(p.omega_vec)/(2*np.pi), 3*p.N*max(speed)/60))
    # End of constant-command run only; neither pretend stationarity of moving
    # force nor mix pre- and post-step commands. Variable cases use spectrogram.
    segments = [(lo, hi) for lo, hi in zip(starts[:-1], starts[1:]) if hi-lo>=256]
    if segments:
        fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        details = []
        for lo, hi in segments:
            n = min(4096, hi-lo)
            label = f"{speed[lo]:g} rpm, {depth[lo]:g} mm"
            details.append(dict(start_s=float(t[lo]), end_s=float(t[hi-1]), bin_hz=1/(n*dt)))
            for j in range(r["w"].shape[1]):
                f, psd = welch_displacement(r["w"][lo:hi, j]*1e6, 1/dt, n)
                ax[0].semilogy(f, np.where(psd>0, psd, np.nan), label=f"S{j+1}, {label}")
            f, psd = welch_displacement(series(r, "Fz_total_N")[lo:hi], 1/dt, n)
            if np.any(psd > 0):
                ax[1].semilogy(f, np.where(psd>0, psd, np.nan), label=label)
            else:
                ax[1].text(.5, .5, "Zero axial force", ha="center", transform=ax[1].transAxes)
            for harmonic in range(1, 4):
                for axis in ax:
                    axis.axvline(harmonic*p.N*speed[lo]/60, ls="--", color="tab:orange", alpha=.4)
        for frequency in p.omega_vec/(2*np.pi):
            for axis in ax:
                axis.axvline(frequency, color="grey", ls=":", alpha=.5)
        ax[0].set_ylabel("PSD [µm²/Hz]")
        ax[1].set(xlabel="Frequency [Hz]", ylabel="PSD [N²/Hz]", xlim=(0, fmax))
        decorate(ax)
        fig.suptitle(title+" | constant-command Welch (grey: modes; orange: tooth harmonics)")
        save_plot(fig, out/"welch.png")
        return {"status": "constant-command PSD", "segments": details, "nyquist_hz": .5/dt}

    # Nonstationary commands: full-rate short-time spectral density without interpolation.
    nper = min(1024, len(t))
    f, ts, s = spectrogram(r["w"][:, 0]*1e6, fs=1/dt, nperseg=nper,
                            noverlap=3*nper//4, scaling="density")
    mask = f<=fmax
    fig, ax = plt.subplots(figsize=(10, 4.8))
    db = 10*np.log10(np.maximum(s[mask], 1e-24))
    mesh = ax.pcolormesh(ts+t[0], f[mask], db, shading="auto", cmap="viridis")
    fig.colorbar(mesh, ax=ax, label="PSD [dB re 1 µm²/Hz]")
    ax.plot(t, p.N*speed/60, color="white", lw=1, label="Tooth-pass frequency")
    for frequency in p.omega_vec/(2*np.pi):
        if frequency <= fmax:
            ax.axhline(frequency, color="white", ls=":", alpha=.5)
    ax.set(xlabel="Time [s]", ylabel="Frequency [Hz]", ylim=(0, fmax))
    ax.legend(loc="upper right")
    fig.suptitle(title+" | sensor 1 time-frequency")
    save_plot(fig, out/"spectrogram.png")
    return {"status": "time-frequency", "bin_hz": 1/(nper*dt), "window_s": nper*dt,
            "nyquist_hz": .5/dt}


def plot_spatial(r, out, title, grid_n):
    """Sampled (not continuous-domain) spatial displacement envelope and peak snapshot."""
    if grid_n == 0:
        return {}
    if grid_n < 5:
        raise ValueError("grid-n must be 0 or >=5")
    p, t = r["plant"], r["t"]
    xx, yy = np.meshgrid(np.linspace(0, p.L1, grid_n), np.linspace(0, p.L2, grid_n))
    phi = p.mode_vector(xx, yy).reshape(-1, p.K)
    # Bound temporary memory for long passes and large grids.
    peak = np.zeros(len(t))
    for start in range(0, len(t), 256):
        q = r["x"][start:start+256, ::2]
        peak[start:start+len(q)] = np.max(np.abs(q@phi.T), axis=1)
    k = int(np.argmax(peak))
    field = (phi@r["x"][k, ::2]).reshape(xx.shape)*1e6
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].plot(t, peak*1e6)
    ax[0].axvline(t[k], color="grey", ls=":")
    ax[0].set(xlabel="Time [s]", ylabel="Sampled max |w| [µm]")
    lim = max(np.max(np.abs(field)), 1e-12)
    mesh = ax[1].pcolormesh(xx, yy, field, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
    fig.colorbar(mesh, ax=ax[1], label="w [µm]")
    ax[1].scatter([r["rows"][k]["cutter_x_m"]], [r["rows"][k]["cutter_y_m"]],
                  marker="x", color="black", label="Cutter centre")
    sensors = np.array(p.sensor_points)
    ax[1].scatter(sensors[:, 0], sensors[:, 1], s=18, facecolors="none",
                  edgecolors="black", label="Sensors")
    ax[1].set(xlabel="x [m]", ylabel="y [m]", aspect="equal", title=f"t = {t[k]:.4f} s")
    decorate(ax)
    fig.suptitle(title+" | sampled plate field")
    save_plot(fig, out/"spatial.png")
    return {"grid_n": grid_n, "sampled_peak_m": float(peak[k]), "peak_time_s": float(t[k])}


def convergence(name, a, base, out):
    """Compare fixed-command runs on a common physical time grid; no assumed RK order."""
    runs = [base]+[run(name, a, dt=a.dt/factor) for factor in (2, 4, 8)]
    rows = []
    for i, (coarse, fine) in enumerate(zip(runs[:-1], runs[1:])):
        w1, w2 = coarse["w"], fine["w"][::2]
        n = min(len(w1), len(w2))
        if not np.allclose(coarse["t"][:n], fine["t"][::2][:n], atol=1e-12, rtol=0):
            raise RuntimeError("Refinement clock mismatch")
        diff = w1[:n]-w2[:n]
        denominator = np.linalg.norm(w2[:n])
        rows.append(dict(coarse_dt_s=coarse["dt"], fine_dt_s=fine["dt"],
                         common_end_s=float(coarse["t"][n-1]),
                         coarse_end_s=float(coarse["t"][-1]), fine_end_s=float(fine["t"][-1]),
                         coarse_stop=coarse["reason"], fine_stop=fine["reason"],
                         rms_sensor_difference_m=float(np.sqrt(np.mean(diff**2))),
                         relative_l2_difference=float(np.linalg.norm(diff)/denominator) if denominator>0 else None,
                         peak_sensor_coarse_m=float(np.max(np.abs(w1[:n]))),
                         peak_sensor_fine_m=float(np.max(np.abs(w2[:n])))))
    write_csv(out/"refinement.csv", rows)
    return rows


def report_case(name, a, out):
    out.mkdir(parents=True, exist_ok=True)
    base = run(name, a)
    p = base["plant"]
    pair = None
    if name != "free":
        pert = run(name, a, perturbation=a.perturbation)
        pair = paired_metrics(base, pert)
        write_csv(out/"paired_difference.csv", [
            dict(t_s=t, modal_distance_m=e) for t, e in zip(pair[0], pair[1])])
        write_csv(out/"perturbed.csv", pert["rows"])
    ablation = None
    if name != "free" and (a.ablation or name == "chatter"):
        ablation = run(name, a, regeneration=False)
        write_csv(out/"no_regeneration.csv", ablation["rows"])
    write_csv(out/"response.csv", base["rows"])
    title = f"{a.operation.capitalize()} / {name} / {a.contact_model}"
    plot_response(base, out, title, a, pair, ablation)
    w = base["w"]
    delay = series(base, "delay_available")
    phase = series(base, "phase_residual_rad")
    summary = dict(profile=name, operation=a.operation, contact_model=a.contact_model,
                   dt_s=a.dt, command_dt_s=a.command_dt, requested_horizon_s=a.duration,
                   end_s=float(base["t"][-1]), stop_reason=base["reason"],
                   max_abs_sensor_m=float(np.max(np.abs(w))),
                   peak_per_sensor_m=np.max(np.abs(w), axis=0).tolist(),
                   rms_per_sensor_m=np.sqrt(np.mean(w*w, axis=0)).tolist(),
                   max_abs_Fz_N=float(np.max(np.abs(series(base, "Fz_total_N")))),
                   max_abs_regen_chip_mm=float(np.max(series(base, "max_abs_regen_chip_mm"))),
                   first_delay_available_s=float(base["t"][np.argmax(delay)]) if np.any(delay) else None,
                   max_phase_residual_rad=float(np.max(np.abs(phase[delay]))) if np.any(delay) else None,
                   max_delay_vs_instantaneous_s=float(np.max(np.abs(series(base, "tau_s")[delay] -
                       series(base, "tau_instantaneous_s")[delay]))) if np.any(delay) else None,
                   max_buffer_entries=int(np.max(series(base, "state_history_len"))),
                   natural_frequencies_hz=(p.omega_vec/(2*np.pi)).tolist(),
                   sensor_points_m=np.asarray(p.sensor_points).tolist(),
                   w_limit_m=p.w_limit, teeth=p.N, cutter_diameter_mm=p.force_module.D_mm,
                   feed_mm_per_tooth=p.feed_per_tooth_mm,
                   radial_immersion_mm=p.ae_default, damping=p.zeta_vec.tolist(),
                   x_start_m=base["rows"][0]["cutter_x_m"], y_m=a.y,
                   depth_min_mm=float(np.min(base["commands"][:, 1])),
                   depth_max_mm=float(np.max(base["commands"][:, 1])),
                   rpm_min=float(np.min(base["commands"][:, 0])),
                   rpm_max=float(np.max(base["commands"][:, 0])),
                   applied_depth_range_mm=[float(np.min(series(base, "ap_mm"))), float(np.max(series(base, "ap_mm")))],
                   applied_rpm_range=[float(np.min(series(base, "omega_rpm"))), float(np.max(series(base, "omega_rpm")))],
                   seed=a.seed, initial_mode=a.mode, perturbation_m=a.perturbation,
                   free_amplitude_m=a.free_amplitude, modulation_hz=a.modulation_hz,
                   step_time_s=a.step_time, rms_window_s=a.rms_window,
                   spectrum=spectral_plots(base, out, title, a),
                   spatial=plot_spatial(base, out, title, a.grid_n))
    if pair:
        summary["paired"] = pair[2]
    if ablation:
        n=min(len(w), len(ablation["w"]))
        summary["no_regeneration"] = {
            "end_s": float(ablation["t"][-1]), "stop_reason": ablation["reason"],
            "common_end_s": float(base["t"][n-1]),
            "common_peak_with_regen_m": float(np.max(np.abs(w[:n]))),
            "common_peak_without_regen_m": float(np.max(np.abs(ablation["w"][:n]))),
        }
    if a.convergence:
        summary["refinement"] = convergence(name, a, base, out)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(f"{title}: {summary['end_s']:.4f} s | peak {summary['max_abs_sensor_m']*1e6:.3g} µm | "
          f"{summary['stop_reason']} | growth {summary.get('paired', {}).get('growth_ratio')}", flush=True)
    return summary


def suite_overview(summaries, root):
    """Compare only the prescribed cases, not a stability map or boundary."""
    rows = [dict(profile=s["profile"], operation=s["operation"], contact_model=s["contact_model"],
                 end_s=s["end_s"], stop_reason=s["stop_reason"],
                 peak_sensor_um=s["max_abs_sensor_m"]*1e6,
                 peak_Fz_N=s["max_abs_Fz_N"],
                 max_abs_regen_chip_mm=s["max_abs_regen_chip_mm"],
                 growth_ratio=s.get("paired", {}).get("growth_ratio"),
                 growth_common_end_s=s.get("paired", {}).get("common_end_s"),
                 max_phase_residual_rad=s["max_phase_residual_rad"]) for s in summaries]
    write_csv(root/"suite_summary.csv", rows)
    if len(rows) < 2:
        return
    names = [f"{s['profile']} ({s['end_s']:.3f} s)" for s in rows]
    positions = np.arange(len(rows))
    fig, ax = plt.subplots(1, 2, figsize=(12, max(4, .47*len(rows)+1.6)), sharey=True)
    peak = np.array([s["peak_sensor_um"] for s in rows])
    colors = ["tab:red" if s["stop_reason"] == "excessive_sensor_displacement" else "tab:blue" for s in rows]
    ax[0].scatter(peak, positions, c=colors, zorder=3)
    ax[0].axvline(summaries[0]["w_limit_m"]*1e6, color="tab:red", ls=":", label="Sensor limit")
    ax[0].set(xlabel="Peak sampled displacement [µm]", yticks=positions, yticklabels=names, xscale="log")
    for j, s in enumerate(rows):
        if s["growth_ratio"] is not None:
            ax[1].scatter(s["growth_ratio"], j, color=colors[j], zorder=3)
        else:
            ax[1].text(.03, j, "n/a", transform=ax[1].get_yaxis_transform(), va="center")
    ax[1].axvline(1, color="grey", ls=":")
    ax[1].set(xlabel="Late / early paired RMS (finite time)", xscale="log")
    ax[0].invert_yaxis()
    decorate(ax)
    fig.suptitle(f"{summaries[0]['operation'].capitalize()} prescribed open-loop cases")
    save_plot(fig, root/"suite_comparison.png")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES+("stable", "all"), default="all",
                   help="'stable' is a legacy alias for low-load, not a proven label")
    p.add_argument("--operation", choices=("roughing", "finishing"), default="roughing")
    p.add_argument("--contact-model", choices=("centre", "point_insert"), default="centre")
    p.add_argument("--duration", type=float, default=.16)
    p.add_argument("--dt", type=float, default=DEFAULT_ENV_DT)
    p.add_argument("--command-dt", type=float, default=DEFAULT_ENV_DT*DEFAULT_ENV_N_SUBSTEPS)
    p.add_argument("--rpm", type=float, default=1000)
    p.add_argument("--ap", type=float, default=.4)
    p.add_argument("--low-rpm", type=float, default=3000)
    p.add_argument("--low-ap", type=float, default=.05)
    p.add_argument("--chatter-rpm", type=float, default=400)
    p.add_argument("--chatter-ap", type=float, default=1.0)
    p.add_argument("--reference-rpm", type=float, default=1000)
    p.add_argument("--reference-ap", type=float, default=.4)
    p.add_argument("--step-rpm", type=float, default=2000)
    p.add_argument("--step-ap", type=float, default=1.0)
    p.add_argument("--step-time", type=float, default=.08)
    p.add_argument("--modulation-hz", type=float, default=10)
    p.add_argument("--y", type=float, default=DEFAULT_ENV_Y_CUTTER)
    p.add_argument("--x-start", type=float)
    p.add_argument("--damping", type=float, default=DEFAULT_ENV_MODAL_DAMPING_RATIO)
    p.add_argument("--free-amplitude", type=float, default=1e-5)
    p.add_argument("--perturbation", type=float, default=1e-8)
    p.add_argument("--mode", type=int, default=1)
    p.add_argument("--rms-window", type=float, default=.02)
    p.add_argument("--grid-n", type=int, default=25)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--ablation", action="store_true", help="Add no-regeneration comparison (always on for chatter)")
    p.add_argument("--convergence", action="store_true", help="Add dt/2, dt/4, dt/8 runs with same command clock")
    p.add_argument("--out-dir", "--outdir", type=Path, default=Path("verification_results/open_loop"))
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    if not np.isfinite([a.damping, a.free_amplitude, a.perturbation, a.rms_window]).all() or (
        a.damping < 0 or min(a.free_amplitude, a.perturbation, a.rms_window) <= 0
    ):
        raise ValueError("Invalid damping, initial perturbation or RMS window")
    names = ("free", "low-load", "chatter", "reference", "speed-step", "speed-sine",
             "depth-step", "depth-sine", "combined") if a.profile == "all" else (
                 "low-load" if a.profile == "stable" else a.profile,)
    if a.operation == "finishing" and a.profile == "all":
        names = tuple(n for n in names if n not in DEPTH_PROFILES)
    root = a.out_dir/a.operation/a.contact_model
    summaries = [report_case(name, a, root/name) for name in names]
    (root/"suite_summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False)+"\n")
    suite_overview(summaries, root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
