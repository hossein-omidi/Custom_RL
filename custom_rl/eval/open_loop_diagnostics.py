"""Read accepted face-milling diagnostics without changing the plant or history."""
from __future__ import annotations

import numpy as np


def force_snapshot(plant, t, *, initial=False):
    """Flatten accepted force diagnostics, including actual per-tooth chip increments.

    At startup the plant reports a nominal delay but has no preceding tooth
    state. Distinguish these quantities. Relative displacement is tool minus
    workpiece; the point-insert chip increment is recovered from the actual h.
    """
    fm = plant.force_module
    f = fm.last_force_info
    if f is None or abs(f.t - t) > 1e-10:
        raise RuntimeError("No force diagnostics at accepted endpoint")
    sh, kh = fm._state_history, fm._kinematic_history
    if not initial and (not sh or abs(sh[-1][0] - t) > 1e-10):
        raise RuntimeError("Missing accepted state endpoint")
    if not kh or abs(kh[-1][0] - t) > 1e-10:
        raise RuntimeError("Missing accepted kinematics endpoint")
    td, tau = fm.regenerative_delay_time(t, f.omega_rad_s)
    residual = np.nan
    if td is not None:
        if fm._get_state_at_time(td) is None:
            raise RuntimeError("Missing delayed state at accepted endpoint")
        previous_phase = fm.spindle_phase(td, f.omega_rad_s)
        residual = kh[-1][2] - previous_phase - fm.tooth_pitch_phase()
        if abs(residual) > 1e-8 or abs(f.tau - tau) > 1e-10:
            raise RuntimeError("Inconsistent accepted delay")
    h0 = np.where(f.engagement, f.ft_mm * np.sin(f.theta), 0.0)
    dh = f.chip_raw_mm - h0
    result = {
        "tau_s": float(tau) if td is not None else np.nan,
        "tau_instantaneous_s": fm.tooth_period(f.omega_rad_s),
        "delay_time_s": np.nan if td is None else float(td),
        "delay_available": td is not None, "phase_residual_rad": residual,
        "state_history_len": len(sh), "kinematic_history_len": len(kh),
        "state_history_span_s": sh[-1][0] - sh[0][0] if sh else 0.0,
        "spindle_phase_rad": kh[-1][2], "feed_distance_m": kh[-1][1],
        "cutter_x_m": f.cutter_xy_m[0], "cutter_y_m": f.cutter_xy_m[1],
        "omega_rpm": f.n_rpm, "ap_mm": f.ap_mm, "ae_mm": f.ae_mm,
        "engaged_teeth": int(np.count_nonzero(f.engagement)),
        "positive_chip_teeth": int(np.count_nonzero(f.chip_eff_mm > 0)),
        "max_chip_raw_mm": float(np.max(f.chip_raw_mm)),
        "max_chip_eff_mm": float(np.max(f.chip_eff_mm)),
        "mean_chip_eff_mm": float(np.mean(f.chip_eff_mm)),
        "max_abs_regen_chip_mm": float(np.max(np.abs(dh))),
        "delta_rel_norm_mm": float(np.linalg.norm(f.delta_rel_mm)),
        "F_total_norm_N": float(np.linalg.norm(f.F_total_N)),
    }
    for i, axis in enumerate("xyz"):
        result[f"delta_rel_{axis}_mm"] = f.delta_rel_mm[i]
        result[f"rel_now_{axis}_mm"] = f.rel_now_mm[i]
        result[f"rel_delay_{axis}_mm"] = f.rel_delay_mm[i]
        result[f"F{axis}_total_N"] = f.F_total_N[i]
        result[f"F{axis}_cut_N"] = f.F_cut_N[i]
        result[f"F{axis}_pd_N"] = f.F_pd_N[i]
    for i in range(plant.N):
        j = i + 1
        for key, value in (
            ("theta_rad", f.theta[i]), ("engaged", bool(f.engagement[i])),
            ("h_nominal_mm", h0[i]), ("h_raw_mm", f.chip_raw_mm[i]),
            ("h_eff_mm", f.chip_eff_mm[i]), ("dh_regen_mm", dh[i]),
            ("Fz_N", f.tooth_forces_global_N[i, 2]),
        ):
            result[f"tooth{j}_{key}"] = value
        if f.tooth_xy_m is not None:
            result[f"tooth{j}_x_m"], result[f"tooth{j}_y_m"] = f.tooth_xy_m[i]
    for i, value in enumerate(f.F_modal_N_per_kg, 1):
        result[f"mode{i}_force_N_per_kg"] = value
    return result


def trailing_rms(values, samples):
    """Full-rate trailing RMS, with partial window at startup (plot_results.py idea)."""
    v = np.asarray(values, dtype=float)
    n = max(1, int(samples))
    cs = np.concatenate((np.zeros_like(v[:1]), np.cumsum(v*v, axis=0)), axis=0)
    end = np.arange(1, len(v)+1)
    start = np.maximum(end-n, 0)
    count = (end-start).reshape((-1,) + (1,)*(v.ndim-1))
    return np.sqrt(np.maximum((cs[end]-cs[start])/count, 0.0))
