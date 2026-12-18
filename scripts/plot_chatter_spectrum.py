"""Plot high-fidelity vibration spectra from FULL-resolution paired trajectories.

Welch PSD is computed on original saved per-environment-step observations. This
script REFUSES record_every>1 data, nonuniform time, missing sensor measurements,
or undersampled target frequencies. It never interpolates to fake bandwidth.
A PSD of stored sensor samples cannot establish inter-RK4-substep peaks.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def welch_displacement(signal: np.ndarray, fs: float, nperseg: int = 4096):
    x = np.asarray(signal, dtype=float).reshape(-1)
    if x.size < 256 or not np.isfinite(x).all() or not 0 < fs < float("inf"):
        raise ValueError("Need >=256 finite full-rate samples and a positive sampling frequency")
    n = min(int(nperseg), x.size)
    if n < 256:
        raise ValueError("Welch segment too short")
    hop = n // 2
    window = np.hanning(n)
    norm = fs * float(np.dot(window, window))
    accum = np.zeros(n//2 + 1)
    count = 0
    for start in range(0, x.size - n + 1, hop):
        chunk = x[start:start+n]
        detrended = chunk - np.mean(chunk)
        y = np.fft.rfft(detrended * window)
        psd = (np.abs(y)**2) / norm
        if n % 2 == 0:
            psd[1:-1] *= 2
        else:
            psd[1:] *= 2
        accum += psd
        count += 1
    if count <= 0:
        raise ValueError("Insufficient segments")
    return np.fft.rfftfreq(n, d=1/fs), accum/count


def _load_case(file: Path, episode: int, mc: int):
    episodes = json.loads(file.read_text(encoding="utf-8"))
    for idx, outer in enumerate(episodes):
        if int(outer.get("episode", idx)) != episode:
            continue
        meta = outer.get("metadata", {})
        runs = outer.get("runs") or [outer]
        for j, run in enumerate(runs):
            if int(run.get("mc_index", j)) == mc:
                return run, run.get("metadata") or meta
    raise ValueError(f"No episode={episode} MC={mc} in {file}")


def _physical_trace(run: dict, meta: dict, sensor: int):
    rec = int(meta.get("trajectory_record_every", 1))
    if rec != 1:
        raise ValueError(f"Saved stride record_every={rec}; full-rate PSD prohibited")
    t = np.asarray(run.get("times", []), dtype=float).reshape(-1)
    s = np.asarray(run.get("w_sensor", []), dtype=float)
    if s.ndim != 2 or not 0 <= sensor < s.shape[1] or len(t) != len(s):
        raise ValueError("Sensor trace absent or shape mismatch")
    if not np.isfinite(t).all() or len(t) < 256:
        raise ValueError("Too few or invalid time samples")
    dd = np.diff(t)
    dt = float(np.median(dd))
    if dt <= 0 or not np.allclose(dd, dt, atol=1e-8, rtol=1e-4):
        raise ValueError("Nonuniform/missing sample clock; cannot compute Welch PSD without resampling")
    declared_dt = float(meta.get("step_dt", dt))
    if not math.isclose(declared_dt, dt, rel_tol=1e-4, abs_tol=1e-8):
        raise ValueError("Measured time stride differs from declared physical environment step")
    if int(run.get("length", len(t))) != len(t):
        raise ValueError("Full-step count differs from stored samples")
    return t, s[:, sensor], 1/dt


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--training-seed", type=int, default=0)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--mc", type=int, default=0)
    p.add_argument("--sensor", type=int, default=0)
    p.add_argument("--min-analysed-frequency-hz", type=float, default=1.0)
    p.add_argument("--max-analysed-frequency-hz", type=float, default=None)
    a=p.parse_args(argv)
    rl, rm=_load_case(a.run_dir/"evaluation"/f"trajectories_seed{a.training_seed}.json", a.episode,a.mc)
    mc, mm=_load_case(a.run_dir/"mpc"/f"trajectories_seed{a.training_seed}.json", a.episode,a.mc)
    rt, rw, rf=_physical_trace(rl, rm, a.sensor)
    mt, mw, mf=_physical_trace(mc, mm, a.sensor)
    nyquist=min(rf,mf)/2
    fmax = a.max_analysed_frequency_hz or (0.8*nyquist)
    if fmax > nyquist or fmax <= a.min_analysed_frequency_hz:
        raise ValueError(f"Requested frequency range exceeds supported Nyquist {nyquist:g} Hz")
    freqr, pr=welch_displacement(rw,rf)
    freqm, pm=welch_displacement(mw,mf)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax=plt.subplots(figsize=(9,5.2))
    for name,freq,px in (("PPO",freqr,pr),("NMPC+MHE",freqm,pm)):
        filt=(freq>=a.min_analysed_frequency_hz)&(freq<=fmax)
        ax.semilogy(freq[filt], np.maximum(px[filt],1e-30)*1e12, label=name)
    ax.set(xlabel="Frequency [Hz]", ylabel="Displacement PSD [µm²/Hz]",
           title=f"Sensor {a.sensor+1}, seed {a.training_seed}, scenario {a.episode}, MC {a.mc}")
    ax.grid(alpha=.25, which="both")
    ax.legend()
    fig.tight_layout()
    out=a.run_dir/"comparison"/f"welch_psd_seed{a.training_seed}_ep{a.episode}_mc{a.mc}_sensor{a.sensor}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out,dpi=300)
    fig.savefig(out.with_suffix('.pdf'))
    plt.close(fig)
    print(f"Saved {out}; sample Nyquist={nyquist:.3f} Hz. A full-step signal still may miss RK4 intersubstep peaks.")
    return 0

if __name__=='__main__':
    raise SystemExit(main())
