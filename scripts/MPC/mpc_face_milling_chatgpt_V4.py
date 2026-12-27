"""Phase-domain pseudospectral output-feedback NMPC + MHE for face-milling chatter.

The coupled membrane energy is restricted to the selected Gym modes.
Transport, tooth averaging and phase collocation are approximations.
v is physical velocity. dF is a common acceleration bias [m/s^2]
projected by the tool shape, with regularization in nominal phase units.
"""

from __future__ import annotations

import argparse
import tempfile
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

try:
    import casadi as ca
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import do_mpc
except Exception as exc:
    raise SystemExit(f"do-mpc and CasADi required: pip install do-mpc casadi ({exc})")

import gymnasium as gym

from custom_rl import DEFAULT_TRAJ_DIR, register_envs
from custom_rl.envs.registration import gym_make_plate
from custom_rl.eval.monte_carlo import face_milling_process_from_info
from custom_rl.eval.pipeline import plate_env_kwargs, plant_plot_metadata
from custom_rl.plants.ritz_plate import restoring
from custom_rl.plants.plate import omega_to_rpm

MODAL_DISP_TO_MM = 1000.0
PROCESS_KEYS = (
    "omega_rad_s", "omega_rpm", "ap_mm", "ae_mm", "cutter_x", "cutter_y",
    "feed_progress", "feed_distance_m", "spindle_phase_rad", "mean_chip_mm",
    "max_chip_mm", "max_abs_w_m", "Fx_N", "Fy_N", "Fz_N", "F_mag_N",
)
PASS_COMPLETED_REASONS = {"pass_completed_90percent", "pass_completed"}


# ===========================================================================
# Chebyshev-Lobatto differentiation matrix on [0, 1], nodes ascending
# ===========================================================================
def cheb_lobatto_D(M: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (xi, D) with xi_0=0 < ... < xi_M=1 and D = d/dxi on that grid."""
    j = np.arange(M + 1)
    x = np.cos(np.pi * j / M)                      # [1 ... -1]
    c = np.ones(M + 1)
    c[0] = c[-1] = 2.0
    c = c * (-1.0) ** j
    X = np.tile(x, (M + 1, 1)).T
    dX = X - X.T + np.eye(M + 1)
    D = np.outer(c, 1.0 / c) / dX
    D -= np.diag(D.sum(axis=1))
    # map x in [-1,1] -> xi = (1-x)/2 in [0,1]:  d/dxi = -2 d/dx ; sort ascending
    idx = np.argsort((1.0 - x) / 2.0)
    return ((1.0 - x) / 2.0)[idx], (-2.0 * D)[np.ix_(idx, idx)]


# ===========================================================================
# Plant constants + analytic force coefficients
# ===========================================================================
class PhasePlant:
    """Constants from the gym env, plus the phase-domain force coefficients.

    This class is used by both the validation script and the MPC/MHE.
    Structural data and axial cutting coefficients come from the Gym plant.
    """

    def __init__(self, env: gym.Env, n_modes: int | None = None) -> None:
        base = env.unwrapped
        plant = base.plant
        self.plant = plant
        self.base = base
        # V4 is validated only for the axial (z) force projection, fixed ae,
        # and no extra process-damping force. Silent model mismatch is forbidden.
        unsupported = []
        if not plant.force_module.USE_DELAYED_CUTTER_POSITION_FOR_REGEN:
            unsupported.append("stationary delayed contact")
        if plant.contact_model != "centre": unsupported.append("contact_model")
        if getattr(plant, "control_ae", False): unsupported.append("control_ae")
        if getattr(plant, "use_process_damping", False): unsupported.append("use_process_damping")
        if getattr(plant, "force_projection_mode", "z") != "z": unsupported.append("force_projection_mode")
        if unsupported:
            raise ValueError(f"V4 model does not support plant features: {unsupported}")
        self.control_ap = bool(getattr(plant, "control_ap", True))

        K_full = int(plant.K)
        self.K_full = K_full

        # Read the structural model DIRECTLY from the Gym plant.
        # This is the same extraction used by the validation script.
        def _modal_array(value, name: str) -> np.ndarray:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
            if arr.size == 1 and K_full > 1:
                arr = np.full(K_full, float(arr[0]), dtype=np.float64)
            if arr.size != K_full:
                raise ValueError(
                    f"Gym plant modal array {name!r} has length {arr.size}, "
                    f"expected K={K_full}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Gym plant modal array {name!r} contains non-finite values.")
            return arr

        wn_full = _modal_array(plant.omega_vec, "omega_vec")
        zeta_full = _modal_array(plant.zeta_vec, "zeta_vec")
        Mm_full = _modal_array(plant.M_modal, "M_modal")

        Phi_full = np.asarray(plant.Phi, dtype=np.float64)
        if Phi_full.ndim != 2 or Phi_full.shape[1] != K_full:
            raise ValueError(
                f"Expected plant.Phi shape (n_sensor,{K_full}), got {Phi_full.shape}."
            )

        # ---- model reduction by CUTTER-POINT COMPLIANCE PARTICIPATION --------
        # This is the same criterion used in the validation script.
        xs = np.linspace(0.0, float(plant.L1), 41)
        yc0 = float(plant.y_cutter)
        Pmat = np.array([self._phi_full(x, yc0) for x in xs])          # (41, K_full)
        part = np.mean(Pmat**2, axis=0) / (Mm_full * wn_full**2)
        self.participation = part / max(part.sum(), 1e-300)
        self.K = int(n_modes) if n_modes is not None else K_full
        if not 1 <= self.K <= K_full:
            raise ValueError("Invalid retained mode count")
        self.sel = np.sort(np.argsort(-self.participation)[: self.K])
        self.participation_kept = float(self.participation[self.sel].sum())

        # Retained structural core (same arrays as the validator).
        self.wn = wn_full[self.sel]
        self.zeta = zeta_full[self.sel]
        pairs = (self.sel[:, None] * K_full + self.sel).ravel()
        H = np.asarray(plant.membrane_H, dtype=float)
        if (H.shape != (K_full**2, K_full**2) or not np.isfinite(H).all()
                or np.any(Mm_full <= 0) or np.any(wn_full <= 0)
                or not np.isfinite(Phi_full).all()):
            raise ValueError("Invalid Gym structural data")
        self.membrane_H = H[np.ix_(pairs, pairs)]
        self.Mm = Mm_full[self.sel]
        self.Phi = Phi_full[:, self.sel]
        self.nS = int(self.Phi.shape[0])
        self.Phi_pinv = np.linalg.pinv(self.Phi)

        self.N = int(plant.N)
        self.Ka = float(plant.Ka)
        self.Kae = float(plant.Kae)
        self.ft = float(plant.feed_per_tooth_mm)
        self.kr = MODAL_DISP_TO_MM * float(np.sin(plant.gamma_L))
        self.D_mm = float(plant.D_mm)
        self.ae = float(plant.ae_default)
        self.mode = str(plant.milling_mode).lower()
        self.theta0 = float(getattr(plant, "theta0", 0.0))

        self.omega_min = float(plant.omega_min)
        self.omega_max = float(plant.omega_max)
        if not (self.omega_min > 0.0 and self.omega_max >= self.omega_min):
            raise ValueError(
                "Phase-domain formulation requires 0 < omega_min <= omega_max "
                "because d/dtheta = (1/omega) d/dt."
            )
        self.ap_min = float(plant.ap_min)
        self.ap_max = float(plant.ap_max)
        self.w_limit = float(plant.w_limit)
        self.w_obs = float(plant.w_obs_scale)
        self.wd_obs = float(plant.wdot_obs_scale)
        # Physical vibration scales and productivity gate follow the environment's
        # existing dense reward; the NMPC has just two tunable running weights.
        reward = base.reward_fn
        self.reward_w_scale = float(getattr(reward, "w_scale", 1.5e-3))
        self.reward_v_scale = float(getattr(reward, "wdot_scale", 1.0))
        self.reward_w_weight = float(getattr(reward, "w_weight", 0.6))
        self.reward_v_weight = float(getattr(reward, "wdot_weight", 0.02))
        self.reward_gate_w = float(getattr(reward, "productivity_w_gate", 1.0e-3))
        self.reward_gate_v = float(getattr(reward, "productivity_wdot_gate", 1.0))
        self.reward_gate_v_weight = float(getattr(reward, "productivity_wdot_gate_weight", 0.05))
        self.reward_gate_power = float(getattr(reward, "productivity_gate_power", 2.0))
        if abs(self.reward_gate_power - 2.0) > 1e-12:
            raise ValueError("The simple NMPC gate currently expects RL gate_power=2.")
        if min(self.reward_w_scale, self.reward_v_scale,
               self.reward_gate_w, self.reward_gate_v) <= 0.0:
            raise ValueError("RL reward's physical vibration scales must be positive.")
        self.L1 = float(plant.L1)
        self.L2 = float(plant.L2)
        self.env_dt = float(base.dt) * int(base.n_substeps)

        # radial-immersion engagement window [theta_s, theta_e]
        imm = float(np.clip(self.ae / max(self.D_mm, 1e-12), 0.0, 1.0))
        if self.mode in {"down", "climb", "climb_milling"}:
            self.th_s = float(np.arccos(np.clip(2.0 * imm - 1.0, -1.0, 1.0)))
            self.th_e = float(np.pi)
        else:
            self.th_s = 0.0
            self.th_e = float(np.arccos(np.clip(1.0 - 2.0 * imm, -1.0, 1.0)))
        c = self.N / (2.0 * np.pi)
        self.S0 = float(c * (self.th_e - self.th_s))
        self.S1 = float(c * (np.cos(self.th_s) - np.cos(self.th_e)))

        self.p = 2.0 * np.pi / self.N          # one tooth pitch [rad]
        # smoothing parameters (overwritten from CLI)
        self._vsharp = 40.0
        self._veps = 2.0e-3

    # ---- per-tooth periodic coefficients ----------------------------------
    def tooth_terms(self, theta: float, sharp: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Return (g, s): engagement weight and sin(theta_i) for each of N teeth.

        sharp>0 replaces the hard indicator by a product of sigmoids of that
        sharpness so the NLP stays differentiable; sharp=0 reproduces the
        plant's exact open-interval indicator (used for verification).
        """
        a = (theta + self.theta0
             + 2.0 * np.pi * np.arange(self.N) / self.N) % (2.0 * np.pi)
        if sharp > 0.0:
            g = (1.0 / (1.0 + np.exp(-sharp * (a - self.th_s)))) * \
                (1.0 / (1.0 + np.exp(sharp * (a - self.th_e))))
        else:
            g = ((a > self.th_s) & (a < self.th_e)).astype(np.float64)
        return g, np.sin(a)

    @staticmethod
    def n_quad_nodes(N: int, nq: int) -> int:
        """Fixed TVP length used by :meth:`tooth_grid` (N teeth x 2 segments x nq)."""
        return int(N) * 2 * max(1, int(nq))

    def tooth_grid(self, theta: float, dtheta: float, nq: int) -> tuple[np.ndarray, np.ndarray]:
        """Interval-averaging weights w_j and sin(theta_j) over [theta, theta+dtheta).

        This is the same averaging used in the validation script.
        """
        nq = max(1, int(nq))
        dth = float(dtheta)
        w = np.zeros(self.N * 2 * nq)
        s = np.zeros(self.N * 2 * nq)
        two_pi = 2.0 * np.pi
        for i in range(self.N):
            lo = (theta + self.theta0 + two_pi * i / self.N) % two_pi
            hi = lo + dth
            for k, shift in enumerate((0.0, two_pi)):
                s0 = max(lo, self.th_s + shift)
                s1 = min(hi, self.th_e + shift)
                if s1 <= s0:
                    continue
                nodes = s0 + (np.arange(nq) + 0.5) * (s1 - s0) / nq
                j = (i * 2 + k) * nq
                w[j:j + nq] = (s1 - s0) / (nq * dth)
                s[j:j + nq] = np.sin(nodes)
        return w, s

    def engagement(self, theta: float, sharp: float = 0.0) -> tuple[float, float]:
        """Return the engaged-tooth sums (Gc, Gs) = (sum g_i, sum g_i sin th_i)."""
        g, s = self.tooth_terms(theta, sharp)
        return float(g.sum()), float((g * s).sum())

    def _phi_full(self, xc: float, yc: float) -> np.ndarray:
        """Mode-shape vector at (xc, yc) for ALL K_full modes (plant convention)."""
        v = np.zeros(int(self.plant.K), dtype=np.float64)
        i = 0
        for m in range(self.plant.m_max):
            for n in range(self.plant.n_max):
                v[i] = float(self.plant.W_mn[m][n](float(xc), float(yc)))
                i += 1
        return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)

    def phi_at(self, xc: float, yc: float) -> np.ndarray:
        return self._phi_full(xc, yc)[self.sel]

    def cutter_from_obs(self, obs: np.ndarray) -> tuple[float, float]:
        a = np.asarray(obs, dtype=np.float64).reshape(-1)
        return (float(np.clip(a[2 * self.nS], 0.0, 1.0) * self.L1),
                float(np.clip(a[2 * self.nS + 1], 0.0, 1.0) * self.L2))

    def meas_from_obs(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs, dtype=np.float64).reshape(-1)[: 2 * self.nS].copy()

    def modal_from_obs(self, obs: np.ndarray) -> np.ndarray:
        y = self.meas_from_obs(obs)
        return np.concatenate([self.Phi_pinv @ (y[: self.nS] * self.w_obs),
                               self.Phi_pinv @ (y[self.nS:] * self.wd_obs)])

    # ---- reduced structural core -----------------------------------
    def modal_force_accel(self, phi: np.ndarray, force_N: float) -> np.ndarray:
        """Generalized modal acceleration from an axial force [N].

        This is exactly the forcing relation used in the independent step/sine
        validator: q_i = phi_i * F / M_i.
        """
        ph = np.asarray(phi, dtype=np.float64).reshape(-1)
        if ph.size != self.K:
            raise ValueError(f"Expected phi length {self.K}, got {ph.size}.")
        return ph * (float(force_N) / self.Mm)

    def structural_accel(self, eta: np.ndarray, v: np.ndarray,
                         modal_force_accel: np.ndarray | None = None) -> np.ndarray:
        """Verified retained-mode physical-time acceleration core.

        ddeta = -2*zeta*wn*v - wn^2*eta - M^-1 grad(U_membrane) + q_external.
        The phase-domain model uses this same quantity divided by omega.
        """
        eta = np.asarray(eta, dtype=np.float64).reshape(-1)
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        if eta.size != self.K or v.size != self.K:
            raise ValueError(f"Expected eta,v length {self.K}; got {eta.size},{v.size}.")
        q = (np.zeros(self.K, dtype=np.float64) if modal_force_accel is None
             else np.asarray(modal_force_accel, dtype=np.float64).reshape(-1))
        if q.size != self.K:
            raise ValueError(f"Expected modal force acceleration length {self.K}, got {q.size}.")
        return (-2.0 * self.zeta * self.wn * v
                - self.wn**2 * eta
                - restoring(self.membrane_H, eta) / self.Mm
                + q)

    # ---- modal acceleration of the prediction model (numpy twin of build_model) ----
    def qf_model(self, theta, xc, yc, eta, wd, ap, sharp=0.0, eps=0.0,
                 dtheta=0.0, nq=1) -> np.ndarray:
        """Modal acceleration from the tooth-wise force law (numpy twin of the
        CasADi model in build_model -- the two must agree bit-for-bit).
        """
        if dtheta > 0.0:
            g, s = self.tooth_grid(theta, dtheta, nq)
        else:
            g, s = self.tooth_terms(theta, sharp)
        phi = self.phi_at(xc, yc)
        wc = float(phi @ eta)
        h = self.ft * s + self.kr * (wc - wd)                 # [mm], per node
        if eps > 0.0:
            root = np.sqrt(h * h + eps * eps)
            h_eff = 0.5 * (h + root)
            gate = 0.5 * (1.0 + h / root)
        else:
            h_eff = np.maximum(h, 0.0)
            gate = (h > 0.0).astype(np.float64)
        Fz = ap * float(np.sum(g * (self.Ka * h_eff + self.Kae * gate)))
        return self.modal_force_accel(phi, Fz)


# ===========================================================================
# do-mpc phase-domain model (reduced structural core)
# ===========================================================================
def build_model(pp: PhasePlant, M: int, chip_eps: float,
                nq: int) -> tuple["do_mpc.model.Model", np.ndarray]:
    """Build the CasADi model used by NMPC and MHE.

    The phase schedule supplies realized past and nominal future increments.
    """
    xi, D = cheb_lobatto_D(M)
    nq = max(1, int(nq))
    ng = PhasePlant.n_quad_nodes(pp.N, nq)
    DII = D[1:, 1:]
    DI0 = D[1:, 0]

    model = do_mpc.model.Model("continuous")   # independent variable = PHASE
    K = pp.K

    eta = model.set_variable("_x", "eta", (K, 1))
    v = model.set_variable("_x", "v", (K, 1))
    qh = model.set_variable("_x", "qh", (M, 1))
    dF = model.set_variable("_x", "dF")

    omega = model.set_variable("_u", "omega")
    ap = model.set_variable("_u", "ap")

    # Known TVPs: deterministic in phase.
    phi = model.set_variable("_tvp", "phi", (K, 1))
    gvec = model.set_variable("_tvp", "gvec", (ng, 1))     # quadrature weights
    svec = model.set_variable("_tvp", "svec", (ng, 1))     # sin(theta_i)

    # Reparameterize each recorded MHE interval onto one nominal step.
    ratio = 1 + model.set_variable("_tvp", "phase_delta")
    model.set_variable("_tvp", "previous_delta")
    model.set_variable("_tvp", "progress")
    wc = ca.mtimes(phi.T, eta)                 # cutter displacement now
    wd = qh[M - 1]                             # = q(xi=1) : one tooth back

    # Tooth-wise chip thickness [mm] at the quadrature nodes.
    eps = float(chip_eps)
    # Before the first tooth passage the plant uses static chip load.
    startup = model.set_variable("_tvp", "startup")
    h = pp.ft * svec + pp.kr * (1-startup) * (wc - wd)
    root = ca.sqrt(h * h + eps * eps)
    h_eff = 0.5 * (h + root)                   # -> max(h,0)   as eps -> 0
    gate = 0.5 * (1.0 + h / root)              # -> 1{h>0}     as eps -> 0
    Fz = ap * ca.sum1(gvec * (pp.Ka * h_eff + pp.Kae * gate))

    # REDUCED STRUCTURAL CORE
    modal_mass = ca.DM(pp.Mm.reshape(-1, 1))
    qf = phi * (Fz / modal_mass)
    wn = ca.DM(pp.wn.reshape(-1, 1))
    zt = ca.DM(pp.zeta.reshape(-1, 1))
    # Differentiate the same reduced membrane energy used by the plant.
    z = ca.kron(eta, eta)
    energy = 0.5 * ca.dot(z, ca.DM(pp.membrane_H) @ z)
    structural_acc = (-2 * zt * wn * v - wn**2 * eta
                      - ca.gradient(energy, eta) / modal_mass + qf)

    # Add model mismatch (used by MHE)
    acc = structural_acc + dF * phi

    model.set_rhs("eta", ratio * v / omega, process_noise=False)
    model.set_rhs("v", ratio * acc / omega, process_noise=True)
    # deterministic transport (history shift)
    model.set_rhs("qh", -ratio * (ca.DM(DII) @ qh + ca.DM(DI0.reshape(-1, 1)) * wc) / pp.p,
                  process_noise=False)
    model.set_rhs("dF", ca.DM.zeros(1, 1), process_noise=True)

    Phi = ca.DM(pp.Phi)
    model.set_meas("y_w", ca.mtimes(Phi, eta) / pp.w_obs, meas_noise=True)
    model.set_meas("y_wd", ca.mtimes(Phi, v) / pp.wd_obs, meas_noise=True)
    model.set_meas("u_om", omega, meas_noise=False)
    model.set_meas("u_ap", ap, meas_noise=False)
    model.setup()
    return model, xi


# ===========================================================================
# TVP scheduling on the measured phase grid; past intervals use recorded phase spans
# ===========================================================================
class PhaseSchedule:
    """Future TVPs use known feed/phase geometry; past TVPs use actual records."""

    def __init__(self, pp: PhasePlant, dtheta: float, sharp: float, nq: int = 8) -> None:
        self.pp = pp
        self.dtheta = float(dtheta)
        self.sharp = float(sharp)
        self.nq = max(1, int(nq))
        self.theta = 0.0
        self.xc = pp.L1
        self.yc = pp.L2 * 0.5
        self.dxc = -pp.ft * pp.N / (2.0 * np.pi * 1000.0)
        self.hist: list[tuple[float, float, float]] = []
        self.phase_origin: float | None = None

    def set_now(self, theta: float, xc: float, yc: float) -> None:
        self.theta, self.xc, self.yc = float(theta), float(xc), float(yc)
        if self.phase_origin is None:
            self.phase_origin = self.theta
        if not np.isfinite([theta, xc, yc]).all():
            raise FloatingPointError("Invalid phase schedule")
        if self.hist and self.theta <= self.hist[-1][0]:
            raise ValueError("Spindle phase history must be strictly increasing.")
        self.hist.append((self.theta, self.xc, self.yc))
        if len(self.hist) > 512:
            del self.hist[:256]

    def at(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """TVPs k control intervals ahead (k<0 = behind) of the current phase."""
        th = self.theta + k * self.dtheta
        if k < 0 and self.hist:
            if -k < len(self.hist):
                th, xc, yc = self.hist[k-1]
                span = self.hist[k][0] - th
                g, s = self.pp.tooth_grid(th, span, self.nq)
                return self.pp.phi_at(xc, yc), g, s
            # Startup padding only. Reject estimates until the window is full.
            xc, yc = self.hist[0][1:]
        else:
            xc = float(np.clip(self.xc + k * self.dtheta * self.dxc, 0.0, self.pp.L1))
            yc = self.yc
        g, s = self.pp.tooth_grid(th, self.dtheta, self.nq)
        return self.pp.phi_at(xc, yc), g, s


def _fill_tvp(tmpl, k: int, phi: np.ndarray, g: np.ndarray, s: np.ndarray) -> None:
    tmpl["_tvp", k, "phi"] = phi.reshape(-1, 1)
    tmpl["_tvp", k, "gvec"] = g.reshape(-1, 1)
    tmpl["_tvp", k, "svec"] = s.reshape(-1, 1)


def mpc_tvp_fun(sched: PhaseSchedule, mpc):
    tmpl = mpc.get_tvp_template()
    Np = int(mpc.settings.n_horizon)

    def fun(t_now):
        for k in range(Np + 1):
            _fill_tvp(tmpl, k, *sched.at(k))
            start = sched.theta - (sched.phase_origin or 0) + k*sched.dtheta
            tmpl["_tvp", k, "startup"] = np.clip((sched.pp.p-start)/sched.dtheta, 0, 1)
            plant = sched.pp.plant
            feed = -(sched.theta - (sched.phase_origin or 0) + k*sched.dtheta)*sched.dxc
            cut = max(0., min(feed - sched.dtheta*sched.dxc, plant._pass_feed_end_m)
                      - max(feed, plant._pass_feed_start_m))
            tmpl["_tvp", k, "progress"] = cut / plant._pass_length_m
        if len(sched.hist) >= 2:
            span = sched.hist[-1][0] - sched.hist[-2][0]
            tmpl["_tvp", 0, "previous_delta"] = span / sched.dtheta - 1
        return tmpl
    return fun


def mhe_tvp_fun(sched: PhaseSchedule, mhe):
    tmpl = mhe.get_tvp_template()
    Ne = int(mhe.settings.n_horizon)

    def fun(t_now):
        for k in range(Ne + 1):
            j = k - Ne
            _fill_tvp(tmpl, k, *sched.at(j))
            if j < 0 and -j < len(sched.hist):
                span = sched.hist[j][0] - sched.hist[j-1][0]
                start = sched.hist[j-1][0] - sched.phase_origin
                tmpl["_tvp", k, "startup"] = np.clip((sched.pp.p-start)/span, 0, 1)
                tmpl["_tvp", k, "phase_delta"] = span / sched.dtheta - 1
        return tmpl
    return fun


# ===========================================================================
# NMPC
# ===========================================================================
def build_mpc(model, pp: PhasePlant, sched: PhaseSchedule, M: int, a: argparse.Namespace,
              ap_fixed: float | None, omega_cap: float):
    """Build the phase-domain economic NMPC.

    The independent variable is spindle phase theta. Any running cost that is
    physically defined per unit TIME must therefore be transformed using

        dt = dtheta / omega.

    A constant reference speed is multiplied into this Jacobian only to keep
    the stage cost dimensionless; it does not change the optimum.

    A discrete actuator slew limit is defined over the PRECEDING hold interval:

        |u_k-u_{k-1}| <= r * dt_{k-1},  dt_{k-1} ~= dtheta/omega_{k-1}.

    The online actuator projection uses the previous interval's measured
    duration, removing the phase-grid rounding approximation from the applied
    command. Zero-order holds imply these are sampled-command slew limits,
    not instantaneous continuous actuator-velocity limits.

    These inequalities are appended directly to the NLP for every prediction
    stage (not only for the first move).
    """
    mpc = do_mpc.controller.MPC(model)
    mpc.settings.t_step = sched.dtheta          # PHASE step [rad]
    mpc.settings.n_horizon = int(a.mpc_horizon)
    mpc.settings.n_robust = 0
    mpc.settings.open_loop = False
    mpc.settings.state_discretization = "collocation"
    mpc.settings.collocation_type = "radau"
    mpc.settings.collocation_deg = int(a.coll_deg)
    mpc.settings.collocation_ni = int(a.coll_ni)
    # IMPORTANT: the tooth engagement TVPs below are interval-averaged and are
    # held constant inside a control interval.  Enforcing nonlinear constraints
    # at Radau collocation points would therefore constrain an artificial
    # within-interval trajectory driven by averaged tooth force.  Keep endpoint
    # checking as the default; the switch remains available for experiments with
    # a future phase-resolved force TVP.
    mpc.settings.nl_cons_check_colloc_points = bool(a.nl_cons_collocation_check)
    mpc.settings.store_full_solution = False
    mpc.settings.store_lagr_multiplier = False
    mpc.settings.nlpsol_opts = {
        "ipopt.print_level": 0, "ipopt.sb": "yes", "print_time": 0,
        "ipopt.tol": 1e-6, "ipopt.constr_viol_tol": 1e-7, "ipopt.mu_strategy": "adaptive", "ipopt.max_iter": int(a.max_iter),
        "ipopt.max_wall_time": float(a.max_wall_time_s),
        "ipopt.bound_relax_factor": 0.0,
    }

    eta = model.x["eta"]
    v = model.x["v"]
    omega = model.u["omega"]
    ap = model.u["ap"]
    Phi = ca.DM(pp.Phi)
    omega_hi = float(min(pp.omega_max, omega_cap))
    if omega_hi < pp.omega_min:
        raise ValueError("No admissible spindle speed after the phase-sampling cap.")

    # ------------------------------------------------------------------
    # Stage approximation to the productive Gym reward. Normalize all
    # stages by the running scale for one reference-speed phase step.
    r = pp.base.reward_fn
    if r.w_clip is not None or r.wdot_clip is not None or pp.ap_min < 0:
        raise ValueError("V4 requires unclipped productive reward and nonnegative depth")
    w2 = ca.sumsqr(Phi @ eta) / pp.nS
    v2 = ca.sumsqr(Phi @ v) / pp.nS
    vibration = r.w_weight*w2/r.w_scale**2 + r.wdot_weight*v2/r.wdot_scale**2
    gate = 1.0
    if r.productivity_gate_enabled:
        raw = 1/(1 + w2/r.productivity_w_gate**2
                 + r.productivity_wdot_gate_weight*v2/r.productivity_wdot_gate**2)
        gap = raw - r.productivity_gate_min
        gate = r.productivity_gate_min + 0.5*(gap + ca.sqrt(gap**2 + 1e-16))
    speed = (omega - pp.omega_min)/(pp.omega_max - pp.omega_min)
    cost = (a.vibration_weight*vibration + r.omega_cost_weight*speed**2
            + r.action_weight*(2*speed-1)**2 - r.alive_bonus)
    if pp.control_ap:
        depth_cmd = 2*(ap-pp.ap_min)/(pp.ap_max-pp.ap_min)-1
        cost += (r.ap_action_weight + r.action_weight)*depth_cmd**2
        score = ap / pp.ap_max
    else:
        score = omega / pp.omega_max
    ref = (pp.omega_min + pp.omega_max)/2
    scale = r.running_reward_scale * sched.dtheta / (ref * pp.env_dt)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid running reward scale")
    credit = r.productivity_weight * model.tvp["progress"] * gate * score
    lterm = ref/omega * cost - a.prod_weight * credit / scale
    mterm = a.terminal_weight * vibration
    mpc.set_objective(lterm=lterm, mterm=mterm)
    # do-mpc uses its rterm for action-increment penalties.  Explicitly zero.
    mpc.set_rterm(omega=0.0, ap=0.0)

    # Optional MPC-only admissible operating subset for diagnostic trials.
    # The true plant and model retain their original 400--4000 rpm range.
    omega_floor = _mpc_speed_floor(pp, a)
    if omega_floor > omega_hi:
        raise ValueError("MPC-only speed floor exceeds the admissible spindle maximum.")
    mpc.bounds["lower", "_u", "omega"] = omega_floor
    mpc.bounds["upper", "_u", "omega"] = omega_hi
    if ap_fixed is not None:
        mpc.bounds["lower", "_u", "ap"] = float(ap_fixed)
        mpc.bounds["upper", "_u", "ap"] = float(ap_fixed)
    else:
        # Optional operational floor prevents the safety-first objective from
        # completing a nominal "machining pass" at exactly zero depth.
        ap_lower = max(pp.ap_min, float(a.minimum_cut_depth))
        ap_upper = _mpc_depth_ceiling(pp, a)
        if ap_lower > ap_upper:
            raise ValueError("MPC-only depth ceiling is smaller than the required minimum depth.")
        mpc.bounds["lower", "_u", "ap"] = ap_lower
        mpc.bounds["upper", "_u", "ap"] = ap_upper

    mpc.scaling["_x", "eta"] = 1e-3
    mpc.scaling["_x", "v"] = 1e-1
    mpc.scaling["_x", "qh"] = 1e-3

    # ------------------------------------------------------------------
    # Relax the inner margin only up to the physical envelope.
    # Constraints remain nominal and collocation-point-limited, NOT a robust
    # intersample safety guarantee.  The plant threshold remains unchanged.
    # ------------------------------------------------------------------
    w = ca.mtimes(Phi, eta) / pp.w_limit
    wc = ca.mtimes(model.tvp["phi"].T, eta) / pp.w_limit
    hard_marg = float(a.hard_w_margin)
    if not (0.0 < hard_marg <= 1.0):
        raise ValueError("--hard-w-margin must lie in (0,1].")
    hard_constraints = [("w_hard_up", w), ("w_hard_dn", -w)]
    if a.limit_cutter_w:
        hard_constraints.extend([("wc_hard_up", wc), ("wc_hard_dn", -wc)])
    for nm, ex in hard_constraints:
        mpc.set_nl_cons(nm, ex, ub=hard_marg, soft_constraint=hard_marg < 1,
                        penalty_term_cons=100., maximum_violation=1-hard_marg)

    mpc.set_tvp_fun(mpc_tvp_fun(sched, mpc))

    # ------------------------------------------------------------------
    # Full-horizon sampled-command slew limits, timed by the PREVIOUS hold.
    # do-mpc's ordinary set_nl_cons cannot couple u_k and u_{k-1}; use the
    # documented low-level NLP extension after prepare_nlp().
    # These are ONLY physical sampled actuator slew constraints, not costs.
    # ------------------------------------------------------------------
    mpc.prepare_nlp()
    A_om = float(a.omega_rate) * float(sched.dtheta)
    A_ap = float(a.ap_rate) * float(sched.dtheta)
    Np = int(a.mpc_horizon)

    # do-mpc stage constraints omit the terminal node.
    eta_end = mpc.opt_x["_x", Np, 0, -1, "eta"] * 1e-3
    end = Phi @ eta_end
    if a.limit_cutter_w:
        end = ca.vertcat(end, mpc.opt_p["_tvp", Np, "phi"].T @ eta_end)
    mpc.nlp_cons.append(end / pp.w_limit)
    mpc.nlp_cons_lb.append(-np.ones(end.shape))
    mpc.nlp_cons_ub.append(np.ones(end.shape))
    for k in range(Np):
        om_k = mpc.opt_x["_u", k, 0, "omega"]
        ap_k = mpc.opt_x["_u", k, 0, "ap"]
        if k == 0:
            om_prev = mpc.opt_p["_u_prev", "omega"]
            ap_prev = mpc.opt_p["_u_prev", "ap"]
        else:
            om_prev = mpc.opt_x["_u", k - 1, 0, "omega"]
            ap_prev = mpc.opt_x["_u", k - 1, 0, "ap"]

        # |Delta u_k| <= rate * dtheta/omega_(k-1), omega_(k-1)>0.
        # Using the previous speed is consistent with the interval elapsed
        # between consecutive command applications (not the future hold).
        c_om = ca.vertcat((om_k - om_prev) * om_prev,
                          (om_prev - om_k) * om_prev)
        if k == 0:
            elapsed = mpc.opt_p["_tvp", 0, "previous_delta"]
            c_om -= A_om * elapsed
        mpc.nlp_cons.append(c_om / max(A_om, 1.0))
        mpc.nlp_cons_lb.append(np.full(c_om.shape, -np.inf))
        mpc.nlp_cons_ub.append(np.full(c_om.shape, A_om / max(A_om, 1.0)))

        if ap_fixed is None:
            c_ap = ca.vertcat((ap_k - ap_prev) * om_prev,
                              (ap_prev - ap_k) * om_prev)
            if k == 0:
                c_ap -= A_ap * elapsed
            mpc.nlp_cons.append(c_ap)
            mpc.nlp_cons_lb.append(np.full(c_ap.shape, -np.inf))
            mpc.nlp_cons_ub.append(np.full(c_ap.shape, A_ap))

    mpc.create_nlp()
    return mpc


# ===========================================================================
# MHE
# ===========================================================================
def build_mhe(model, pp: PhasePlant, sched: PhaseSchedule, M: int, a: argparse.Namespace):
    mhe = do_mpc.estimator.MHE(model, p_est_list=[])
    mhe.settings.t_step = sched.dtheta
    mhe.settings.n_horizon = int(a.mhe_horizon)
    mhe.settings.meas_from_data = True
    mhe.settings.store_full_solution = False
    mhe.settings.store_lagr_multiplier = False
    mhe.settings.state_discretization = "collocation"
    mhe.settings.collocation_type = "radau"
    mhe.settings.collocation_deg = int(a.coll_deg)
    mhe.settings.collocation_ni = int(a.coll_ni)
    mhe.settings.nlpsol_opts = {
        "ipopt.print_level": 0, "ipopt.sb": "yes", "print_time": 0,
        "ipopt.tol": 1e-6, "ipopt.constr_viol_tol": 1e-7, "ipopt.mu_strategy": "adaptive", "ipopt.max_iter": int(a.max_iter),
        "ipopt.max_wall_time": float(a.max_wall_time_s),
    }

    K = pp.K
    P_x = np.linalg.inv(np.diag([a.arr_eta**2] * K + [a.arr_v**2] * K
                                + [a.arr_qh**2] * M + [a.arr_dF**2]))
    P_v = np.linalg.inv(np.diag([a.meas_w**2] * pp.nS + [a.meas_wd**2] * pp.nS))
    P_w = np.linalg.inv(np.diag([a.proc_v**2] * K + [a.proc_dF**2]))
    mhe.set_default_objective(P_x=P_x, P_v=P_v, P_w=P_w)

    mhe.scaling["_x", "eta"] = 1e-3
    mhe.scaling["_x", "v"] = 1e-1
    mhe.scaling["_x", "qh"] = 1e-3

    big = 50.0 * pp.w_limit
    mhe.bounds["lower", "_x", "eta"] = -big
    mhe.bounds["upper", "_x", "eta"] = big
    mhe.bounds["lower", "_x", "qh"] = -big
    mhe.bounds["upper", "_x", "qh"] = big
    mhe.bounds["lower", "_u", "omega"] = pp.omega_min
    mhe.bounds["upper", "_u", "omega"] = pp.omega_max
    mhe.bounds["lower", "_u", "ap"] = pp.ap_min
    mhe.bounds["upper", "_u", "ap"] = pp.ap_max

    mhe.set_tvp_fun(mhe_tvp_fun(sched, mhe))
    mhe.setup()
    return mhe


# ===========================================================================
# Verification helpers (used by validation script)
# ===========================================================================
def delay_channel_error(pp: PhasePlant, M: int, n_om: int = 1025) -> float:
    """Sample the full nondimensional band, including DC and modal endpoints."""
    _, D = cheb_lobatto_D(M)
    A, b = -D[1:, 1:], -D[1:, 0]
    if np.max(np.linalg.eigvals(A).real) >= 0:
        return np.inf
    ends = pp.wn[:, None]*pp.p / np.array([pp.omega_min, pp.omega_max])
    grid = np.unique(np.r_[np.linspace(0, ends.max(), max(n_om, int(64*ends.max()))),
                           ends.ravel()])
    eye = np.eye(M)
    return max(abs(np.linalg.solve(1j*x*eye-A, b)[-1] - np.exp(-1j*x)) for x in grid)


def radau_delay_error(pp, M, fraction, degree, elements):
    """Nominal linear transport, sinusoidal boundary evaluated at Radau nodes.

    In tooth-pitch units, one finite element maps z to P z + B u_nodes.
    The harmonic steady response solves (exp(i*x*h) I - P) z = B u_nodes.
    This tests temporal and spatial error together, excluding hold jitter.
    """
    _, D = cheb_lobatto_D(M)
    A, b = -D[1:, 1:], -D[1:, :1]
    h = fraction / elements
    nodes = ca.collocation_points(degree, "radau")
    C = np.asarray(ca.collocation_coeff(nodes)[0]).T
    eye = np.eye(M)
    lhs = np.kron(C[:, 1:], eye) - h*np.kron(np.eye(degree), A)
    rhs = np.c_[-np.kron(C[:, :1], eye), h*np.kron(np.eye(degree), b)]
    step = np.linalg.solve(lhs, rhs)[-M:]
    P, B = step[:, :M], step[:, M:]
    if np.max(np.abs(np.linalg.eigvals(P))) >= 1:
        raise ValueError("Unstable discretized delay channel")
    ends = pp.wn[:, None]*pp.p / np.array([pp.omega_min, pp.omega_max])
    x = np.unique(np.r_[np.linspace(0, ends.max(), 4097), ends.ravel()])
    def error(w):
        drive = B @ np.exp(1j*w*h*np.asarray(nodes))
        z = np.linalg.solve(np.exp(1j*w*h)*eye - P, drive)
        return abs(z[-1] - np.exp(-1j*w))
    return float(np.max([error(w) for w in x]))


def auto_delay_order(pp: PhasePlant, tol: float, M_min: int = 6, M_max: int = 48) -> int:
    """Smallest even M whose delay-channel error meets `tol`."""
    for M in range(M_min, M_max + 1, 2):
        if delay_channel_error(pp, M) <= tol:
            return M
    raise ValueError(f"Delay error exceeds {tol:g} through M={M_max}")


# ===========================================================================
# Closed loop (phase-synchronous execution on the time-domain gym plant)
# ===========================================================================
def _sf(v, d=float("nan")):
    try:
        o = float(v)
    except Exception:
        return float(d)
    return o if np.isfinite(o) else float(d)


def _json(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    return v


def _proc(info, plant):
    pr = face_milling_process_from_info(info, plant)
    for k in ("cutter_x", "cutter_y", "feed_progress", "feed_distance_m", "spindle_phase_rad"):
        if k in info:
            pr[k] = _sf(info[k])
    if "w_sensor" in info:
        ws = np.asarray(info["w_sensor"], dtype=np.float64).reshape(-1)
        pr["max_abs_w_m"] = float(np.max(np.abs(ws))) if ws.size else float("nan")
    if "F_total_N" in info:
        f = np.asarray(info["F_total_N"], dtype=np.float64).reshape(-1)
        if f.size >= 3:
            pr["Fx_N"], pr["Fy_N"], pr["Fz_N"] = _sf(f[0]), _sf(f[1]), _sf(f[2])
            pr["F_mag_N"] = _sf(float(np.linalg.norm(f)))
    return {k: _sf(pr.get(k, np.nan)) for k in PROCESS_KEYS}


def _deint(xm, Kf):
    x = np.asarray(xm, dtype=np.float64).reshape(-1)
    return np.concatenate([x[0::2], x[1::2]])


def _mpc_speed_floor(pp: PhasePlant, a: argparse.Namespace) -> float:
    """Experimental MPC-only floor; does not modify the Gym plant or MHE."""
    rpm = getattr(a, "mpc_omega_floor_rpm", None)
    floor = pp.omega_min if rpm is None else max(pp.omega_min, float(rpm) * (2.0 * np.pi / 60.0))
    return float(floor)


def _mpc_depth_ceiling(pp: PhasePlant, a: argparse.Namespace) -> float:
    """Experimental MPC-only upper bound, leaving plant limits untouched."""
    value = getattr(a, "mpc_ap_ceiling_mm", None)
    return float(pp.ap_max if value is None else min(pp.ap_max, float(value)))


def _interval_safety_ratio(current_w: np.ndarray, current_v: np.ndarray,
                           dt: float, gain: float, last_interval_peak: float,
                           w_limit: float) -> float:
    """Conservative measured/first-order risk INDICATOR, not a future bound."""
    predicted = float(np.max(np.abs(current_w) + gain * dt * np.abs(current_v)))
    return max(predicted, float(last_interval_peak)) / max(float(w_limit), 1e-15)


def _phase_hold_samples(omega: float, env_dt: float, dtheta: float,
                        phase_error: float = 0.0) -> int:
    """Integer ZOH samples with bounded phase-grid drift (error feedback).

    Previous phase_error = theta_actual - (theta_origin + k*dtheta).
    This compensates the previous rounding error instead of accumulating it.
    Residual after a completed constant-speed hold <= omega*env_dt/2 provided
    the target requires at least one sample.  No plant step is shortened.
    """
    if omega <= 0 or env_dt <= 0 or dtheta <= 0:
        raise ValueError("Positive omega, env_dt and dtheta required.")
    target = (dtheta - phase_error) / (omega * env_dt)
    return max(1, int(np.floor(target + 0.5)))


def _project_realized_rate_limits(u_cmd: np.ndarray, u_prev: np.ndarray,
                                  pp: PhasePlant, dtheta: float,
                                  omega_hi: float, omega_rate: float,
                                  ap_rate: float, ap_fixed: float | None,
                                  previous_dt: float | None = None,
                                  omega_floor: float | None = None,
                                  ap_ceiling: float | None = None,
                                  phase_error: float = 0.0) -> tuple[np.ndarray, int, float]:
    """Project onto sampled-command slew limits using the PREVIOUS hold duration.

    A control change u_k-u_(k-1) occurs after the elapsed interval dt_(k-1).
    In the first step, where no preceding controlled interval exists, use
    dtheta/omega_prev as the nominal initialization interval. This matches
    the MPC horizon constraint and avoids self-referential (future-duration)
    rate bounds. The plant's actual dt remains unchanged.
    """
    u = np.asarray(u_cmd, dtype=np.float64).reshape(-1).copy()
    prev = np.asarray(u_prev, dtype=np.float64).reshape(-1)
    dt_prev = (float(previous_dt) if previous_dt is not None else
               float(dtheta) / max(float(prev[0]), 1e-12))
    if not np.isfinite(dt_prev) or dt_prev <= 0.0:
        raise ValueError("Previous actuator-hold duration must be positive and finite.")
    om_step = max(float(omega_rate), 0.0) * dt_prev
    lo = max(pp.omega_min, float(omega_floor) if omega_floor is not None else pp.omega_min)
    if lo > min(omega_hi, prev[0] + om_step) + 1e-12:
        raise ValueError("MPC speed floor cannot be reached under the actuator slew limit.")
    u[0] = np.clip(u[0], max(lo, prev[0] - om_step),
                   min(omega_hi, prev[0] + om_step))
    if ap_fixed is not None:
        u[1] = float(ap_fixed)
    else:
        ap_step = max(float(ap_rate), 0.0) * dt_prev
        hi = min(pp.ap_max, float(ap_ceiling) if ap_ceiling is not None else pp.ap_max)
        if hi < max(pp.ap_min, prev[1] - ap_step) - 1e-12:
            raise ValueError("MPC depth ceiling cannot be reached under the actuator slew limit.")
        u[1] = np.clip(u[1], max(pp.ap_min, prev[1] - ap_step),
                       min(hi, prev[1] + ap_step))
    n_hold = _phase_hold_samples(float(u[0]), float(pp.env_dt),
                                 float(dtheta), float(phase_error))
    return u, n_hold, float(n_hold * pp.env_dt)

def _delay_history_state(theta_now: float, pp: PhasePlant, M: int,
                         theta_hist: list[float], wc_hist: list[float]) -> np.ndarray:
    """Fallback approximation of q(xi,theta)=w_c(theta-p*xi).

    Instantaneous modal reconstruction from two sensors is not unique for three
    modes.  Do NOT overwrite a successful dynamically estimated MHE history with
    this fallback. Before one pitch is observed, hold the oldest known sample.
    """
    xi, _ = cheb_lobatto_D(int(M))
    targets = float(theta_now) - pp.p * xi[1:]
    if not theta_hist:
        return np.zeros(int(M), dtype=np.float64)
    th = np.asarray(theta_hist, dtype=np.float64)
    wc = np.asarray(wc_hist, dtype=np.float64)
    # hist is monotone in the normal unwrapped phase convention; sort defensively.
    order = np.argsort(th)
    th = th[order]
    wc = wc[order]
    return np.interp(targets, th, wc, left=wc[0], right=wc[-1]).astype(np.float64)


def _hysteretic_guard_active(latched: bool, risk: float, entry: float,
                             release: float, enabled: bool) -> bool:
    """Pure Schmitt-trigger decision; 0 <= release <= entry <= 1."""
    if not enabled:
        return False
    return bool(risk >= (release if latched else entry))


def _apply_mhe_delay_policy(x_hat: np.ndarray, *, policy: str, mhe_ready: bool,
                            K: int, M: int, theta_now: float, pp: PhasePlant,
                            theta_hist: list[float], wc_hist: list[float],
                            qh_pinv: np.ndarray, phi_now: np.ndarray) -> tuple[np.ndarray, str]:
    """Construct a coherent MPC initial delay state without reading plant truth.

    ``estimated`` trusts the MHE's internally constrained delay-transport state
    when the MHE horizon is populated and the optimization succeeded.  Unlike
    the older logic, it does NOT discard the successful MHE delay estimate.
    ``modal-history`` interpolates the past MHE-reconstructed cutter displacement
    to form the delay line; it is an alternative approximation for A/B testing.
    ``pinv`` exactly preserves the legacy sensor pseudoinverse history.

    Pseudoinverse history is unavoidable during initial MHE warm-up or failure.
    Both output and delay-channel accuracy must be checked against ground truth
    *only in evaluation diagnostics*, never inside this helper.
    """
    out = np.asarray(x_hat, dtype=np.float64).reshape(-1, 1).copy()
    if policy == "estimated" and mhe_ready:
        return out, "estimated"
    if policy == "modal-history" and mhe_ready:
        wc_hist[-1] = float(np.asarray(phi_now).reshape(-1) @ out[:K, 0])
        out[2*K:2*K+M, 0] = _delay_history_state(
            theta_now, pp, M, theta_hist, wc_hist)
        return out, "modal-history"
    out[2*K:2*K+M, 0] = np.asarray(qh_pinv).reshape(-1)
    return out, "pinv-fallback" if policy != "pinv" else "pinv"


def _feasible(solver, tol=1e-6):
    """Check primal residuals in the supplied NLP coordinates."""
    for values, lower, upper in (
        (solver.opt_g_num, solver.nlp_cons_lb, solver.nlp_cons_ub),
        (solver.opt_x_num.cat, solver._lb_opt_x.cat, solver._ub_opt_x.cat),
    ):
        x, lo, hi = (np.asarray(t, dtype=float).ravel() for t in (values, lower, upper))
        if not (np.isfinite(x).all() and (x >= lo-tol).all() and (x <= hi+tol).all()):
            return False
    return True


def run_episode(env, pp: PhasePlant, model, M, a, *, seed, reset_options, metadata):
    plant = env.unwrapped.plant
    K = pp.K
    dtheta = a.dtheta_frac * pp.p

    obs, rinfo = env.reset(seed=seed, options=reset_options)
    # Evaluation-only initial state needed for an actual paired reset contract.
    # This information is never supplied to the optimizer or state estimator.
    rinfo = dict(rinfo)
    initial_modal = np.asarray(env.unwrapped._state, dtype=np.float64).reshape(-1)
    if not initial_modal.size or not np.all(np.isfinite(initial_modal)):
        raise RuntimeError("Invalid initial modal state in NMPC simulation")
    rinfo["x_modal"] = initial_modal.tolist()
    oa = np.asarray(obs, dtype=np.float64).reshape(-1)
    if oa.size < 2*pp.nS+2 or not np.isfinite(oa).all():
        raise FloatingPointError("Invalid initial sensor or cutter coordinates")
    ap_fixed = None
    if not pp.control_ap and a.safety_guard:
        raise ValueError("Depth-retreat guard is only available for roughing")
    if not pp.control_ap:
        ap_fixed = float(rinfo["ap_fixed_mm"])
        if not (0 < ap_fixed and pp.ap_min <= ap_fixed <= pp.ap_max):
            raise ValueError("Invalid known finishing depth")

    # C3: a dtheta-rad interval lasts dtheta/omega s and cannot be shorter than
    # the plant sampling period -> omega <= dtheta/dt_env.
    omega_cap = dtheta / pp.env_dt if a.omega_sampling_cap else float("inf")
    omega_hi = float(min(pp.omega_max, omega_cap))
    omega_floor = _mpc_speed_floor(pp, a)
    ap_ceiling = _mpc_depth_ceiling(pp, a)
    if omega_floor > omega_hi:
        raise ValueError("MPC speed floor exceeds the maximum speed.")
    if ap_fixed is not None and ap_ceiling < ap_fixed:
        raise ValueError("MPC-only depth cap is below the episode-fixed cutting depth.")

    sched = PhaseSchedule(pp, dtheta, a.sharp, a.n_quad)
    xc, yc = pp.cutter_from_obs(oa)
    theta_now = float(rinfo["spindle_phase_rad"])
    phase_origin = theta_now
    sched.set_now(theta_now, xc, yc)

    mpc = build_mpc(model, pp, sched, M, a, ap_fixed, omega_cap)
    mhe = build_mhe(model, pp, sched, M, a)
    if a.compile_nlp:
        # Compilation is optional: it does not change the NLP or discretization.
        # Keep generated C/shared libraries in a temporary directory, not the repo.
        lib_suffix = (".dll" if sys.platform == "win32" else
                      ".dylib" if sys.platform == "darwin" else ".so")
        prefix = Path(a.nlp_compile_dir) / f"seed{seed}_mpc"
        mpc.compile_nlp(cname=str(prefix) + ".c", libname=str(prefix) + lib_suffix,
                        overwrite=True)
        prefix = Path(a.nlp_compile_dir) / f"seed{seed}_mhe"
        mhe.compile_nlp(cname=str(prefix) + ".c", libname=str(prefix) + lib_suffix,
                        overwrite=True)

    z0m = pp.modal_from_obs(oa)
    phi0 = pp.phi_at(xc, yc)
    wc0 = float(phi0 @ z0m[:K])
    x0 = np.concatenate([z0m[:K], z0m[K:], np.full(M, wc0), [0.0]]).reshape(-1, 1)
    u0 = np.array([[float(np.clip(0.5 * (pp.omega_min + omega_hi), omega_floor, omega_hi))],
                   [ap_fixed if ap_fixed is not None else
                    max(pp.ap_min, float(a.minimum_cut_depth))]])
    mhe.x0 = x0
    mhe.u0 = u0
    mhe.set_initial_guess()
    mpc.x0 = x0
    mpc.u0 = u0
    mpc.set_initial_guess()

    u_prev = u0.reshape(-1).copy()
    previous_hold_dt = None
    previous_interval_peak = 0.0

    logs = dict(times=[], observations=[], physical_signals=[], x_modal=[], actions=[],
                physical_actions=[], rewards=[], w_sensor=[], wdot_sensor=[],
                process={k: [] for k in PROCESS_KEYS})
    d = dict(feasible=[], fallback_used=[], solve_time_s=[], mhe_solve_ok=[],
             mpc_finite_output=[], mhe_finite_output=[],
             mhe_solve_time_s=[], mhe_output_err=[], mhe_modal_err=[], ekf_output_err=[],
             ekf_modal_err=[], dtheta_realized=[], rate_clip_active=[], n_hold=[],
             u_applied_omega=[], u_applied_ap=[], dt_interval_s=[],
             phase_grid_error_rad=[],
             mpc_solver_success=[], mpc_return_status=[],
             mhe_solver_success=[], mhe_return_status=[],
             safety_guard_active=[], safety_guard_ratio=[],
             delay_history_span_rad=[],
             measured_w_ratio=[], measured_velocity_ratio=[],
             previous_interval_peak_ratio=[],
             cutter_reconstruction_error_over_wlimit=[],
             mhe_history_disagreement_rms=[], mhe_meas_residual_rms=[],
             mhe_history_policy_used=[], mhe_disturbance_accel=[])

    reason = None
    term_f = trunc_f = passed = False
    step = 0
    n_ctrl = 0
    t0 = time.time()
    x_hat = x0.copy()
    guard_latched = False

    # Maintain a diagnostic/fallback phase history, but retain successfully
    # MHE-estimated transport states in the actual NMPC state by default.
    delay_theta_hist: list[float] = [float(theta_now)]
    delay_wc_hist: list[float] = [float(wc0)]

    while step < a.max_env_steps:
        # Only the last Ne-1 measurements are needed by make_step.
        # Discard duplicate do-mpc archives without resetting the NLP warm start.
        mpc.data.init_storage()
        if len(mhe.data._y) >= a.mhe_horizon:
            recent = mhe.data._y[1:].copy()
            mhe.data.init_storage()
            mhe.data._y = recent
        tA = time.perf_counter()
        try:
            u_candidate = np.asarray(mpc.make_step(x_hat), dtype=np.float64).reshape(-1)
            finite_u = bool(np.all(np.isfinite(u_candidate)))
        except RuntimeError as exc:
            warnings.warn(f"Solver exception: {exc}")
            u_candidate, finite_u = u_prev.copy(), False
        d["solve_time_s"].append(time.perf_counter() - tA)
        stats = mpc.solver_stats if finite_u else {"return_status": "invalid_output_or_exception"}
        solver_ok = bool(finite_u and stats.get("success", False))
        d["mpc_finite_output"].append(finite_u)
        d["mpc_solver_success"].append(solver_ok)
        d["mpc_return_status"].append(str(stats.get("return_status", "unavailable")))
        ok = solver_ok and _feasible(mpc)
        d["feasible"].append(ok)
        d["fallback_used"].append(not ok)

        if ok:
            u = u_candidate.copy()
        else:
            # Never warm-start the next iteration with a rejected solution.
            mpc.x0, mpc.u0 = x_hat, u_prev.reshape(-1, 1)
            mpc.set_initial_guess()
            mpc.flags["initial_run"] = False
            # Best-effort backup only. Never apply a failed NLP iterate and
            # do not simply hold an aggressive cutting condition.  Hold spindle
            # speed and retreat axial depth by one physically rate-limited move.
            u = u_prev.copy()
            if ap_fixed is None:
                dt_nom = dtheta / max(u_prev[0], 1e-12)
                u[1] = max(max(pp.ap_min, float(a.minimum_cut_depth)),
                           u_prev[1] - float(a.ap_rate) * dt_nom)

        # First-order heuristic only, with no acceleration bound.
        # |w(t+dt)| approximately |w(t)| + dt*|wdot(t)|, evaluated with the candidate hold
        # duration.  When model mismatch or a fast transient consumes the safety
        # headroom, retreat depth before the simulator's hard displacement stop.
        meas_now = pp.meas_from_obs(oa)
        w_now = meas_now[:pp.nS] * pp.w_obs
        wd_now = meas_now[pp.nS:] * pp.wd_obs
        dt_guard = dtheta / max(float(u[0]), 1e-12)
        guard_ratio = _interval_safety_ratio(
            w_now, wd_now, dt_guard, float(a.safety_guard_gain),
            previous_interval_peak, pp.w_limit)
        d["previous_interval_peak_ratio"].append(previous_interval_peak / pp.w_limit)
        d["measured_w_ratio"].append(float(np.max(np.abs(w_now)) / max(pp.w_limit, 1e-15)))
        d["measured_velocity_ratio"].append(float(
            np.max(dt_guard * np.abs(wd_now)) / max(pp.w_limit, 1e-15)))
        # Schmitt-trigger-like safety state: enter early, stay in retreat mode
        # until the measured envelope has clearly returned below the lower
        # threshold. This removes noisy switching of the emergency intervention.
        guard_latched = _hysteretic_guard_active(
            guard_latched, guard_ratio, float(a.safety_guard_margin),
            float(a.guard_release_margin), bool(a.safety_guard))
        guard_active = guard_latched
        if guard_active and ap_fixed is None:
            u[1] = min(float(u[1]),
                       max(max(pp.ap_min, float(a.minimum_cut_depth)),
                           u_prev[1] - float(a.ap_rate) * dt_guard))
        d["safety_guard_active"].append(guard_active)
        d["safety_guard_ratio"].append(guard_ratio)

        # Final implementation projection uses the integer hold time actually
        # realized by the simulator, eliminating the 4-5% rate-limit overshoot
        # visible with nominal phase-time clipping.
        u_raw = u.copy()
        # Align the time-domain integer ZOH intervals to the MHE/NMPC phase
        # grid.  The grid is uniform in theta, the plant remains time-domain.
        phase_error = theta_now - (phase_origin + n_ctrl * dtheta)
        u, n_hold, dt_real = _project_realized_rate_limits(
            u, u_prev, pp, dtheta, omega_hi, a.omega_rate, a.ap_rate,
            ap_fixed, previous_dt=previous_hold_dt,
            omega_floor=omega_floor, ap_ceiling=ap_ceiling,
            phase_error=phase_error
        )
        tol = 1e-6 * np.maximum(1.0, np.abs(u_raw))
        d["rate_clip_active"].append(bool(np.any(np.abs(u - u_raw) > tol)))

        # Synchronize do-mpc's previous-input parameter with the command that is
        # actually sent to the plant.
        low = np.asarray(plant._ctrl_low, dtype=np.float64)
        high = np.asarray(plant._ctrl_high, dtype=np.float64)
        an = np.clip(2.0 * (u[: low.size] - low) / (high - low) - 1.0, -1.0, 1.0)

        d["n_hold"].append(int(n_hold))
        d["u_applied_omega"].append(float(u[0]))
        d["u_applied_ap"].append(float(u[1]))
        d["dt_interval_s"].append(float(dt_real))
        theta_before = theta_now
        done = False
        measured_peak_this_interval = 0.0
        for hold_index in range(n_hold):
            obs, rew, term, trunc, info = env.step(an)
            applied = np.array([info["omega_rad_s"], info["ap_mm"]], dtype=float)
            if not np.allclose(applied, u, rtol=1e-6, atol=1e-6):
                raise RuntimeError(f"Command mismatch {u} vs {applied}")
            oa = np.asarray(obs, dtype=np.float64).reshape(-1)
            if not np.isfinite(oa).all():
                raise FloatingPointError("Invalid MHE observation")
            logs["actions"].append(an.tolist())
            logs["physical_actions"].append([float(u[0]), float(u[1])])
            logs["observations"].append(oa.tolist())
            ws = np.asarray(info["w_sensor"], dtype=float).reshape(-1)
            wds = np.asarray(info["wdot_sensor"], dtype=float).reshape(-1)
            peak = float(info["max_displacement_m"])
            if (ws.size != pp.nS or wds.size != pp.nS or not np.isfinite(peak)
                    or peak < 0 or not np.isfinite(ws).all() or not np.isfinite(wds).all()):
                raise FloatingPointError("Invalid sensor or substep safety data")
            measured_peak_this_interval = max(measured_peak_this_interval, peak)
            logs["w_sensor"].append(ws.tolist())
            logs["wdot_sensor"].append(wds.tolist())
            logs["physical_signals"].append(np.concatenate([ws, wds]).tolist())
            if "x_modal" in info:
                logs["x_modal"].append(np.asarray(info["x_modal"], dtype=np.float64).reshape(-1).tolist())
            for k2, v2 in _proc(info, plant).items():
                logs["process"][k2].append(v2)
            logs["rewards"].append(float(rew))
            logs["times"].append(float(info.get("t", (step + 1) * pp.env_dt)))
            step += 1
            if term or trunc:
                term_f, trunc_f = bool(term), bool(trunc)
                reason = info.get("termination_reason")
                if not reason:
                    reason = ("environment_terminated" if term else "environment_time_limit")
                passed = bool(info.get("pass_completed") or reason in PASS_COMPLETED_REASONS)
                done = True
                break
            if step >= a.max_env_steps:
                trunc_f = True
                reason = "max_env_steps"
                done = True
                break

        # Guard for the NEXT optimization uses the largest observation from
        # this hold, not merely its final potentially zero-crossing sample.
        previous_interval_peak = measured_peak_this_interval

        # ---- re-synchronise the schedule to the plant's OWN spindle phase ----
        xc, yc = pp.cutter_from_obs(oa)
        theta_now = float(info["spindle_phase_rad"])
        if not np.isclose(theta_now - theta_before, applied[0]*(hold_index+1)*pp.env_dt,
                          rtol=1e-6, atol=1e-9):
            raise RuntimeError("Spindle phase and applied command disagree")
        d["dtheta_realized"].append(float(theta_now - theta_before))
        d["phase_grid_error_rad"].append(
            float(theta_now - (phase_origin + (n_ctrl + 1) * dtheta)))
        sched.set_now(theta_now, xc, yc)

        # Direct sensor-to-retained-mode reconstruction is used only to maintain
        # the deterministic delay embedding.  MHE still estimates eta, v and dF.
        zm_direct = pp.modal_from_obs(oa)
        phi_direct = pp.phi_at(xc, yc)
        wc_direct = float(phi_direct @ zm_direct[:K])
        # Evaluation-only diagnostic: the simulator exposes its full modal
        # state in info, but this quantity NEVER feeds the controller.
        # A large error here identifies the 2-sensor -> 3-mode pseudoinverse
        # as a likely source of wrong regenerative-delay predictions.
        if "x_modal" in info:
            full_eta = _deint(info["x_modal"], pp.K_full)[:pp.K_full]
            wc_true = float(pp._phi_full(xc, yc) @ full_eta)
            d["cutter_reconstruction_error_over_wlimit"].append(
                abs(wc_direct - wc_true) / max(pp.w_limit, 1e-15))
        delay_theta_hist.append(float(theta_now))
        delay_wc_hist.append(wc_direct)
        # Retain a little more than one tooth pitch for interpolation.
        cutoff = float(theta_now - 1.25 * pp.p)
        while len(delay_theta_hist) > 2 and delay_theta_hist[1] < cutoff:
            del delay_theta_hist[0]
            del delay_wc_hist[0]
        qh_hist = _delay_history_state(theta_now, pp, M, delay_theta_hist, delay_wc_hist)
        d["delay_history_span_rad"].append(float(delay_theta_hist[-1] - delay_theta_hist[0]))

        u = applied
        mpc.u0 = u.reshape(-1, 1)
        y = np.concatenate([pp.meas_from_obs(oa), u]).reshape(-1, 1)
        n_ctrl += 1
        # do-mpc otherwise pads missing samples and propagates their fitted
        # trajectory into the arrival cost of the first real window.
        warm = len(mhe.data._y) + 1 < a.mhe_horizon
        finite_x = False
        stats = {"return_status": "collecting_measurements"}
        tB = time.perf_counter()
        if warm:
            mhe.data.update(_y=y)
        else:
            try:
                x_mhe = np.asarray(mhe.make_step(y), dtype=float).reshape(-1, 1)
                finite_x = bool(np.isfinite(x_mhe).all())
                stats = mhe.solver_stats
            except RuntimeError as exc:
                warnings.warn(f"MHE exception: {exc}")
                stats = {"return_status": "solver_exception"}
        d["mhe_solve_time_s"].append(0.0 if warm else time.perf_counter() - tB)
        mhe_solver_ok = bool(finite_x and stats.get("success", False))
        d["mhe_finite_output"].append(finite_x)
        d["mhe_solver_success"].append(mhe_solver_ok)
        d["mhe_return_status"].append(str(stats.get("return_status", "unavailable")))
        eok = mhe_solver_ok and _feasible(mhe)
        if eok and not warm:
            x_hat = x_mhe
        else:
            # During MHE warm-up/failure use directly reconstructed retained
            # modes.  The delay line is supplied separately from phase history.
            x_hat = np.concatenate([zm_direct[:K], zm_direct[K:],
                                    qh_hist, [0.0]]).reshape(-1, 1)
            if not warm:
                # Rebuild a complete measurement window after estimator failure.
                mhe.data.init_storage()
                mhe.x0, mhe.u0 = x_hat, u.reshape(-1, 1)
                mhe.set_initial_guess()
                mhe.flags["initial_run"] = False
        # A solved MHE includes a dynamically constrained estimate of the
        # transport history. Overwriting it with two-sensor pseudoinverse data
        # discards information from its time-window and can corrupt regeneration.
        # Keep legacy behavior selectable for an exact A/B comparison.
        mhe_ready = bool(eok and not warm)
        if mhe_ready:
            disagreement = float(np.sqrt(np.mean(
                (x_hat[2*K:2*K+M, 0] - qh_hist)**2))
                / max(pp.w_limit, 1e-15))
        else:
            disagreement = float("nan")
        d["mhe_history_disagreement_rms"].append(disagreement)
        x_hat, policy_used = _apply_mhe_delay_policy(
            x_hat, policy=a.mhe_history_policy, mhe_ready=mhe_ready,
            K=K, M=M, theta_now=theta_now, pp=pp,
            theta_hist=delay_theta_hist, wc_hist=delay_wc_hist,
            qh_pinv=qh_hist, phi_now=phi_direct)
        d["mhe_history_policy_used"].append(policy_used)
        # Residual in the actual normalized measurement channels (not truth).
        est_ob = np.concatenate([pp.Phi @ x_hat[:K, 0] / pp.w_obs,
                                 pp.Phi @ x_hat[K:2*K, 0] / pp.wd_obs])
        d["mhe_meas_residual_rms"].append(float(np.sqrt(
            np.mean((est_ob - pp.meas_from_obs(oa))**2))))
        d["mhe_disturbance_accel"].append(float(x_hat[-1, 0]))
        d["mhe_solve_ok"].append(mhe_ready)

        if "x_modal" in info:
            zt = _deint(info["x_modal"], pp.K_full)[np.concatenate([pp.sel, pp.K_full + pp.sel])]
            wt = pp.Phi @ zt[:K]
            we = pp.Phi @ x_hat[:K, 0]
            oe = float(np.linalg.norm(we - wt) / (np.linalg.norm(wt) + 1e-12))
            me = float(np.linalg.norm(x_hat[:K, 0] - zt[:K]) / (np.linalg.norm(zt[:K]) + 1e-12))
            d["mhe_output_err"].append(oe)
            d["ekf_output_err"].append(oe)
            d["mhe_modal_err"].append(me)
            d["ekf_modal_err"].append(me)

        u_prev = u.copy()
        previous_hold_dt = dt_real
        if a.progress_every and n_ctrl % int(a.progress_every) == 0:
            el = time.time() - t0
            feed_progress_pct = 100.0 * max(0.0, 1.0 - xc / max(pp.L1, 1e-12))
            wmax = float(np.max(np.abs(np.asarray(logs["w_sensor"])))) if logs["w_sensor"] else 0.0
            simulated_seconds = float(logs["times"][-1]) if logs["times"] else float(step * pp.env_dt)
            print(f"      [{n_ctrl:5d} ctrl / {step:6d} env steps] wall={el:6.1f}s sim={simulated_seconds:.3f}s "
                  f"({1e3*el/max(n_ctrl,1):.0f} wall-ms/ctrl) "
                  f"feed={feed_progress_pct:.1f}% omega={u[0]:7.1f} ap={u[1]:6.3f} "
                  f"peak|w|_so_far={wmax:.2e} mpc_ok={100*np.mean(d['feasible']):.0f}% "
                  f"guard={d['safety_guard_ratio'][-1] if d['safety_guard_ratio'] else float('nan'):.2f}", flush=True)
        if done:
            break

    wall = time.time() - t0
    warr = np.asarray(logs["w_sensor"], dtype=np.float64)
    maxw = float(np.max(np.abs(warr))) if warr.size else float("nan")
    dth = np.asarray(d["dtheta_realized"], dtype=np.float64)
    dth_full = dth[:-1] if dth.size > 1 else dth
    dth_err = (float(np.max(np.abs(dth_full - dtheta)) / dtheta)
               if dth_full.size else float("nan"))
    # Full-step physical outcome integration. V4 logs every accepted env step.
    force_values = np.asarray(logs["process"]["F_mag_N"], dtype=np.float64)
    valid_force = force_values[np.isfinite(force_values)]
    ae_vals = np.asarray(logs["process"].get("ae_mm", []), dtype=np.float64)
    if ae_vals.size and not np.all(np.isfinite(ae_vals)):
        ae_vals = np.where(np.isfinite(ae_vals), ae_vals, pp.ae)
    feed_vals = np.asarray(logs["process"].get("feed_progress", []), dtype=np.float64)
    if feed_vals.size and np.isfinite(feed_vals[-1]):
        final_feed_progress = float(feed_vals[-1])
    elif logs["observations"]:
        final_feed_progress = float(1.0 - logs["observations"][-1][-2])
    else:
        final_feed_progress = float("nan")
    oms = np.asarray([pa[0] for pa in logs["physical_actions"]], dtype=np.float64)
    aps = np.asarray([pa[1] for pa in logs["physical_actions"]], dtype=np.float64)
    if ae_vals.size != aps.size:
        ae_vals = np.full(aps.size, float(pp.ae))
    nominal_volume = float(np.sum(
        (pp.ft * pp.N / (2.0 * np.pi)) * oms * np.maximum(aps, 0.0)
        * np.maximum(ae_vals, 0.0) * pp.env_dt))
    physical_duration = float(logs["times"][-1]) if logs["times"] else float("nan")
    uo = np.asarray(d["u_applied_omega"], dtype=np.float64)
    ua = np.asarray(d["u_applied_ap"], dtype=np.float64)
    dti = np.asarray(d["dt_interval_s"], dtype=np.float64)
    if uo.size > 1:
        # Commands changed after the preceding hold interval (dt_i, not dt_(i+1)).
        om_rate = float(np.max(np.abs(np.diff(uo)) / np.maximum(dti[:-1], 1e-30)))
        ap_rate = float(np.max(np.abs(np.diff(ua)) / np.maximum(dti[:-1], 1e-30)))
    else:
        om_rate = ap_rate = float("nan")
    print(f"    seed {seed}: env_steps={len(logs['rewards'])} return={sum(logs['rewards']):.1f} "
          f"pass={'Y' if passed else 'N'} reason={reason} max|w|={maxw:.3e} "
          f"mpc_ok={100*np.mean(d['feasible']) if d['feasible'] else 0:.0f}% "
          f"mhe_accepted={100*np.mean(d['mhe_solve_ok']) if d['mhe_solve_ok'] else 0:.0f}% wall={wall:.1f}s")
    print(f"      omega [rad/s] {oms.min():.1f}..{oms.max():.1f} (span {oms.max()-oms.min():.1f}); "
          f"ap [mm] {aps.min():.3f}..{aps.max():.3f}")
    print(f"      max accumulated phase-grid error: "
          f"{np.max(np.abs(d['phase_grid_error_rad'])) if d['phase_grid_error_rad'] else float('nan'):.4g} rad")
    print(f"      dtheta nominal {dtheta:.4f} rad, realized "
          f"{np.mean(dth_full) if dth_full.size else float('nan'):.4f} +- "
          f"{np.std(dth_full) if dth_full.size else float('nan'):.4f} "
          f"(max rel dev {dth_err:.1%}, completed intervals only); "
          f"n_hold {int(np.min(d['n_hold'])) if d['n_hold'] else 0}"
          f"..{int(np.max(d['n_hold'])) if d['n_hold'] else 0} env steps")
    print(f"      realized rates (per control interval): |d omega/dt|max "
          f"{om_rate:.3g} rad/s^2 (limit {a.omega_rate:g}), |d ap/dt|max "
          f"{ap_rate:.3g} mm/s (limit {a.ap_rate:g})")
    print(f"      external rate clip active on "
          f"{100*np.mean(d['rate_clip_active']) if d['rate_clip_active'] else 0:.1f}% of steps "
          f"(projection uses realized integer hold time); safety guard active on "
          f"{100*np.mean(d['safety_guard_active']) if d['safety_guard_active'] else 0:.1f}%")

    return {
        "controller": "mpc", "estimator": "mhe-phase", "metadata": metadata,
        "run_budget_env_steps": int(a.max_env_steps),
        "scenario_seed": int(seed), "reset_options": reset_options,
        "reset_info": _json(dict(rinfo)),
        "y_line_m": _sf(rinfo.get("y_cutter", np.nan)),
        "ap_fixed_mm": _sf(ap_fixed) if ap_fixed is not None else float("nan"),
        **{k: logs[k] for k in ("times", "observations", "physical_signals", "x_modal",
                                "actions", "physical_actions", "rewards", "w_sensor",
                                "wdot_sensor")},
        "process": logs["process"],
        "return": float(sum(logs["rewards"])), "length": int(len(logs["rewards"])),
        "terminated": term_f, "truncated": trunc_f, "pass_completed": passed,
        "termination_reason": reason,
        "mpc_diagnostics": d,
        "mhe": {"estimator": "mhe-phase", "n_modes": pp.K, "n_delay": M,
                "n_states": int(2 * pp.K + M + 1), "n_measurements": int(2 * pp.nS),
                "dtheta_rad": dtheta,
                "mean_output_err": float(np.mean(d["mhe_output_err"])) if d["mhe_output_err"] else float("nan"),
                "final_modal_err": float(d["mhe_modal_err"][-1]) if d["mhe_modal_err"] else float("nan")},
        "ekf": {"feedback": "mhe-phase", "n_measurements": int(2 * pp.nS),
                "n_states": int(2 * pp.K + M + 1), "observability_rank": None,
                "observability_full": None, "process_noise_scale": float(a.proc_v),
                "measurement_noise_scale": float(a.meas_w), "mean_nis": float("nan"),
                "mean_output_err": float(np.mean(d["mhe_output_err"])) if d["mhe_output_err"] else float("nan"),
                "final_modal_err": float(d["mhe_modal_err"][-1]) if d["mhe_modal_err"] else float("nan")},
        "summary": {
            "return": float(sum(logs["rewards"])), "length": int(len(logs["rewards"])),
            "max_abs_w_m": maxw,
            "rms_w_m": float(np.sqrt(np.mean(warr**2))) if warr.size else float("nan"),
            "duration_s": physical_duration,
            "nominal_removed_volume_mm3": nominal_volume,
            "mean_nominal_mrr_mm3_s": float(nominal_volume / physical_duration) if physical_duration > 0 else float("nan"),
            "rms_force_N": float(np.sqrt(np.mean(valid_force**2))) if valid_force.size else None,
            "peak_force_N": float(np.max(np.abs(valid_force))) if valid_force.size else None,
            "spindle_speed_total_variation_rpm": float(np.sum(np.abs(np.diff(oms)))*60/(2*np.pi)),
            "depth_total_variation_mm": float(np.sum(np.abs(np.diff(aps)))) if pp.control_ap else None,
            "final_feed_progress": float(final_feed_progress),
            "pass_completed": passed, "termination_reason": reason,
            "mpc_solve_feasible_frac": float(np.mean(d["feasible"])) if d["feasible"] else 0.0,
            "mpc_fallback_frac": float(np.mean(d["fallback_used"])) if d["fallback_used"] else 1.0,
            "mpc_mean_solve_time_s": float(np.mean(d["solve_time_s"])) if d["solve_time_s"] else float("nan"),
            "mhe_solve_ok_frac": float(np.mean(d["mhe_solve_ok"])) if d["mhe_solve_ok"] else 0.0,
            "mhe_mean_output_err": float(np.mean(d["mhe_output_err"])) if d["mhe_output_err"] else float("nan"),
            "mpc_wall_time_s": float(wall),
            "dtheta_nominal_rad": float(dtheta),
            "max_phase_grid_error_rad": float(np.max(np.abs(d["phase_grid_error_rad"])))
                if d["phase_grid_error_rad"] else float("nan"),
            "dtheta_realized_mean_rad": (float(np.mean(dth_full)) if dth_full.size
                                        else float("nan")),
            "dtheta_max_rel_dev": dth_err,
            "rate_clip_active_frac": (float(np.mean(d["rate_clip_active"]))
                                      if d["rate_clip_active"] else float("nan")),
            "safety_guard_active_frac": (float(np.mean(d["safety_guard_active"]))
                                          if d["safety_guard_active"] else 0.0),
            "mpc_omega_floor_rpm": a.mpc_omega_floor_rpm,
            "mpc_ap_ceiling_mm": a.mpc_ap_ceiling_mm,
            "previous_hold_peak_max_ratio": (float(np.max(d["previous_interval_peak_ratio"]))
                                               if d["previous_interval_peak_ratio"] else 0.0),
            "max_safety_guard_ratio": (float(np.max(d["safety_guard_ratio"]))
                                       if d["safety_guard_ratio"] else float("nan")),
            "realized_max_omega_rate_rad_s2": om_rate,
            "realized_max_ap_rate_mm_s": ap_rate,
            "omega_rate_limit_rad_s2": float(a.omega_rate),
            "ap_rate_limit_mm_s": float(a.ap_rate),
            "omega_span_rad_s": float(oms.max() - oms.min()) if oms.size else float("nan"),
            "modal_participation_kept": float(pp.participation_kept),
            "mhe_history_policy": str(a.mhe_history_policy),
            "mhe_meas_residual_rms_mean": float(np.nanmean(d["mhe_meas_residual_rms"])),
            "mhe_history_disagreement_rms_mean": (
                float(np.nanmean(d["mhe_history_disagreement_rms"]))
                if np.any(np.isfinite(d["mhe_history_disagreement_rms"]))
                else float("nan")),
            "mhe_disturbance_accel_abs_p95": float(np.nanpercentile(
                np.abs(d["mhe_disturbance_accel"]), 95))},
    }


# ===========================================================================
# Verification functions (for --verify-only)
# ===========================================================================
def verify_delay(pp: PhasePlant, Ms=(16, 20, 24, 32, 40)) -> None:
    """Frequency-domain error of the pseudospectral delay vs exp(-i nu p)."""
    print("\n=== Delay-channel verification (|G_M(i nu) - e^{-i nu p}|) ===")
    print(f"  retained modes K={pp.K}: f = "
          f"{np.round(pp.wn/2/np.pi,1).tolist()} Hz;  p={pp.p:.4f} rad")
    oms = np.linspace(pp.omega_min, pp.omega_max, 60)
    nus = np.unique(np.concatenate([pp.wn / om for om in oms]))
    print(f"{'M':>4} | {'max err':>10} | {'max|eig(Aq)|':>12} (stiffness)")
    for M in Ms:
        _, D = cheb_lobatto_D(M)
        Aq = -D[1:, 1:] / pp.p
        Bq = -D[1:, 0] / pp.p
        eM = np.zeros(M)
        eM[-1] = 1.0
        err = max(abs(eM @ np.linalg.solve(1j * nu * np.eye(M) - Aq, Bq)
                      - np.exp(-1j * nu * pp.p)) for nu in nus)
        print(f"{M:>4} | {err:>10.3e} | {np.abs(np.linalg.eigvals(Aq)).max():>12.1f}")


def _plant_modal_force(pp: PhasePlant, theta: float, xc: float, omega: float, ap: float,
                       eta_full: np.ndarray, eta_del_full: np.ndarray):
    from copy import copy
    f2 = copy(pp.plant.force_module)
    p = 2.0 * np.pi / pp.N
    tau = p / omega
    t0 = 10.0
    t_del = t0 - tau
    feed0 = float(pp.L1 - float(pp.plant.x0_cutter) - xc)
    feed_del = feed0 - pp.ft / 1000.0
    f2.reset_state_history()
    f2.set_accepted_kinematic_state(t_del, max(feed_del, 0.0), theta - p)
    f2.set_accepted_kinematic_state(t0, max(feed0, 0.0), theta)
    xm = np.zeros(2 * pp.K_full)
    xm[0::2] = eta_full
    xd = np.zeros(2 * pp.K_full)
    xd[0::2] = eta_del_full
    _, F_modal, info = f2.compute_face_milling_force(
        t0, xm, xd, omega, ap, pp.ae, t_delay_s=t_del, delay_available=True)
    return np.asarray(F_modal, dtype=np.float64).reshape(-1), info


def _force_sample(pp: PhasePlant, rng, amp, yc):
    th = rng.uniform(0.0, 2.0 * np.pi)
    xc = rng.uniform(0.05 * pp.L1, pp.L1)
    om = rng.uniform(pp.omega_min, pp.omega_max)
    ap = rng.uniform(max(pp.ap_min, 1e-3), max(pp.ap_max, 1e-3))
    ef = np.zeros(pp.K_full)
    ed = np.zeros(pp.K_full)
    ef[pp.sel] = rng.normal(0.0, amp, pp.K)
    ed[pp.sel] = rng.normal(0.0, amp, pp.K)
    q_ref_full, info = _plant_modal_force(pp, th, xc, om, ap, ef, ed)
    xc_d, yc_d = info.cutter_xy_delay_m
    wd = float(pp._phi_full(xc_d, yc_d) @ ed)
    lost = bool(np.any(info.engagement & (info.chip_raw_mm <= 0.0)))
    e = ef[pp.sel]
    return (q_ref_full[pp.sel],
            pp.qf_model(th, xc, yc, e, wd, ap, sharp=0.0, eps=0.0),
            pp.qf_model(th, xc, yc, e, wd, ap, sharp=pp._vsharp, eps=pp._veps),
            lost)


def verify_force(pp: PhasePlant, env, n=400, seed=0) -> None:
    print("\n=== Force-law verification (APPROX 2) ===")
    print("  reference = custom_rl.plants.f_nonlinear2_face_milling."
          "compute_face_milling_force")
    print(f"  NLP switches: chip_eps={pp._veps:g} mm, sharp={pp._vsharp:g} "
          f"(feed mark ft={pp.ft:g} mm, kr={pp.kr:.1f} mm/m)")
    yc = float(pp.plant.y_cutter)
    print(f"{'w amplitude':>12} | {'exact switches':>15} | {'NLP switches':>13} | "
          f"{'chip loss':>10}")
    for frac in (0.05, 0.25, 0.60):
        rng = np.random.default_rng(seed)
        e_ex, e_sm, refs, nloss = [], [], [], 0
        for _ in range(n):
            q_ref, q_ex, q_sm, lost = _force_sample(pp, rng, frac * pp.w_limit, yc)
            e_ex.append(float(np.linalg.norm(q_ex - q_ref)))
            e_sm.append(float(np.linalg.norm(q_sm - q_ref)))
            refs.append(float(np.linalg.norm(q_ref)))
            nloss += int(lost)
        den = float(np.sqrt(np.mean(np.asarray(refs) ** 2))) + 1e-300
        if not np.isfinite(den) or np.linalg.norm(e_ex)/np.sqrt(n)/den > 1e-9:
            raise AssertionError("Exact axial force mismatch")
        print(f"{frac:>11.0%} | {np.sqrt(np.mean(np.asarray(e_ex)**2))/den:>15.2e} | "
              f"{np.sqrt(np.mean(np.asarray(e_sm)**2))/den:>13.2e} | {nloss:>6d}/{n}")
    print("  (NRMSE of the modal acceleration over the retained modes; the first")
    print("   column is an algebra check and must be at machine precision)")
    print(f"  engagement window = [{np.degrees(pp.th_s):.1f}, {np.degrees(pp.th_e):.1f}] deg "
          f"({pp.mode}-milling, immersion {pp.ae/pp.D_mm:.3f}); "
          f"pitch-averaged S0={pp.S0:.4f}, S1={pp.S1:.4f}")
    th0, xc0, ap0 = 0.7, 0.5 * pp.L1, 2.0
    eta0 = np.full(pp.K, 0.2 * pp.w_limit)
    wd0 = 0.1 * pp.w_limit
    dh = 1e-10
    f = lambda e, w: pp.qf_model(th0, xc0, yc, e, w, ap0, sharp=pp._vsharp, eps=pp._veps)
    J_eta = np.column_stack([(f(eta0 + dh * np.eye(pp.K)[i], wd0)
                              - f(eta0 - dh * np.eye(pp.K)[i], wd0)) / (2 * dh)
                             for i in range(pp.K)])
    J_wd = (f(eta0, wd0 + dh) - f(eta0, wd0 - dh)) / (2 * dh)
    phi0 = pp.phi_at(xc0, yc)
    res = np.linalg.norm(J_eta + np.outer(J_wd, phi0)) / (np.linalg.norm(J_eta) + 1e-300)
    print(f"  rank-1 regenerative structure: ||J_eta + J_wd phi^T||/||J_eta|| = {res:.2e} "
          f"(J_d = -J_p, rank(J_eta)={np.linalg.matrix_rank(J_eta, tol=1e-12)})")


def verify_prediction(pp: PhasePlant, env, M: int, a: argparse.Namespace,
                      dtheta: float, n_pred=8, warm=4000, seed=0) -> None:
    print("\n=== Open-loop multi-step prediction vs the environment ===")
    xi, _ = cheb_lobatto_D(M)
    model, _ = build_model(pp, M, a.chip_eps, a.n_quad)
    # Compare mixed-mode symbolic acceleration with the full plant restricted
    # to the retained subspace, including a non-nominal realized phase span.
    rng = np.random.default_rng(seed)
    tv = model.tvp(0)
    tv["phase_delta"] = 0.23
    for _ in range(32):
        q = rng.normal(0, 0.2*pp.w_limit, pp.K)
        v = rng.normal(0, 0.1, pp.K)
        full = np.zeros(pp.K_full)
        full[pp.sel] = q
        om = rng.uniform(pp.omega_min, pp.omega_max)
        ref = (-2*pp.zeta*pp.wn*v - pp.wn**2*q
               - restoring(pp.plant.membrane_H, full)[pp.sel]/pp.Mm)
        rhs = model._rhs_fun(np.r_[q, v, np.zeros(M+1)], [om, pp.ap_max],
                             [], tv, [], np.zeros(pp.K+1))
        np.testing.assert_allclose(np.asarray(rhs).ravel()[pp.K:2*pp.K]*om/1.23,
                                   ref, rtol=1e-10, atol=1e-10)
    print("  Coupled structural acceleration and phase scaling passed")
    sim = do_mpc.simulator.Simulator(model)
    sim.settings.t_step = dtheta
    sim.settings.integration_tool = "idas"
    sched = PhaseSchedule(pp, dtheta, a.sharp, a.n_quad)
    tmpl = sim.get_tvp_template()

    def tvp_fun(t_now):
        phi, g, s = sched.at(0)
        tmpl["phase_delta"] = sched.dtheta/dtheta - 1
        tmpl["phi"] = phi.reshape(-1, 1)
        tmpl["gvec"] = g.reshape(-1, 1)
        tmpl["svec"] = s.reshape(-1, 1)
        return tmpl
    sim.set_tvp_fun(tvp_fun)
    sim.setup()

    plant = env.unwrapped.plant
    obs, rinfo = env.reset(seed=seed)
    low = np.asarray(plant._ctrl_low, dtype=np.float64)
    high = np.asarray(plant._ctrl_high, dtype=np.float64)
    om_c = float(np.clip(0.35 * (pp.omega_min + pp.omega_max), pp.omega_min, pp.omega_max))
    ap_c = (float(np.clip(0.05 * pp.ap_max, pp.ap_min, pp.ap_max))
            if pp.control_ap else float(rinfo["ap_fixed_mm"]))
    u_c = np.array([om_c, ap_c])
    an = np.clip(2.0 * (u_c[: low.size] - low) / (high - low) - 1.0, -1.0, 1.0)

    th_hist, wc_hist, wcf_hist, w_hist, xm_hist, xc_hist = [], [], [], [], [], []

    def record(info):
        xm = np.asarray(info["x_modal"], dtype=np.float64).reshape(-1)
        xc = float(info.get("cutter_x", pp.L1))
        th_hist.append(float(info["spindle_phase_rad"]))
        xm_hist.append(xm)
        xc_hist.append(xc)
        phif = pp._phi_full(xc, plant.y_cutter)
        wc_hist.append(float(phif[pp.sel] @ xm[0::2][pp.sel]))
        wcf_hist.append(float(phif @ xm[0::2]))
        w_hist.append(np.asarray(info["w_sensor"], dtype=np.float64).reshape(-1).copy())

    warm = min(warm, int(np.ceil(1.5*pp.p/(om_c*pp.env_dt)))+1)
    for _ in range(warm):
        obs, _, term, trunc, info = env.step(an)
        record(info)
        if term or trunc:
            break

    if term or trunc or th_hist[-1] - th_hist[0] < pp.p:
        raise RuntimeError("Prediction check requires a live plant with one tooth of history")
    th0 = th_hist[-1]
    xm0 = xm_hist[-1]
    tha = np.asarray(th_hist)
    qh0 = np.interp(th0 - pp.p * xi[1:], tha, np.asarray(wc_hist))
    x0 = np.concatenate([xm0[0::2][pp.sel], xm0[1::2][pp.sel], qh0, [0.0]]).reshape(-1, 1)
    sched.set_now(th0, xc_hist[-1], plant.y_cutter)
    sim.x0 = x0
    sim.set_initial_guess()

    print(f"  constant command: omega={om_c:.1f} rad/s ({omega_to_rpm(om_c):.0f} rpm), "
          f"ap={ap_c:.3f} mm;  warm-up {len(th_hist)} env steps "
          f"({tha[-1]-tha[0]:.2f} rad = {(tha[-1]-tha[0])/pp.p:.1f} tooth pitches)")
    wcf = np.asarray(wcf_hist)
    wcs_ = np.asarray(wc_hist)
    print(f"  mode truncation at the cutter: w_c full {wcf[-1]:+.4e} m vs retained "
          f"{wcs_[-1]:+.4e} m ({abs(wcf[-1]-wcs_[-1])/max(abs(wcf[-1]),1e-30):.2%} of the "
          f"displacement, but only "
          f"{abs((wcf[-1]-wcf[0])-(wcs_[-1]-wcs_[0]))/max(abs(wcf[-1]-wcf[0]),1e-30):.2%} "
          f"of its variation)")
    print(f"{'k':>3} | {'phase [rad]':>11} | {'|w| plant':>11} | {'|w| model':>11} | "
          f"{'rel err':>9}")

    w_scale = max(float(np.max(np.abs(np.asarray(w_hist[-500:])))), 1e-12)
    for k in range(1, n_pred + 1):

        n_hold = max(1, int(round((dtheta / om_c) / pp.env_dt)))
        done = False
        for _ in range(n_hold):
            obs, _, term, trunc, info = env.step(an)
            record(info)
            if term or trunc:
                done = True
                break
        sched.dtheta = th_hist[-1] - sched.theta
        sim.make_step(u_c.reshape(-1, 1))
        xk = np.asarray(sim.x0.cat, dtype=np.float64).reshape(-1)
        sched.set_now(th_hist[-1], xc_hist[-1], plant.y_cutter)
        w_true = w_hist[-1]
        w_pred = pp.Phi @ xk[: pp.K]
        rel = float(np.linalg.norm(w_pred - w_true) / w_scale)
        print(f"{k:>3} | {th_hist[-1]:>11.3f} | {np.linalg.norm(w_true):>11.3e} | "
              f"{np.linalg.norm(w_pred):>11.3e} | {rel:>9.2e}")
        if done:
            break
    print(f"  (relative error normalised by the recent |w| amplitude {w_scale:.3e} m;")
    print(f"   a growing trend over the horizon is expected -- this is open loop)")


def verify_quadrature(pp: PhasePlant, dtheta: float, n=200, seed=0,
                      nqs=(1, 2, 4, 8, 16)) -> None:
    print(f"\n=== Interval-averaging of the periodic coefficients (APPROX 3) ===")
    print(f"  control interval dtheta = {dtheta:.4f} rad = {dtheta/pp.p:.3f} tooth pitch")
    yc = float(pp.plant.y_cutter)
    rng0 = np.random.default_rng(seed)
    pts = [(rng0.uniform(0, 2 * np.pi), rng0.uniform(0.05 * pp.L1, pp.L1),
            rng0.uniform(1e-3, max(pp.ap_max, 1e-3)),
            rng0.normal(0, 0.25 * pp.w_limit, pp.K),
            rng0.normal(0, 0.25 * pp.w_limit)) for _ in range(n)]
    ref = [np.mean([pp.qf_model(th + o, xc, yc, e, wd, ap, sharp=0.0, eps=0.0)
                    for o in (np.arange(400) + 0.5) * dtheta / 400], axis=0)
           for (th, xc, ap, e, wd) in pts]
    den = float(np.sqrt(np.mean([np.dot(r, r) for r in ref]))) + 1e-300
    print(f"{'nq':>4} | {'NRMSE vs interval mean':>24}")
    for nq in nqs:
        err = [np.linalg.norm(pp.qf_model(th, xc, yc, e, wd, ap, sharp=pp._vsharp,
                                          eps=pp._veps, dtheta=dtheta, nq=nq) - r)
               for (th, xc, ap, e, wd), r in zip(pts, ref)]
        print(f"{nq:>4} | {float(np.sqrt(np.mean(np.asarray(err)**2)))/den:>24.2e}")


# ===========================================================================
# CLI
# ===========================================================================
def _full_pass_step_budget(length_m: float, feed_per_tooth_mm: float,
                           n_teeth: int, omega_min: float, env_dt: float) -> int:
    """Full L1 travel at minimum speed, plus 10% headroom.

    Uses the same constant-feed-per-tooth kinematics as PhaseSchedule.
    This is a run budget only: all plant termination conditions stay active.
    """
    values = np.asarray([length_m, feed_per_tooth_mm, n_teeth, omega_min, env_dt],
                        dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("Full-pass budget requires positive finite geometry, feed, speed and dt.")
    feed_m_s = feed_per_tooth_mm * n_teeth * omega_min / (2.0 * np.pi * 1000.0)
    return int(np.ceil(1.10 * length_m / (feed_m_s * env_dt)))



def _paired_manifest(path: Path) -> dict[int, dict[int, list[dict]]]:
    """Read PPO's authoritative full-step MC scenario manifest.

    Fail closed for duplicate keys, missing numeric conditions or nonrectangular
    scenario/replica sets. No random scenario generation happens in MPC.
    """
    import csv
    if not path.is_file():
        raise FileNotFoundError(path)
    result: dict[int, dict[int, list[dict]]] = {}
    seen: set[tuple[int, int, int]] = set()
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            try:
                seed = int(row["training_seed"])
                ep = int(row["scenario_index"])
                mc = int(row["mc_index"])
                reset_seed = int(row["reset_seed"])
                y = float(row["y_line_m"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid PPO pairing CSV row: {row}") from error
            if any(v < 0 for v in (seed, ep, mc, reset_seed)) or not np.isfinite(y):
                raise ValueError(f"Non-finite or negative paired scenario: {row}")
            ap_text = row.get("ap_fixed_mm")
            ap = float(ap_text) if ap_text not in (None, "") else None
            if ap is not None and not np.isfinite(ap):
                raise ValueError(f"Invalid finishing ap in paired scenario: {row}")
            k = (seed, ep, mc)
            if k in seen:
                raise ValueError(f"Duplicate paired scenario key: {k}")
            seen.add(k)
            result.setdefault(seed, {}).setdefault(ep, []).append(
                {"mc_index": mc, "reset_seed": reset_seed, "y_line_m": y, "ap_fixed_mm": ap})
    if not seen:
        raise ValueError("Empty pairing CSV")
    for seed, scenarios in result.items():
        reference = None
        for ep, replicas in scenarios.items():
            replicas.sort(key=lambda r: r["mc_index"])
            indices = [r["mc_index"] for r in replicas]
            if indices != list(range(len(indices))):
                raise ValueError(f"seed {seed} ep {ep}: noncontiguous MC indices {indices}")
            if reference is None:
                reference = indices
            elif indices != reference:
                raise ValueError(f"seed {seed}: inconsistent MC replication between scenarios")
    return result


def main() -> int:
    P = argparse.ArgumentParser(description="Phase-domain pseudospectral NMPC+MHE.")
    P.add_argument("--env-id", default="CustomODEPlate-v0",
                   choices=["CustomODEPlate-v0", "CustomODEPlateFinish-v0"])
    P.add_argument("--seeds", nargs="+", type=int, default=[0])
    P.add_argument("--n-episodes", type=int, default=1)
    P.add_argument("--scenario-manifest", type=str, default=None,
                   help="physical_outcomes_replicas.csv from the patched PPO evaluation")
    P.add_argument("--allow-undersampled-mhe", action="store_true",
                   help="EXPLORATORY ONLY: bypass >=4 samples/cycle estimator sampling gate")
    P.add_argument("--allow-restricted-mpc-speed", action="store_true",
                   help="EXPLORATORY ONLY: allow MPC speed cap below physical action bound")
    P.add_argument("--out-dir", default="mpc_phase_trajectories")
    P.add_argument("--dt", type=float, default=None,
                   help="Plant RK substep [s].  Default AUTO: chosen so the control "
                        "interval spans at least --min-n-hold environment steps at the "
                        "maximum spindle speed (capped at 1e-4 s for integration "
                        "accuracy).  A fixed value here is plant-specific -- 1e-5 suits a "
                        "40000 rpm spindle and needlessly slows a 4000 rpm one by 10x.")
    P.add_argument("--min-n-hold", type=int, default=10,
                   help="Environment steps per control interval at omega_max; sets AUTO --dt.")
    P.add_argument("--n-substeps", type=int, default=1,
                   help="Environment steps hold dt*n_substeps seconds.  Phase-synchronous "
                        "control needs dt_env <= dtheta/omega_max, hence 1 (0.1 ms) here "
                        "rather than the RL default of 10.")
    P.add_argument("--max-episode-steps", type=int, default=None,
                   help="Environment time limit; defaults to the resolved run budget.")
    P.add_argument("--max-env-steps", type=int, default=None,
                   help="Run budget; default AUTO covers full L1 travel at omega_min "
                        "plus 10 percent. Set 20000 to reproduce the original short run.")
    P.add_argument("--reward", default="dense",
                   choices=["dense", "productive"])
    P.add_argument("--dynamics-uncertainty-std", type=float, default=0.0)
    P.add_argument("--randomize-y0", action=argparse.BooleanOptionalAction, default=True)
    P.add_argument("--reset-seed-offset", type=int, default=None,
                   help="Optional paired-evaluation seed offset. Without this flag retain historical MPC episode seeds.")
    P.add_argument("--plant-override", default=None,
                   help="JSON dict of plant kwargs (e.g. '{\"omega_max\":418.879,"
                        "\"w_limit\":0.003}') for reproducing another machine's setup.")
    P.add_argument("--y0", type=float, default=None)
    P.add_argument("--ap", type=float, default=None)
    # model size
    P.add_argument("--n-modes", type=int, default=3, help="Retained modes K (default 3).")
    P.add_argument("--n-delay", type=int, default=None,
                   help="Collocation order M for the delay line.  Default AUTO: the "
                        "smallest order meeting --delay-tol over the actual retained "
                        "modes and speed range.  Every node is an NLP state.")
    P.add_argument("--radau-delay-tol", type=float, default=0.01,
                   help="Absolute complex transfer error budget on nominal phase grid.")
    P.add_argument("--delay-tol", type=float, default=1.0e-6,
                   help="Target delay-channel error used by AUTO --n-delay.")
    P.add_argument("--dtheta-frac", type=float, default=0.05,
                   help="Control interval as a fraction of one tooth pitch p.")
    P.add_argument("--sharp", type=float, default=0.0,
                   help="Engagement-window sigmoid sharpness.  Default 0 (exact "
                        "indicator): theta is a known TVP, not a decision variable, so "
                        "smoothing it buys the NLP nothing and only biases the force.")
    P.add_argument("--n-quad", type=int, default=2,
                   help="Midpoint nodes per control interval used to average the "
                        "periodic engagement coefficients (note APPROX 3).")
    P.add_argument("--chip-eps", type=float, default=2.0e-3,
                   help="Chip-loss smoothing eps [mm] in max(h,0) ~ (h+sqrt(h^2+eps^2))/2.")
    P.add_argument("--coll-deg", type=int, default=3,
                   help="Radau collocation degree per finite element.")
    P.add_argument("--coll-ni", type=int, default=1,
                   help="Finite elements per control interval.")
    P.add_argument("--nl-cons-collocation-check", action=argparse.BooleanOptionalAction, default=False,
                   help="Experimental: enforce nonlinear vibration constraints at Radau collocation points. "
                        "Default OFF because tooth-force TVPs are interval-averaged; endpoint checking is "
                        "the internally consistent choice until the force is phase-resolved inside each interval.")
    P.add_argument("--omega-sampling-cap", action=argparse.BooleanOptionalAction, default=True,
                   help="Bound omega <= dtheta/dt_env so the phase-synchronous control "
                        "interval is realizable on the time-sampled plant (note C3).")
    # physical actuator rate limits
    P.add_argument("--omega-rate", type=float, default=2.0e4,
                   help="Spindle angular acceleration limit [rad/s^2].")
    P.add_argument("--ap-rate", type=float, default=20.0,
                   help="Axial-depth (Z axis) feed-rate limit [mm/s].")
    # horizons
    P.add_argument("--mpc-horizon", type=int, default=8,
                   help="Prediction horizon in phase intervals; 8 at dtheta=p/20 spans 0.4 tooth periods.")
    P.add_argument("--mhe-horizon", type=int, default=8)
    # Two running-cost weights and one terminal vibration weight.
    P.add_argument("--vibration-weight", type=float, default=1.0,
                   help="Multiplier of the environment-reward physical vibration cost.")
    P.add_argument("--prod-weight", type=float, default=1.0,
                   help="Multiplier on the resolved Gym productivity credit (1 for parity).")
    P.add_argument("--terminal-weight", type=float, default=1.0,
                   help="Terminal cost multiplier on the same physical vibration metric.")
    P.add_argument("--limit-cutter-w", action=argparse.BooleanOptionalAction, default=True,
                   help="Include predicted cutter-point hard displacement constraint")
    P.add_argument("--hard-w-margin", type=float, default=0.80,
                   help="Inner margin / physical limit. Bounded slack up to the physical limit.")
    P.add_argument("--safety-guard", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable the measured one-interval displacement-growth safety guard.")
    P.add_argument("--safety-guard-margin", type=float, default=0.75,
                   help="Trigger the safety guard when |w|+dt|wdot| exceeds this fraction of w_limit.")
    P.add_argument("--safety-guard-gain", type=float, default=1.0,
                   help="Multiplier on the dt*|wdot| term in the measured safety envelope.")
    P.add_argument("--guard-release-margin", type=float, default=0.75,
                   help="Lower normalized-vibration threshold for ending a depth-retreat "
                        "episode; use a value below --safety-guard-margin for hysteresis.")
    P.add_argument("--minimum-cut-depth", type=float, default=0.0,
                   help="Optional nonzero axial depth floor (mm) for roughing only. "
                        "Set according to machining requirements.")
    P.add_argument("--mpc-omega-floor-rpm", type=float, default=None,
                   help="DIAGNOSTIC ONLY: restrict MPC's speed decisions to rpm >= this "
                        "value. Does not change plant range or sensor dynamics.")
    P.add_argument("--mpc-ap-ceiling-mm", type=float, default=None,
                   help="DIAGNOSTIC ONLY: upper bound for commanded depth in mm. "
                        "Does not change the plant's permissible depth or reward.")
    P.add_argument("--mhe-history-policy", choices=("pinv", "estimated", "modal-history"),
                   default="estimated", help="How the MPC receives the regenerative delay state: "
                   "'pinv' reproduces V3, 'estimated' preserves the successful MHE "
                   "transport estimate, and 'modal-history' interpolates past MHE "
                   "modal predictions. During MHE warm-up/failure use pinv fallback. "
                   "Compare on the same seed; neither policy uses plant truth.")
    P.add_argument("--balanced-pass", action="store_true",
                   help="Experimental joint speed/depth economic NMPC profile between "
                   "the aggressive baseline and overly conservative stability-first "
                   "profile; preserves the original plant and action bounds.")
    P.add_argument("--stability-first", action="store_true",
                   help="Apply a conservative EXPERIMENTAL MPC-only tuning profile, "
                        "without changing explicitly supplied CLI options, plant or RL.")


    # MHE weights
    P.add_argument("--meas-w", type=float, default=2.0e-2)
    P.add_argument("--meas-wd", type=float, default=5.0e-2)
    P.add_argument("--proc-v", type=float, default=5.0e-2)
    P.add_argument("--proc-dF", type=float, default=1.0e-2)
    P.add_argument("--arr-eta", type=float, default=1.0e-3)
    P.add_argument("--arr-v", type=float, default=1.0e-1)
    P.add_argument("--arr-qh", type=float, default=1.0e-3)
    P.add_argument("--arr-dF", type=float, default=1.0e-1)
    # solver
    P.add_argument("--max-iter", type=int, default=200)
    P.add_argument("--max-wall-time-s", type=float, default=4.0)
    P.add_argument("--compile-nlp", action=argparse.BooleanOptionalAction, default=False,
                   help="Compile unchanged MPC and MHE CasADi NLPs to temporary shared "
                        "libraries (requires working C compiler; benchmark before using).")
    P.add_argument("--progress-every", type=int, default=100,
                   help="Print a closed-loop progress line every N control steps (0 = off).")
    # verification
    P.add_argument("--verify-delay", action="store_true")
    P.add_argument("--verify-force", action="store_true")
    P.add_argument("--verify-prediction", action="store_true",
                   help="Open-loop multi-step prediction of the full model vs the env.")
    P.add_argument("--verify-only", action="store_true")
    P.add_argument("--preflight-only", action="store_true",
                   help="Validate scenario, physical plant and phase sampling without solving NLPs")
    a = P.parse_args()
    scenario_plan = _paired_manifest(Path(a.scenario_manifest)) if a.scenario_manifest else None
    if scenario_plan is not None:
        if a.y0 is not None or a.ap is not None:
            P.error("--scenario-manifest cannot be mixed with manually overridden --y0/--ap")
        explicit_seed_filter = set(a.seeds) if "--seeds" in sys.argv[1:] else set(scenario_plan)
        missing_seeds = explicit_seed_filter - set(scenario_plan)
        if missing_seeds:
            P.error(f"Requested seeds not present in PPO scenario manifest: {sorted(missing_seeds)}")
        a.seeds = sorted(explicit_seed_filter)
    for covariance_scale in ("meas_w", "meas_wd", "proc_v", "proc_dF",
                             "arr_eta", "arr_v", "arr_qh", "arr_dF"):
        value = float(getattr(a, covariance_scale))
        if not np.isfinite(value) or value <= 0:
            P.error(f"MHE covariance scale --{covariance_scale.replace('_', '-')} must be positive finite")
    if not np.isfinite(a.dtheta_frac) or a.dtheta_frac <= 0:
        P.error("--dtheta-frac must be finite and positive")
    if not a.omega_sampling_cap:
        P.error("V4 requires --omega-sampling-cap; disabling it breaks phase-grid realizability")

    if a.mpc_omega_floor_rpm is not None and (
            not np.isfinite(a.mpc_omega_floor_rpm) or a.mpc_omega_floor_rpm <= 0):
        P.error("--mpc-omega-floor-rpm must be a positive finite number.")
    if a.mpc_ap_ceiling_mm is not None and (
            not np.isfinite(a.mpc_ap_ceiling_mm) or a.mpc_ap_ceiling_mm < 0):
        P.error("--mpc-ap-ceiling-mm must be a finite nonnegative number.")

    for name in ("max_env_steps", "max_episode_steps"):
        value = getattr(a, name)
        if value is not None and value <= 0:
            P.error(f"--{name.replace('_', '-')} must be positive.")

    if not (0.0 < a.safety_guard_margin <= 1.0):
        P.error("--safety-guard-margin must lie in (0,1].")
    if not (0.0 <= a.guard_release_margin <= a.safety_guard_margin):
        P.error("Require 0 <= --guard-release-margin <= --safety-guard-margin.")
    if a.minimum_cut_depth < 0.0:
        P.error("--minimum-cut-depth must be nonnegative.")
    if a.safety_guard_margin > a.hard_w_margin and a.safety_guard:
        P.error("--safety-guard-margin must not exceed --hard-w-margin.")
    if a.safety_guard_gain < 0.0:
        P.error("--safety-guard-gain must be non-negative.")
    if a.vibration_weight < 0.0 or a.prod_weight < 0.0 or a.terminal_weight < 0.0:
        P.error("Objective weights must be nonnegative.")

    for key in ("n_modes", "n_quad", "coll_deg", "coll_ni", "mpc_horizon", "mhe_horizon",
                "delay_tol", "radau_delay_tol", "chip_eps", "arr_eta", "arr_v", "arr_qh", "arr_dF", "proc_v",
                "proc_dF", "meas_w", "meas_wd", "max_wall_time_s", "max_iter"):
        if not np.isfinite(getattr(a, key)) or getattr(a, key) <= 0:
            P.error(f"{key} must be positive and finite")
    if a.coll_deg > 9:
        P.error("CasADi Radau degree must be between 1 and 9")
    if a.sharp != 0:
        P.error("Tooth quadrature requires exact geometric engagement (--sharp 0)")
    if a.mhe_horizon > 256:
        P.error("MHE window exceeds retained phase history")
    if a.n_delay is not None and a.n_delay < 2:
        P.error("Require at least two delay nodes")
    if not np.isfinite([a.prod_weight, a.vibration_weight, a.terminal_weight,
                        a.omega_rate, a.ap_rate]).all() or min(a.omega_rate, a.ap_rate) < 0:
        P.error("Invalid objective or rate settings")
    register_envs()
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    override = json.loads(a.plant_override) if a.plant_override else {}

    def _make(dt):
        kw = plate_env_kwargs(
            reward_id=a.reward, dt=dt, n_substeps=a.n_substeps,
            max_episode_steps=a.max_episode_steps,
            dynamics_uncertainty_std=a.dynamics_uncertainty_std,
            randomize_y0=a.randomize_y0)
        kw.update(override)
        # gym_make_plate forwards max_episode_steps into ODEControlEnv
        # (plain gym.make steals that name for TimeLimit and drops it).
        return gym_make_plate(a.env_id, **kw)

    # ---- AUTO sizing ----
    probe = _make(1.0e-4)
    pr = PhasePlant(probe, n_modes=a.n_modes)
    dtheta = a.dtheta_frac * pr.p
    dt_auto = a.dt
    if dt_auto is None:
        dt_auto = min(1.0e-4, dtheta / (pr.omega_max * max(1, int(a.min_n_hold))
                                        * max(1, int(a.n_substeps))))
        dt_auto = float(dt_auto)
    budget_auto = a.max_env_steps is None
    if budget_auto:
        # Account for dt/n_substeps overrides already resolved by the probe.
        effective_dt = float(override.get("dt", dt_auto))
        a.max_env_steps = _full_pass_step_budget(
            pr.L1, pr.ft, pr.N, pr.omega_min,
            effective_dt * int(probe.unwrapped.n_substeps))
    if a.max_episode_steps is None and "max_episode_steps" not in override:
        a.max_episode_steps = a.max_env_steps
    probe.close()

    env = _make(dt_auto)
    pp = PhasePlant(env, n_modes=a.n_modes)
    pp._vsharp = float(a.sharp)
    pp._veps = float(a.chip_eps)

    M = int(a.n_delay) if a.n_delay else auto_delay_order(pp, float(a.delay_tol))
    delay_err = delay_channel_error(pp, M)
    if not np.isfinite(delay_err) or delay_err > a.delay_tol:
        raise ValueError(f"M={M} delay error {delay_err:g} exceeds {a.delay_tol:g}")

    dtheta = a.dtheta_frac * pp.p
    omega_cap = dtheta / pp.env_dt if a.omega_sampling_cap else float("inf")
    omega_hi = min(pp.omega_max, omega_cap)

    discrete_err = radau_delay_error(pp, M, a.dtheta_frac, a.coll_deg, a.coll_ni)
    print(f"Nominal Chebyshev + Radau delay error: {discrete_err:.3g}")
    if not np.isfinite(discrete_err) or discrete_err > a.radau_delay_tol:
        raise ValueError("Nominal delay error exceeds --radau-delay-tol. "
                         "Increase collocation degree or reduce phase step.")

    # MHE observes the system only once per control interval, not once per RK4
    # substep. Check its actual information sampling rate at the slowest spindle.
    f_fast = float(np.max(pp.wn) / (2.0*np.pi))
    f_sample_slowest = float(pp.omega_min / dtheta)
    samples_per_cycle = f_sample_slowest / max(f_fast, 1e-30)
    if pp.env_dt > dtheta / pp.omega_max and not a.allow_restricted_mpc_speed:
        raise ValueError(f"Need dt*n_substeps <= {dtheta/pp.omega_max:.6g} s to cover full RPM range.")
    if samples_per_cycle < 4.0:
        print(f"WARNING: MHE samples/cycle={samples_per_cycle:.3f} < 4 at minimum speed")
        if not a.allow_undersampled_mhe:
            raise ValueError("MHE undersampling in paired research experiment: "
                             "a smaller dtheta-frac AND common finer environment step are required. "
                             "Use --allow-undersampled-mhe only for labelled exploratory runs.")


    print(f"Phase-domain pseudospectral NMPC + MHE")
    print(f"  run budget: {a.max_env_steps} env steps"
          f"{' (AUTO: full travel at minimum speed + 10%)' if budget_auto else ' (explicit)'}; "
          "plant threshold/pass termination remains active")
    print(f"  modes K={pp.K}/{pp.K_full} (f={np.round(pp.wn/2/np.pi,1).tolist()} Hz), "
          f"delay order M={M}{'' if a.n_delay else ' (AUTO)'} "
          f"[delay-channel error {delay_err:.1e}]  ->  n_z={2*pp.K+M+1}")
    if a.dt is None:
        print(f"  dt AUTO = {dt_auto:g} s (>= {a.min_n_hold} env steps per control "
              f"interval at omega_max)")
    fn_all = np.asarray(pp.plant.omega_vec).reshape(-1) / (2 * np.pi)
    print("  cutter-point compliance participation phi^2/(M wn^2), pass-averaged:")
    for i in np.argsort(-pp.participation):
        print(f"      mode {i}  {fn_all[i]:8.2f} Hz   {100*pp.participation[i]:6.2f} %"
              f"{'   [KEPT]' if i in pp.sel else ''}")
    print(f"    retained share = {100*pp.participation_kept:.3f} %  "
          f"(remainder enters only through the measurement and d_F)")
    print(f"  tooth pitch p={pp.p:.4f} rad, control interval dtheta={dtheta:.4f} rad "
          f"({a.dtheta_frac:.2f} p), dt_env={pp.env_dt*1e3:.3f} ms")
    modal_angle_lo = float(np.max(pp.wn) * dtheta / (max(pp.omega_min, 1e-12) * max(1, int(a.coll_ni))))
    modal_angle_hi = float(np.max(pp.wn) * dtheta / (max(omega_hi, 1e-12) * max(1, int(a.coll_ni))))
    print(f"  collocation resolution: fastest retained mode advances {modal_angle_lo:.2f} rad/FE "
          f"at omega_min and {modal_angle_hi:.2f} rad/FE at omega_max")
    if modal_angle_lo > 2.0 * np.pi:
        print("    WARNING: at low spindle speed one finite element spans more than one cycle "
              "of the fastest retained structural mode. Low-speed predictions can have large "
              "phase error; increase --coll-ni or reduce --dtheta-frac before trusting that region.")
    if a.mpc_omega_floor_rpm is not None or a.mpc_ap_ceiling_mm is not None:
        print(f"  DIAGNOSTIC ONLY controller bounds: rpm >= "
              f"{omega_to_rpm(_mpc_speed_floor(pp,a)):.0f}; "
              f"ap <= {_mpc_depth_ceiling(pp,a):.2f} mm (PLANT UNCHANGED)")
    print(f"  spindle {omega_to_rpm(pp.omega_min):.0f}-{omega_to_rpm(pp.omega_max):.0f} rpm, "
          f"ap {pp.ap_min:g}-{pp.ap_max:g} mm, |w|<={pp.w_limit:g} m (hard/termination)")
    print(f"  nominal soft vibration margin: {a.hard_w_margin:g} * "
          f"w_limit = {a.hard_w_margin * pp.w_limit:g} m "
          "(sampled predicted states; no robust/intersample guarantee)")
    print(f"  economic objective: vibration={a.vibration_weight:g}, "
          f"Gym credit multiplier={a.prod_weight:g}, terminal vibration={a.terminal_weight:g}; "
          f"MHE history={a.mhe_history_policy}")
    if np.isfinite(omega_cap):
        print(f"  phase-synchronous sampling limit (C3): omega <= dtheta/dt_env = "
              f"{omega_cap:.1f} rad/s ({omega_to_rpm(omega_cap):.0f} rpm) -> MPC upper "
              f"bound {omega_hi:.1f} rad/s ({omega_to_rpm(omega_hi):.0f} rpm, "
              f"{100*(omega_hi-pp.omega_min)/(pp.omega_max-pp.omega_min):.0f}% of the "
              f"actuator span retained)")
        if omega_cap < pp.omega_min:
            print("  ERROR: dtheta/dt_env < omega_min -- increase --dtheta-frac or "
                  "decrease --n-substeps/--dt.")
            env.close()
            return 2
    print(f"  actuator rates: |d omega/dt| <= {a.omega_rate:g} rad/s^2, "
          f"|d ap/dt| <= {a.ap_rate:g} mm/s "
          f"(-> {a.omega_rate*dtheta/omega_hi:.1f} rad/s and "
          f"{a.ap_rate*dtheta/omega_hi:.4f} mm per interval at omega_max)")

    # phase-hold rounding
    print("  phase-hold resolution (realized dtheta = omega * n_hold * dt_env):")
    worst = 0.0
    for om in np.linspace(pp.omega_min, omega_hi, 7):
        nh = max(1, int(round(dtheta / (om * pp.env_dt))))
        dev = abs(om * nh * pp.env_dt - dtheta) / dtheta
        worst = max(worst, dev)
        print(f"      omega {om:8.1f} rad/s ({omega_to_rpm(om):6.0f} rpm): "
              f"n_hold {nh:5d}  ->  dtheta {om*nh*pp.env_dt:.4f} rad ({dev:+.1%})")
    if worst > 0.10:
        print(f"    WARNING: worst-case phase-step rounding {worst:.0%}.  Reduce --dt "
              f"or raise --dtheta-frac; the prediction assumes a {dtheta:.4f} rad step.")
    else:
        print(f"    worst-case rounding over the admissible speed range: {worst:.1%}")

    # pass budget
    dxc = pp.ft * pp.N / (2.0 * np.pi * 1000.0)          # m of feed per rad
    th_pass = pp.L1 / max(dxc, 1e-30)
    n_ctrl_pass = th_pass / dtheta
    om_typ = 0.5 * (pp.omega_min + omega_hi)
    n_env_pass = th_pass / (om_typ * pp.env_dt)
    frac = min(1.0, a.max_env_steps / max(n_env_pass, 1e-30))
    print(f"  pass budget: {th_pass:.0f} rad of phase for the full {pp.L1:g} m pass "
          f"-> {n_ctrl_pass:.0f} control steps, ~{n_env_pass:.3g} env steps at "
          f"{omega_to_rpm(om_typ):.0f} rpm")
    print(f"    --max-env-steps {a.max_env_steps} covers about {frac:.1%} of the pass"
          + ("  <-- this is a short TRANSIENT, not steady state; the controller will "
             "still be ramping" if frac < 0.5 else ""))
    print(f"    expected {n_ctrl_pass:.0f} NMPC decisions for 100% nominal phase travel "
          "(actual wall time depends on solved NLPs). Do not enlarge dtheta "
          "without a separate modal-resolution test.")

    if a.prod_weight != 1.0:
        warnings.warn("--prod-weight now multiplies Gym credit. Use 1 for matched weighting.")
    if a.preflight_only:
        env.close()
        print("NMPC/MHE paired preflight PASS; no NLP or trajectory was run")
        return 0
    if a.verify_delay or a.verify_only:
        verify_delay(pp)
    if a.verify_force or a.verify_only:
        verify_force(pp, env)
        verify_quadrature(pp, dtheta)
    if a.verify_prediction or a.verify_only:
        verify_prediction(pp, env, M, a, dtheta)
    if a.verify_only:
        env.close()
        return 0

    model, _ = build_model(pp, M, a.chip_eps, a.n_quad)
    meta = plant_plot_metadata(env)
    meta["initial_eta_std"] = float(pp.plant.initial_eta_std)
    meta["initial_etad_std"] = float(pp.plant.initial_etad_std)
    meta["process_noise_std"] = float(env.unwrapped.process_noise_std)
    meta["obs_noise_std"] = float(env.unwrapped.obs_noise_std)
    meta.update(controller="mpc", estimator="mhe-phase", reward_id=a.reward)
    meta["mpc"] = {"framework": "do-mpc phase-domain pseudospectral",
                   "effective_omega_max_rad_s": float(omega_hi),
                   "limit_cutter_w": bool(a.limit_cutter_w),
                   "hard_w_margin": float(a.hard_w_margin),
                   "omega_rate_limit_rad_s2": float(a.omega_rate),
                   "ap_rate_limit_mm_s": float(a.ap_rate),
                   "safety_guard_enabled": bool(a.safety_guard),
                   "controller_dtheta_rad": float(dtheta),
                   "mhe_samples_per_fastest_cycle_at_min_rpm": float(samples_per_cycle),
                   "undersampled_mhe_exploratory": bool(samples_per_cycle < 4.0),
                   "omega_sampling_cap_enabled": bool(a.omega_sampling_cap),
                   "mhe_sampling_bypass_requested": bool(a.allow_undersampled_mhe),
                   "restricted_speed_bypass_requested": bool(a.allow_restricted_mpc_speed),
                   "n_modes": pp.K, "n_delay": M, "mpc_horizon": a.mpc_horizon,
                   "mhe_horizon": a.mhe_horizon, "dtheta_rad": a.dtheta_frac * pp.p,
                   "w_limit": pp.w_limit,
                   "w_hard_limit": pp.w_limit,
                   "w_soft_limit": a.hard_w_margin * pp.w_limit,
                   "vibration_weight": a.vibration_weight,
                   "prod_weight": a.prod_weight,
                   "terminal_weight": a.terminal_weight,
                   "economic_objective": "Gym running cost and gated pass credit, terminal vibration",
                   "objective_scales": {
                       "w_scale_m": pp.reward_w_scale,
                       "wdot_scale_m_s": pp.reward_v_scale,
                       "w_weight": pp.reward_w_weight,
                       "wdot_weight": pp.reward_v_weight,
                       "gate_w_m": pp.reward_gate_w,
                       "gate_wdot_m_s": pp.reward_gate_v,
                       "gate_wdot_weight": pp.reward_gate_v_weight},
                   "revision": "two-term-phase-mhe-consistent-2026-10",
                   "phase_rounding": "integer hold with accumulated phase-error compensation",
                   "mhe_history_policy": a.mhe_history_policy,
                   "solver_acceptance": "finite+success; failed solve triggers rate-limited depth retreat",
                   "delay_feedback": "MHE estimated transport by default",
                   "safety_guard_margin": a.safety_guard_margin,
                   "guard_release_margin": a.guard_release_margin,
                   "minimum_cut_depth": a.minimum_cut_depth,
                   "mpc_omega_floor_rpm": a.mpc_omega_floor_rpm,
                   "mpc_ap_ceiling_mm": a.mpc_ap_ceiling_mm,
                   "rate_constraints": "sampled-command slew limits timed by preceding phase hold"}

    with tempfile.TemporaryDirectory(prefix="milling_mpc_nlp_") as compiled_dir:
        a.nlp_compile_dir = compiled_dir
        for seed in a.seeds:
            trajs = []
            episodes = (sorted(scenario_plan[seed]) if scenario_plan is not None
                        else list(range(a.n_episodes)))
            for ep in episodes:
                if scenario_plan is not None:
                    rows = scenario_plan[seed][ep]
                    mc_runs = []
                    for case in rows:
                        ro = {"y0": float(case["y_line_m"])}
                        if not pp.control_ap:
                            if case["ap_fixed_mm"] is None:
                                raise ValueError("Finishing scenario manifest missing fixed axial depth")
                            ro["ap"] = float(case["ap_fixed_mm"])
                        actual_seed = int(case["reset_seed"])
                        r = run_episode(env, pp, model, M, a, seed=actual_seed,
                                        reset_options=ro, metadata=meta)
                        r["mc_index"] = int(case["mc_index"])
                        r["seed"] = actual_seed  # physical reset seed, not training seed
                        r["episode"] = int(ep)
                        mc_runs.append(r)
                    trajs.append({"episode": int(ep), "seed": int(seed),
                                  "metadata": meta, "runs": mc_runs, "n_mc": len(mc_runs),
                                  "y_line_m": mc_runs[0]["y_line_m"],
                                  "summary": mc_runs[0]["summary"]})
                    continue
                ro: dict[str, Any] = {}
                if a.y0 is not None:
                    ro["y0"] = float(np.clip(a.y0, 0.0, pp.L2))
                if a.ap is not None and not pp.control_ap:
                    ro["ap"] = float(a.ap)
                print(f"  [seed {seed} ep {ep}] phase-domain closed loop...")
                actual_seed = int(seed * 1000 + ep) if a.reset_seed_offset is None else int(seed + a.reset_seed_offset + ep)
                r = run_episode(env, pp, model, M, a, seed=actual_seed,
                                reset_options=ro or None, metadata=meta)
                r["episode"] = int(ep)
                r["seed"] = int(seed)
                trajs.append(r)
            p = out / f"trajectories_seed{seed}.json"
            with open(p, "w", encoding="utf-8") as f:
                json.dump(_json(trajs), f, indent=2)
            print(f"  saved -> {p}")

    env.close()
    print("Done.")
    print(f"Compare: python scripts/compare_mpc_rl.py --rl-dir {DEFAULT_TRAJ_DIR} --mpc-dir {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
    
# FAIR_EVAL_2026_10
