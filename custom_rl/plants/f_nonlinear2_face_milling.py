"""Instance-owned face-milling dynamics. Effective axial width in mm.
The rigid tool and transverse workpiece use tool minus workpiece displacement.
One-pitch memory and nominal cutter-centre projection assume uniform contact
along the engaged depth. No stock evolution or axial tool repositioning.
"""

import bisect
from dataclasses import dataclass
from typing import Optional, Tuple
from operator import itemgetter
import numpy as np
from .ritz_plate import restoring

_HISTORY_TIME_KEY = itemgetter(0)
_HISTORY_PHASE_KEY = itemgetter(2)


@dataclass
class FaceMillingForceInfo:
    t: float
    omega_rad_s: float
    n_rpm: float
    tau: float
    ap_mm: float
    ae_mm: float
    ft_mm: float
    cutter_xy_m: Tuple[float, float]
    cutter_xy_delay_m: Tuple[float, float]
    rel_now_mm: np.ndarray
    rel_delay_mm: np.ndarray
    delta_rel_mm: np.ndarray
    rel_vel_now_mm_s: np.ndarray
    theta: np.ndarray
    engagement: np.ndarray
    chip_raw_mm: np.ndarray
    chip_eff_mm: np.ndarray
    tooth_forces_local_N: np.ndarray
    tooth_forces_global_N: np.ndarray
    F_cut_N: np.ndarray
    F_pd_N: np.ndarray
    F_total_N: np.ndarray
    F_modal_N_per_kg: np.ndarray
    tooth_xy_m: np.ndarray | None
    regenerative_mm: np.ndarray | None


class FaceMilling:
    def __init__(self, omega_min, omega_max, teeth):
        if teeth <= 0:
            raise ValueError("Invalid tooth count")
        self.window = 2 * np.pi / (teeth * omega_min)
        self.min_delay = 2 * np.pi / (teeth * omega_max)
        self.reset_state_history()

    def trim(self, history, t):
        # Keep a left bracket, including the previous held-command segment.
        while len(history) > 2 and history[1][0] < t - self.window - 1e-10:
            del history[0]

    # Modal/plate configuration
    m_max = None
    n_max = None
    N = None  # number of teeth/inserts
    K = None  # number of retained modes = m_max*n_max

    zeta_vec = None  # damping ratios, shape (K,)
    lambda_vec = None  # cubic stiffness coefficients, shape (K,)
    omega_vec = None  # natural circular frequencies [rad/s], shape (K,)

    W_mn = None  # scalar transverse mode shapes W_mn[m][n](x,y)
    W_mn_x = None  # optional vector mode-shape x component
    W_mn_y = None  # optional vector mode-shape y component
    W_mn_z = None  # optional vector mode-shape z component
    M_modal = None  # scalar modal mass or array of length K

    # Geometry/path. Coordinates are meters because mode-shape functions use meters.
    L1 = None  # workpiece/plate length in feed direction [m]
    L2 = None  # optional width [m]
    x0_cutter = 0.0  # initial feed offset from x=L1 [m]
    y_cutter = 0.2  # nominal cutter center/contact y-coordinate [m]

    # Feed and action convention
    cf = None  # feed per tooth ft [mm/tooth]
    ACTION_OMEGA_UNIT = "rad/s"  # "rad/s" or "rpm"; previous code used rad/s

    # Face-milling geometry and force coefficients.
    # These must be set by PlatePlant for the actual tool/material.
    D_mm = None  # cutter diameter [mm]
    ae_default_mm = None  # radial depth/immersion [mm]
    gamma_L = None  # lead/approach angle [rad]
    gamma_r = None  # radial rake angle [rad], optional
    gamma_a = None  # axial rake angle [rad], optional
    eta_c = None  # chip-flow angle [rad], optional

    Kt = None  # tangential cutting coefficient [N/mm^2]
    Kr = None  # radial cutting coefficient [N/mm^2]
    Ka = None  # axial cutting coefficient [N/mm^2]
    Kte = 0.0  # tangential edge coefficient [N/mm]
    Kre = 0.0  # radial edge coefficient [N/mm]
    Kae = 0.0  # axial edge coefficient [N/mm]

    milling_mode = "up"  # "up" or "down"
    theta0 = 0.0  # initial tooth angle [rad]

    # Process damping parameters. Disabled by default for first validation.
    USE_PROCESS_DAMPING = False
    Ksp = None  # specific indentation coefficient [N/mm^3]
    mu = 0.3  # Coulomb friction coefficient [-]
    VB = 0.0  # flank wear land [mm]
    lambda_L = None  # axial/inclination angle used in bzz term [rad]

    # Projection and displacement reconstruction settings.
    FORCE_PROJECTION_MODE = "z"  # "z" or "vector"
    MODAL_DISPLACEMENT_TO_MM = 1000.0  # reconstructed displacement [m] -> [mm]
    USE_DELAYED_CUTTER_POSITION_FOR_REGEN = True
    EDGE_FORCE_WHEN_ZERO_CHIP = False

    # Numerical safety.
    OMEGA_EPS = 1e-9
    MAX_FORCE = 1e6
    MAX_ACCEL = 1e8
    MIN_IMMERSION = 0.0

    # ============================================================
    # History for regenerative chatter
    # ============================================================

    _KINEMATIC_TOL = 1e-11
    _kinematic_t0 = 0.0
    _kinematic_feed0_m = 0.0
    _kinematic_phase0_rad = 0.0

    def reset_state_history(
        self,
    ) -> None:
        """Clear modal and accepted-kinematic histories at episode/pass reset."""
        self._state_history = []
        self._kinematic_history = []
        self._kinematic_t0 = 0.0
        self._kinematic_feed0_m = 0.0
        self._kinematic_phase0_rad = 0.0
        self.last_force_info = None
        self._shape_cache = {}

    def _append_state_history(self, t: float, x: np.ndarray) -> None:
        if not np.isfinite(t) or not np.isfinite(x).all():
            raise FloatingPointError("Invalid accepted state")
        if self._state_history and t <= self._state_history[-1][0]:
            raise RuntimeError("Non-increasing state time")
        self._state_history.append((float(t), np.array(x, copy=True)))
        self.trim(self._state_history, t)

    def _get_state_at_time(self, t_query: float) -> Optional[np.ndarray]:
        """Return modal state at t_query by linear interpolation from history."""
        n = len(self._state_history)
        if n == 0:
            return None

        t_query = float(t_query)
        idx = bisect.bisect_left(self._state_history, t_query, key=_HISTORY_TIME_KEY)

        if idx == 0:
            # If the requested delay time exactly matches the first accepted
            # state, return it instead of treating it as unavailable.
            if abs(self._state_history[0][0] - t_query) < 1e-11:
                return self._state_history[0][1].copy()
            return None
        if idx == n:
            # Do not extrapolate a future delayed state from the last accepted state.
            # If this happens, the RK substep is too large for the current tooth delay
            # or a proper within-step DDE interpolant is required.
            if t_query <= self._state_history[-1][0] + 1e-11:
                return self._state_history[-1][1].copy()
            return None

        t1, x1 = self._state_history[idx - 1]
        t2, x2 = self._state_history[idx]
        if abs(t2 - t1) < 1e-11:
            return x1.copy()

        a = (t_query - t1) / (t2 - t1)
        return (1.0 - a) * x1 + a * x2

    # ============================================================
    # Accepted tool-path / spindle kinematic history
    # ============================================================

    def _append_kinematic_history(self, t, feed_distance_m, spindle_phase_rad):
        item = (t, feed_distance_m, spindle_phase_rad)
        if not np.isfinite(item).all():
            raise FloatingPointError("Invalid kinematics")
        if self._kinematic_history:
            prev = self._kinematic_history[-1]
            if abs(t - prev[0]) < self._KINEMATIC_TOL:
                if not np.allclose(prev, item, rtol=0, atol=self._KINEMATIC_TOL):
                    raise RuntimeError("Inconsistent phase")
                return
            if t <= prev[0] or spindle_phase_rad <= prev[2]:
                raise RuntimeError("Nonmonotone phase history")
        self._kinematic_history.append(item)
        self.trim(self._kinematic_history, t)

    def set_accepted_kinematic_state(
        self,
        t: float,
        feed_distance_m: float,
        spindle_phase_rad: float,
        *,
        append: bool = True,
    ) -> None:
        """Set accepted tool-path/spindle kinematics used by cutter_point().

        Parameters
        ----------
        t:
            Accepted time [s].
        feed_distance_m:
            Accumulated feed distance from the free side toward the clamped side [m].
        spindle_phase_rad:
            Accumulated spindle phase angle [rad]. This may be unbounded.
        append:
            If True, store the accepted kinematic state for delayed interpolation.
        """
        self._kinematic_t0 = float(t)
        self._kinematic_feed0_m = max(float(feed_distance_m), 0.0)
        self._kinematic_phase0_rad = float(spindle_phase_rad)
        if append:
            self._append_kinematic_history(
                self._kinematic_t0, self._kinematic_feed0_m, self._kinematic_phase0_rad
            )

    def _get_kinematic_at_time(self, t_query: float):
        """Return (feed_distance_m, spindle_phase_rad) at t_query by interpolation."""
        if len(self._kinematic_history) == 0:
            return None

        t_query = float(t_query)
        n = len(self._kinematic_history)
        idx = bisect.bisect_left(self._kinematic_history, t_query, key=_HISTORY_TIME_KEY)

        if idx == 0:
            if abs(self._kinematic_history[0][0] - t_query) < self._KINEMATIC_TOL:
                return self._kinematic_history[0][1], self._kinematic_history[0][2]
            return None

        if idx == n:
            # For queries after the last accepted point, the caller should normally
            # propagate from the current accepted state using the current held omega.
            return self._kinematic_history[-1][1], self._kinematic_history[-1][2]

        t1, feed1, phase1 = self._kinematic_history[idx - 1]
        t2, feed2, phase2 = self._kinematic_history[idx]
        if abs(t2 - t1) < self._KINEMATIC_TOL:
            return feed1, phase1

        a = (t_query - t1) / (t2 - t1)
        feed = (1.0 - a) * feed1 + a * feed2
        phase = (1.0 - a) * phase1 + a * phase2
        return float(feed), float(phase)

    def feed_phase_at_time(self, t: float, omega_rad_s: float) -> Tuple[float, float]:
        """Return accumulated feed distance [m] and spindle phase [rad] at time t.

        Past times are interpolated from
        accepted kinematic history and current RK-stage times are propagated from
        the last accepted state. This avoids artificial jumps when the RL action
        changes omega between environment steps.
        """
        t = float(t)
        omega_rad_s = max(float(omega_rad_s), self.OMEGA_EPS)

        if t >= self._kinematic_t0 - self._KINEMATIC_TOL:
            dt_local = max(t - self._kinematic_t0, 0.0)
            feed = self._kinematic_feed0_m + self.feed_rate_m_s(omega_rad_s) * dt_local
            phase = self._kinematic_phase0_rad + omega_rad_s * dt_local
            return float(feed), float(phase)

        past = self._get_kinematic_at_time(max(t, 0.0))
        if past is not None:
            return past

        raise RuntimeError("Missing feed history")

    def spindle_phase(self, t: float, omega_rad_s: float) -> float:
        """Return accumulated spindle phase [rad] at time t."""
        _, phase = self.feed_phase_at_time(t, omega_rad_s)
        return float(phase)

    def tooth_pitch_phase(
        self,
    ) -> float:
        """Return one-tooth pitch angle [rad]."""
        return 2.0 * np.pi / float(self.N)

    def _get_time_at_phase(self, phase_query: float) -> Optional[float]:
        """Return the time at which the accepted spindle phase reached phase_query.

        The kinematic history stores unwrapped spindle phase, so the inverse mapping
        phase -> time is well defined while the spindle speed is positive.
        """
        if len(self._kinematic_history) == 0:
            return None

        phase_query = float(phase_query)
        n = len(self._kinematic_history)
        idx = bisect.bisect_left(self._kinematic_history, phase_query, key=_HISTORY_PHASE_KEY)

        if idx == 0:
            if abs(self._kinematic_history[0][2] - phase_query) < self._KINEMATIC_TOL:
                return float(self._kinematic_history[0][0])
            return None

        if idx == n:
            if phase_query <= self._kinematic_history[-1][2] + self._KINEMATIC_TOL:
                return float(self._kinematic_history[-1][0])
            return None

        t1, _, phase1 = self._kinematic_history[idx - 1]
        t2, _, phase2 = self._kinematic_history[idx]
        if abs(phase2 - phase1) < self._KINEMATIC_TOL:
            return float(t1)

        a = (phase_query - phase1) / (phase2 - phase1)
        return float((1.0 - a) * t1 + a * t2)

    def regenerative_delay_time(self, t: float, omega_rad_s: float) -> Tuple[Optional[float], float]:
        """Return (t_delay, tau_eff) for one-tooth regenerative delay.

        For constant spindle speed, this reduces to t_delay = t - 2*pi/(N*omega).
        For variable spindle speed, the delayed time is defined by one tooth pitch
        of unwrapped spindle phase:

            phase(t) - phase(t_delay) = 2*pi/N

        If less than one tooth of accepted history exists, t_delay is None and the
        caller should use zero regenerative displacement.
        """
        t = float(t)
        omega_rad_s = max(float(omega_rad_s), self.OMEGA_EPS)
        tau_const = self.tooth_period(omega_rad_s)

        phase_now = self.spindle_phase(t, omega_rad_s)
        target_phase = phase_now - self.tooth_pitch_phase()

        if target_phase < -self._KINEMATIC_TOL:
            return None, tau_const
        target_phase = max(target_phase, 0.0)

        # If the whole delay lies inside the current held-action segment, compute it
        # directly. The state history may not support this case unless the RK substep
        # is smaller than the tooth delay; f_nonlinear2 checks that before use.
        if (
            t >= self._kinematic_t0 - self._KINEMATIC_TOL
            and target_phase >= self._kinematic_phase0_rad - self._KINEMATIC_TOL
        ):
            t_delay = self._kinematic_t0 + max(target_phase - self._kinematic_phase0_rad, 0.0) / omega_rad_s
            t_delay = min(max(t_delay, 0.0), t)
            return float(t_delay), float(t - t_delay)

        t_delay = self._get_time_at_phase(target_phase)
        if t_delay is None:
            raise RuntimeError("Missing phase history")

        t_delay = min(max(float(t_delay), 0.0), t)
        return t_delay, float(t - t_delay)

    def _latest_state_history_time(
        self,
    ) -> Optional[float]:
        """Return the latest accepted modal-history time, if available."""
        if len(self._state_history) == 0:
            return None
        return float(self._state_history[-1][0])

    def _require_initialized(
        self,
    ) -> None:
        """Check that the required parameters are initialized."""
        required = {
            "m_max": self.m_max,
            "n_max": self.n_max,
            "N": self.N,
            "K": self.K,
            "zeta_vec": self.zeta_vec,
            "lambda_vec": self.lambda_vec,
            "omega_vec": self.omega_vec,
            "W_mn": self.W_mn,
            "M_modal": self.M_modal,
            "cf": self.cf,
            "L1": self.L1,
            "D_mm": self.D_mm,
            "ae_default_mm": self.ae_default_mm,
            "gamma_L": self.gamma_L,
            "Kt": self.Kt,
            "Kr": self.Kr,
            "Ka": self.Ka,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise RuntimeError(
                "Face-milling f_nonlinear2 parameters are not initialized. "
                f"Missing: {missing}. Set these in PlatePlant.__init__ before calling dynamics."
            )

        if int(self.K) != int(self.m_max) * int(self.n_max):
            raise RuntimeError(
                f"K must equal m_max*n_max. Got K={self.K}, m_max*n_max={self.m_max * self.n_max}."
            )

    def set_force_coefficients_from_rake(
        self, Kn: float, Kf: float, gamma_r_value: float, gamma_a_value: float, eta_c_value: float
    ) -> Tuple[float, float, float]:
        """
        Compute Kt, Kr, Ka from rake-face normal/friction pressure coefficients.

        This function follows the CS2->CS1 matrix product:

            [Ft, Fr, Fa]^T = R_r(gamma_r) R_a(gamma_a)
                             [Fn, Ff*cos(eta_c), Ff*sin(eta_c)]^T

        Parameters are angles in rad and pressure coefficients in N/mm^2.
        """
        cr, sr = np.cos(gamma_r_value), np.sin(gamma_r_value)
        ca, sa = np.cos(gamma_a_value), np.sin(gamma_a_value)
        ce, se = np.cos(eta_c_value), np.sin(eta_c_value)

        kt = Kn * cr * ca + Kf * sr * ce + Kf * cr * sa * se
        kr = -Kn * sr * ca + Kf * cr * ce - Kf * sr * sa * se
        ka = -Kn * sa + Kf * ca * se
        return float(kt), float(kr), float(ka)

    def _safe_action(self, u: np.ndarray) -> Tuple[float, float, float]:
        """
        Read physical action.

        Expected:
            u[0] = omega [rad/s] by default, or [rpm] if ACTION_OMEGA_UNIT="rpm"
            u[1] = ap    [mm]
            u[2] = ae    [mm], optional. If absent, ae_default_mm is used.
        """
        u = np.asarray(u, dtype=np.float64).reshape(-1)
        if u.size < 2:
            raise ValueError(f"Expected action [omega, ap] or [omega, ap, ae], got {u.shape}.")

        omega_in = float(u[0])
        ap_mm = float(u[1])
        ae_mm = float(u[2]) if u.size >= 3 else float(self.ae_default_mm)

        if not np.isfinite([omega_in, ap_mm, ae_mm]).all() or omega_in <= 0 or min(ap_mm, ae_mm) < 0:
            raise ValueError("Invalid cutting command")
        if self.ACTION_OMEGA_UNIT.lower() in {"rpm", "rev/min", "r/min"}:
            omega = 2.0 * np.pi * omega_in / 60.0
        else:
            omega = omega_in

        return omega, ap_mm, ae_mm

    def _modal_mass_vec(
        self,
    ) -> np.ndarray:
        mass = np.asarray(self.M_modal, dtype=np.float64)
        if mass.size == 1:
            return np.full(int(self.K), float(mass), dtype=np.float64)
        mass = mass.reshape(-1)
        if mass.size != int(self.K):
            raise RuntimeError(f"M_modal must be scalar or length K={self.K}, got shape {mass.shape}.")
        return mass

    def _eval_mode_vector(self, mode_family, xc: float, yc: float) -> np.ndarray:
        """Evaluate mode shapes at a physical point; return vector of length K."""
        phi = np.zeros(int(self.K), dtype=np.float64)
        if mode_family is None:
            return phi

        cnt = 0
        for m in range(int(self.m_max)):
            for n in range(int(self.n_max)):
                phi[cnt] = float(mode_family[m][n](float(xc), float(yc)))
                cnt += 1
        if not np.isfinite(phi).all():
            raise FloatingPointError("Nonfinite phi")
        return phi

    def _phi_components(self, xc: float, yc: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return mode-shape component vectors (phi_x, phi_y, phi_z)."""
        if self.W_mn_x is None and self.W_mn_y is None and self.W_mn_z is None:
            # RK stages 2/3 share a location, as do adjacent endpoints.
            key = (xc, yc)
            if key not in self._shape_cache:
                if len(self._shape_cache) >= 8:
                    self._shape_cache.clear()
                self._shape_cache[key] = self.mode_vector(xc, yc)
            return (
                np.zeros(int(self.K), dtype=np.float64),
                np.zeros(int(self.K), dtype=np.float64),
                self._shape_cache[key],
            )

        phi_x = self._eval_mode_vector(self.W_mn_x, xc, yc)
        phi_y = self._eval_mode_vector(self.W_mn_y, xc, yc)
        phi_z = self._eval_mode_vector(self.W_mn_z if self.W_mn_z is not None else self.W_mn, xc, yc)
        return phi_x, phi_y, phi_z

    # ============================================================
    # Tool path, engagement, and face-milling kinematics
    # ============================================================

    def spindle_rpm(self, omega_rad_s: float) -> float:
        return float(omega_rad_s) * 60.0 / (2.0 * np.pi)

    def tooth_period(self, omega_rad_s: float) -> float:
        return 2.0 * np.pi / (float(self.N) * max(float(omega_rad_s), self.OMEGA_EPS))

    def feed_rate_m_s(self, omega_rad_s: float) -> float:
        """Straight tool-center feed speed [m/s] using cf as feed per tooth [mm/tooth]."""
        ft_mm = float(self.cf)
        teeth_per_second = float(self.N) * max(float(omega_rad_s), self.OMEGA_EPS) / (2.0 * np.pi)
        return (ft_mm / 1000.0) * teeth_per_second

    def cutter_point(self, t: float, omega_rad_s: float) -> Tuple[float, float]:
        """
        Nominal tool-center/contact point for force projection [m].

        The path starts at the free side x=L1 and feeds toward the clamped side x=0.
        With accepted kinematics enabled, accumulated feed distance is continuous
        when omega changes between RL steps.
        """
        feed_dist, _ = self.feed_phase_at_time(t, omega_rad_s)
        xc = float(self.L1) - (float(feed_dist) + float(self.x0_cutter))
        xc = float(np.clip(xc, 0.0, float(self.L1)))
        yc = float(self.y_cutter)
        return xc, yc

    def entry_exit_angles(self, ae_mm: float) -> Tuple[float, float]:
        """Return face-milling entry and exit angles [rad]."""
        immersion = float(ae_mm) / max(float(self.D_mm), 1e-12)
        immersion = float(np.clip(immersion, self.MIN_IMMERSION, 1.0))

        mode = str(self.milling_mode).lower()
        if mode in {"down", "climb", "climb_milling"}:
            theta_s = np.arccos(np.clip(2.0 * immersion - 1.0, -1.0, 1.0))
            theta_e = np.pi
        elif mode in {"up", "conventional", "conventional_milling"}:
            theta_s = 0.0
            theta_e = np.arccos(np.clip(1.0 - 2.0 * immersion, -1.0, 1.0))
        else:
            raise ValueError("milling_mode must be 'up'/'conventional' or 'down'/'climb'.")

        return float(theta_s), float(theta_e)

    def _engaged(self, theta: float, theta_s: float, theta_e: float) -> bool:
        return bool(theta_s < theta < theta_e)

    # ============================================================
    # Relative displacement/velocity reconstruction at the cutter point
    # ============================================================

    def relative_displacement_mm(
        self, x_modal: np.ndarray, xc: float, yc: float, phi_components=None
    ) -> np.ndarray:
        """
        Relative dynamic displacement r = cutter - workpiece at (xc,yc), in mm.

        The cutter is assumed dynamically rigid here, so r = -workpiece displacement.
        If vector mode shapes are not provided, only z displacement is reconstructed.
        ``phi_components`` may be a precomputed (phi_x, phi_y, phi_z) tuple at (xc,yc)
        to avoid re-evaluating the mode shapes (they are reused within one force call).
        """
        x_modal = np.asarray(x_modal, dtype=np.float64).reshape(-1)
        eta = x_modal[0::2]

        phi_x, phi_y, phi_z = phi_components if phi_components is not None else self._phi_components(xc, yc)
        w_x_m = float(phi_x @ eta)
        w_y_m = float(phi_y @ eta)
        w_z_m = float(phi_z @ eta)

        workpiece_mm = self.MODAL_DISPLACEMENT_TO_MM * np.array([w_x_m, w_y_m, w_z_m], dtype=np.float64)
        cutter_dynamic_mm = np.zeros(3, dtype=np.float64)
        return cutter_dynamic_mm - workpiece_mm

    def relative_velocity_mm_s(
        self, x_modal: np.ndarray, xc: float, yc: float, phi_components=None
    ) -> np.ndarray:
        """Relative dynamic velocity r_dot = cutter_dot - workpiece_dot at (xc,yc), in mm/s."""
        x_modal = np.asarray(x_modal, dtype=np.float64).reshape(-1)
        etad = x_modal[1::2]

        phi_x, phi_y, phi_z = phi_components if phi_components is not None else self._phi_components(xc, yc)
        wd_x_m_s = float(phi_x @ etad)
        wd_y_m_s = float(phi_y @ etad)
        wd_z_m_s = float(phi_z @ etad)

        workpiece_mm_s = self.MODAL_DISPLACEMENT_TO_MM * np.array(
            [wd_x_m_s, wd_y_m_s, wd_z_m_s], dtype=np.float64
        )
        cutter_dynamic_mm_s = np.zeros(3, dtype=np.float64)
        return cutter_dynamic_mm_s - workpiece_mm_s

    # ============================================================
    # Face-milling force model
    # ============================================================

    def process_damping_matrix(
        self, theta_values: np.ndarray, engagement: np.ndarray, omega_rad_s: float, ap_mm: float
    ) -> np.ndarray:
        """Return B(t) process-damping matrix from the face-milling model."""
        B = np.zeros((3, 3), dtype=np.float64)
        if not self.USE_PROCESS_DAMPING:
            return B
        if self.Ksp is None:
            raise RuntimeError("USE_PROCESS_DAMPING=True requires Ksp [N/mm^3].")

        vt_mm_s = max(float(self.D_mm) * max(float(omega_rad_s), self.OMEGA_EPS) / 2.0, 1e-12)
        cd = 0.25 * float(self.VB) ** 2
        ceq = float(self.Ksp) * float(ap_mm) * cd / vt_mm_s

        tan_gL = np.tan(float(self.gamma_L))
        tan_lL = np.tan(float(self.lambda_L if self.lambda_L is not None else self.gamma_L))
        mu_val = float(self.mu)

        for th, eng in zip(theta_values, engagement):
            if not eng:
                continue
            s = np.sin(th)
            c = np.cos(th)
            B[0, 0] += ceq * (mu_val * c + s) * s
            B[0, 1] += ceq * (mu_val * c + s) * c
            B[0, 2] += ceq * (mu_val * c + s) * tan_gL
            B[1, 0] += ceq * (-mu_val * s + c) * s
            B[1, 1] += ceq * (-mu_val * s + c) * c
            B[1, 2] += ceq * (-mu_val * s + c) * tan_gL
            B[2, 0] += ceq * (-s)
            B[2, 1] += ceq * (-c)
            B[2, 2] += ceq * (-tan_lL)

        return B

    def compute_face_milling_force(
        self,
        t: float,
        x_modal: np.ndarray,
        x_delay_modal: np.ndarray,
        omega_rad_s: float,
        ap_mm: float,
        ae_mm: float,
        *,
        t_delay_s: Optional[float] = None,
        tau_s: Optional[float] = None,
        delay_available: bool = True,
        phase_geometry=None,  # (phase, current xy, delayed xy, interior phase)
    ):
        """
        Compute global face-milling force and diagnostic quantities.

        Returns:
            F_total_N : np.ndarray shape (3,), [Fx,Fy,Fz]
            F_modal   : generalized modal force vector shape (K,)
            info      : FaceMillingForceInfo
        """
        t = float(t)
        if omega_rad_s <= 0:
            raise ValueError("Spindle speed must be positive")
        if min(ap_mm, ae_mm) < 0 or not np.isfinite(x_modal).all():
            raise ValueError("Invalid force inputs")
        ap_mm, ae_mm = float(ap_mm), float(ae_mm)
        ft_mm = float(self.cf)
        if (
            not np.isfinite(
                [
                    t,
                    omega_rad_s,
                    ap_mm,
                    ae_mm,
                    ft_mm,
                    self.D_mm,
                    self.gamma_L,
                    self.Kt,
                    self.Kr,
                    self.Ka,
                    self.Kte,
                    self.Kre,
                    self.Kae,
                    self.theta0,
                ]
            ).all()
            or self.D_mm <= 0
            or ae_mm > self.D_mm
        ):
            raise ValueError("Invalid cutting parameters")
        if not np.isfinite(x_delay_modal).all():
            raise FloatingPointError("Invalid delayed state")

        tau = self.tooth_period(omega_rad_s) if tau_s is None else max(float(tau_s), 0.0)
        theta_s, theta_e = self.entry_exit_angles(ae_mm)

        if phase_geometry is not None:
            phase, (xc, yc), (xc_delay, yc_delay), interior = phase_geometry
        else:
            phase = self.spindle_phase(t, omega_rad_s)
            xc, yc = self.cutter_point(t, omega_rad_s)
        if phase_geometry is not None:
            if not delay_available:
                xc_delay, yc_delay = xc, yc
        elif delay_available and self.USE_DELAYED_CUTTER_POSITION_FOR_REGEN:
            t_delay = max(t - tau, 0.0) if t_delay_s is None else max(float(t_delay_s), 0.0)
            xc_delay, yc_delay = self.cutter_point(t_delay, omega_rad_s)
        else:
            # Before one-tooth history exists, use zero regenerative displacement:
            # compare current state with itself at the same cutter location.
            xc_delay, yc_delay = xc, yc

        # Evaluate the cutter-point mode shapes ONCE per point and reuse them:
        # rel_now, rel_vel_now, and the modal force projection all use phi at (xc,yc),
        # while rel_delay uses phi at the (slightly different) delayed cutter point.
        phi_now = self._phi_components(xc, yc)
        phi_delay = (
            phi_now if (xc_delay == xc and yc_delay == yc) else self._phi_components(xc_delay, yc_delay)
        )

        rel_now = self.relative_displacement_mm(x_modal, xc, yc, phi_components=phi_now)
        rel_delay = (
            self.relative_displacement_mm(x_delay_modal, xc_delay, yc_delay, phi_components=phi_delay)
            if delay_available
            else rel_now.copy()
        )
        delta_rel = rel_now - rel_delay
        rel_vel_now = self.relative_velocity_mm_s(x_modal, xc, yc, phi_components=phi_now)

        phi_pitch = 2.0 * np.pi / float(self.N)
        theta_base = phase + float(self.theta0)
        theta_values = np.zeros(int(self.N), dtype=np.float64)
        engagement = np.zeros(int(self.N), dtype=bool)
        chip_raw = np.zeros(int(self.N), dtype=np.float64)
        chip_eff = np.zeros(int(self.N), dtype=np.float64)
        local_forces = np.zeros((int(self.N), 3), dtype=np.float64)  # Ft, Fr, Fa
        global_forces = np.zeros((int(self.N), 3), dtype=np.float64)  # Fx, Fy, Fz

        point = self.contact_model == "point_insert"
        locations = np.zeros((self.N, 2)) if point else None
        regen = np.zeros(self.N) if point else None
        if point:
            loads = np.zeros(self.K)
        cos_gL = np.cos(float(self.gamma_L))
        sin_gL = np.sin(float(self.gamma_L))

        for i in range(int(self.N)):
            theta = (theta_base + i * phi_pitch) % (2.0 * np.pi)
            theta_values[i] = theta

            # A split RK segment uses the one-sided engagement at both ends.
            gate_angle = theta if phase_geometry is None else (
                interior + self.theta0 + i * phi_pitch) % (2 * np.pi)
            is_engaged = self._engaged(gate_angle, theta_s, theta_e)
            if point:
                # Radial direction follows the negative radial force column.
                dx, dy = self.D_mm / 2000 * np.array([np.sin(theta), np.cos(theta)])
                a, b = xc + dx, yc + dy
                locations[i] = (a, b)
                is_engaged = is_engaged and 0 <= a <= self.L1 and 0 <= b <= self.L2
            engagement[i] = is_engaged and ap_mm > 0 and ae_mm > 0
            if not is_engaged or ap_mm <= 0.0 or ae_mm <= 0.0:
                continue

            s = np.sin(theta)
            c = np.cos(theta)

            h = ft_mm * s + delta_rel[0] * s * cos_gL + delta_rel[1] * c * cos_gL - delta_rel[2] * sin_gL
            if point:
                W = self.mode_vector(a, b)
                # Equal pitch and feed per tooth. Outside the previous footprint
                # use the same first-contact convention as during startup.
                if delay_available and 0 <= xc_delay + dx <= self.L1 and 0 <= yc_delay + dy <= self.L2:
                    Wd = self.mode_vector(xc_delay + dx, yc_delay + dy)
                    regen[i] = self.MODAL_DISPLACEMENT_TO_MM * (W @ x_modal[::2] - Wd @ x_delay_modal[::2])
                h = ft_mm * s + sin_gL * regen[i]
            chip_raw[i] = h
            h_eff = max(float(h), 0.0)
            chip_eff[i] = h_eff

            if h_eff <= 0.0 and not self.EDGE_FORCE_WHEN_ZERO_CHIP:
                continue

            Ft = float(self.Kt) * ap_mm * h_eff + float(self.Kte) * ap_mm
            Fr = float(self.Kr) * ap_mm * h_eff + float(self.Kre) * ap_mm
            Fa = float(self.Ka) * ap_mm * h_eff + float(self.Kae) * ap_mm

            local_forces[i, :] = [Ft, Fr, Fa]

            Fx_i = -Ft * c - Fr * s
            Fy_i = Ft * s - Fr * c
            Fz_i = Fa
            global_forces[i, :] = [Fx_i, Fy_i, Fz_i]
            if point:
                loads += W * Fz_i

        F_cut = np.sum(global_forces, axis=0)
        if not np.isfinite(F_cut).all():
            raise FloatingPointError("Nonfinite F_cut")
        if np.max(np.abs(F_cut)) > self.MAX_FORCE:
            raise FloatingPointError("Numerical limit exceeded: F_cut")

        B_pd = self.process_damping_matrix(theta_values, engagement, omega_rad_s, ap_mm)
        F_pd = B_pd @ rel_vel_now
        if not np.isfinite(F_pd).all():
            raise FloatingPointError("Nonfinite F_pd")
        if np.max(np.abs(F_pd)) > self.MAX_FORCE:
            raise FloatingPointError("Numerical limit exceeded: F_pd")

        F_total = F_cut + F_pd
        if not np.isfinite(F_total).all():
            raise FloatingPointError("Nonfinite F_total")
        if np.max(np.abs(F_total)) > self.MAX_FORCE:
            raise FloatingPointError("Numerical limit exceeded: F_total")

        F_modal = (
            loads / self.M_modal
            if point
            else self.project_force_to_modal(F_total, xc, yc, phi_components=phi_now)
        )
        if not np.isfinite(F_modal).all():
            raise FloatingPointError("Invalid generalized force")

        info = FaceMillingForceInfo(
            t=t,
            omega_rad_s=omega_rad_s,
            n_rpm=self.spindle_rpm(omega_rad_s),
            tau=tau,
            ap_mm=ap_mm,
            ae_mm=ae_mm,
            ft_mm=ft_mm,
            cutter_xy_m=(xc, yc),
            cutter_xy_delay_m=(xc_delay, yc_delay),
            rel_now_mm=rel_now,
            rel_delay_mm=rel_delay,
            delta_rel_mm=delta_rel,
            rel_vel_now_mm_s=rel_vel_now,
            theta=theta_values,
            engagement=engagement,
            chip_raw_mm=chip_raw,
            chip_eff_mm=chip_eff,
            tooth_forces_local_N=local_forces,
            tooth_forces_global_N=global_forces,
            F_cut_N=F_cut,
            F_pd_N=F_pd,
            F_total_N=F_total,
            F_modal_N_per_kg=F_modal,
            tooth_xy_m=locations,
            regenerative_mm=regen,
        )
        return F_total, F_modal, info

    def project_force_to_modal(
        self, F_global_N: np.ndarray, xc: float, yc: float, phi_components=None
    ) -> np.ndarray:
        """Project [Fx,Fy,Fz] onto modal coordinates at cutter point."""
        F_global_N = np.asarray(F_global_N, dtype=np.float64).reshape(3)
        mass = self._modal_mass_vec()
        if not np.all(np.isfinite(mass) & (mass > 0)):
            raise ValueError("Invalid modal mass")

        phi_x, phi_y, phi_z = phi_components if phi_components is not None else self._phi_components(xc, yc)

        mode = str(self.FORCE_PROJECTION_MODE).lower()
        if mode == "vector":
            q = (phi_x * F_global_N[0] + phi_y * F_global_N[1] + phi_z * F_global_N[2]) / mass
        elif mode in {"z", "axial", "transverse"}:
            q = (phi_z * F_global_N[2]) / mass
        else:
            raise ValueError("FORCE_PROJECTION_MODE must be 'z' or 'vector'.")

        if not np.isfinite(q).all():
            raise FloatingPointError("Nonfinite q")
        return q

    # ============================================================
    # Main plant dynamics
    # ============================================================

    def force_at(self, t, x, u):
        """
        Modal plate dynamics forced by the face-milling cutting force.

        The structural equation is intentionally not delayed. Regeneration appears
        only inside the chip-thickness term through x(t)-x(t_delay), where t_delay
        is selected by one-tooth phase separation when accepted kinematics are used.
        """
        self._require_initialized()

        omega_rad_s, ap_mm, ae_mm = self._safe_action(u)

        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.size != 2 * int(self.K):
            raise ValueError(f"Expected state shape ({2 * self.K},), got {x.shape}.")
        if not np.isfinite(x).all():
            raise FloatingPointError("Nonfinite x")

        t_delay, tau = self.regenerative_delay_time(float(t), omega_rad_s)
        delay_available = t_delay is not None
        if delay_available:
            latest_t = self._latest_state_history_time()
            if latest_t is not None and t_delay > latest_t + 1e-12:
                raise RuntimeError(
                    "Regenerative delay time falls inside the current RK substep. "
                    "Reduce env dt or increase n_substeps so each RK substep is "
                    "smaller than the minimum tooth-passing delay, or use a DDE "
                    "integrator with within-step interpolation."
                )
            x_delay = self._get_state_at_time(t_delay)
            if x_delay is None:
                raise RuntimeError("Missing accepted delayed state")
        else:
            # Before one-tooth history exists, use current state. This gives zero
            # regenerative displacement and keeps the static chip-load force active.
            x_delay = x.copy()

        _, Fk, info = self.compute_face_milling_force(
            t=float(t),
            x_modal=x,
            x_delay_modal=x_delay,
            omega_rad_s=omega_rad_s,
            ap_mm=ap_mm,
            ae_mm=ae_mm,
            t_delay_s=t_delay,
            tau_s=tau,
            delay_available=delay_available,
        )
        return Fk, info

    def f_nonlinear2(self, t, x, u):
        Fk, _ = self.force_at(t, x, u)
        return self.modal_rhs(x, Fk)

    def modal_rhs(self, x, Fk):
        """Physical derivative. Fk is already divided by modal mass."""
        eta = x[0::2]
        etad = x[1::2]

        zeta_omega = (
            2.0 * np.asarray(self.zeta_vec, dtype=np.float64) * np.asarray(self.omega_vec, dtype=np.float64)
        )
        omega2 = np.asarray(self.omega_vec, dtype=np.float64) ** 2

        ddeta = -zeta_omega * etad - omega2 * eta - restoring(self.membrane_H, eta) / self.M_modal + Fk
        if not np.isfinite(ddeta).all():
            raise FloatingPointError("Nonfinite ddeta")
        if np.max(np.abs(ddeta)) > self.MAX_ACCEL:
            raise FloatingPointError("Numerical limit exceeded: ddeta")

        dx = np.zeros(2 * int(self.K), dtype=np.float64)
        dx[0::2] = etad
        dx[1::2] = ddeta
        return dx

    # ============================================================
    # Optional utilities for environment/debugging
    # ============================================================

    def modal_to_face_milling_observation(
        self, x_modal: np.ndarray, t: float, omega_rad_s: float
    ) -> np.ndarray:
        """
        Return physical displacement and velocity at the cutter point.

        Output is [rx, ry, rz, rdx, rdy, rdz] in [mm, mm/s], where r is
        cutter-workpiece relative dynamic displacement.
        """
        xc, yc = self.cutter_point(t, omega_rad_s)
        r = self.relative_displacement_mm(x_modal, xc, yc)
        rd = self.relative_velocity_mm_s(x_modal, xc, yc)
        return np.concatenate([r, rd])

    def get_last_force_info(
        self,
    ):
        """Return diagnostics from the most recent force calculation."""
        return self.last_force_info
