"""Shared angular transition, finite-window MHE, and economic NMPC."""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import casadi as ca
import numpy as np
from scipy.linalg import expm


def transport(order, fraction):
    """Chebyshev-Lobatto shift over a pitch fraction with linear boundary input.

    Maps [history, starting boundary, boundary increment] to the new history.
    The boundary at xi=0 is eliminated; xi=1 is one tooth pitch in the past.
    """
    if order < 2 or not 0 < fraction <= 1:
        raise ValueError("Invalid history order or phase increment")
    j = np.arange(order + 1)
    xi = (1 - np.cos(np.pi * j / order)) / 2
    c = (-1.0) ** j
    c[[0, -1]] *= 2
    D = (c[:, None] / c) / (xi[:, None] - xi + np.eye(order + 1))
    D -= np.diag(D.sum(1))
    A = np.zeros((order + 2, order + 2))
    A[:order, :order] = -D[1:, 1:]
    A[:order, order] = -D[1:, 0]
    A[order, -1] = 1 / fraction
    return ca.DM(expm(A * fraction)[:order])


def delay_error(order, events, substeps, cycles):
    """Maximum sampled complex transfer error of the discrete delay channel."""
    E = np.asarray(transport(order, 1 / (events * substeps)))
    A, B = E[:, :order], E[:, order:]
    z = np.exp(2j * np.pi * np.linspace(0, cycles, 513) / (events * substeps))
    rhs = B[:, 0][None, :] + (z[:, None] - 1) * B[:, 1]
    response = np.linalg.solve(z[:, None, None] * np.eye(order) - A, rhs[:, :, None])[:, -1, 0]
    return float(np.max(np.abs(response - z ** (-events * substeps))))


class Model:
    """Reduced axial plant with physical q,v and moving-centre angular history."""

    def __init__(self, sim, order=26, substeps=2):
        if not sim.regeneration:
            raise ValueError("Regeneration ablation is open-loop only")
        b, f = sim.plant, sim.force
        self.b, self.sim = b, sim
        if sim.events < 40 or f.EDGE_FORCE_WHEN_ZERO_CHIP:
            raise ValueError("Use >=40 events/pitch and zero edge force without chip")
        if not isinstance(substeps, int) or substeps < 2:
            raise ValueError("At least two prediction substeps required")
        self.order, self.substeps = order, substeps
        lo, hi = f.entry_exit_angles(b.ae_default)
        self.arcs = min(
            b.N,
            max(
                1,
                int(np.ceil((hi - lo + sim.pitch / (sim.events * substeps)) / sim.pitch + 1e-12)),
            ),
        )
        self.ng = 11 + 4 * self.arcs
        # Select modes on the actual reset cutter line and pass.
        path = np.array([b.mode_vector(*sim.xy(t)) for t in np.linspace(0, sim.end, 41)])
        score = np.mean(path**2, axis=0) / (b.M_modal * b.omega_vec**2)
        self.sel = s = np.sort(np.argsort(-score)[:3])
        self.P = P = b.Phi[:, s]
        if P.shape != (4, 3) or np.linalg.cond(P) > 1e4:
            raise ValueError("Poor sensor conditioning for retained modes")
        self.pin = np.linalg.pinv(P)
        self.h = sim.event_width
        self.n = 6 + order
        self.last = sim.event_count - 1
        self.tail = sim.end - self.last * self.h
        if max(b.omega_vec[s]) * self.h / (b.omega_min * substeps) > 0.7:
            raise ValueError("Refine prediction substeps for selected modes")
        self.delay_error = delay_error(
            order,
            sim.events,
            substeps,
            max(b.omega_vec[s]) * sim.pitch / (2 * np.pi * b.omega_min),
        )
        if not np.isfinite(self.delay_error) or self.delay_error > 0.015:
            raise ValueError("Refine prediction substeps or Chebyshev order for retained bandwidth")
        self.shift = np.asarray(transport(order, 1 / (sim.events * substeps)))
        self.transition = self._transition(self.h)
        self.tail_transition = (
            self.transition if abs(self.tail - self.h) < 1e-10 else self._transition(self.tail)
        )

    def observe(self, x):
        return ca.vertcat(self.P @ x[:3], self.P @ x[3:6])

    def phi(self, k):
        return self.b.mode_vector(*self.sim.xy(k * self.h))[self.sel]

    def _transition(self, width):
        b, f, s = self.b, self.sim.force, self.sel
        pairs = (s[:, None] * b.K + s).ravel()
        H = ca.DM(b.membrane_H[np.ix_(pairs, pairs)])
        m, wn, zeta = map(ca.DM, (b.M_modal[s], b.omega_vec[s], b.zeta_vec[s]))
        q = ca.SX.sym("q", 3)
        z = ca.kron(q, q)
        restore = ca.Function("restore", [q], [ca.gradient(0.5 * ca.dot(z, H @ z), q)])
        X = ca.SX.sym("x", self.n)
        U = ca.SX.sym("u", 2)
        G = ca.SX.sym("geometry", self.ng, self.substeps)
        d = ca.SX.sym("accel", 3)
        step = width / self.substeps
        E = transport(self.order, step / self.sim.pitch)
        half = transport(self.order, step / (2 * self.sim.pitch))[-1, :]
        x, hist = X[:6], X[6:]
        outputs = []
        for i in range(self.substeps):
            g = G[:, i]
            a, mid, end = g[:3], g[3:6], g[6:9]
            wc = ca.dot(a, x[:3])

            def delayed(state, phi, row):
                return row @ ca.vertcat(hist, wc, ca.dot(phi, state[:3]) - wc)

            def rhs(state, phi, wd):
                q, v = state[:3], state[3:]
                regen = (
                    f.MODAL_DISPLACEMENT_TO_MM * np.sin(f.gamma_L) * g[9] * (ca.dot(phi, q) - wd)
                )
                chip = f.cf * g[10 : 10 + 2 * self.arcs] + regen
                r = ca.sqrt(chip**2 + 1e-10)
                force = U[1] * ca.dot(
                    g[10 + 2 * self.arcs : -1], f.Ka * (chip + r) / 2 + f.Kae * (1 + chip / r) / 2
                )
                acc = -2 * zeta * wn * v - wn**2 * q + (phi * force - restore(q)) / m + d
                return ca.vertcat(v, acc) / U[0]

            k1 = rhs(x, a, hist[-1])
            x2 = x + step * k1 / 2
            k2 = rhs(x2, mid, delayed(x2, mid, half))
            x3 = x + step * k2 / 2
            k3 = rhs(x3, mid, delayed(x3, mid, half))
            x4 = x + step * k3
            k4 = rhs(x4, end, delayed(x4, end, E[-1, :]))
            x = x + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            hist = E @ ca.vertcat(hist, wc, ca.dot(end, x[:3]) - wc)
            outputs.append(self.observe(x))
        return ca.Function("transition", [X, U, G, d], [ca.vertcat(x, hist), ca.horzcat(*outputs)])

    def F(self, x, u, g, d):
        return self.transition(x, u, g, d)[0]

    @lru_cache(maxsize=512)
    def geometry(self, k):
        """Two Gauss points per engaged insert and structural substep.

        Include every insert, including simultaneous engagement and phase wrap.
        The force evaluated by RK is an angular average over the substep.
        """
        if not 0 <= k <= self.last:
            raise ValueError("Prediction outside machining pass")
        b, sim = self.b, self.sim
        lo, hi = sim.force.entry_exit_angles(b.ae_default)
        width = (self.tail if k == self.last else self.h) / self.substeps
        cols = []
        for i in range(self.substeps):
            a = k * self.h + i * width
            phi = [b.mode_vector(*sim.xy(t))[self.sel] for t in (a, a + width / 2, a + width)]
            sine, weights = [], []
            for j in range(b.N):
                start = (a + sim.force.theta0 + j * sim.pitch) % (2 * np.pi)
                # The interval can straddle 2*pi, while engagement is in [0,pi].
                arcs = [
                    (max(lo, start + shift), min(hi, start + shift + width))
                    for shift in (0.0, -2 * np.pi)
                ]
                active = [(l, r) for l, r in arcs if r - l > 1e-13]
                if not active:
                    continue
                l, r = active[0]
                sine.extend(np.sin((l + r) / 2 + (r - l) * np.array([-1.0, 1.0]) / np.sqrt(12)))
                weights.extend([(r - l) / (2 * width)] * 2)
            if len(sine) > 2 * self.arcs:
                raise ArithmeticError("Unexpected engagement arc count")
            sine.extend([0.0] * (2 * self.arcs - len(sine)))
            weights.extend([0.0] * (2 * self.arcs - len(weights)))
            # Active nominal swept distance as fraction of this substep.
            progress = max(
                0.0,
                min(sim.feed * (a + width), b._pass_feed_end_m)
                - max(sim.feed * a, b._pass_feed_start_m),
            ) / (sim.feed * width)
            cols.append(np.r_[*phi, float(k >= sim.events), sine, weights, progress])
        return np.column_stack(cols)


def solve(o):
    start = perf_counter()
    sol = o.solve()
    g = np.asarray(sol.value(o.g)).reshape(-1)
    lo, hi = [np.asarray(sol.value(v)).reshape(-1) for v in (o.lbg, o.ubg)]
    if (
        not sol.stats()["success"]
        or not np.isfinite(sol.value(o.f))
        or not np.isfinite(g).all()
        or np.any(g < lo - 1e-6)
        or np.any(g > hi + 1e-6)
    ):
        raise RuntimeError("Invalid NLP solution")
    return sol, perf_counter() - start


def setup(o, cost):
    o.minimize(cost)
    o.solver(
        "ipopt",
        {"print_time": False},
        {"print_level": 0, "sb": "yes", "max_iter": 100, "tol": 1e-7, "bound_relax_factor": 0.0},
    )


class Estimator:
    """Regularized finite-window MHE with a sensor-derived fixed history prior."""

    def __init__(self, m, first, n=8):
        if n < 1 or first.theta != 0 or first.reason is not None:
            raise ValueError("Estimator requires a fresh full initial sample and positive horizon")
        if np.asarray(first.y).shape != (8,) or not np.isfinite(first.y).all():
            raise ValueError("Expected eight finite sensor channels")
        self.m, self.n = m, n
        self.window = deque([np.asarray(first.y).copy()], maxlen=n + 1)
        self.inputs = deque(maxlen=n)
        self.k = 0
        self.current = self.initial(np.asarray(first.y))
        self.history = deque([self.current[6:].copy()], maxlen=n + 1)
        self.o = o = ca.Opti()
        self.A = o.parameter(m.n)
        self.Y = o.parameter(8, n + 1)
        self.U = o.parameter(2, n)
        self.G = o.parameter(m.ng, m.substeps * n)
        self.Z = o.variable(6)
        self.D = o.variable(3, n)
        # y at the window start observes all retained q,v. The fixed delay
        # prior carries older samples; no reuse of the last smoothed state
        # as an independent statistical observation.
        x = ca.vertcat(self.A[:6] + ca.DM([1e-4] * 3 + [0.05] * 3) * self.Z, self.A[6:])
        scale = ca.DM(np.repeat(np.maximum(m.sim.noise, [2e-6, 0.002]), 4))
        cost = ca.sumsqr(self.D)
        for j in range(n + 1):
            cost += ca.sumsqr((m.observe(x) - self.Y[:, j]) / scale)
            if j < n:
                g = self.G[:, m.substeps * j : m.substeps * (j + 1)]
                x = m.F(x, self.U[:, j], g, 10 * self.D[:, j])
        self.out = x
        setup(o, cost)

    def initial(self, y):
        q, v = self.m.pin @ y[:4], self.m.pin @ y[4:]
        return np.r_[q, v, np.full(self.m.order, self.m.phi(0) @ q)]

    def update(self, sample):
        m = self.m
        self.k += 1
        if (
            sample.reason
            or not np.isclose(sample.theta, self.k * m.h, atol=1e-9, rtol=0)
            or np.asarray(sample.y).shape != (8,)
            or not np.isfinite(sample.y).all()
            or sample.applied is None
        ):

            raise ValueError("Expected one complete encoder interval")
        omega, depth = sample.applied
        b = m.b
        lo, hi = m.sim.depth_bounds or (b.ap_min, b.ap_max)
        if not (b.omega_min <= omega <= b.omega_max and lo <= depth <= hi):
            raise ValueError("Invalid applied input")
        if not b.control_ap and depth != m.sim.fixed:
            raise ValueError("Applied finishing depth differs from fixed depth")
        q = m.pin @ sample.y[:4]
        q0, v0 = m.pin @ self.window[-1][:4], m.pin @ self.window[-1][4:]
        v = m.pin @ sample.y[4:]
        omega = sample.applied[0]
        # Cubic Hermite modal interpolation uses the preceding actual speed.
        # Reconstruct the moving cutter boundary at internal prediction nodes.
        h = self.history[-1]
        old = m.phi(self.k - 1) @ q0
        for i in range(1, m.substeps + 1):
            s = i / m.substeps
            qi = (
                q0
                + s * s * (3 - 2 * s) * (q - q0)
                + m.h / omega * s * (1 - s) * ((1 - s) * v0 - s * v)
            )
            wc = m.phi(self.k - 1 + s) @ qi
            h = m.shift @ np.r_[h, old, wc - old]
            old = wc
        self.history.append(h)
        self.inputs.append(sample.applied)
        self.window.append(sample.y.copy())
        if self.k < self.n:
            self.current = np.r_[q, m.pin @ sample.y[4:], h]
            return self.current, 0.0
        prior = self.initial(self.window[0])
        prior[6:] = self.history[0]
        for p, v in [
            (self.A, prior),
            (self.Y, np.array(self.window).T),
            (self.U, np.array(self.inputs).T),
            (self.G, np.hstack([m.geometry(i) for i in range(self.k - self.n, self.k)])),
        ]:
            self.o.set_value(p, v)
        self.o.set_initial(self.Z, 0)
        sol, elapsed = solve(self.o)
        self.objective = float(sol.value(self.o.f))
        D = np.asarray(sol.value(self.D)).reshape(3, self.n)
        self.o.set_initial(self.D, np.c_[D[:, 1:], D[:, -1]])
        self.current = np.asarray(sol.value(self.out)).reshape(-1)
        if not np.isfinite(self.current).all():
            raise RuntimeError("Invalid MHE state")
        return self.current, elapsed


@dataclass(frozen=True)
class EconomicSettings:
    """Dimensionless economic objective and sampled actuator limits.

    Depth bounds are in mm; velocity in m/s; angular speed rate in rad/s².
    The plant safety limit is independent of displacement cost scaling.
    """

    mrr_weight: float = 1.0
    displacement_weight: float = 0.25
    displacement_ref_mm: float = 4.0
    velocity_weight: float = 0.02
    velocity_ref: float = 0.4
    speed_weight: float = 0.005
    move_weight: float = 0.001
    min_depth: float = 0.1
    max_depth: float | None = None
    speed_rate: float = 20000.0
    depth_rate: float = 20.0

    @classmethod
    def for_mode(cls, rough, **overrides):
        defaults = (
            {}
            if rough
            else dict(
                displacement_weight=1.0,
                displacement_ref_mm=0.5,
                velocity_ref=0.1,
                speed_weight=0.1,
            )
        )
        return cls(**(defaults | {k: v for k, v in overrides.items() if v is not None}))

    def __post_init__(self):
        for key, val in vars(self).items():
            if val is None and key == "max_depth":
                continue
            if not np.isfinite(val) or val < 0:
                raise ValueError(f"Invalid economic setting: {key}")
        if (
            min(
                self.displacement_ref_mm,
                self.velocity_ref,
                self.min_depth,
                self.speed_rate,
                self.depth_rate,
            )
            <= 0
        ):
            raise ValueError("Require positive references, productive depth and rates")

    def bounds(self, b, fixed):
        if not b.control_ap:
            if not 0 < fixed or not b.ap_min <= fixed <= b.ap_max:
                raise ValueError("Invalid fixed finishing depth")
            return float(fixed), float(fixed)
        lo = max(self.min_depth, b.ap_min)
        hi = b.ap_max if self.max_depth is None else self.max_depth
        if not lo <= hi <= b.ap_max:
            raise ValueError("Productive floor and depth cap must lie within plant bounds")
        return lo, hi

    @property
    def rates(self):
        return np.array([self.speed_rate, self.depth_rate])


def normalized_mrr(volume, time):
    """Volume in units of depth_ref*feed*h*ae; time in units h/omega_max."""
    return volume / time


class Controller:
    """Condensed single shooting with optional angular control move blocking."""

    def __init__(self, m, previous, n=8, block=1, terminal=False, settings=None):
        if min(n, block) < 1:
            raise ValueError("Positive horizon and move block required")
        self.m, self.prev, self.n = m, np.array(previous, float), n
        if self.prev.shape != (2,) or not np.isfinite(self.prev).all():
            raise ValueError("Expected a valid previous physical command")
        self.block, self.terminal = block, terminal
        b = m.b
        if not (
            b.omega_min <= self.prev[0] <= b.omega_max and b.ap_min <= self.prev[1] <= b.ap_max
        ):
            raise ValueError("Previous command outside physical bounds")
        self.settings = c = (
            settings if settings is not None else EconomicSettings.for_mode(b.control_ap)
        )
        self.depth_low, self.depth_high = c.bounds(b, self.prev[1])
        if m.sim.depth_bounds is not None and m.sim.depth_bounds != (self.depth_low, self.depth_high):
            raise ValueError("Simulator and NMPC operational depth bounds differ")
        if not self.depth_low <= self.prev[1] <= self.depth_high:
            raise ValueError("Initial/applied depth must satisfy the productive depth range")
        self.lower = np.array([b.omega_min, self.depth_low])
        self.upper = np.array([b.omega_max, self.depth_high])
        if not b.control_ap and self.prev[1] != m.sim.fixed:
            raise ValueError("Finishing depth must match the simulator")
        self.o = o = ca.Opti()
        self.X = o.parameter(m.n)
        self.P = o.parameter(2)
        self.G = o.parameter(m.ng, n * m.substeps)
        self.moves = o.variable(2 if b.control_ap else 1, int(np.ceil(n / block)))
        self.slack = o.variable(1, n)
        o.subject_to(o.bounded(0, self.slack, 0.2))
        prev, x = self.P, self.X
        controls = []
        volume, time, total_phase, move_cost = 0, 0, 0, 0
        vibration_cost, speed_cost, slack_cost = 0, 0, 0
        wscale = c.displacement_ref_mm * 1e-3
        for i in range(n):
            dt = m.h / prev[0]
            w = self.moves[0, i // block] * b.omega_max
            ap = self.moves[1, i // block] * self.depth_high if b.control_ap else self.P[1]
            du = (w - prev[0]) / (c.speed_rate * dt)
            if b.control_ap:
                du = ca.vertcat(du, (ap - prev[1]) / (c.depth_rate * dt))
            u = ca.vertcat(w, ap)
            controls.append(u)
            if i % block == 0:
                o.subject_to(o.bounded(-1, du, 1))
                o.subject_to(o.bounded(b.omega_min, w, b.omega_max))
                if b.control_ap:
                    o.subject_to(o.bounded(self.depth_low, ap, self.depth_high))
            g = self.G[:, m.substeps * i : m.substeps * (i + 1)]
            tail = terminal and i == n - 1
            transition = m.tail_transition if tail else m.transition
            x, y = transition(x, u, g, ca.DM.zeros(3))
            if i == 0:
                self.predicted = y[:, -1]
            z = y[:4, :] / b.w_limit
            o.subject_to(ca.vec(ca.vertcat(z, -z)) <= 0.8 + self.slack[i])
            # Integrate dimensionless volume and time over the angular horizon.
            # The nominal swept length, not instantaneous tooth engagement, sets volume.
            ratio = m.tail / m.h if tail else 1.0
            active = ca.sum2(g[-1, :]) / m.substeps
            volume += ratio * active * ap / self.depth_high
            time += ratio * b.omega_max / w
            total_phase += ratio

            vibration = (
                c.displacement_weight * ca.sumsqr(y[:4, :] / wscale)
                + c.velocity_weight * ca.sumsqr(y[4:, :] / c.velocity_ref)
            ) / (4 * m.substeps)
            vibration_cost += ratio * vibration
            speed_cost += ratio * c.speed_weight * (w / b.omega_max) ** 2
            slack_cost += ratio * 1000 * self.slack[i] ** 2
            if i % block == 0:
                move_cost += c.move_weight * ca.sumsqr(du)
            prev = u
        self.first = controls[0]
        self.controls = ca.horzcat(*controls)
        self.solution = None
        self.predicted_mrr = normalized_mrr(volume, time)
        terminal_y = m.observe(x)
        terminal_cost = (
            c.displacement_weight * ca.sumsqr(terminal_y[:4] / wscale)
            + c.velocity_weight * ca.sumsqr(terminal_y[4:] / c.velocity_ref)
        ) / 4
        # Keep diagnostic terms identical to the actual symbolic objective.
        self.cost_terms = ca.vertcat(
            -c.mrr_weight * self.predicted_mrr,
            vibration_cost / total_phase + 0.05 * terminal_cost,
            speed_cost / total_phase,
            move_cost / total_phase,
            slack_cost / total_phase,
        )
        self.mrr_reference = (
            b.ae_default * b.feed_per_tooth_mm * b.N * b.omega_max / (2 * np.pi) * self.depth_high
        )
        self.economic_output = ca.vertcat(self.cost_terms, self.mrr_reference * self.predicted_mrr)
        setup(o, ca.sum1(self.cost_terms))

    def command(self, k, x):
        m, b = self.m, self.m.b
        if np.asarray(x).shape != (m.n,) or not np.isfinite(x).all():
            raise FloatingPointError("Invalid estimated state")
        if k < 0 or k + self.n - 1 > m.last or self.terminal != (k + self.n - 1 == m.last):
            raise ValueError("Controller horizon does not match phase pass boundary")
        geometry = [m.geometry(i) for i in range(k, k + self.n)]
        self.o.set_value(self.X, x)
        self.o.set_value(self.P, self.prev)
        self.o.set_value(self.G, np.hstack(geometry))
        # Shift previous commands onto the new block grid, project sequentially
        # to rate constraints. Roll out a dynamically consistent initial guess.
        moves, slacks = [], []
        u = self.prev.copy()
        for i, g in enumerate(geometry):
            if i % self.block == 0:
                target = u if self.solution is None else self.solution[:, min(i + 1, self.n - 1)]
                delta = self.settings.rates * m.h / u[0]
                u = np.clip(target, u - delta, u + delta)
                u = np.clip(u, self.lower, self.upper)
                if not b.control_ap:
                    u[1] = self.prev[1]
                moves.append((u / self.upper)[: self.moves.size1()])
            F = m.tail_transition if self.terminal and i == self.n - 1 else m.transition
            out, y = F(x, u, g, np.zeros(3))
            x = np.asarray(out).ravel()
            if not np.isfinite(x).all():
                raise RuntimeError("Nonfinite warm-start prediction")
            slacks.append(np.clip(np.max(np.abs(np.asarray(y)[:4])) / b.w_limit - 0.8, 0, 0.2))
        self.o.set_initial(self.moves, np.array(moves).T)
        self.o.set_initial(self.slack, np.array(slacks)[None, :])
        sol, t = solve(self.o)
        self.diagnostics = np.r_[
            float(sol.value(self.o.f)),
            np.max(sol.value(self.slack)),
            np.asarray(sol.value(self.predicted)).ravel(),
        ]
        self.economics = np.asarray(sol.value(self.economic_output)).reshape(-1)
        if not np.isfinite(self.economics).all():
            raise RuntimeError("Invalid economic diagnostic")
        self.solution = np.asarray(sol.value(self.controls)).reshape(2, self.n)
        u = np.asarray(sol.value(self.first)).ravel()
        # Numerical tolerance only: verify actual command after clipping.
        u = np.clip(u, self.lower, self.upper)
        if not b.control_ap:
            u[1] = self.prev[1]
        if not np.isfinite(u).all() or np.any(
            np.abs(u - self.prev) > self.settings.rates * m.h / self.prev[0] + 1e-7
        ):
            raise RuntimeError("Command violates physical slew limit")
        return u, t
