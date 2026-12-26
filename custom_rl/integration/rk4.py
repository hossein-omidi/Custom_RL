"""RK4 with read-only stages and a single accepted-state commit per step."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np


Array = np.ndarray
DynamicsFn = Callable[[float, Array, Array], Array]


def _validate_dt(dt: float) -> float:
    """Validate and return a positive finite time step."""
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be a positive finite scalar, got {dt!r}.")
    return dt


def _as_state(x: Array, name: str = "x") -> Array:
    """Return a finite 1D float64 state vector."""
    x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if x_arr.size == 0:
        raise ValueError(f"{name} must be a non-empty state vector.")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return x_arr


def _as_control(u: Array) -> Array:
    """Return a finite 1D float64 control vector."""
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    if u_arr.size == 0:
        raise ValueError("u must be a non-empty control vector.")
    if not np.all(np.isfinite(u_arr)):
        raise ValueError("u contains NaN or infinite values.")
    return u_arr


def _stage(dynamics, t, x, u):
    x_dot = np.asarray(dynamics(float(t), x, u), dtype=float).reshape(-1)
    if x_dot.shape != x.shape:
        raise ValueError(
            f"dynamics returned derivative with incompatible shape. Expected {x.shape}, got {x_dot.shape}."
        )
    if not np.all(np.isfinite(x_dot)):
        raise FloatingPointError("dynamics returned NaN or infinite derivative values.")

    return x_dot


def rk4_step(
    dynamics: DynamicsFn,
    t: float,
    x: Array,
    u: Array,
    dt: float,
    *,
    history_module: Optional[Any] = None,
    commit_history: bool = True,
) -> Array:
    """
    Single fixed-step fourth-order Runge-Kutta update.

    Parameters
    ----------
    dynamics:
        Callable f(t, x, u) -> x_dot.
    t:
        Current time [s].
    x:
        Current accepted state vector.
    u:
        Control input, held constant during the step.
    dt:
        Step size [s].
    history_module:
        Optional module/object that owns regenerative-delay history. For the
        face-milling force module, pass ``plant.history_module``.
    commit_history:
        If True and ``history_module`` is supplied, commit only accepted states
        to the regenerative history.

    Returns
    -------
    x_next:
        Accepted state after one RK4 step.

    Notes
    -----
    With ``history_module=None`` this is a standard RK4 implementation.

    The supplied dynamics must leave accepted history unchanged.
    """
    dt = _validate_dt(dt)
    t = float(t)
    x = _as_state(x, "x")
    u = _as_control(u)

    owner = getattr(getattr(dynamics, "__self__", None), "history_module", None)
    if owner is not None and history_module is not owner:
        raise ValueError("Use the bound plant.history_module")
    if commit_history and history_module is not None:
        if dt >= history_module.min_delay:
            raise ValueError("RK4 step must be below minimum tooth delay")
        hist = history_module._state_history
        if not hist:
            history_module._append_state_history(t, x)
        elif abs(hist[-1][0] - t) > 1e-10 or not np.array_equal(hist[-1][1], x):
            raise RuntimeError("State and accepted history disagree")

    k1 = _stage(dynamics, t, x, u)
    k2 = _stage(
        dynamics,
        t + 0.5 * dt,
        x + 0.5 * dt * k1,
        u,
    )
    k3 = _stage(
        dynamics,
        t + 0.5 * dt,
        x + 0.5 * dt * k2,
        u,
    )
    k4 = _stage(
        dynamics,
        t + dt,
        x + dt * k3,
        u,
    )

    x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    x_next = np.asarray(x_next, dtype=np.float64).reshape(-1)

    if not np.all(np.isfinite(x_next)):
        raise FloatingPointError("rk4_step produced NaN or infinite state values.")

    if commit_history and history_module is not None:
        history_module._append_state_history(t + dt, x_next)

    return x_next


def integrate(
    dynamics: DynamicsFn,
    t0: float,
    x0: Array,
    u: Array,
    dt: float,
    n_steps: int = 1,
    *,
    history_module: Optional[Any] = None,
    commit_history: bool = True,
    accepted_callback: Optional[Callable[[float, Array], None]] = None,
) -> Array:
    """
    Integrate an ODE for ``n_steps`` fixed RK4 steps with constant control.

    Pass ``history_module=plant.history_module`` only when the dynamics
    uses regenerative-delay history. Otherwise leave it as None.
    """
    dt = _validate_dt(dt)
    n_steps = int(n_steps)
    if n_steps < 0:
        raise ValueError(f"n_steps must be non-negative, got {n_steps!r}.")

    x = _as_state(x0, "x0").copy()
    u = _as_control(u)
    t = float(t0)

    for _ in range(n_steps):
        x = rk4_step(
            dynamics,
            t,
            x,
            u,
            dt,
            history_module=history_module,
            commit_history=commit_history,
        )
        t += dt
        if accepted_callback is not None:
            accepted_callback(t, x)

    return x


__all__ = ["rk4_step", "integrate"]
