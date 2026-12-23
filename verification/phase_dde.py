"""Independent adaptive phase-domain DDE benchmark, with shared spatial data only."""

import numpy as np
from custom_rl.plants.plate import PlatePlant
from custom_rl.integration.rk4 import integrate
from scipy.integrate import solve_ivp
from bisect import bisect_left

pitch = 2 * np.pi / 4
end = np.arccos(1 - 2 * 28 / 63)


def run(commands, rtol, maxphase):
    rpm, ap = np.array(commands).T
    om = rpm * np.pi / 30
    phase = np.r_[0.0, np.cumsum(om * 0.001)]
    final = phase[-1]
    # Split at control changes, method-of-steps boundaries, and known immersion events.
    breaks = {0.0, final}
    for j in range(1, len(om)):
        if om[j] != om[j - 1] or ap[j] != ap[j - 1]:
            breaks.add(phase[j])
    n = int(np.floor(final / pitch)) + 1
    for i in range(n + 1):
        for x in [i * pitch, i * pitch + end]:
            if 0 < x < final:
                breaks.add(x)
    breaks = sorted(breaks)
    points = []
    sols = []
    x = np.zeros(12)

    def phi(th):
        c = 1 - 0.0002 * th / pitch
        return p.mode_vector(c, 0.2)

    def delayed(th):
        j = bisect_left(points, th)
        if j >= len(sols):  # target at boundary to roundoff
            assert abs(th - points[-1]) < 1e-10
            j = len(sols) - 1
        return sols[j](th)

    for left, right in zip(breaks[:-1], breaks[1:]):
        if right - left < 1e-13:
            continue
        mid = 0.5 * (left + right)
        j = np.searchsorted(phase, mid, side="right") - 1
        engaged = ((mid + np.arange(4) * pitch) % (2 * np.pi)) < end
        startup = mid < pitch

        def fun(th, x):
            W = phi(th)
            delta = (
                0.0
                if startup
                else 1000
                * np.sin(p.gamma_L)
                * (W @ x[::2] - phi(max(0, th - pitch)) @ delayed(max(0, th - pitch))[::2])
            )
            h = 0.2 * np.sin(th + np.arange(4) * pitch) + delta
            F = np.sum(np.where(engaged & (h > 0), ap[j] * (p.Ka * h + p.Kae), 0.0))
            dx = np.empty(12)
            q = x[::2]
            v = x[1::2]
            dx[::2] = v / om[j]
            dx[1::2] = (
                -2 * p.zeta_vec * p.omega_vec * v
                - p.omega_vec**2 * q
                - np.einsum("ijkl,j,k,l->i", T, q, q, q) / p.M_modal
                + W * F / p.M_modal
            ) / om[j]
            return dx

        solution = solve_ivp(
            fun,
            (left, right),
            x,
            method="DOP853",
            rtol=rtol,
            atol=rtol * 1e-6,
            max_step=maxphase,
            dense_output=True,
        )
        assert solution.success, solution.message
        x = solution.y[:, -1]
        points.append(right)
        sols.append(solution.sol)
    return np.array([delayed(ph)[::2] @ p.Phi.T for ph in phase[1:]])


def from_repo(commands, sub):
    x = p.reset(None)[0]
    ys = []
    for j, (rpm, ap) in enumerate(commands):
        u = np.array([(rpm - 2200) / 1800, ap / 6 - 1])
        if not p.control_ap:
            u = u[:1]
        p.begin_step(j * 0.001, u)
        x = integrate(p.dynamics, j * 0.001, x, u, 0.001 / sub, sub, history_module=f)
        p.end_step((j + 1) * 0.001, u)
        ys.append(p.modal_to_physical(x)[0])
    return np.array(ys)


for case in ("rough", "finish"):
    p = PlatePlant(randomize_y0=False, y_cutter=0.2, control_ap=case == "rough", ap_fixed=1.0)
    f = p.history_module
    A = p.membrane_H.reshape((6,) * 4)
    T = A + A.swapaxes(0, 1)
    cmds = [(1500 if j < 14 else 3721, 1.0 if case == "finish" or j < 18 else 0.35) for j in range(38)]
    a = run(cmds, 1e-8, 0.012)
    b = run(cmds, 1e-10, 0.006)
    assert np.linalg.norm(a - b) < 1e-5 * np.linalg.norm(b)
    print(
        case,
        "independent ref rel tolerance change",
        np.linalg.norm(a - b) / np.linalg.norm(b),
        "peak um",
        1e6 * np.max(abs(b)),
        flush=True,
    )
    for sub in [10, 20, 40, 80]:
        c = from_repo(cmds, sub)
        assert np.linalg.norm(c - b) < 0.01 * np.linalg.norm(b)
        print(
            "substeps",
            sub,
            "rel trace error to reference",
            np.linalg.norm(c - b) / np.linalg.norm(b),
            "peak um",
            1e6 * np.max(abs(c)),
            flush=True,
        )
