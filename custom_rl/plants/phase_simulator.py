"""Fixed angular grid for the axial, centre-contact PlatePlant. No Gym stepping."""
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sample:
    theta: float
    seconds: float
    xy_m: tuple
    y: np.ndarray  # four displacements [m], then four physical velocities [m/s]
    applied: tuple | None  # preceding (rad/s, mm)
    peak_m: float  # simulation diagnostic only, accepted nodes
    reason: str | None


class PhaseSimulator:
    """Own a dedicated PlatePlant. Use reset before the first advance.

    The angular mesh repeats every pitch, split at known engagement edges.
    Each history record covers one accepted segment, including its speed.
    No physical clock drives propagation or random sampling.
    """

    def __init__(self, plant, *, steps=400, events=40, noise=(0., 0.), regeneration=True,
                 depth_bounds=None):
        self.regeneration = regeneration
        self.plant = b = plant
        self.force = f = b.force_module
        if (b.control_ae or b.contact_model != 'centre' or b.use_process_damping
                or b.force_projection_mode != 'z' or not f.USE_DELAYED_CUTTER_POSITION_FOR_REGEN):
            raise ValueError("Requires fixed radial width and axial moving-centre contact")
        points = np.asarray(b.sensor_points)
        if (points.shape != (4, 2) or len(set(b.sensor_points)) != 4
                or not np.all((points >= 0) & (points <= [b.L1, b.L2]))
                or not np.isfinite(b.Phi).all()):
            raise ValueError("Provide four distinct on-plate sensor locations in metres")
        if (not all(type(n) is int and n > 0 for n in (steps, events))
                or steps % events or steps < 2):
            raise ValueError("steps >= 2 must be divisible by events")
        self.noise = np.asarray(noise, float)
        if self.noise.shape != (2,) or not np.all(np.isfinite(self.noise) & (self.noise >= 0)):
            raise ValueError("Expected nonnegative displacement and velocity standard deviations")
        self.pitch = p = 2*np.pi/b.N
        # Reject meshes outside the nominal undamped RK4 stability interval.
        # Passing this necessary screen does not certify nonlinear accuracy.
        if p/steps*np.max(f.omega_vec)/b.omega_min >= np.sqrt(8):
            raise ValueError("Refine angular grid for highest structural frequency")
        if not np.isfinite(b.w_limit) or b.w_limit <= 0:
            raise ValueError("Positive finite displacement limit required")
        # Operational bounds may narrow, but never extend, the physical plant.
        self.depth_bounds = None if depth_bounds is None else tuple(map(float, depth_bounds))
        if self.depth_bounds is not None:
            lo, hi = self.depth_bounds
            if not b.ap_min <= lo <= hi <= b.ap_max:
                raise ValueError("Operational depth bounds outside physical plant")
        self.events = events
        self.event_width = p / events
        self.feed = b.feed_per_tooth_mm / (1000*p)
        if not self.feed > 0:
            raise ValueError("Positive feed required")
        if not 0 <= b.x0_cutter < b.L1:
            raise ValueError("Phase centre-contact plant must start on the plate")
        self.end = b._pass_feed_end_m / self.feed
        ratio = self.end / self.event_width
        nearest = round(ratio)
        # Collapse only floating-point roundoff at an exact encoder event.
        # Do not add a spurious near-zero interval or drop a genuine partial one.
        coordinate_scale = max(abs(b.L1), abs(b.x0_cutter), abs(b.x_pass_end_m))
        tolerance = 8 * max(np.spacing(ratio),
                            np.spacing(coordinate_scale) / (self.feed * self.event_width))
        self.event_count = (
            nearest if nearest > 0 and abs(ratio - nearest) <= tolerance
            else int(np.ceil(ratio))
        )
        # Avoid very short duplicate segments when an edge lies on the grid.
        grid = np.linspace(0., p, steps+1)
        edges = (np.asarray(f.entry_exit_angles(b.ae_default))-f.theta0) % p
        extra = [e for e in edges if np.min(abs(grid-e)) > 1e-12*p]
        self.mesh = np.unique(np.r_[grid, extra])
        self.stops = np.searchsorted(self.mesh, grid[::steps//events])
        self.history = deque(maxlen=len(self.mesh)-1)
        self.reason = 'reset_required'

    def xy(self, theta):
        b = self.plant
        return (float(np.clip(b.L1-b.x0_cutter-self.feed*theta, 0, b.L1)), b.y_cutter)

    def reset(self, seed=0, *, x0=None, y_cutter=None):
        self.reason = 'reset_required'
        if y_cutter is not None and not 0 <= y_cutter <= self.plant.L2:
            raise ValueError("Cutter line outside plate")
        init, drive, sensor = np.random.SeedSequence(seed).spawn(3)
        self.drive = np.random.default_rng(drive)
        self.sensor = np.random.default_rng(sensor)
        opts = {} if y_cutter is None else {'y_cutter': y_cutter}
        x, info = self.plant.reset(np.random.default_rng(init), opts)
        self.fixed = info.get('ap_fixed_mm')
        if not self.plant.control_ap and self.depth_bounds is not None:
            if self.depth_bounds != (self.fixed, self.fixed):
                raise ValueError("Finishing operational bounds must equal the fixed depth")
        self.x = x if x0 is None else np.array(x0, dtype=float, copy=True)
        if self.x.shape != x.shape or not np.isfinite(self.x).all():
            raise ValueError("Invalid interleaved modal initial state")
        self.x.flags.writeable = False
        self.event_force = None
        self.history.clear()
        self.theta = self.seconds = 0.
        self.index = 0
        self.reason = None
        return self._sample(None, self._peak())

    def _peak(self):
        w = self.plant.Phi @ self.x[::2]
        if not np.isfinite(w).all():
            raise FloatingPointError("Invalid sensor displacement")
        peak = float(np.max(abs(w)))
        if peak >= self.plant.w_limit:
            self.reason = 'displacement_limit'
        return peak

    def _sample(self, applied, peak):
        y = np.concatenate(self.plant.modal_to_physical(self.x))
        if self.noise.any():
            y += np.repeat(self.noise, 4)*self.sensor.standard_normal(8)
        if not np.isfinite(y).all():
            raise FloatingPointError("Invalid measurement")
        return Sample(self.theta, self.seconds, self.xy(self.theta), y, applied, peak, self.reason)

    def _segment(self, end, omega, ap, disturbance):
        a, x, t = self.theta, self.x, self.seconds
        h = end-a
        if h <= 0:
            raise ArithmeticError("Non-increasing phase")
        old = self.regeneration and len(self.history) == self.history.maxlen
        if old:
            start, left, right, speed, stamp, width = self.history[0]
            if abs(a-start-self.pitch) > 1e-9 or h > width+1e-9:
                raise ArithmeticError("Misaligned regenerative history")

        def rhs(c, state):
            theta = a+c*h
            now = t+c*h/omega
            if old:
                # Hermite displacement inside the previous tooth's segment.
                # Use its own speed at BOTH ends, including command jumps.
                s = min(1., c*h/width)
                delayed = left.copy()
                delayed[::2] = (left[::2] + s*s*(3-2*s)*(right[::2]-left[::2])
                                + width/speed*s*(1-s)*((1-s)*left[1::2]-s*right[1::2]))
                tau = now-(stamp+s*width/speed)
            else:
                delayed, tau = state, 0.
            geometry = (theta, self.xy(theta), self.xy(theta-self.pitch), a+h/2)
            _, load, info = self.force.compute_face_milling_force(
                now, state, delayed, omega, ap, self.plant.ae_default,
                tau_s=tau, delay_available=old, phase_geometry=geometry)
            if c == 0 and self.event_force is None:
                self.event_force = info  # right-hand load at the command event
            dx = self.force.modal_rhs(state, load)
            dx[1::2] += disturbance
            return dx/omega

        k1 = rhs(0., x)
        k2 = rhs(.5, x+h*k1/2)
        k3 = rhs(.5, x+h*k2/2)
        k4 = rhs(1., x+h*k3)
        new = x+h/6*(k1+2*k2+2*k3+k4)
        if not np.isfinite(new).all():
            raise FloatingPointError("Nonfinite phase state")
        self.history.append((a, x, new, omega, t, h))
        new.flags.writeable = False
        self.x, self.theta, self.seconds = new, float(end), t+h/omega

    def advance(self, omega, ap=None):
        """One encoder interval. A terminal record may cover only part of it."""
        if self.reason:
            raise RuntimeError(self.reason)
        b = self.plant
        if b.control_ap != (ap is not None):
            raise ValueError("Supply depth only for roughing")
        omega, ap = float(omega), float(ap if b.control_ap else self.fixed)
        if not (b.omega_min <= omega <= b.omega_max and b.ap_min <= ap <= b.ap_max):
            raise ValueError("Command outside physical limits")
        if self.depth_bounds is not None and not self.depth_bounds[0] <= ap <= self.depth_bounds[1]:
            raise ValueError("Command outside operational depth bounds")
        if self.index >= self.event_count:
            raise RuntimeError("Encoder interval outside machining pass")
        tooth, j = divmod(self.index, self.events)
        # Optional modal acceleration in m/s^2, iid per angular event.
        d = b.dynamics_uncertainty_std*self.drive.standard_normal(b.K)
        self.event_force = None
        peak = self._peak()
        self.reason = 'incomplete_advance'  # require reset after numerical failure
        nodes = self.mesh[self.stops[j]+1:self.stops[j+1]+1]
        for i, node in enumerate(nodes):
            end = min(self.end, tooth*self.pitch+node)
            if self.index == self.event_count-1 and i == len(nodes)-1:
                end = self.end  # exact shared terminal phase, including roundoff
            self._segment(end, omega, ap, d)
            peak = max(peak, self._peak())
            if self.reason == 'displacement_limit':
                break
            if self.theta >= self.end:
                self.reason = 'pass_complete'
                break
        else:
            self.reason = None
            self.index += 1
        return self._sample((omega, ap), peak)
