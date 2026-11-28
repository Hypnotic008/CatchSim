"""
Landing-burn guidance for the tower catch -- one law, three dimensions.

WHY THIS REPLACED THE OLD LANDING BLOCK
---------------------------------------
The previous landing guidance grew by accretion: an energy-matched vertical
axis, a per-axis lateral stopping law, a separate "forward-predicted" terminal
law, a crossrange axis that was only ever DAMPED (never steered to the target),
a tilt clamp whose taper was cancelled by a 20 deg floor, and a thrust
magnitude that treated drag as if it always pointed up. It flew the nominal
trajectory beautifully and nothing else: a 2 km arrival error (what a +/-2 km
separation dispersion produces) left the vehicle ~1 km from the tower, and a
5 m/s crossrange error at separation was never corrected at all.

This module replaces it with a single, standard construction used in both
engine phases:

  1. A VERTICAL reference that defines the time-to-go.
  2. A LATERAL velocity-field law: the allowed approach speed toward the
     target is min(sqrt(2 a d), d / tau, a (t_go - t_settle)), tracked with
     a gain. It is bounded everywhere (no 1/t_go^2 singularity), stops the
     vehicle before the final settle window, and its lean goes to zero with
     the error -- so the vehicle arrives upright because it arrives converged.
  3. A THRUST-VECTOR solve in 3-D: required specific force =
     desired acceleration - gravity - (estimated drag)/m. Its direction is the
     attitude command, its magnitude the throttle. Tilt and throttle limits
     are applied to that vector with an explicit priority: vertical first.

THE LATERAL LAW
---------------
Both engine phases use a velocity field toward the target point,

    v_des = -e_hat * min( sqrt(2 a_d |e|),  |e| / tau,  a_d (t_go - t_lag) + v_0 )
    a_lat = k (v_des - v)

-- the lateral twin of the vertical energy matching. The three caps are the
stopping-distance limit, a linear region near the target, and "the speed must
be gone before the phase runs out". It has no time-to-go singularity, is
bounded everywhere, applies to both horizontal axes at once (a planar state
gives a planar command), and its lean goes to zero as the error does. In the
final approach a disturbance observer adds the steady wind force it measures.

A quadratic-acceleration (Apollo E-guidance) law is kept as ``poly_accel``:

    a0 = a_f - 6 (v_f - v) / T + 12 (r_f - r - v T) / T^2

It was the first choice here and was replaced. Over a short brake it
accelerates toward the target first and brakes late, and with T collapsing
at the gate it demanded 150+ m/s^2 while the attitude loop lagged.

PHASES
------
    COAST     engines off, attitude held engines-first against the velocity.
              Ignition is tested every step (energy test, below).
    BRAKE     13 engines, then 5 (13-5-3, as flown on Flight 14): the brake
              drops to 5 engines as soon as 5 can deliver the required
              deceleration with throttle headroom to spare. Vertical: energy
              matching to the GATE state
              (h_gate, v_gate), recomputed every step from the actual state,
              so throttle is an output rather than a schedule. Lateral: a
              velocity-field braking law toward the point above the tower,
              so 13 engines do the divert and hand over nearly overhead.
    TERMINAL  3 engines (5 -> 3 at the gate). Vertical: one constant-deceleration arc from the
              handover speed (~24 m/s) to v_touch at the catch plane, so
              the speed is wiped off smoothly rather than stopped high and
              crept down.
              Lateral: the velocity field sized for 3-engine authority, plus
              the disturbance observer. A tilt envelope that closes a settle
              time before the catch keeps the final attitude inside the catch
              tolerance even when the lateral law would like more.

WHAT GUIDANCE KNOWS
-------------------
Guidance is handed its OWN vehicle and aero models. In the Monte Carlo these
are the nominal models while the truth plant is dispersed (thrust, Isp, drag,
density, wind). Nothing here reads the truth models, so every dispersion has
to be absorbed by feedback -- which is the definition of robust we care about.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from . import environment as ENV
from . import quaternion as Q
from .aero import AeroModel
from .vehicle import Vehicle


COAST, BRAKE, TERMINAL, DONE = "coast", "brake", "terminal", "done"


@dataclass
class LandingConfig:
    """Tuning and targets for the landing burn. SI units, angles in rad."""

    target: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 105.0]))

    # --- engines ---------------------------------------------------------
    n_brake: int = 13
    # Landing-burn engine sequence 13 -> 5 -> 3 (Flight 14). The 5-engine stage
    # takes over during the brake once the required specific force fits within
    # `mid_frac` of what 5 engines give at full throttle, so the same guidance
    # law keeps flying with headroom left for the lateral divert. 0 = old 13 -> 3.
    n_mid: int = 5
    mid_frac: float = 0.80
    lat_size_on_mid: bool = True          # brake lateral field sized on 5-engine authority
    # q-alpha limit: the thrust (and so the body) stays within
    # q_alpha_max / q of the relative wind, so a fast, high-q ignition does not
    # lean the booster 30+ deg into a 100 kPa airstream. With the CFD
    # aerodynamics (near-neutral stability, large normal force) that lean
    # tumbled it. 0 = off.
    q_alpha_max: float = 600.0          # kPa * deg
    alpha_min: float = np.radians(3.0)
    hard13_frac: float = 0.85        # 13-engine brake level while 5 cannot yet cope
    n_terminal: int = 3
    throttle_floor: float = 0.40          # Raptor deep-throttle floor
    # Effective floor on the final 3-engine approach. Three engines at 40%
    # have T/W ~ 1 in this mass model, which cannot descend; see SOLUTION.md.
    # A modelling assumption, not a measured engine limit.
    terminal_throttle_floor: float = 0.34

    # --- ignition / brake ------------------------------------------------
    # Ignite when the deceleration needed to reach the gate reaches this
    # fraction of what 13 engines can deliver. <1 leaves throttle headroom
    # for dispersions and for leaning over to divert.
    brake_margin: float = 0.45
    # Absolute altitude of the 5 -> 3 handover. The 3-engine phase brakes from v_gate at
    # a_flare down to the settle height, then settles into the arms: 300 m / 26 m/s /
    # 2.0 m/s^2 is ~12 s of braking and ~3 s of settling. The earlier 320 m / 24 m/s /
    # 1.35 m/s^2 crawled for ~20 s on three engines and looked like a long hover. Harder
    # (240 m / 30 m/s / 3.4 m/s^2) left the lateral loop too little time: it arrived at the
    # arms still 2 m off and held there, the very hover this was meant to remove.
    gate_altitude: float = 300.0
    # The 13 -> 3 handover happens at a real descent rate, and the 3-engine
    # phase then decelerates CONTINUOUSLY to the catch (v_gate = v_desc and
    # a_flare chosen so the flare spans the whole final approach). The old
    # 8 m/s handover made the booster stop high and creep ~25 s into the arms.
    v_gate: float = 26.0                  # descent rate at the handover
    max_tilt_brake: float = np.radians(30.0)
    # Hand over to 3 engines once the brake has slowed below this multiple of
    # v_gate. Waiting for the gate altitude with 13 engines at their floor
    # would over-brake and climb.
    handover_speed_factor: float = 1.3

    # --- terminal --------------------------------------------------------
    v_desc: float = 26.0                  # cap on the terminal descent rate
    a_flare: float = 2.0                  # terminal braking down to the settle height, m/s^2
    settle_height: float = 3.0            # m above the catch plane where the settle starts
    v_settle: float = 2.0                 # descent rate entering the settle, m/s
    v_touch: float = 0.50                 # descent rate at the catch plane
    k_v: float = 1.5                      # vertical velocity-error gain, 1/s
    max_tilt_terminal: float = np.radians(12.0)
    # Tilt envelope: allowed lean grows with time-to-go at this rate, so the
    # attitude loop always has time to bring the vehicle upright.
    tilt_envelope_rate: float = np.radians(2.0)   # rad per second of t_go
    tilt_envelope_floor: float = np.radians(0.25)
    # Minimum time-to-go the lateral law is evaluated at. The polynomial gains
    # scale as 1/T^2; flooring T keeps them finite, and the envelope above
    # keeps the resulting lean small.
    t_go_floor: float = 2.5
    settle_time: float = 2.5              # s of near-upright flight at the end
    # Terminal lateral velocity field (see the brake equivalents).
    # Tuned against the landing-detail plots: 0.5 / 3.5 s / 0.8 caught, but
    # as a 3 s limit cycle swinging 0-12 deg against attitude-loop lag.
    # Retuned for the ~18 s continuous-deceleration final approach (was
    # 0.3 / 5 s / 0.4 for the old ~25 s creep).
    term_lat_frac: float = 0.5
    term_lat_tau: float = 4.0
    term_lat_gain: float = 0.55
    term_lat_lag: float = 1.5             # s, velocity-loop allowance
    term_stop_frac: float = 0.6           # of envelope stopping capacity
    dist_tau: float = 3.0                 # s, disturbance-observer filter
    dist_max: float = 0.5                 # m/s^2, observer clamp
    # Brake lateral velocity field: design deceleration as a fraction of the
    # tilt-limited lateral authority, near-target time constant, and gain.
    brake_lat_frac: float = 0.35
    brake_lat_tau: float = 3.0
    brake_lat_gain: float = 0.9
    brake_lat_lag: float = 1.0            # s, attitude-loop allowance
    v_lat_handover: float = 1.0           # m/s allowed at the handover

    # --- roll ------------------------------------------------------------
    # Body z (third grid fin) must point away from the tower at the catch.
    catch_roll_axis: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    roll_rate: float = np.radians(12.0)   # mean roll rate budget
    roll_lock_window: float = np.radians(35.0)
    roll_min_duration: float = 6.0        # s

    # --- approach corridor (tower arms) -----------------------------------
    # With Tower 2 the returning booster comes in ACROSS the open arms. If the
    # error across the arms is still larger than `corridor_halfwidth` when the
    # hull's lower end nears arm height, the descent is slowed in proportion
    # to the remaining gap (down to a hover `hold_margin` above the arms) until the lateral
    # law has lined the booster up between the arms. None = no corridor.
    corridor_across: np.ndarray | None = None   # unit (x, y) across the arms
    corridor_halfwidth: float = 2.0       # m, allowed across error at the arms
    arm_height: float = 140.0             # m, arm (hardpoint) height above ground
    hull_below_com: float = 30.0          # m, CoM to the lower end of the hull
    hold_band: float = 30.0               # m above the hold height where the hold acts
    hold_margin: float = 8.0              # m, hull bottom held this far above the arms
    resume_accel: float = 1.5             # m/s^2, descent pick-up after a hold
    hold_tgo: float = 12.0                # s, lateral time-to-go allowed while held
    # Final hold: if the booster is still more than `final_hold_tol` off the catch point
    # (or sliding sideways faster than `final_hold_vh`) within `final_hold_band` above it,
    # slow to a hover `final_hold_height` above the catch point until it is lined up and
    # nearly stopped: within half the tolerance and under the speed limit (hysteresis). It
    # lasts up to `final_hold_max` s while more than `final_hold_reserve` of propellant is
    # left (a hover burns ~0.9 t/s). Losing one of the three engines late in the approach cuts
    # the attitude authority by a third and the lateral loop overshot by 3 m with no time left
    # to come back. The same engine-out with a 12 m/s surface wind needs the late engagement and
    # the raw release below (Flight 15 Monte Carlo: 39/41 before them, 41/41 with them).
    # 0 = off.
    final_hold_tol: float = 1.0           # m (no tower geometry: raw error)
    # The arms track the booster: position error inside their travel is absorbed (see
    # tower.compensated_error), so with a tower the hold only acts on error beyond the travel,
    # less `arm_travel_margin`. Holding on the raw 1 m held 62 of 101 dispersed catches.
    arm_travel_toward: float = 3.0        # m, toward / away from the tower
    arm_travel_across: float = 5.0        # m, across the arms
    arm_travel_margin: float = 1.0        # m
    # ...but the catch is scored on the raw offset (1 m), so a hold, once engaged, ends only lined
    # up within `final_hold_release_tol`; and close to the arms (`final_hold_late_band` above
    # the hold height) a raw offset beyond `final_hold_late_tol` engages it too. Flight 15 engine
    # failures: one released 1.2 m off once steady (inside the arm travel) and touched 1.34 m
    # off; one chased a 2.5 m offset through the last 7 m and touched at 0.71 m/s sideways.
    final_hold_release_tol: float = 0.7   # m, raw (0.5 hovered a 11 m/s-wind case into a 0.8 deg tilt)
    final_hold_late_band: float = 6.0     # m
    final_hold_late_tol: float = 1.2      # m, raw
    final_hold_vh: float = 0.35           # m/s
    final_hold_band: float = 20.0         # m
    final_hold_height: float = 4.0        # m
    final_hold_max: float = 12.0          # s
    final_hold_reserve: float = 5000.0    # kg of propellant kept back
    # ...and while the body is still turning faster than this (the catch needs < 1 deg/s;
    # a gusty case arrived lined up but rocking at 1.4 deg/s). Estimated from the attitude.
    final_hold_rate: float = np.radians(0.6)  # rad/s


@dataclass
class LandingCommand:
    phase: str
    n_lit: int
    throttle: float
    direction: np.ndarray          # inertial thrust (= nose) direction
    roll_ref: np.ndarray           # inertial vector body z should lean toward
    info: dict


def poly_accel(r, v, r_f, v_f, a_f, T):
    """Acceleration now for a quadratic accel profile hitting (r_f, v_f, a_f)
    at time T. Vectorised over axes."""
    r = np.asarray(r, float)
    v = np.asarray(v, float)
    return (np.asarray(a_f, float) - 6.0 * (np.asarray(v_f, float) - v) / T
            + 12.0 * (np.asarray(r_f, float) - r - v * T) / (T * T))


def _limit_tilt(f: np.ndarray, max_tilt: float) -> np.ndarray:
    """Clamp the horizontal part of a specific-force vector to a lean limit,
    keeping its vertical part (vertical has priority)."""
    fz = max(float(f[2]), 1e-3)
    fh = f[:2]
    nh = float(np.linalg.norm(fh))
    lim = fz * np.tan(max_tilt)
    if nh > lim:
        fh = fh * (lim / nh)
    return np.array([fh[0], fh[1], fz])


def _limit_cone(f: np.ndarray, axis: np.ndarray, alpha: float) -> np.ndarray:
    """Turn f (same magnitude) into the cone of half-angle alpha about the unit
    vector axis, if it lies outside it."""
    n = float(np.linalg.norm(f))
    if n < 1e-9:
        return f
    c = float(f @ axis) / n
    if c >= np.cos(alpha):
        return f
    perp = f - float(f @ axis) * axis
    pn = float(np.linalg.norm(perp))
    if pn < 1e-9:
        return n * axis
    return n * (np.cos(alpha) * axis + np.sin(alpha) * perp / pn)


def _rotate_about(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    return Q.rotate(Q.from_axis_angle(axis, angle), v)


class LandingGuidance:
    """Stateful landing-burn guidance. Call ``step`` once per control tick."""

    def __init__(self, cfg: LandingConfig, vehicle: Vehicle, aero: AeroModel):
        self.cfg = cfg
        self.vehicle = vehicle
        self.aero = aero
        self.reset()

    def reset(self):
        self.phase = COAST
        self.n_lit = 0
        # engines available on the landing burn, from engine telemetry once the burn has
        # started (None: all of them). The 5- and 3-engine stages use any healthy engine of
        # the 13 (the inner ring gimbals too), so only the count matters.
        self.n_healthy = None
        self.ignition_alt = float("nan")
        self.ignition_speed = float("nan")
        self.ignition_t = float("nan")
        self.handover_alt = float("nan")
        self.handover_t = float("nan")
        self.mid_alt = float("nan")
        self.mid_t = float("nan")
        self.hold_time = 0.0               # s spent slowed by the corridor hold
        self.final_hold_time = 0.0         # s spent in the final hold
        self._final_holding = False
        self.final_hold_t = float("nan")   # when the final hold first engaged
        self._q_prev = None
        self._rate_est = 0.0               # body rate estimated from the attitude [rad/s]
        self._t_prev = None
        self.roll_start = None
        self._d_hat = np.zeros(2)
        self._obs_prev = None

    # ------------------------------------------------------------------
    # vertical references

    def _terminal_profile(self, h_left: float):
        """Descent-rate reference v_ref(h), time-to-go, whether it is decelerating, and
        dv_ref/dh (the feed-forward deceleration is dv_ref/dh * |vz|).

        Constant deceleration a_flare from v_desc down to v_settle at settle_height above the
        catch plane, then a short settle, linear in height, from v_settle to v_touch: fast
        and continuous until the booster is in the arms, slow only for the last few metres."""
        c = self.cfg
        h_left = max(h_left, 0.0)
        hs = max(c.settle_height, 1e-3)
        k = (c.v_settle - c.v_touch) / hs                  # settle: v = v_touch + k h
        t_settle = np.log(c.v_settle / c.v_touch) / k if k > 0 else hs / c.v_touch
        h_flare = hs + (c.v_desc ** 2 - c.v_settle ** 2) / (2.0 * c.a_flare)
        t_flare = (c.v_desc - c.v_settle) / c.a_flare
        if h_left > h_flare:
            return c.v_desc, (h_left - h_flare) / c.v_desc + t_flare + t_settle, False, 0.0
        if h_left > hs:
            v_ref = float(np.sqrt(c.v_settle ** 2 + 2.0 * c.a_flare * (h_left - hs)))
            return v_ref, (v_ref - c.v_settle) / c.a_flare + t_settle, True, c.a_flare / v_ref
        v_ref = c.v_touch + k * h_left
        t_go = np.log(v_ref / c.v_touch) / k if k > 0 else h_left / c.v_touch
        return v_ref, float(t_go), True, k

    def _envelope_stop(self, f_z: float, tau: float) -> float:
        """Lateral speed removable in the last ``tau`` s before the settle
        window if the lean follows the closing envelope, i.e.
        integral_0^tau f_z tan(min(max_tilt, rate s)) ds."""
        c = self.cfg
        s1 = c.max_tilt_terminal / c.tilt_envelope_rate
        if tau <= s1:
            return f_z * -np.log(np.cos(c.tilt_envelope_rate * tau)) \
                / c.tilt_envelope_rate
        return f_z * (-np.log(np.cos(c.max_tilt_terminal))
                      / c.tilt_envelope_rate
                      + (tau - s1) * np.tan(c.max_tilt_terminal))

    def _avail(self, n: int) -> int:
        return n if self.n_healthy is None else max(min(n, self.n_healthy), 0)

    def _thrust(self, n: int) -> float:
        """Full-throttle thrust of n commanded engines, counting only those available."""
        return self.vehicle.axial_thrust(self._avail(n), 1.0)

    def _a_max_vertical(self, n: int, m: float, drag_up: float) -> float:
        return self._thrust(n) / m - ENV.G0 + drag_up / m

    # ------------------------------------------------------------------

    def step(self, r, v, q, prop, t) -> LandingCommand:
        c = self.cfg
        self._t = t
        r = np.asarray(r, float)
        v = np.asarray(v, float)
        h = float(r[2])
        vz = float(v[2])
        m = self.vehicle.mass(prop)
        if self._q_prev is not None and self._t_prev is not None and t > self._t_prev:
            # rate at which the body axis tips (pitch / yaw), not roll: the booster rolls its
            # fins into line with the arms during the final approach, and counting that roll
            # (11-20 deg/s) held every nominal catch for ~6 s
            xa = Q.rotate(self._q_prev, np.array([1.0, 0.0, 0.0]))
            xb = Q.rotate(np.asarray(q, float), np.array([1.0, 0.0, 0.0]))
            ang = float(np.arctan2(np.linalg.norm(np.cross(xa, xb)), float(xa @ xb)))
            self._rate_est += 0.3 * (ang / (t - self._t_prev) - self._rate_est)   # light low-pass
        self._q_prev = np.asarray(q, float).copy()
        # Guidance's ESTIMATE of the aerodynamic force: axial drag plus the
        # body normal force at the current attitude (large during the brake,
        # when the vehicle leans up to 30 deg off a 300 m/s relative wind).
        drag = self.aero.drag_force(v, h) + self.aero.normal_force(q, v, h)
        g_vec = np.array([0.0, 0.0, -ENV.G0])
        tgt = np.asarray(c.target, float)
        h_left = h - tgt[2]
        info = {}

        # ---------------- ignition test --------------------------------
        if self.phase == COAST:
            dh = h - c.gate_altitude
            a_need = ((vz * vz - c.v_gate ** 2) / (2.0 * max(dh, 1.0))
                      if vz < -c.v_gate else 0.0)
            a_max = self._a_max_vertical(c.n_brake, m, float(drag[2]))
            info.update(a_need=a_need, a_max=a_max)
            if dh <= 0.0 or a_need >= c.brake_margin * a_max:
                self.phase = BRAKE
                self.n_lit = c.n_brake
                self.ignition_alt = h
                self.ignition_speed = float(np.linalg.norm(v))
                self.ignition_t = t
            else:
                # Engines-first against the velocity: the aerodynamic trim
                # attitude, so the coast hold costs no RCS and ignition
                # starts with thrust already retrograde.
                sp = float(np.linalg.norm(v))
                d = -v / sp if sp > 1.0 else np.array([0.0, 0.0, 1.0])
                return LandingCommand(COAST, 0, 0.0, d,
                                      self._roll_keep(q, d), info)

        # ---------------- brake -> terminal handover --------------------
        if self.phase == BRAKE:
            slow = vz > -c.handover_speed_factor * c.v_gate
            low = h <= c.gate_altitude
            a_stop = vz * vz / (2.0 * max(h_left, 1.0)) + ENV.G0
            capable = (self._thrust(c.n_terminal) / m * 0.85 >= a_stop)
            if (slow or low) and capable:
                self.phase = TERMINAL
                self.n_lit = c.n_terminal
                self.handover_alt = h
                self.handover_t = t

        if h_left <= 0.0:
            self.phase = DONE

        # ---------------- vertical + lateral commands -------------------
        if self.phase == BRAKE:
            dh = max(h - c.gate_altitude, 1.0)
            # Energy matching to the gate, recomputed from the actual state.
            a_z = max((vz * vz - c.v_gate ** 2) / (2.0 * dh), 0.0)
            # 13 -> 5 -> 3. Energy matching alone holds a_z constant, so the
            # demand never falls to what 5 engines can give. Instead the 13
            # brake hard (hard13_frac of full thrust) until the remaining
            # energy-matched brake fits in mid_frac of 5-engine authority,
            # then 8 shut down (for good) and the 5 fly the same law.
            if c.n_mid and self.n_lit == c.n_brake:
                # thrust alone, no credit for drag: at a fast, high ignition the drag is
                # large but falls away as the booster slows, and 5 engines must finish the
                # brake without it
                a5 = c.mid_frac * self._thrust(c.n_mid) / m - ENV.G0
                if a_z <= a5:
                    self.n_lit = c.n_mid
                    self.mid_alt = h
                    self.mid_t = t
                else:
                    a_hard = (c.hard13_frac * self._thrust(c.n_brake) / m
                              - ENV.G0 + float(drag[2]) / m)
                    a_z = max(a_z, a_hard)
            t_go = 2.0 * dh / max(abs(vz) + c.v_gate, 1.0)
            # LATERAL: velocity-field braking law, no time-to-go.
            #
            #   v_des = -e_hat * min( sqrt(2 a_d |e|), |e| / tau )
            #   a     = k (v_des - v)
            #
            # The quadratic plan used in the terminal phase is the wrong shape
            # here: over a ~7 s brake it first ACCELERATES toward the target
            # and brakes hard at the end, and with its time-to-go collapsing
            # at the gate it demanded 150+ m/s^2 while the attitude loop was
            # still catching up. A velocity field is the lateral twin of the
            # vertical energy matching: it asks "how fast may I approach from
            # here?", is bounded everywhere, and hands over nearly overhead
            # and slow regardless of where the burn started.
            f_z_est = a_z + ENV.G0 - float(drag[2]) / m
            # The stopping profile is sized on the lateral authority that will be there to
            # finish the job: after 13 -> 5, five engines' thrust. Sized on the 13 engines
            # lit at ignition, it let the booster close on the tower at 70-80 m/s, then the
            # 5 could not stop it: it overflew the tower by ~85 m and crawled back above the arms.
            f_lat = max(f_z_est, ENV.G0)
            if c.lat_size_on_mid and c.n_mid and self.n_lit == c.n_brake:
                f_lat = min(f_lat, c.mid_frac * self._thrust(c.n_mid) / m)
            a_d = c.brake_lat_frac * f_lat * np.tan(c.max_tilt_brake)
            e = r[:2] - tgt[:2]
            d = float(np.linalg.norm(e))
            if d > 1e-6:
                # Third cap: the speed the brake can still remove before the
                # handover. Without it the field (sized for 13-engine
                # authority) allowed 67 m/s at 250 m, and the vehicle crossed
                # the tower at 71 m/s into a 3-engine phase with ~2 m/s^2 of
                # lateral authority.
                sp = min(np.sqrt(2.0 * a_d * d), d / c.brake_lat_tau,
                         a_d * max(t_go - c.brake_lat_lag, 0.0)
                         + c.v_lat_handover)
                v_des = -e / d * sp
            else:
                v_des = np.zeros(2)
            a_xy = c.brake_lat_gain * (v_des - v[:2])
            max_tilt = c.max_tilt_brake
            floor = c.throttle_floor
        else:
            v_ref, t_go_v, in_flare, dvdh = self._terminal_profile(h_left)
            held = False
            if c.corridor_across is not None:
                gap = h - c.hull_below_com - c.arm_height - c.hold_margin
                ax = np.asarray(c.corridor_across, float)
                c_err = abs(float((r[:2] - tgt[:2]) @ ax))
                if 0.0 < gap + 5.0 and gap < c.hold_band \
                        and c_err > c.corridor_halfwidth:
                    v_cap = v_ref * float(np.clip(gap / c.hold_band, 0.0, 1.0))
                    if v_cap < v_ref:
                        v_ref, in_flare = v_cap, False
                        if self._t_prev is not None:
                            self.hold_time += t - self._t_prev
                    # while held, steer across with the room of a normal approach
                    # (the profile's time-to-go near the arms would close the lean
                    # envelope and crawl the booster across at a few m/s)
                    t_go_v = max(t_go_v, c.hold_tgo)
                    held = True
            if (c.final_hold_tol > 0.0 and not held and self.final_hold_time < c.final_hold_max
                    and prop > c.final_hold_reserve):
                gap_f = h_left - c.final_hold_height
                e_xy = r[:2] - tgt[:2]
                e_now = float(np.linalg.norm(e_xy))
                e_raw = e_now
                if c.corridor_across is not None:     # error the arms cannot absorb
                    ax_c = np.asarray(c.corridor_across, float)
                    ax_c = ax_c / np.linalg.norm(ax_c)
                    ax_a = np.array([-ax_c[1], ax_c[0]])
                    res_a = max(abs(float(e_xy @ ax_a)) - (c.arm_travel_toward - c.arm_travel_margin), 0.0)
                    res_c = max(abs(float(e_xy @ ax_c)) - (c.arm_travel_across - c.arm_travel_margin), 0.0)
                    e_now = float(np.hypot(res_a, res_c))
                    tol_on, tol_off = 0.0, 0.0
                else:
                    tol_on, tol_off = c.final_hold_tol, 0.5 * c.final_hold_tol
                vh_now = float(np.linalg.norm(v[:2]))
                rate_now = self._rate_est
                if gap_f >= c.final_hold_band:
                    # decided only inside the band: higher up, ordinary sideways motion (> 1 m/s)
                    # latched the hold, which then waited out the stricter release thresholds
                    self._final_holding = False
                elif self._final_holding:     # release only lined up, stopped AND steady
                    self._final_holding = (e_now > tol_off
                                           or (c.corridor_across is not None and e_raw > c.final_hold_release_tol)
                                           or vh_now > c.final_hold_vh
                                           or rate_now > c.final_hold_rate)
                else:                         # engage only where the catch would fail: off by
                    self._final_holding = (e_now > tol_on                      # more than the
                                           or vh_now > 1.0                     # arms absorb,
                                           or rate_now > np.radians(1.0)       # > 1 m/s, > 1 deg/s,
                                           or (c.corridor_across is not None   # or still > 1.2 m
                                               and gap_f < c.final_hold_late_band  # off just
                                               and e_raw > c.final_hold_late_tol))  # above the arms
                if os.environ.get("CATCHSIM_DEBUG_HOLD") and gap_f < c.final_hold_band:
                    print(f"t {t:7.2f} h_left {h_left:6.2f} e {e_now:5.2f} vh {vh_now:5.2f} "
                          f"rate {np.degrees(rate_now):5.2f} holding {self._final_holding}")
                if gap_f < c.final_hold_band and self._final_holding:
                    v_cap = v_ref * float(np.clip(gap_f / c.final_hold_band, 0.0, 1.0))
                    if v_cap < v_ref:
                        v_ref, in_flare = v_cap, False
                        if not np.isfinite(self.final_hold_t):
                            self.final_hold_t = t
                        if self._t_prev is not None:
                            dt_h = t - self._t_prev
                            self.final_hold_time += dt_h
                            self.hold_time += dt_h
                    t_go_v = max(t_go_v, c.hold_tgo)
                    held = True
            # Feed-forward is the profile's own deceleration along the
            # ACTUAL descent: d(v_ref)/dt = a_flare * |vz| / v_ref. A constant
            # a_flare here held a stopped vehicle 0.1 m above the catch plane
            # (a_z = a_flare - k_v * v_ref > 0 at vz = 0) until the tanks ran
            # dry.
            a_ff = (dvdh * float(np.clip(-vz, 0.0, 1.5 * v_ref))
                    if in_flare else 0.0)
            a_z = a_ff + c.k_v * ((-v_ref) - vz)
            # After a corridor hold the vehicle is slower than the profile;
            # pick the descent back up gently rather than diving at it.
            if self.hold_time > 0.0:
                a_z = max(a_z, -c.resume_accel)
            t_go = max(t_go_v, c.t_go_floor)
            # Same velocity-field law as the brake, sized for 3-engine
            # authority and capped so the approach speed is gone before the
            # final settle window. (The quadratic E-guidance plan, kept as
            # poly_accel, accelerates first and brakes late; with a closing
            # tilt envelope it overshot a 400 m handover error by 50 m.)
            f_z_est = max(a_z + ENV.G0, 0.3 * ENV.G0)
            a_d = c.term_lat_frac * f_z_est * np.tan(c.max_tilt_terminal)
            e = r[:2] - tgt[:2]
            d = float(np.linalg.norm(e))
            if d > 1e-6:
                # Fourth cap: the speed the CLOSING tilt envelope can still
                # remove before the settle window, allowing for the lag of
                # the velocity loop. The envelope limits lean to rate*tau,
                # so the lateral speed it can remove over the last tau
                # seconds grows like tau^2; a constant a_d over-promised it
                # and a windy handover overshot the tower by 15 m.
                tau = max(t_go_v - c.settle_time - c.term_lat_lag, 0.0)
                if held:
                    # descent paused: only "able to stop at the target" applies,
                    # not the time left before the settle window
                    sp = min(np.sqrt(2.0 * a_d * d), d / c.term_lat_tau)
                else:
                    sp = min(np.sqrt(2.0 * a_d * d), d / c.term_lat_tau,
                             a_d * max(t_go_v - c.settle_time, 0.0),
                             c.term_stop_frac * self._envelope_stop(f_z_est, tau))
                v_des = -e / d * sp
            else:
                v_des = np.zeros(2)
            a_xy = c.term_lat_gain * (v_des - v[:2])
            # Cancel the estimated steady lateral disturbance (wind force the
            # drag model does not know). Without it a 12 m/s surface wind
            # left a ~0.9 m steady offset: the velocity field needs an error
            # to generate any force.
            a_xy = a_xy - self._d_hat
            # Envelope closes `settle_time` before the catch so the attitude
            # loop has time to null the last of the lean and its rate.
            max_tilt = min(c.max_tilt_terminal,
                           max(c.tilt_envelope_floor,
                               c.tilt_envelope_rate
                               * (t_go_v - c.settle_time)))
            floor = c.terminal_throttle_floor

        a_des = np.array([a_xy[0], a_xy[1], a_z])
        f = a_des - g_vec - drag / m                 # required specific force
        f = _limit_tilt(f, max_tilt)
        if c.q_alpha_max > 0.0:
            v_air = self.aero.air_velocity(v, h)
            sp = float(np.linalg.norm(v_air))
            if sp > 1.0:
                q_kpa = 0.5 * ENV.density(h) * sp * sp / 1e3
                a_lim = max(np.radians(c.q_alpha_max / max(q_kpa, 1e-6)), c.alpha_min)
                if a_lim < np.pi / 2:
                    f = _limit_cone(f, -v_air / sp, a_lim)

        # Throttle: vertical first. If the full vector exceeds what the
        # engines can give, shed horizontal demand rather than vertical.
        f_avail = max(self._thrust(self.n_lit), 1.0) / m
        fn = float(np.linalg.norm(f))
        if fn > f_avail:
            fz = min(float(f[2]), f_avail)
            fh_max = np.sqrt(max(f_avail ** 2 - fz ** 2, 0.0))
            fh = f[:2]
            nh = float(np.linalg.norm(fh))
            if nh > fh_max and nh > 0.0:
                fh = fh * (fh_max / nh)
            f = np.array([fh[0], fh[1], fz])
            fn = float(np.linalg.norm(f))
        throttle = float(np.clip(fn / f_avail, floor, 1.0))
        direction = f / max(fn, 1e-9)
        self._observe(t, v, q, m, drag, throttle)

        self._t_prev = t
        info.update(t_go=t_go, a_x=float(a_des[0]), a_y=float(a_des[1]),
                    a_z=float(a_des[2]),
                    tilt_cmd=float(np.degrees(np.arccos(direction[2]))),
                    tilt_limit=float(np.degrees(max_tilt)),
                    zem=float(np.linalg.norm(tgt[:2] - r[:2] - v[:2] * t_go)))

        return LandingCommand(self.phase, self.n_lit, throttle, direction,
                              self._roll_ref(q, direction, h), info)

    def _observe(self, t, v, q, m, drag, throttle):
        """
        Horizontal disturbance observer, terminal phase only.

        Measured horizontal acceleration (differenced velocity, i.e. an ideal
        IMU) minus what the thrust vector ACTUALLY pointing along the current
        body axis, plus the modelled drag, should have produced one tick
        earlier. Comparing against the actual attitude rather than the
        command keeps attitude-loop lag out of the estimate (the first
        version did, and biased a calm-air catch by 0.3 m). Low-pass filtered
        over `dist_tau`, clamped, and reset at handover.
        """
        c = self.cfg
        if self.phase != TERMINAL:
            self._d_hat = np.zeros(2)
            self._obs_prev = None
            return
        x_b = Q.rotate(q, np.array([1.0, 0.0, 0.0]))
        f = self.vehicle.axial_thrust(self.n_lit, throttle) / m
        a_exp = (f * x_b + drag / m)[:2]
        if self._obs_prev is not None:
            t0, v0, a0 = self._obs_prev
            dt = t - t0
            if dt > 1e-6:
                a_meas = (v[:2] - v0[:2]) / dt
                k = min(dt / c.dist_tau, 1.0)
                self._d_hat = self._d_hat + k * ((a_meas - a0) - self._d_hat)
                n = float(np.linalg.norm(self._d_hat))
                if n > c.dist_max:
                    self._d_hat *= c.dist_max / n
        self._obs_prev = (t, v.copy(), a_exp)

    # ------------------------------------------------------------------
    # roll

    @staticmethod
    def _roll_keep(q, direction):
        """Current body z projected normal to the thrust direction: a roll
        reference that asks for no roll motion at all."""
        z = Q.rotate(q, np.array([0.0, 0.0, 1.0]))
        z = z - float(z @ direction) * direction
        n = float(np.linalg.norm(z))
        if n < 1e-9:
            return np.array([1.0, 0.0, 0.0])
        return z / n

    def _roll_ref(self, q, direction, h):
        """
        Hold the incoming roll through the brake, then roll to the catch
        orientation on a smooth, TIME-based profile during the terminal
        descent.

        The coast hands over with the fin roll anywhere -- frequently ~180 deg
        from the catch orientation, since weathercocking does not care about
        roll. Two traps:

          * Re-deciding the roll direction every step with atan2 flips sign
            at +/-180 deg, so the reference chatters and then snaps through
            the whole manoeuvre at ~50 deg/s. The direction and total angle
            are therefore decided ONCE, at the handover.
          * Blending the start and end VECTORS linearly passes through zero
            for a 180 deg roll. The reference is instead the start vector
            rotated about the thrust axis by a smoothstep fraction of the
            total angle.
        """
        c = self.cfg
        keep = self._roll_keep(q, direction)
        want = np.asarray(c.catch_roll_axis, float)
        want = want - float(want @ direction) * direction
        nw = float(np.linalg.norm(want))
        # ROLL LOCK: the coast already delivers the catch roll (rudder fin
        # +x), so hold it for the whole burn instead of rolling late. Only a
        # vehicle that arrives off-roll (by more than roll_lock_window) falls
        # back to keep-then-roll in the final approach.
        if nw > 1e-6:
            want /= nw
            if float(keep @ want) > np.cos(c.roll_lock_window):
                return want
        if self.phase != TERMINAL:
            return keep
        want = np.asarray(c.catch_roll_axis, float)
        if self.roll_start is None:
            start = keep.copy()
            w = want - float(want @ direction) * direction
            nw = float(np.linalg.norm(w))
            ang = 0.0
            if nw > 1e-9:
                w /= nw
                ang = float(np.arctan2(float(np.cross(start, w) @ direction),
                                       float(start @ w)))
                if abs(ang) > np.radians(179.0):
                    ang = abs(ang)          # pick one direction, once
            dur = max(c.roll_min_duration, 1.5 * abs(ang) / c.roll_rate)
            self.roll_start = (start, ang, self.handover_t, dur)
        start, ang, t0, dur = self.roll_start
        u = float(np.clip((self._t - t0) / dur, 0.0, 1.0))
        u = u * u * (3.0 - 2.0 * u)
        ref = _rotate_about(start, direction, u * ang)
        ref = ref - float(ref @ direction) * direction
        n = float(np.linalg.norm(ref))
        return ref / n if n > 1e-9 else keep
