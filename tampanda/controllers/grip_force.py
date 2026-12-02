"""Grip force for a two-finger friction grasp.

Per-finger normal force so the object neither slides nor swings about the
finger axis (soft-finger contact, elliptic friction cone: sliding and
torsional friction share one budget, (f_t/mu)^2 + (tau/gamma)^2 <= N^2):

    N_req = (m/2) * sqrt( (|g + a| / mu)^2 + (h * a / gamma)^2 )

m mass [kg], mu pad/object sliding friction, gamma torsional friction [m],
h distance from the centre of mass to the finger axis [m], a design TCP
acceleration [m/s^2].  The command is clamp(S * N_req, f_min, f_max) with a
safety factor S = 2, common sizing practice for friction grippers.
"""

from dataclasses import dataclass

import numpy as np

G = 9.81
TORSIONAL_FRICTION = 0.004   # [m], gamma = 2/3 * mu * a for a ~1 cm rubber contact patch
F_MIN = 3.0                  # [N] floor: light objects slid out of 2 N grips in simulation


def required_force(mass: float, mu: float, arm: float, accel: float,
                   gamma: float = TORSIONAL_FRICTION) -> float:
    """Per-finger normal force [N] that just holds the object at TCP acceleration ``accel``."""
    return 0.5 * mass * float(np.hypot((G + accel) / mu, arm * accel / gamma))


def allowed_accel(force: float, mass: float, mu: float, arm: float, safety: float,
                  gamma: float = TORSIONAL_FRICTION, a_cap: float = 10.0) -> float:
    """Largest acceleration [m/s^2] with ``safety * required_force(a) <= force`` (0 if none)."""
    if safety * required_force(mass, mu, arm, 0.0, gamma) > force:
        return 0.0
    if safety * required_force(mass, mu, arm, a_cap, gamma) <= force:
        return a_cap
    lo, hi = 0.0, a_cap
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if safety * required_force(mass, mu, arm, mid, gamma) <= force:
            lo = mid
        else:
            hi = mid
    return lo


@dataclass
class GripPlan:
    force: float          # commanded clamping force per finger [N]
    accel: float          # TCP acceleration limit while carrying [m/s^2]
    required: float       # N_req at that acceleration [N]
    feasible: bool        # False if even a_min needs more than f_max


def plan_grip(mass: float, mu: float, arm: float, f_max: float, safety: float = 2.0,
              a_design: float = 0.5, a_min: float = 0.1, f_min: float = F_MIN,
              gamma: float = TORSIONAL_FRICTION) -> GripPlan:
    """Grip force and carry acceleration: ``a_design`` if ``f_max`` affords it, else the
    largest acceleration it allows (down to ``a_min``).  ``f_max`` is e.g. ``spec.gripper.max_force``."""
    a = min(a_design, allowed_accel(f_max, mass, mu, arm, safety, gamma))
    feasible = a >= a_min
    a = max(a, a_min)
    req = required_force(mass, mu, arm, a, gamma)
    return GripPlan(force=float(np.clip(safety * req, f_min, f_max)), accel=a, required=req, feasible=feasible)
