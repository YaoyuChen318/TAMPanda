"""Force-controlled parallel gripper (non-blocking, advanced by ``update()`` every physics step).

``close()`` first closes in position mode at ``close_speed``: a pure force
command from the open position accelerates the light fingers so much that
they tunnel through thin objects.  Once the fingers stall against the object
(they lag their position target by ``stall_gap``) the actuator becomes a pure
force source, force = ctrl - kd * qdot, and the clamping force ramps to
``force`` newtons per finger.  One actuator drives both fingers through the
joint equality, so it is commanded with twice that force.  If the fingers
close on nothing, or the object slips out, the gripper holds closed in
position mode: in force mode the light fingers would be pushed far through
their soft joint limit.  ``kd`` keeps a slipped finger slow enough that it
stops within a few millimetres of the closed limit; it is capped in proportion
to 1 / timestep, above that the held fingers jitter.
"""

import numpy as np


class ForceGripper:
    def __init__(self, env, force: float = 20.0, close_speed: float = 0.04, stall_gap: float = 0.003,
                 ramp_time: float = 0.2, kd: float = 60.0, empty_gap: float = 0.001):
        self.env = env
        self.max_force = env.spec.gripper.max_force
        self.force = float(np.clip(force, 0.0, self.max_force))
        self.close_speed = close_speed      # [m/s] opening rate while closing
        self.stall_gap = stall_gap
        self.ramp_time = ramp_time
        self.kd = min(kd, 0.2 / env.model.opt.timestep)    # [N s/m] damping in force mode
        self.empty_gap = empty_gap          # [m] finger travel left below which nothing is held
        m, a = env.model, env.gripper_ctrl
        self._joint = m.actuator_trnid[a, 0]
        self._qadr = m.jnt_qposadr[self._joint]
        self._position_params = (m.actuator_gainprm[a].copy(), m.actuator_biasprm[a].copy(),
                                 m.actuator_ctrlrange[a].copy(), m.actuator_forcerange[a].copy(),
                                 m.jnt_actfrcrange[self._joint].copy())
        self.state = "open"                 # "open", "closing", "squeezing" or "closed" (empty)
        self._target = 0.0
        self._force_now = 0.0

    @property
    def width(self) -> float:
        return 2.0 * float(self.env.data.qpos[self._qadr])

    @property
    def settled(self) -> bool:
        """True when the gripper is not in the middle of closing or ramping its force."""
        return self.state in ("open", "closed") or (self.state == "squeezing" and self._force_now == self.force)

    def _position_mode(self):
        m, a = self.env.model, self.env.gripper_ctrl
        (m.actuator_gainprm[a], m.actuator_biasprm[a], m.actuator_ctrlrange[a],
         m.actuator_forcerange[a], m.jnt_actfrcrange[self._joint]) = (p.copy() for p in self._position_params)

    def _force_mode(self):
        m, a = self.env.model, self.env.gripper_ctrl
        fmax = 2.0 * self.max_force
        m.actuator_gainprm[a] = 0.0
        m.actuator_gainprm[a, 0] = 1.0
        m.actuator_biasprm[a] = 0.0
        m.actuator_biasprm[a, 2] = -self.kd
        m.actuator_ctrlrange[a] = [-fmax, fmax]
        m.actuator_forcerange[a] = [-fmax, fmax]
        m.jnt_actfrcrange[self._joint] = [-fmax, fmax]
        # start from the force the position servo was already applying
        self._force_now = float(np.clip(-self.env.data.actuator_force[a] / 2.0, 0.0, self.force))

    def open(self):
        self._position_mode()
        self.state = "open"
        self.env.data.ctrl[self.env.gripper_ctrl] = self.env.spec.gripper_open_ctrl

    def close(self, force: float = None):
        if force is not None:
            self.force = float(np.clip(force, 0.0, self.max_force))
        self._position_mode()
        self.state = "closing"
        self._target = float(self.env.data.qpos[self._qadr])

    def _hold_closed(self):
        self._position_mode()
        self.state = "closed"
        self.env.data.ctrl[self.env.gripper_ctrl] = self.env.spec.gripper_close_ctrl

    def update(self):
        d, a = self.env.data, self.env.gripper_ctrl
        q = d.qpos[self._qadr]
        if self.state == "closing":
            self._target = max(0.0, self._target - 0.5 * self.close_speed * self.env.model.opt.timestep)
            d.ctrl[a] = self._target
            if q - self._target > self.stall_gap or (self._target == 0.0 and q > self.empty_gap):
                self._force_mode()
                self.state = "squeezing"
            elif self._target == 0.0:
                self._hold_closed()
        elif self.state == "squeezing" and q < self.empty_gap:
            self._hold_closed()             # the object slipped out
        if self.state == "squeezing":
            if self._force_now != self.force:
                step = self.force * self.env.model.opt.timestep / max(self.ramp_time, 1e-9)
                self._force_now = float(np.clip(self.force, self._force_now - step, self._force_now + step))
            d.ctrl[a] = -2.0 * self._force_now
