"""Middle-tier base class for robot arm environments."""

from abc import abstractmethod

import mujoco
import numpy as np

from tampanda.core.base_env import BaseEnvironment


class RobotArmEnvironment(BaseEnvironment):
    """Base class for robot arm environments.

    Extends BaseEnvironment with IK access and gravity compensation,
    which are specific to articulated arm robots.  Subclasses set ``spec``
    (a :class:`~tampanda.robots.RobotSpec`) and call ``_bind_robot()``.
    """

    spec = None

    @abstractmethod
    def get_ik(self):
        """Return the inverse kinematics solver."""
        pass

    @property
    def ndof(self) -> int:
        return self.spec.ndof

    @property
    def home_qpos(self) -> np.ndarray:
        return self.spec.home_qpos

    def _bind_robot(self):
        """Resolve the spec's joint and actuator names in ``self.model``."""
        m, s = self.model, self.spec
        self.arm_qadr = np.array([m.joint(j).qposadr[0] for j in s.arm_joints])
        self.arm_dofadr = np.array([m.joint(j).dofadr[0] for j in s.arm_joints])
        self.finger_qadr = np.array([m.joint(j).qposadr[0] for j in s.finger_joints])
        self.finger_dofadr = np.array([m.joint(j).dofadr[0] for j in s.finger_joints])
        self.arm_ctrl = np.array([m.actuator(a).id for a in s.arm_actuators])
        self.gripper_ctrl = m.actuator(s.gripper_actuator).id
        # planners slice qpos[:ndof] / ctrl[:ndof]
        n = s.ndof
        if not (np.array_equal(self.arm_qadr, np.arange(n)) and np.array_equal(self.arm_ctrl, np.arange(n))):
            raise ValueError(f"{s.name}: arm joints and actuators must come first in the model")
        self.tcp_site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s.tcp_site)

    def gravity_compensated_target(self, goal_q: np.ndarray) -> np.ndarray:
        """Return a ctrl target adjusted for gravity-induced steady-state error.

        The default implementation is a no-op (returns goal_q unchanged).
        Subclasses for specific robots should override this with an empirically
        calibrated implementation.
        """
        return goal_q
