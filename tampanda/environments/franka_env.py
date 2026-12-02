"""Franka Panda robot environment implementation."""

import mujoco
import numpy as np

from tampanda.environments.arm_env import ArmEnvironment
from tampanda.robots import PANDA


# Empirically measured effective PD gain per joint for the Franka MuJoCo model.
# Discrete-time actuator dynamics reduce apparent stiffness below the XML gainprm
# values. Joint 1 (base rotation) has zero gravity torque so its gain is inf.
_EFF_KP = np.array([np.inf, 1000., 750., 750., 300., 300., 300.])


class FrankaEnvironment(ArmEnvironment):
    """Environment for Franka Emika Panda robot simulation."""

    spec = PANDA
    HOME_QPOS = PANDA.home_qpos

    def _configure_collision_geoms(self):
        # Enable contact detection and add a clearance margin for the lower-arm
        # collision geoms (link5/6/7).  In base_panda.xml the collision class
        # sets contype=0 conaffinity=0 on all arm mesh geoms, so they never
        # generate contacts with scene objects.  The hand and fingers already
        # have dedicated contact-capable geoms (hand_capsule, fingertip pads).
        # We fix link5/6/7 here: set conaffinity=1 so cylinder contacts are
        # generated, and add a 3mm margin so the arm must stay 3mm clear.
        # check_collisions flags dist < 0.001, giving ~2mm effective buffer.
        _ARM_LINK_BODIES = {"link5", "link6", "link7"}
        _ARM_COLLISION_MARGIN = 0.003  # 3 mm contact window
        for geom_id in range(self.model.ngeom):
            if self.model.geom_group[geom_id] != 3:
                continue  # not a collision-class geom — skip
            body_id = self.model.geom_bodyid[geom_id]
            body_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, body_id
            )
            if body_name in _ARM_LINK_BODIES:
                self.model.geom_conaffinity[geom_id] = 1
                self.model.geom_margin[geom_id] = _ARM_COLLISION_MARGIN

    def get_approach_pose(
        self,
        target: np.ndarray,
        offset: np.ndarray = np.array([0, -0.1, 0.1]),
        orientation: np.ndarray = np.array([-0.5, 0.5, 0.5, 0.5])
    ):
        pos = target + offset
        return pos, orientation
    
    def get_grasp_pose(
        self,
        target: np.ndarray,
        offset: np.ndarray = np.array([0, 0, 0.03]),
        orientation: np.ndarray = np.array([-0.5, 0.5, 0.5, 0.5])
    ):
        pos = target + offset
        return pos, orientation
    
    def get_lift_pose(
        self,
        target: np.ndarray,
        offset: np.ndarray = np.array([0, 0, 0.2]),
        orientation: np.ndarray = np.array([-0.5, 0.5, 0.5, 0.5])
    ):
        pos = target + offset
        return pos, orientation
    
    def get_dropoff_pose(self):
        return np.array([0.5, 0, 0.5]), np.array([0, 1, 0, 0])
    
    def _compensate_trajectory(self, traj: list) -> list:
        """Apply gravity compensation to every waypoint in a single save/restore cycle.

        Without this, only the last waypoint holds the arm correctly against
        gravity.  When a new trajectory starts, the PD controller's ctrl drops
        from the compensated hold value to the uncompensated first waypoint,
        causing a transient sag of up to 14 mm (measured empirically).
        """
        qpos_save = self.data.qpos.copy()
        qvel_save = self.data.qvel.copy()
        ctrl_save = self.data.ctrl.copy()

        self.data.qvel[:] = 0.0
        result = []
        for wp in traj:
            self.data.qpos[:self.ndof] = wp
            mujoco.mj_forward(self.model, self.data)
            result.append(wp + self.data.qfrc_bias[:self.ndof] / _EFF_KP)

        self.data.qpos[:] = qpos_save
        self.data.qvel[:] = qvel_save
        self.data.ctrl[:] = ctrl_save
        mujoco.mj_forward(self.model, self.data)
        return result

    def gravity_compensated_target(self, goal_q: np.ndarray) -> np.ndarray:
        """Return the ctrl target that makes the robot settle exactly at goal_q.

        Single-waypoint version of _compensate_trajectory, kept for external use
        (e.g. IK-based scripts that set ctrl directly).
        """
        qpos_save = self.data.qpos.copy()
        qvel_save = self.data.qvel.copy()
        ctrl_save = self.data.ctrl.copy()

        self.data.qpos[:self.ndof] = goal_q
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        e_ss = self.data.qfrc_bias[:self.ndof] / _EFF_KP

        self.data.qpos[:] = qpos_save
        self.data.qvel[:] = qvel_save
        self.data.ctrl[:] = ctrl_save
        mujoco.mj_forward(self.model, self.data)
        return goal_q + e_ss
