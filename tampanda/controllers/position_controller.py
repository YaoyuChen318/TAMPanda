"""Position controller implementation."""

import numpy as np
from typing import List, Optional

from tampanda.core.robot_arm_controller import RobotArmController
from tampanda.core.base_controller import ControllerStatus


class PositionController(RobotArmController):
    """Position-based controller for robot manipulation."""

    @staticmethod
    def interpolate_linear_points(
        start: np.ndarray,
        end: np.ndarray,
        step_size: float
    ) -> List[np.ndarray]:
        steps = max(1, int(np.linalg.norm(end - start) / step_size))
        trajectory = [start + (end - start) * (i / steps) for i in range(steps + 1)]
        return trajectory

    def interpolate_linear_path(
        self,
        path: List[np.ndarray],
        steps_per_segment: int = 10,
        step_size: float = None
    ) -> List[np.ndarray]:
        if len(path) <= 1:
            return path

        interpolated = [path[0].copy()]
        for i in range(len(path) - 1):
            start, end = path[i], path[i + 1]
            if step_size is not None:
                steps = max(1, int(np.ceil(np.linalg.norm(end - start) / step_size)))
            else:
                steps = steps_per_segment

            for step in range(1, steps + 1):
                alpha = step / steps
                interpolated.append((1 - alpha) * start + alpha * end)
        return interpolated

    def __init__(self, model, data, ndof: int = 7, gripper_ctrl: int = 7,
                 gripper_open: float = 255.0, gripper_close: float = -0.2):
        self.model = model
        self.data = data
        self.ndof = ndof
        self.gripper_ctrl = gripper_ctrl
        self.gripper_open = gripper_open
        self.gripper_close = gripper_close
        # finger joint driven by the gripper actuator
        self._finger_qadr = model.jnt_qposadr[model.actuator_trnid[gripper_ctrl, 0]]
        self.gripper = None    # a ForceGripper takes over open/close when set
        self.status = ControllerStatus.IDLE
        self.trajectory = []   # compensated ctrl targets
        self._waypoints = []   # uncompensated joint targets (used for advance condition)

    def step(self, delta: float = 0.1, grasping_delta: float = 0.3):
        if self.status == ControllerStatus.IDLE:
            if self.trajectory:
                self.status = ControllerStatus.MOVING
            else:
                return

        if self.status == ControllerStatus.MOVING:
            if self.trajectory:
                ctrl    = self.data.ctrl.copy()[:self.ndof]
                qpos    = self.data.qpos.copy()[:self.ndof]
                ctrl_ref = self.trajectory[0]
                # Advance condition uses the uncompensated waypoint so that
                # gravity-compensated trajectories (where ctrl_ref = wp + bias/Kp)
                # don't require |bias/Kp| < delta to advance — they advance as soon
                # as the arm reaches the actual joint target wp.
                wp_ref   = self._waypoints[0] if self._waypoints else ctrl_ref

                if np.linalg.norm(wp_ref - qpos) < delta and (ctrl == ctrl_ref).all():
                    self.trajectory.pop(0)
                    if self._waypoints:
                        self._waypoints.pop(0)
                    if not self.trajectory:
                        self.status = ControllerStatus.IDLE
                        return
                    ctrl_ref = self.trajectory[0]

                if (ctrl != ctrl_ref).any():
                    self.data.ctrl[:self.ndof] = ctrl_ref
            else:
                self.status = ControllerStatus.IDLE
                return

        if self.status == ControllerStatus.GRASPING:
            ctrl = self.data.ctrl[self.gripper_ctrl]
            qpos = self.data.qpos[self._finger_qadr]
            if np.linalg.norm(ctrl - qpos) < grasping_delta:
                self.status = ControllerStatus.IDLE
                return

    def move_to(self, configuration: np.ndarray):
        if self.status != ControllerStatus.IDLE:
            print("Controller is busy. Cannot move to new position.")
            return
        self.trajectory = [configuration]
        self._waypoints = []

    def move_to_incremental(self, target_configuration: np.ndarray, step_size: float = 0.01):
        start = self.data.qpos.copy()[:self.ndof]
        end = target_configuration
        self.trajectory = PositionController.interpolate_linear_points(start, end, step_size)
        self._waypoints = []

    def get_status(self) -> ControllerStatus:
        return self.status

    def stop(self):
        self.status = ControllerStatus.IDLE
        self.trajectory = []
        self._waypoints = []

    def open_gripper(self):
        # Status stays IDLE so follow_trajectory is not blocked; callers that need to
        # wait for full opening poll the finger velocity (PickPlaceExecutor._wait_gripper_open).
        if self.gripper is not None:
            self.gripper.open()
        else:
            self.data.ctrl[self.gripper_ctrl] = self.gripper_open
        self.status = ControllerStatus.IDLE

    def close_gripper(self):
        if self.gripper is not None:
            self.gripper.close()
        else:
            self.data.ctrl[self.gripper_ctrl] = self.gripper_close
        # Status stays IDLE; callers poll the finger velocity via _wait_gripper_closed.
        self.status = ControllerStatus.IDLE

    def follow_trajectory(
        self,
        trajectory: List[np.ndarray],
        waypoints: Optional[List[np.ndarray]] = None,
    ):
        """Load a trajectory for execution.

        Args:
            trajectory: Compensated ctrl targets sent to the actuators.
            waypoints: Uncompensated joint targets used for the advance
                       condition.  When gravity compensation is applied,
                       pass the raw (pre-compensation) waypoints here so
                       the advance fires when qpos reaches the intended
                       joint target rather than the shifted ctrl value.
                       If None, trajectory is used for both (legacy mode).
        """
        if self.status != ControllerStatus.IDLE:
            print("Controller is busy. Cannot follow new trajectory.")
            return
        self.trajectory = trajectory
        self._waypoints = waypoints if waypoints is not None else []

