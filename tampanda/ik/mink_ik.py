"""Inverse kinematics implementation using MINK."""

import mujoco
try:
    import mujoco.viewer
except ImportError:
    pass
import numpy as np
import mink

from tampanda.core.base_ik import BaseIK
from tampanda.ik.multi_start import MultiStartMixin


class MinkIK(BaseIK):
    """Inverse kinematics solver using the MINK library.

    For a non-redundant arm the posture task competes with the end-effector
    task, so use a small ``posture_cost`` (see MinkMultiIK).
    """

    def __init__(self, model, data, target_name: str = "target", frame_name: str = "attachment_site",
                 posture_cost: float = 1e-2, lm_damping: float = 1.0):
        self.model = model
        self.data = data
        self.aux_tasks = []
        self.solver = "quadprog"
        self.pos_threshold = 0.002  # tightened from 0.007 → 2 mm
        self.ori_threshold = 1e-3
        self.max_iters = 1000       # increased from 600 to handle tighter tolerance
        self.ee_task = None
        self.posture_task = None
        self.target_name = target_name
        self.frame_name = frame_name
        self.posture_cost = posture_cost
        self.lm_damping = lm_damping

        self.configuration = mink.Configuration(model)

        self.set_ee_task()
        self.set_posture_task()

    def add_aux_task(self, task):
        self.aux_tasks.append(task)

    def set_ee_task(self, task=None):
        if task is None:
            self.ee_task = mink.FrameTask(
                frame_name=self.frame_name,
                frame_type="site",
                position_cost=1.0,
                orientation_cost=1.0,
                lm_damping=self.lm_damping,
            )
        else:
            self.ee_task = task

    def set_posture_task(self, task=None):
        if task is None:
            self.posture_task = mink.PostureTask(model=self.model, cost=self.posture_cost)
        else:
            self.posture_task = task

    def tasks(self):
        tasks = []
        if self.ee_task is not None:
            tasks.append(self.ee_task)
        if self.posture_task is not None:
            tasks.append(self.posture_task)
        tasks.extend(self.aux_tasks)
        return tasks

    def set_target_position(self, pos: np.ndarray, quat: np.ndarray):
        self.data.mocap_pos[0] = pos
        self.data.mocap_quat[0] = quat

    def converge_ik(self, dt: float) -> bool:
        # Update the end effector task target from the mocap body
        T_wt = mink.SE3.from_mocap_name(self.model, self.data, self.target_name)
        self.ee_task.set_target(T_wt)
        return self._converge(dt)

    def _converge(self, dt: float) -> bool:
        self.posture_task.set_target_from_configuration(self.configuration)
        for _ in range(self.max_iters):
            vel = mink.solve_ik(self.configuration, self.tasks(), dt, self.solver, 1e-3)
            self.configuration.integrate_inplace(vel, dt)

            err = self.ee_task.compute_error(self.configuration)
            pos_achieved = np.linalg.norm(err[:3]) <= self.pos_threshold
            ori_achieved = np.linalg.norm(err[3:]) <= self.ori_threshold

            if pos_achieved and ori_achieved:
                return True
        return False
    
    def update_configuration(self, qpos: np.ndarray):
        self.configuration.update(qpos)


class MinkMultiIK(MultiStartMixin, MinkIK):
    """MinkIK with random restarts and ``solve_all``, for arms without redundancy."""

    def __init__(self, model, data, ndof: int, n_restarts: int = 4, n_seeds: int = 8, seed: int = 0,
                 **kwargs):
        super().__init__(model, data, **kwargs)
        self._init_multi_start(ndof, n_restarts, n_seeds, seed)

    def _target_ready(self):
        self.ee_task.set_target(mink.SE3.from_mocap_name(self.model, self.data, self.target_name))

    def _solve_from(self, qpos: np.ndarray, dt: float):
        self.configuration.update(qpos)
        return self.configuration.q[:self.ndof].copy() if self._converge(dt) else None
