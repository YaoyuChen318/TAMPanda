"""AgileX PiPER X robot environment implementation."""

import copy
from typing import List, Optional

import mujoco
import numpy as np

from tampanda.environments.arm_env import ArmEnvironment
from tampanda.ik.dls_ik import DLSIK
from tampanda.ik.mink_ik import MinkMultiIK
from tampanda.robots import PIPERX


class PiperXEnvironment(ArmEnvironment):
    """Environment for the AgileX PiPER X (6-DOF) with the AgileX gripper.

    The actuators compensate gravity (``actuatorgravcomp``), so joint targets
    are sent unchanged.  Collision queries run on a copy of the model whose
    robot geoms carry a ``collision_clearance`` margin, so planning keeps that
    clearance without changing the simulated contacts.  All robot geoms
    collide in base_piper_x.xml, so self collisions are checked too.
    """

    spec = PIPERX
    HOME_QPOS = PIPERX.home_qpos
    check_self_collision = True

    def __init__(self, path: str, rate: float = 200.0, collision_bodies: Optional[List[str]] = None,
                 ik_solver: str = "mink", collision_clearance: float = 0.003, **kwargs):
        self._clearance = collision_clearance
        super().__init__(path, rate=rate, collision_bodies=collision_bodies, ik_solver=ik_solver, **kwargs)

    def _make_ik(self, ik_solver: str):
        if ik_solver not in self.spec.ik_solvers:
            return super()._make_ik(ik_solver)    # raises
        if ik_solver == "dls":
            return DLSIK(self.model, self.data, ndof=self.ndof, frame_name=self.spec.tcp_site, n_restarts=8)
        # no redundancy: the posture task would pull the TCP off target, and a
        # single solve often ends in a local minimum at a joint limit
        return MinkMultiIK(self.model, self.data, ndof=self.ndof, frame_name=self.spec.tcp_site,
                           posture_cost=1e-6, lm_damping=1e-3)

    def _configure_collision_geoms(self):
        self._cmodel = copy.deepcopy(self.model)
        for g in range(self._cmodel.ngeom):
            if self._cmodel.geom_bodyid[g] in self._robot_body_ids:
                self._cmodel.geom_margin[g] = self._clearance
        self._cdata = mujoco.MjData(self._cmodel)
        self.collision_clearance = self._clearance

    def _query(self, configuration: Optional[np.ndarray]) -> bool:
        m, d = self._cmodel, self._cdata
        d.qpos[:] = self.data.qpos
        if configuration is not None:
            d.qpos[:self.ndof] = configuration
        mujoco.mj_kinematics(m, d)
        if self._collision_held_body is not None:
            self._apply_collision_held_body(d)
            mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        return super().check_collisions(m, d)

    def check_collisions(self, model=None, data=None) -> bool:
        if model is not None or data is not None:
            return super().check_collisions(model, data)
        return self._query(None)

    def is_collision_free(self, configuration: np.ndarray) -> bool:
        return self._query(configuration)

    def is_collision_free_no_restore(self, configuration: np.ndarray) -> bool:
        return self._query(configuration)

    def is_path_collision_free(self, config1: np.ndarray, config2: np.ndarray, steps: int = 5) -> bool:
        return all(self._query((1 - i / steps) * config1 + (i / steps) * config2) for i in range(steps + 1))
