"""Damped least-squares IK on MuJoCo Jacobians.

    dq = J^T (J J^T + lambda^2 I)^-1 e,   e = [position error; rotation error]

Each step is capped in size and clamped to the joint limits.  The same law is
easy to run on a real arm, so it doubles as a reference for MinkIK.
"""

from typing import Optional

import mink
import mujoco
import numpy as np

from tampanda.core.base_ik import BaseIK
from tampanda.ik.multi_start import MultiStartMixin


class DLSIK(MultiStartMixin, BaseIK):
    """Same interface as MinkIK, plus ``solve_all``.  Works on a scratch copy of the scene data."""

    def __init__(self, model, data, ndof: int, target_name: str = "target",
                 frame_name: str = "attachment_site", damping: float = 0.05, max_step: float = 0.2,
                 max_iters: int = 300, n_restarts: int = 4, n_seeds: int = 8, seed: int = 0):
        self.model = model
        self.data = data
        self.target_name = target_name
        self.pos_threshold = 0.002
        self.ori_threshold = 1e-3
        self.damping = damping
        self.max_step = max_step
        self.max_iters = max_iters
        self._init_multi_start(ndof, n_restarts, n_seeds, seed)

        self.configuration = mink.Configuration(model)
        self._site_id = model.site(frame_name).id
        self._scratch = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self._target = None

    def set_target_position(self, pos: np.ndarray, quat: np.ndarray):
        self._target = (np.asarray(pos, float).copy(), np.asarray(quat, float) / np.linalg.norm(quat))
        if self.model.nmocap > 0:
            self.data.mocap_pos[0] = pos
            self.data.mocap_quat[0] = quat

    def _target_ready(self):
        if self._target is None:
            raise ValueError("No IK target set.")

    def _solve_from(self, qpos: np.ndarray, dt: float) -> Optional[np.ndarray]:
        m, d, n = self.model, self._scratch, self.ndof
        pos_t, quat_t = self._target
        lo, hi = m.jnt_range[:n, 0], m.jnt_range[:n, 1]
        d.qpos[:] = qpos
        q = np.clip(qpos[:n], lo, hi)
        lam2 = self.damping ** 2
        quat = np.zeros(4)
        r_local = np.zeros(3)
        for _ in range(self.max_iters):
            d.qpos[:n] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            e_pos = pos_t - d.site_xpos[self._site_id]
            R = d.site_xmat[self._site_id].reshape(3, 3)
            mujoco.mju_mat2Quat(quat, d.site_xmat[self._site_id])
            mujoco.mju_subQuat(r_local, quat_t, quat)
            e_rot = R @ r_local
            if np.linalg.norm(e_pos) <= self.pos_threshold and np.linalg.norm(e_rot) <= self.ori_threshold:
                return q
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self._site_id)
            J = np.vstack([self._jacp[:, :n], self._jacr[:, :n]])
            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), np.concatenate([e_pos, e_rot]))
            norm = np.linalg.norm(dq)
            if norm > self.max_step:
                dq *= self.max_step / norm
            q = np.clip(q + dq, lo, hi)
        return None

    def update_configuration(self, qpos: np.ndarray):
        self.configuration.update(qpos)
