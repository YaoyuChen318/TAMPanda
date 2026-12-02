"""Straight-line TCP motions (grasp descent, lift, place, retreat)."""

from typing import List, Optional

import mujoco
import numpy as np


def plan_cartesian(env, target_pos: np.ndarray, target_quat: np.ndarray, step: float = 0.005,
                   max_joint_step: float = 0.15, dt: float = 0.005) -> Optional[List[np.ndarray]]:
    """Joint path moving the TCP on a straight line to ``target_pos`` at ``target_quat``, or None.

    IK is solved every ``step`` metres from the previous solution; a joint jump
    above ``max_joint_step`` (IK switched branch) or a collision (respecting the
    environment's collision exceptions) rejects the path.
    """
    ik, ndof = env.ik, env.ndof
    start = env.data.site_xpos[env.tcp_site_id].copy()
    n = max(1, int(np.ceil(np.linalg.norm(target_pos - start) / step)))
    q_full = env.data.qpos.copy()
    path = [q_full[:ndof].copy()]
    for i in range(1, n + 1):
        ik.update_configuration(q_full)
        ik.set_target_position(start + (target_pos - start) * i / n, target_quat)
        if not ik.converge_ik(dt):
            return None
        q = np.asarray(ik.configuration.q[:ndof]).copy()
        if np.abs(q - path[-1]).max() > max_joint_step or not env.is_collision_free(q):
            return None
        path.append(q)
        q_full[:ndof] = q
    return path


def tcp_quat(env) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, env.data.site_xmat[env.tcp_site_id])
    return q
