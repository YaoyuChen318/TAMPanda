"""Multi-start search for numerical IK solvers."""

from typing import Optional

import numpy as np


class MultiStartMixin:
    """``converge_ik`` restarts and ``solve_all`` for a numerical solver.

    The solver implements ``_target_ready()`` (read the current target) and
    ``_solve_from(qpos, dt) -> arm q or None``.  ``solve_all`` solves from the
    current configuration and ``n_seeds`` random arm configurations and
    returns the distinct solutions sorted by distance to the current one, so
    planners can use it like FrantikIK.solve_all.
    """

    ndof: int
    solve_dt: float = 0.005        # integration step for solvers that need one
    n_restarts: int = 4
    n_seeds: int = 8
    min_separation: float = 0.1    # [rad] solutions closer than this are duplicates

    def _init_multi_start(self, ndof: int, n_restarts: int, n_seeds: int, seed: int):
        self.ndof = ndof
        self.n_restarts = n_restarts
        self.n_seeds = n_seeds
        self._rng = np.random.default_rng(seed)

    def _random_qpos(self, q: np.ndarray) -> np.ndarray:
        lo, hi = self.model.jnt_range[:self.ndof, 0], self.model.jnt_range[:self.ndof, 1]
        q = q.copy()
        q[:self.ndof] = self._rng.uniform(lo, hi)
        return q

    def _commit(self, q_full: np.ndarray, q_arm: np.ndarray):
        q = q_full.copy()
        q[:self.ndof] = q_arm
        self.configuration.update(q)

    def converge_ik(self, dt: float = 0.0) -> bool:
        self._target_ready()
        q0 = self.configuration.q.copy()
        for k in range(1 + self.n_restarts):
            q_arm = self._solve_from(q0 if k == 0 else self._random_qpos(q0), dt or self.solve_dt)
            if q_arm is not None:
                self._commit(q0, q_arm)
                return True
        return False

    def solve_all(self, pos: Optional[np.ndarray] = None,
                  quat: Optional[np.ndarray] = None) -> np.ndarray:
        """Distinct (N, ndof) solutions, nearest to the current configuration first."""
        if pos is not None:
            self.set_target_position(pos, quat)
        self._target_ready()
        q0 = self.configuration.q.copy()
        found = []
        for k in range(1 + self.n_seeds):
            q_arm = self._solve_from(q0 if k == 0 else self._random_qpos(q0), self.solve_dt)
            if q_arm is not None and all(np.linalg.norm(q_arm - f) >= self.min_separation for f in found):
                found.append(q_arm)
        self.configuration.update(q0)
        if not found:
            return np.empty((0, self.ndof))
        found = np.array(found)
        return found[np.argsort(np.linalg.norm(found - q0[:self.ndof], axis=1))]
