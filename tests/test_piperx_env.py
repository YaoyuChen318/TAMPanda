"""Tests for PiperXEnvironment on the blocks-domain table scene."""

import mujoco
import numpy as np
import pytest

from tampanda import ArmSceneBuilder, FrankaEnvironment, GraspPlanner, PIPERX, PiperXEnvironment, RRTStar
from tampanda.planners import PickPlaceExecutor
from tampanda.symbolic.domains.blocks.env_builder import make_blocks_builder

TABLE_Z = 0.27
DOWN = np.array([0.0, 0.0, 1.0, 0.0])   # TCP z down, fingers along world y (within joint-6 range)
READY_Q = np.array([0.0, 1.5302, -1.2795, 1.4071, 0.0, 0.0])   # TCP 15 cm above the base, pointing down
READY_TCP = np.array([0.30, 0.0, TABLE_Z + 0.15])


def make_env(**kwargs):
    env = make_blocks_builder("piperx").build_env(rate=200.0, **kwargs)
    env.rate.sleep = lambda: None
    for i in range(16):
        env.set_object_pose(f"block_{i}", np.array([100.0, 0.0, 0.03]))
    return env


def place_block(env, xy, name="block_0", half=0.02):
    env.set_object_pose(name, np.array([*xy, TABLE_Z + half + 0.001]))
    env.reset_velocities()
    env.forward()


def tcp(env, q):
    d = mujoco.MjData(env.model)
    d.qpos[:] = env.data.qpos
    d.qpos[:env.ndof] = q
    mujoco.mj_kinematics(env.model, d)
    return d.site_xpos[env.tcp_site_id].copy(), d.site_xmat[env.tcp_site_id].copy()


def random_reachable(env, n, seed):
    rng = np.random.default_rng(seed)
    lo, hi = env.model.jnt_range[:6, 0], env.model.jnt_range[:6, 1]
    out = []
    while len(out) < n:
        pos, mat = tcp(env, rng.uniform(lo, hi))
        if pos[2] < TABLE_Z + 0.05:
            continue
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, mat)
        out.append((pos, quat))
    return out


def test_construction():
    env = make_env()
    assert isinstance(env, PiperXEnvironment) and env.ndof == 6
    assert env.gripper_ctrl == 6 and list(env.finger_dofadr) == [6, 7]
    np.testing.assert_array_equal(env.data.qpos[:8], PIPERX.home_qpos)
    np.testing.assert_allclose(tcp(env, READY_Q)[0], READY_TCP, atol=1e-3)   # base on the pedestal
    with pytest.raises(ValueError):
        make_env(ik_solver="frantik")


@pytest.mark.parametrize("solver", ["mink", "dls"])
def test_ik_reaches_random_reachable_poses(solver):
    env = make_env(ik_solver=solver)
    solved = 0
    for pos, quat in random_reachable(env, 20, seed=0):
        env.reset()
        env.ik.set_target_position(pos, quat)
        if env.ik.converge_ik(0.005):
            solved += 1
            assert np.linalg.norm(tcp(env, env.ik.configuration.q[:6])[0] - pos) < 2.5e-3
    assert solved >= 18, f"{solver}: {solved}/20"


@pytest.mark.parametrize("solver", ["mink", "dls"])
def test_unreachable_target(solver):
    env = make_env(ik_solver=solver)
    env.ik.set_target_position(np.array([1.5, 0.0, 0.4]), DOWN)
    assert not env.ik.converge_ik(0.005)
    assert len(env.ik.solve_all()) == 0


@pytest.mark.parametrize("solver", ["mink", "dls"])
def test_solve_all_returns_distinct_sorted_solutions(solver):
    env = make_env(ik_solver=solver)
    for pos, quat in random_reachable(env, 5, seed=1):
        env.reset()
        sols = env.ik.solve_all(pos, quat)
        assert len(sols) >= 1
        np.testing.assert_array_equal(env.ik.configuration.q, env.data.qpos)   # configuration untouched
        dist = np.linalg.norm(sols - env.spec.home_q, axis=1)
        assert np.all(np.diff(dist) >= 0)
        for i, q in enumerate(sols):
            assert np.linalg.norm(tcp(env, q)[0] - pos) < 2.5e-3
            assert all(np.linalg.norm(q - p) >= env.ik.min_separation for p in sols[:i])


def test_collision_queries_leave_physics_untouched():
    """The clearance margin lives on a copy of the model; queries do not move the simulation."""
    env = make_env()
    robot = np.isin(env.model.geom_bodyid, list(env._robot_body_ids))
    assert np.all(env.model.geom_margin[robot] == 0)
    assert np.all(env._cmodel.geom_margin[robot] == env.collision_clearance)
    qpos = env.data.qpos.copy()
    env.is_collision_free(READY_Q)
    env.is_path_collision_free(env.spec.home_q, READY_Q)
    np.testing.assert_array_equal(env.data.qpos, qpos)


def test_object_and_self_collisions():
    env = make_env()
    assert env.is_collision_free(env.spec.home_q) and env.is_collision_free(READY_Q)
    # fingers 10 cm apart along y: a 4 cm block fits between them, one at a finger is hit
    env.set_object_pose("block_0", READY_TCP + [0.0, 0.0, -0.01])
    assert env.is_collision_free(READY_Q)
    env.set_object_pose("block_0", READY_TCP + [0.0, 0.05, -0.01])
    assert not env.is_collision_free(READY_Q)
    env.add_collision_exception("block_0")
    assert env.is_collision_free(READY_Q)
    env.clear_collision_exceptions()

    rng = np.random.default_rng(1)
    lo, hi = env.model.jnt_range[:6, 0], env.model.jnt_range[:6, 1]
    m, d = env.model, mujoco.MjData(env.model)
    robot = env._robot_body_ids
    for _ in range(2000):
        q = rng.uniform(lo, hi)
        d.qpos[:] = env.data.qpos
        d.qpos[:6] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        if any(m.geom_bodyid[c.geom1] in robot and m.geom_bodyid[c.geom2] in robot and c.dist < 0
               for c in d.contact[:d.ncon]):
            assert not env.is_collision_free(q)
            return
    pytest.fail("no self-colliding configuration found")


def test_holds_posture_without_self_contact_forces():
    """Overlapping link hulls are excluded, so the servos settle exactly (no pushing contacts)."""
    env = make_env()
    for i in range(int(3.0 / env.model.opt.timestep)):
        a = min(1.0, i * env.model.opt.timestep / 1.5)
        env.data.ctrl[:6] = (1 - a) * env.spec.home_q + a * READY_Q
        mujoco.mj_step(env.model, env.data)
    assert np.abs(env.data.qpos[:6] - READY_Q).max() < 0.005


def test_rrt_plan_and_execute():
    env = make_env()
    place_block(env, (0.0, 0.25))
    planner = RRTStar(env)
    target = np.array([0.0, 0.25, TABLE_Z + 0.15])
    np.random.seed(0)
    path = planner.plan_to_pose(target, DOWN, dt=0.005)
    assert path is not None
    assert all(env.is_collision_free(q) for q in path)
    env.execute_path(path, planner)
    assert env.wait_idle(max_steps=10000)
    env.forward()
    assert np.linalg.norm(env.data.site_xpos[env.tcp_site_id] - target) < 3e-3


def test_grasp_planner_uses_piperx_geometry():
    cands = GraspPlanner(table_z=TABLE_Z, robot=PIPERX).generate_candidates(
        np.array([0.0, 0.25, 0.32]), np.full(3, 0.03))
    assert len(cands) == 6     # top-down x / y and front, each also with the fingers flipped
    top, flipped = cands[0], cands[1]
    np.testing.assert_allclose(top.grasp_pos + [0.0, 0.0, -PIPERX.gripper.contact_offset],
                               [0.0, 0.25, 0.32], atol=1e-9)
    assert top.lift_pos[2] - top.grasp_pos[2] == pytest.approx(PIPERX.grasp_lift_height)
    np.testing.assert_allclose(flipped.grasp_pos, top.grasp_pos)
    assert abs(np.dot(flipped.grasp_quat, top.grasp_quat)) < 1e-9   # rotated 180 deg


@pytest.mark.parametrize("mode", ["position", "force"])
def test_pick_block_by_friction(mode):
    """PickPlaceExecutor lifts a block from the table without kinematic attachment."""
    env = make_env(gripper_mode=mode, grip_force=20.0)
    place_block(env, (0.05, 0.22))
    np.random.seed(0)
    planner = RRTStar(env)
    planner.max_iterations, planner.step_size, planner.goal_sample_rate = 3000, 0.2, 0.2
    ex = PickPlaceExecutor(env, planner, GraspPlanner(table_z=TABLE_Z, robot=PIPERX), use_attachment=False)
    env.rest(0.5)
    p0 = env.get_object_position("block_0").copy()
    assert ex.pick("block_0", p0, env.get_object_half_size("block_0"), np.array([1.0, 0, 0, 0]))
    env.rest(0.2)
    if mode == "force":
        # force = ctrl - kd * qdot: read it once the arm has stopped
        assert env.gripper.settled and env.gripper.force == 20.0
        assert -env.data.actuator_force[env.gripper_ctrl] / 2 == pytest.approx(20.0, abs=1.0)
    env.rest(0.8)
    assert env.get_object_position("block_0")[2] - p0[2] > 0.08


def test_franka_mink_defaults_unchanged():
    from tampanda import SCENE_MJX
    ik = FrankaEnvironment(SCENE_MJX.as_posix()).ik
    assert ik.posture_cost == 1e-2 and ik.lm_damping == 1.0 and not hasattr(ik, "solve_all")


def test_scene_builder_selects_robot():
    assert isinstance(ArmSceneBuilder("piperx").build_env(), PiperXEnvironment)
    assert isinstance(ArmSceneBuilder(base=PIPERX.base_xml).build_env(), PiperXEnvironment)
    assert isinstance(ArmSceneBuilder().build_env(), FrankaEnvironment)
