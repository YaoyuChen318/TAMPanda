"""Behaviour shared by all arms, run for each robot (``robot`` fixture in conftest)."""

import numpy as np
import pytest

from tampanda import GraspPlanner, RRTStar
from tampanda.planners import PickPlaceExecutor
from tampanda.planners.cartesian import plan_cartesian
from tampanda.symbolic.domains.blocks import BlocksDomain
from tampanda.symbolic.domains.blocks.env_builder import make_blocks_builder

TABLE_Z = 0.27
BALL_R, BIN_H = 0.025, 0.07


def make_env(robot, **kwargs):
    env = make_blocks_builder(robot.name).build_env(rate=200.0, **kwargs)
    env.rate.sleep = lambda: None
    for i in range(16):
        env.set_object_pose(f"block_{i}", np.array([100.0, 0.0, 0.03]))
    np.random.seed(0)
    return env


def working_centre(env):
    L = env.spec.layout
    b = BlocksDomain(model=env.model, working_area=L.working_area, offset_x=L.offset_x, offset_y=L.offset_y,
                     table_body_name="simple_table", table_geom_name="simple_table_surface").get_working_bounds()
    return np.array([(b["min_x"] + b["max_x"]) / 2, (b["min_y"] + b["max_y"]) / 2])


def executor(env, attach):
    planner = RRTStar(env)
    planner.max_iterations, planner.step_size, planner.goal_sample_rate = 3000, 0.2, 0.2
    return PickPlaceExecutor(env, planner, GraspPlanner(table_z=TABLE_Z, robot=env.spec), use_attachment=attach)


def test_layout_is_reachable(robot):
    """Top-down poses near the working-area corners have IK solutions."""
    env = make_env(robot)
    L = robot.layout
    c = working_centre(env)
    hx, hy = L.working_area[0] / 2 - 0.06, L.working_area[1] / 2 - 0.06
    for dx, dy in [(-hx, -hy), (hx, -hy), (-hx, hy), (hx, hy), (0, 0)]:
        cands = GraspPlanner(table_z=TABLE_Z, robot=robot).generate_candidates(
            np.array([c[0] + dx, c[1] + dy, TABLE_Z + 0.02]), np.full(3, 0.02))
        ok = False
        for cand in cands:
            env.reset()
            env.ik.set_target_position(cand.grasp_pos, cand.grasp_quat)
            if env.ik.converge_ik(0.005):
                ok = True
                break
        assert ok, f"{robot.name}: no IK at {(dx, dy)}"


def test_cartesian_descent_is_straight(robot):
    """plan_cartesian keeps the TCP on the line; execution stays within the controller's tracking error."""
    env = make_env(robot)
    c = working_centre(env)
    for cand in GraspPlanner(table_z=TABLE_Z, robot=robot, approach_dist=0.06).generate_candidates(
            np.array([c[0], c[1], TABLE_Z + 0.02]), np.full(3, 0.02)):
        env.ik.set_target_position(cand.approach_pos, cand.grasp_quat)
        if env.ik.converge_ik(0.005):
            break
    else:
        pytest.fail("no reachable pre-grasp pose")
    q0 = env.ik.configuration.q[:env.ndof].copy()
    env.data.qpos[:env.ndof] = q0
    env.forward()
    env.execute_path([q0, q0], None, smooth=False)     # hold, with the arm's gravity compensation
    env.wait_idle()
    a, b = env.data.site_xpos[env.tcp_site_id].copy(), cand.grasp_pos
    path = plan_cartesian(env, b, cand.grasp_quat)
    assert path is not None

    def off_line(p):
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        return np.linalg.norm(p - (a + t * (b - a)))

    planned = []
    for q in path:
        env.data.qpos[:env.ndof] = q
        env.forward()
        planned.append(off_line(env.data.site_xpos[env.tcp_site_id]))
    env.data.qpos[:env.ndof] = path[0]
    env.forward()
    assert max(planned) < 0.001
    env.execute_path(path, None, step_size=0.003, smooth=False)
    executed = []
    for _ in range(4000):
        env.controller.step()
        env.step()
        executed.append(off_line(env.data.site_xpos[env.tcp_site_id]))
    # the Panda's joints lag unevenly at the start: ~5 mm off the line (a joint-space move: 6 mm)
    assert max(executed) < 0.008 and np.linalg.norm(env.data.site_xpos[env.tcp_site_id] - b) < 0.003


@pytest.mark.parametrize("mode", ["position", "force"])
def test_pick_and_place_block(robot, mode):
    """Friction-only pick of a 4 cm cube and placement 10 cm away."""
    env = make_env(robot, gripper_mode=mode, grip_force=20.0)
    c = working_centre(env)
    env.set_object_pose("block_0", np.array([c[0] - 0.05, c[1], TABLE_Z + 0.021]))
    env.reset_velocities()
    ex = executor(env, attach=False)
    env.rest(0.5)
    p0 = env.get_object_position("block_0").copy()
    assert ex.pick("block_0", p0, np.full(3, 0.02), np.array([1.0, 0, 0, 0]))
    target = np.array([c[0] + 0.05, c[1], TABLE_Z + 0.02])
    assert ex.place("block_0", target, approach_height=0.05)
    env.rest(1.0)
    assert np.linalg.norm(env.get_object_position("block_0")[:2] - target[:2]) < 0.015


def test_ball_into_bin(robot):
    env = make_env(robot)
    c = working_centre(env)
    env.set_object_pose("ball_0", np.array([c[0] - 0.12, c[1], TABLE_Z + BALL_R + 0.002]))
    env.set_object_pose("bin_0", np.array([c[0] + 0.12, c[1], TABLE_Z + 0.001]))
    env.reset_velocities()
    ex = executor(env, attach=True)
    env.rest(1.0)
    ball = env.get_object_position("ball_0")
    assert ex.pick("ball_0", ball, np.full(3, BALL_R), np.array([1.0, 0, 0, 0]))
    bin_pos = env.get_object_position("bin_0")
    release = bin_pos + [0.0, 0.0, BIN_H + 0.02 + BALL_R]
    assert ex.place("ball_0", release, target_block_name="bin_0", approach_height=0.05)
    env.rest(1.5)
    ball, bin_now = env.get_object_position("ball_0"), env.get_object_position("bin_0")
    assert np.linalg.norm(bin_now[:2] - bin_pos[:2]) < 0.01, "bin was pushed"
    assert np.all(np.abs(ball[:2] - bin_now[:2]) < 0.05) and ball[2] < bin_now[2] + BIN_H


def test_reset_arm_to_home_holds(robot):
    """After reset_arm_to_home the servos hold home instead of returning to the last commanded pose."""
    env = make_env(robot)
    env.data.ctrl[:env.ndof] = robot.home_q + 0.3
    env.rest(1.0)
    env.reset_arm_to_home()
    env.rest(1.0)
    np.testing.assert_allclose(env.data.qpos[:env.ndof], robot.home_q, atol=0.01)


def test_force_gripper_clamps_and_releases(robot):
    """Force mode is capped at the hand's rating; closing on nothing holds closed in position mode, then opens."""
    env = make_env(robot, gripper_mode="force", grip_force=1000.0)
    g = env.gripper
    assert g.force == robot.gripper.max_force
    gain = env.model.actuator_gainprm[env.gripper_ctrl].copy()
    g.close(force=15.0)
    for _ in range(int(4.0 / env.model.opt.timestep)):
        env.step()
        if g.state == "closed":
            break
    env.rest(0.5)
    assert g.state == "closed" and g.settled and abs(g.width) < 0.002
    np.testing.assert_array_equal(env.model.actuator_gainprm[env.gripper_ctrl], gain)
    g.open()
    env.rest(1.0)
    assert g.state == "open" and g.width > robot.gripper.max_opening - 0.01


@pytest.mark.parametrize("force", [20.0, 40.0])
def test_force_gripper_holds_still(robot, force):
    """Fingers squeezing a lifted cube do not vibrate."""
    env = make_env(robot, gripper_mode="force", grip_force=force)
    c = working_centre(env)
    env.set_object_pose("block_0", np.array([c[0] - 0.05, c[1], TABLE_Z + 0.021]))
    env.reset_velocities()
    env.rest(0.5)
    assert executor(env, attach=False).pick("block_0", env.get_object_position("block_0"),
                                            np.full(3, 0.02), np.array([1.0, 0, 0, 0]))
    env.rest(1.0)
    dof = [env.model.joint(j).dofadr[0] for j in robot.finger_joints]
    fastest = 0.0
    for _ in range(int(1.0 / env.model.opt.timestep)):
        env.step()
        fastest = max(fastest, np.abs(env.data.qvel[dof]).max())
    assert env.gripper.state == "squeezing" and fastest < 0.002


def test_force_gripper_object_slips_out(robot):
    """When the squeezed object is gone the fingers stop at the closed limit instead of crossing."""
    env = make_env(robot, gripper_mode="force", grip_force=40.0)
    g = env.gripper
    env.forward()
    R = env.data.site_xmat[env.tcp_site_id].reshape(3, 3)
    pads = env.data.site_xpos[env.tcp_site_id] + R[:, 2] * robot.gripper.contact_offset
    env.model.opt.gravity[:] = 0.0                # the cube floats between the open fingers
    env.set_object_pose("block_0", pads)
    env.reset_velocities()
    env.forward()
    g.close()
    for _ in range(int(3.0 / env.model.opt.timestep)):
        env.step()
        if g.settled and g.state == "squeezing":
            break
    assert g.state == "squeezing"
    env.set_object_pose("block_0", np.array([100.0, 0.0, 0.03]))
    lowest = np.inf
    for _ in range(int(1.0 / env.model.opt.timestep)):
        env.step()
        lowest = min(lowest, g.width)
    # a few mm into the (soft) closed limit at most; it used to cross by 2-3 cm
    assert g.state == "closed" and lowest > -0.008 and abs(g.width) < 0.002


def test_objects_rest_on_the_table(robot):
    """Real friction and stiff contacts: nothing sinks into the table, a thin dowel stays upright."""
    env = make_env(robot)
    c = working_centre(env)
    env.set_object_pose("ball_0", np.array([c[0] - 0.08, c[1], TABLE_Z + BALL_R + 0.001]))
    env.set_object_pose("block_0", np.array([c[0], c[1], TABLE_Z + 0.021]))
    env.reset_velocities()
    env.rest(2.0)
    assert BALL_R - (env.get_object_position("ball_0")[2] - TABLE_Z) < 0.001
    assert 0.02 - (env.get_object_position("block_0")[2] - TABLE_Z) < 0.001

    from tampanda.symbolic.domains.tabletop.env_builder import make_symbolic_builder
    env = make_symbolic_builder(robot.name).build_env(rate=200.0)
    env.rate.sleep = lambda: None
    env.set_object_pose("cylinder_0", np.array([c[0], c[1], TABLE_Z + 0.081]))   # 16 cm, 47 g
    env.reset_velocities()
    env.rest(2.0)
    R = env.data.xmat[env.model.body("cylinder_0").id].reshape(3, 3)
    assert R[2, 2] > np.cos(np.radians(1.0))
