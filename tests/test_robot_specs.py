"""Robot specs match their MJCF models."""

import mujoco
import numpy as np
import pytest

from tampanda import FrankaEnvironment, SCENE_MJX, SCENE_PIPERX
from tampanda.robots import PANDA, PIPERX, ROBOTS, get_robot

SPECS = [PANDA, PIPERX]


def _home(spec):
    m = mujoco.MjModel.from_xml_path(str(spec.base_xml))
    d = mujoco.MjData(m)
    d.qpos[:len(spec.home_qpos)] = spec.home_qpos
    mujoco.mj_forward(m, d)
    return m, d


def _in_hand_frame(m, d, spec, world_points):
    h = m.body(spec.hand_body).id
    return (world_points - d.xpos[h]) @ d.xmat[h].reshape(3, 3)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_names_and_layout(spec):
    m, _ = _home(spec)
    for j in spec.arm_joints + spec.finger_joints:
        m.joint(j)
    for a in spec.arm_actuators + (spec.gripper_actuator,):
        m.actuator(a)
    m.site(spec.tcp_site)
    m.body(spec.wrist_body)
    assert [m.joint(j).qposadr[0] for j in spec.arm_joints] == list(range(spec.ndof))
    assert [m.actuator(a).id for a in spec.arm_actuators] == list(range(spec.ndof))
    assert m.actuator(spec.gripper_actuator).trnid[0] == m.joint(spec.finger_joints[0]).id
    for a, b in spec.self_collision_ignore:
        m.body(a), m.body(b)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_bodies_are_the_robot_subtree(spec):
    m, _ = _home(spec)
    root = m.body(spec.bodies[0]).id

    def under_root(i):
        while i:
            if i == root:
                return True
            i = m.body_parentid[i]
        return False

    assert {m.body(i).name for i in range(1, m.nbody) if under_root(i)} == set(spec.bodies)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_home_within_limits(spec):
    m, _ = _home(spec)
    joints = spec.arm_joints + spec.finger_joints
    for j, q in zip(joints, spec.home_qpos):
        lo, hi = m.joint(j).range
        assert lo <= q <= hi, f"{j} = {q} outside [{lo}, {hi}]"


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_gripper_geometry(spec):
    """Stroke, TCP height and fingertip depth agree with the model."""
    m, d = _home(spec)
    g = spec.gripper
    stroke = sum(np.ptp(m.joint(j).range) for j in spec.finger_joints)
    assert stroke == pytest.approx(g.max_opening)
    tcp = _in_hand_frame(m, d, spec, d.site(spec.tcp_site).xpos)
    np.testing.assert_allclose(tcp, [0.0, 0.0, g.hand_to_tcp], atol=1e-6)

    # deepest contact-capable finger geom along the approach axis
    tip = -np.inf
    for j in spec.finger_joints:
        body = m.joint(j).bodyid[0]
        for gid in np.flatnonzero(m.geom_bodyid == body):
            if m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 0:
                continue
            if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[gid]
                local = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            else:
                local = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * m.geom_size[gid]
            world = local @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
            tip = max(tip, _in_hand_frame(m, d, spec, world)[:, 2].max())
    assert tip - g.hand_to_tcp == pytest.approx(g.fingertip_below, abs=1e-3)


def test_panda_spec_matches_franka_environment():
    env = FrankaEnvironment(SCENE_MJX.as_posix())
    np.testing.assert_array_equal(
        FrankaEnvironment.HOME_QPOS, [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853, 0.04, 0.04])
    assert env.ndof == 7 and env.gripper_ctrl == 7
    assert list(env.finger_dofadr) == [7, 8]
    np.testing.assert_array_equal(env.initial_ctrl[:8], [0, 0, 0, -1.57079, 0, 1.57079, -0.7853, 255])


def test_piperx_holds_home_and_actuates_gripper():
    """Gravity-compensated position servos hold home; actuator7 opens and closes both fingers."""
    m = mujoco.MjModel.from_xml_path(SCENE_PIPERX.as_posix())
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    assert np.abs(d.qpos[:PIPERX.ndof] - PIPERX.home_q).max() < 0.01
    fingers = [m.joint(j).qposadr[0] for j in PIPERX.finger_joints]
    for ctrl, expected in ((PIPERX.gripper_close_ctrl, 0.0), (PIPERX.gripper_open_ctrl, 0.05)):
        d.ctrl[m.actuator(PIPERX.gripper_actuator).id] = ctrl
        for _ in range(int(1.0 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        np.testing.assert_allclose(np.abs(d.qpos[fingers]), expected, atol=2e-3)


def test_get_robot():
    assert get_robot("piperx") is PIPERX and set(ROBOTS) == {"panda", "piperx"}
    with pytest.raises(ValueError):
        get_robot("ur5")
