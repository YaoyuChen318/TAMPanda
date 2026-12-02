"""Tests for GraspGenPlanner with a fake server (no GPU, no network)."""

import threading

import mujoco
import numpy as np
import pytest

from tampanda import ArmSceneBuilder, PANDA, PIPERX
from tampanda.planners.graspgen_planner import GraspGenClient, GraspGenPlanner
from tampanda.planners.grasp_planner import GraspType, quat_to_rotmat

PAD_Z = 0.1037          # Franka pad centre above the hand origin, in GraspGen's frame as well


def graspgen_grasp(contact, closing_axis, approach=(0.0, 0.0, -1.0)):
    """A GraspGen-convention grasp (hand base, approach +Z, fingers along X) with pads at ``contact``."""
    z = np.asarray(approach, dtype=float)
    x = np.asarray(closing_axis, dtype=float)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = np.asarray(contact) - PAD_Z * z
    return T


class FakeClient:
    def __init__(self, grasps, confidences, gripper="franka_panda", down=False):
        self.grasps, self.confidences = np.asarray(grasps), np.asarray(confidences)
        self.gripper, self.down = gripper, down

    def metadata(self, timeout_ms=None):
        if self.down:
            raise TimeoutError
        return {"gripper_name": self.gripper}

    def infer(self, points, **params):
        return self.grasps, self.confidences


PADS = {"panda": ("left_finger_pad", "right_finger_pad"), "piperx": ("gripper_link1_pad", "gripper_link2_pad")}


@pytest.fixture(params=["panda", "piperx"])
def robot_env(request, frantik_env):
    if request.param == "panda":
        return frantik_env, PANDA, np.array([0.45, 0.1, 0.35]), 2e-3
    env = ArmSceneBuilder("piperx").build_env()
    # PiPER pad boxes are centred 3.5 mm closer to the palm than the nominal contact point
    return env, PIPERX, np.array([0.0, 0.25, 0.32]), 4e-3


def test_candidates_match_graspgen_grasp(robot_env):
    """Converted poses put the robot's finger pads on either side of the GraspGen contact."""
    env, robot, contact, tol = robot_env
    planner = GraspGenPlanner(table_z=None, robot=robot,
                              client=FakeClient([graspgen_grasp(contact, [1, 0, 0])], [0.9]))
    cands = planner.generate_candidates(np.zeros((10, 3)))
    assert len(cands) == 2                     # both Rz(+90) / Rz(-90) hand frames
    m = env.model
    reached = 0
    for c in cands:
        assert c.grasp_type == GraspType.SIX_DOF and c.score == pytest.approx(0.9)
        R = quat_to_rotmat(c.grasp_quat)
        np.testing.assert_allclose(c.grasp_pos, contact - R[:, 2] * robot.gripper.contact_offset, atol=1e-6)
        assert c.approach_pos[2] > c.grasp_pos[2] and c.lift_pos[2] > c.grasp_pos[2]

        env.reset()
        env.ik.set_target_position(c.grasp_pos, c.grasp_quat)
        if not env.ik.converge_ik(0.005):
            continue                           # one sign may be beyond a limited last joint
        reached += 1
        d = mujoco.MjData(m)
        d.qpos[:] = env.data.qpos
        d.qpos[:env.ndof] = env.ik.configuration.q[:env.ndof]
        d.qpos[env.finger_qadr] = robot.finger_home
        mujoco.mj_forward(m, d)
        left, right = (d.geom_xpos[m.geom(g).id] for g in PADS[robot.name])
        sep = (left - right) / np.linalg.norm(left - right)
        assert abs(sep[0]) > 0.99, f"fingers should close along world X, got {sep}"
        np.testing.assert_allclose((left + right) / 2, contact, atol=tol)
    assert reached >= 1


def test_grasps_below_table_are_dropped():
    from_below = graspgen_grasp([0.45, 0.1, 0.28], [1, 0, 0], approach=[0, 0, 1])
    ok = graspgen_grasp([0.45, 0.1, 0.35], [0, 1, 0])
    planner = GraspGenPlanner(table_z=0.27, client=FakeClient([from_below, ok], [0.99, 0.5]))
    cands = planner.generate_candidates(np.zeros((10, 3)))
    assert len(cands) == 2 and all(c.score == pytest.approx(0.5) for c in cands)


def test_wrong_gripper_or_no_server_fails_fast():
    grasp = graspgen_grasp([0.45, 0.1, 0.35], [1, 0, 0])
    with pytest.raises(RuntimeError, match="robotiq"):
        GraspGenPlanner(client=FakeClient([grasp], [0.9], gripper="robotiq_2f_140")).generate_candidates(np.zeros((10, 3)))
    with pytest.raises(ConnectionError):
        GraspGenPlanner(client=FakeClient([grasp], [0.9], down=True)).generate_candidates(np.zeros((10, 3)))


def test_zmq_protocol_roundtrip():
    """GraspGenClient against a minimal server speaking GraspGen's msgpack protocol."""
    zmq = pytest.importorskip("zmq")
    msgpack = pytest.importorskip("msgpack")
    msgpack_numpy = pytest.importorskip("msgpack_numpy")
    grasp = graspgen_grasp([0.45, 0.1, 0.35], [1, 0, 0]).astype(np.float32)

    ctx = zmq.Context.instance()
    rep = ctx.socket(zmq.REP)
    port = rep.bind_to_random_port("tcp://127.0.0.1")

    def serve():
        for _ in range(2):
            req = msgpack.unpackb(rep.recv(), object_hook=msgpack_numpy.decode, raw=False)
            if req["action"] == "metadata":
                resp = {"gripper_name": "franka_panda"}
            else:
                assert req["point_cloud"].shape == (50, 3) and req["num_grasps"] == 200
                resp = {"grasps": grasp[None], "confidences": np.array([0.8], np.float32)}
            rep.send(msgpack.packb(resp, default=msgpack_numpy.encode, use_bin_type=True))

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    client = GraspGenClient(port=port, timeout_ms=5000)
    cands = GraspGenPlanner(table_z=None, client=client).generate_candidates(np.zeros((50, 3)))
    t.join(timeout=5)
    client.close()
    rep.close()
    assert len(cands) == 2 and cands[0].score == pytest.approx(0.8)
