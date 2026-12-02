"""Write base_piper_x.xml: piper_x.xml plus finger pads, sensors, wrist camera and contact settings.

This is the PiPER X counterpart of base_panda.xml; scenes ``<include>`` it.

Usage: python tools/piper_x/build_base_xml.py
"""

import re
from pathlib import Path

import mujoco
import numpy as np

from tampanda.robots import PIPERX
from tampanda.scenes import physics

MODEL_DIR = Path(__file__).resolve().parents[2] / "tampanda" / "environments" / "assets" / "agilex_piper_x"
ROBOT_XML = MODEL_DIR / "piper_x.xml"
BASE_XML = MODEL_DIR / "base_piper_x.xml"

FINGER_BODIES = ("gripper_link1", "gripper_link2")
FINGER_JOINTS = ("gripper_joint1", "gripper_joint2")

# contact parameters and solver: tampanda/scenes/physics.py
FINGER_FRICTION = list(physics.FINGER_FRICTION)
CONTACT_SOLREF = list(physics.CONTACT_SOLREF)
CONTACT_SOLIMP = list(physics.CONTACT_SOLIMP)
GRIPPER_MAX_FORCE = PIPERX.gripper.max_force
# The arm stands on a pedestal with its base at TAMPanda's table height
# (table_symbolic.xml top at z = 0.27), like an arm mounted on the table.
MOUNT_HEIGHT = 0.27
PEDESTAL_HALF = 0.06


def look_at_quat(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Quaternion of a camera at ``pos`` looking at ``target`` (MuJoCo cameras look along -Z)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    up = np.asarray(up, float)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    z = -f
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, np.cross(z, x), z]).ravel())
    return quat


def build_spec() -> mujoco.MjSpec:
    s = mujoco.MjSpec.from_file(str(ROBOT_XML))
    s.modelname = "piper_x_tamp"
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = physics.SOLVER["impratio"]
    s.option.noslip_iterations = physics.SOLVER["noslip_iterations"]
    for a, b in sorted(sorted(pair) for pair in PIPERX.self_collision_ignore):
        s.add_exclude(bodyname1=a, bodyname2=b)

    s.body("base_link").pos = [0.0, 0.0, MOUNT_HEIGHT]
    s.worldbody.add_geom(name="piper_pedestal", type=mujoco.mjtGeom.mjGEOM_BOX,
                         size=[PEDESTAL_HALF, PEDESTAL_HALF, MOUNT_HEIGHT / 2],
                         pos=[0.0, 0.0, MOUNT_HEIGHT / 2], rgba=[0.35, 0.35, 0.38, 1])

    for finger in FINGER_BODIES:
        for g in s.body(finger).geoms:
            g.friction = FINGER_FRICTION
            g.condim = 4
            g.solref = CONTACT_SOLREF
            g.solimp = CONTACT_SOLIMP
    # piper_x.xml allows 10 N; finger 1's actuator drives both fingers through the equality.
    # With piper_x.xml's armature 0.01 a 25 g finger squeezing a stiff contact oscillates
    # (~0.4 m/s); 0.1, as on the Panda fingers, holds still.
    for j in FINGER_JOINTS:
        s.joint(j).actfrcrange = [-2 * GRIPPER_MAX_FORCE, 2 * GRIPPER_MAX_FORCE]
        s.joint(j).armature = 0.1
        s.joint(j).solref_limit = [0.004, 1.0]    # a slipped finger stops near the closed limit

    gb = s.body("gripper_base")
    gb.add_site(name="ft_site", pos=[0, 0, 0], size=[0.004, 0, 0], group=4)
    s.add_sensor(name="wrist_force", type=mujoco.mjtSensor.mjSENS_FORCE,
                 objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ft_site")
    s.add_sensor(name="wrist_torque", type=mujoco.mjtSensor.mjSENS_TORQUE,
                 objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ft_site")

    # Pads and touch sites are placed in the gripper_base frame, then expressed in each finger frame.
    robot = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    data = mujoco.MjData(robot)
    mujoco.mj_forward(robot, data)
    gb_id = robot.body("gripper_base").id
    R_gb, p_gb = data.xmat[gb_id].reshape(3, 3), data.xpos[gb_id]
    q_finger = abs(data.qpos[robot.joint(FINGER_JOINTS[0]).qposadr[0]])
    # sensor names follow tampanda.sensing.RobotSensors
    for touch, finger, side in zip(("left_touch", "right_touch"), FINGER_BODIES, (-1.0, 1.0)):
        fid = robot.body(finger).id
        R_f, p_f = data.xmat[fid].reshape(3, 3), data.xpos[fid]
        local_quat = np.zeros(4)
        mujoco.mju_mat2Quat(local_quat, (R_f.T @ R_gb).ravel())

        def local(p_in_gb):
            return list(R_f.T @ (p_gb + R_gb @ np.asarray(p_in_gb) - p_f))

        site = f"{touch}_site"
        s.body(finger).add_site(name=site, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.028, 0.006, 0.035],
                                pos=local([0.0, side * (q_finger + 0.002), 0.105]),
                                quat=list(local_quat), rgba=[0.2, 0.9, 0.2, 0.3], group=4)
        s.add_sensor(name=touch, type=mujoco.mjtSensor.mjSENS_TOUCH,
                     objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site)
        # The finger mesh is tapered; a flat pad (z = 0.105 .. 0.138, 0.5 mm proud of
        # the tip) keeps contact on the face instead of the fingertip edge.
        s.body(finger).add_geom(
            name=f"{finger}_pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.011, 0.001, 0.0165],
            pos=local([0.0, side * (q_finger + 0.0005), 0.1215]), quat=list(local_quat),
            mass=0.002, rgba=[0.15, 0.15, 0.15, 1], friction=FINGER_FRICTION,
            condim=4, solref=CONTACT_SOLREF, solimp=CONTACT_SOLIMP)

    cam_pos = [0.05, 0.0, 0.05]
    gb.add_camera(name="wrist_camera", pos=cam_pos, fovy=75.0,
                  quat=list(look_at_quat(cam_pos, [0.0, 0.0, 0.22], up=(1.0, 0.0, 0.0))))
    return s


def to_xml(spec: mujoco.MjSpec) -> str:
    # multiccd is an enable flag before MuJoCo 4 and on by default since; write it explicitly
    xml = spec.to_xml()
    if "multiccd" not in xml:
        xml, n = re.subn(r"<option([^>]*?)/>", r'<option\1>\n    <flag multiccd="enable"/>\n  </option>', xml, count=1)
        assert n == 1
    return xml


if __name__ == "__main__":
    BASE_XML.write_text(to_xml(build_spec()))
    mujoco.MjModel.from_xml_path(str(BASE_XML))
    print("wrote", BASE_XML)
