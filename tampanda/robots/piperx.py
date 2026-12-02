"""AgileX PiPER X (6-DOF) with the AgileX parallel gripper (base_piper_x.xml)."""

from pathlib import Path

import numpy as np

from tampanda.robots.spec import GripperGeometry, HandBoxes, RobotSpec, TabletopLayout

_ASSETS = Path(__file__).resolve().parents[1] / "environments" / "assets" / "agilex_piper_x"

PIPERX = RobotSpec(
    name="piperx",
    base_xml=_ASSETS / "base_piper_x.xml",
    arm_joints=tuple(f"joint{i}" for i in range(1, 7)),
    finger_joints=("gripper_joint1", "gripper_joint2"),
    arm_actuators=tuple(f"actuator{i}" for i in range(1, 7)),
    gripper_actuator="actuator7",
    home_q=np.array([0.0, 0.5, -0.5, 0.0, 0.0, 0.0]),   # arm folded, gripper forward
    finger_home=(0.05, -0.05),
    gripper_open_ctrl=0.05,        # ctrl = half the opening [m]
    gripper_close_ctrl=0.0,
    tcp_site="attachment_site",
    hand_body="gripper_base",
    bodies=("base_link", "link1", "link2", "link3", "link4", "link5", "link6",
            "flange_link", "gripper_base", "gripper_link1", "gripper_link2"),
    wrist_body="link6",
    gripper=GripperGeometry(
        max_opening=0.10,
        hand_to_tcp=0.120,
        contact_offset=0.005,      # pads span z = 0.115 .. 0.138 in gripper_base
        fingertip_below=0.018,
        palm_depth=0.060,
        max_force=50.0,            # AgileX gripper: rated 40 N, max 50 N
        hand_radius=0.045,
        # collision meshes and pads of base_piper_x.xml, fingers open
        hand=HandBoxes(pad_z=(0.105, 0.138), pad_half_x=0.011, finger_y=(0.050, 0.0765),
                       finger_z=(0.0615, 0.138), finger_half_x=0.028,
                       palm_half=(0.042, 0.082), palm_z=(0.0, 0.065)),
    ),
    # Base on a pedestal at table height.  Top-down grasps reach both finger
    # axes over x in [-0.2, 0.2], y in [0.15, 0.35]; the transport pose needs
    # the flipped FRONT orientation and fits 0.30 m above the table.
    layout=TabletopLayout(table_pos=(-0.4, 0.32), working_area=(0.3, 0.2), offset_y=0.03,
                          transport_height=0.30, transport_quat=(0.5, -0.5, 0.5, 0.5)),
    ik_solvers=("mink", "dls"),
    grasp_lift_height=0.10,        # joint 4 limits top-down reach above the table
    grasp_table_clearance=0.008,   # short fingers; IK and tracking errors are ~2 mm
    grasp_flip_fingers=True,       # joint 6 range is +-120 deg
    # grandparent links whose convex hulls overlap around the joint between them
    # (base/link2 and link4/flange at every posture, link4/link6 in 62 %)
    self_collision_ignore=frozenset({
        frozenset({"base_link", "link2"}),
        frozenset({"link4", "flange_link"}),
        frozenset({"link4", "link6"}),
    }),
)
