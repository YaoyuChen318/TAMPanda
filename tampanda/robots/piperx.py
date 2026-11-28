"""AgileX PiPER X (6-DOF) with the AgileX parallel gripper (base_piper_x.xml)."""

from pathlib import Path

import numpy as np

from tampanda.robots.spec import GripperGeometry, RobotSpec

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
    ),
    # grandparent links whose convex hulls overlap around the joint between them
    self_collision_ignore=frozenset({
        frozenset({"base_link", "link2"}),
        frozenset({"link4", "flange_link"}),
        frozenset({"link4", "link6"}),
    }),
)
