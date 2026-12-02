"""Franka Emika Panda with the Franka Hand (base_panda.xml)."""

from pathlib import Path

import numpy as np

from tampanda.robots.spec import GripperGeometry, HandBoxes, RobotSpec, TabletopLayout

_ASSETS = Path(__file__).resolve().parents[1] / "environments" / "assets" / "franka_emika_panda"

PANDA = RobotSpec(
    name="panda",
    base_xml=_ASSETS / "base_panda.xml",
    arm_joints=tuple(f"joint{i}" for i in range(1, 8)),
    finger_joints=("finger_joint1", "finger_joint2"),
    arm_actuators=tuple(f"actuator{i}" for i in range(1, 8)),
    gripper_actuator="actuator8",
    home_q=np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]),
    finger_home=(0.04, 0.04),
    gripper_open_ctrl=255.0,       # clamped to actuator8's ctrlrange 0 .. 0.04
    gripper_close_ctrl=-0.2,
    tcp_site="attachment_site",
    hand_body="hand",
    bodies=("link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7",
            "hand", "right_finger", "left_finger"),
    wrist_body="link7",
    gripper=GripperGeometry(
        max_opening=0.08,
        hand_to_tcp=0.09,
        contact_offset=0.0137,     # pad centre at z = 0.0584 + 0.04525 in the hand frame
        fingertip_below=0.0226,
        palm_depth=0.0337,         # hand_capsule bottom at z = 0.07
        max_force=70.0,            # Franka Hand continuous grasping force
        hand_radius=0.040,         # hand_capsule
        hand=HandBoxes(pad_z=(0.0954, 0.1119), pad_half_x=0.009, finger_y=(0.040, 0.062),
                       finger_z=(0.0584, 0.1126), finger_half_x=0.011,
                       palm_half=(0.040, 0.100), palm_z=(-0.010, 0.070)),
    ),
    layout=TabletopLayout(table_pos=(0.0, 0.4), working_area=(0.4, 0.4)),
    ik_solvers=("mink", "frantik"),
)
