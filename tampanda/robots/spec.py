"""Robot descriptions: joint layout, home posture and gripper geometry per arm.

Planners, controllers and environments read robot-specific values from a
``RobotSpec`` instead of hard-coding the Panda's.  Arm joints must be the
first ``ndof`` qpos/ctrl entries of the scene (the robot XML is included
before any object).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class HandBoxes:
    """Boxes bounding the open hand, in the hand frame (AntipodalGraspPlanner collision model)."""

    pad_z: Tuple[float, float]       # finger pad extent along the approach axis
    pad_half_x: float
    finger_y: Tuple[float, float]    # |y| extent of one open finger (inner face, outer side)
    finger_z: Tuple[float, float]
    finger_half_x: float
    palm_half: Tuple[float, float]   # x, y half extents of the palm
    palm_z: Tuple[float, float]


@dataclass(frozen=True)
class GripperGeometry:
    """Parallel gripper, in the hand frame (+Z approach, fingers along Y)."""

    max_opening: float       # [m] full stroke
    hand_to_tcp: float       # hand body origin -> TCP site along +Z
    contact_offset: float    # TCP -> finger pad centre along +Z
    fingertip_below: float   # TCP -> lowest finger point along +Z
    palm_depth: float        # finger pad centre -> palm face along -Z
    max_force: float         # [N] per finger, used by the force-controlled gripper
    hand_radius: float       # hand half thickness across the fingers, for table clearance
    hand: HandBoxes


@dataclass(frozen=True)
class TabletopLayout:
    """Where the blocks / tabletop domains put the table and their working area for this robot.

    The table is ``table_symbolic.xml`` (top at z = 0.27), rotated 180 deg about z;
    the domains place the working area at the table centre in x and against
    its robot-facing edge in y, shifted by the offsets.
    """

    table_pos: Tuple[float, float]        # table body (x, y)
    working_area: Tuple[float, float]     # (width_x, width_y) [m]
    offset_x: float = 0.0
    offset_y: float = 0.0
    transport_height: float = 0.35        # TCP above the table while carrying (tabletop domain)
    transport_quat: Tuple[float, ...] = (-0.5, 0.5, 0.5, 0.5)   # FRONT: approach +y, fingers along x


@dataclass(frozen=True, eq=False)
class RobotSpec:
    name: str
    base_xml: Path
    arm_joints: Tuple[str, ...]
    finger_joints: Tuple[str, ...]
    arm_actuators: Tuple[str, ...]
    gripper_actuator: str
    home_q: np.ndarray                 # arm joints
    finger_home: Tuple[float, ...]     # finger joints at home (open)
    gripper_open_ctrl: float
    gripper_close_ctrl: float
    tcp_site: str
    hand_body: str
    bodies: Tuple[str, ...]            # all robot bodies, for collision checks and segmentation
    wrist_body: str                    # last arm link before the hand
    gripper: GripperGeometry
    layout: TabletopLayout
    ik_solvers: Tuple[str, ...] = ("mink",)
    grasp_lift_height: float = 0.20       # default lift after a grasp
    grasp_table_clearance: float = 0.025  # fingertips above the table, covers IK + tracking error
    # MuJoCo <option> overrides for the blocks / tabletop domain scenes
    scene_options: Dict[str, str] = field(default_factory=dict)
    # also try each grasp with the fingers swapped (rotated 180 deg about the
    # approach axis): needed when the last joint cannot turn half a revolution
    grasp_flip_fingers: bool = False
    # robot body pairs whose collision hulls overlap; excluded from contacts in the base XML
    self_collision_ignore: frozenset = field(default_factory=frozenset)

    @property
    def ndof(self) -> int:
        return len(self.arm_joints)

    @property
    def home_qpos(self) -> np.ndarray:
        """Arm and finger joints at home, i.e. ``qpos[:ndof + len(finger_joints)]``."""
        return np.concatenate([self.home_q, self.finger_home])
