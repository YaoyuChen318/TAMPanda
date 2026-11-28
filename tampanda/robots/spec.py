"""Robot descriptions: joint layout, home posture and gripper geometry per arm.

Planners, controllers and environments read robot-specific values from a
``RobotSpec`` instead of hard-coding the Panda's.  Arm joints must be the
first ``ndof`` qpos/ctrl entries of the scene (the robot XML is included
before any object).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class GripperGeometry:
    """Parallel gripper, in the hand frame (+Z approach, fingers along Y)."""

    max_opening: float       # [m] full stroke
    hand_to_tcp: float       # hand body origin -> TCP site along +Z
    contact_offset: float    # TCP -> finger pad centre along +Z
    fingertip_below: float   # TCP -> lowest finger point along +Z
    palm_depth: float        # finger pad centre -> palm face along -Z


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
    ik_solvers: Tuple[str, ...] = ("mink",)
    # robot body pairs whose collision meshes overlap at every posture
    self_collision_ignore: frozenset = field(default_factory=frozenset)

    @property
    def ndof(self) -> int:
        return len(self.arm_joints)

    @property
    def home_qpos(self) -> np.ndarray:
        """Arm and finger joints at home, i.e. ``qpos[:ndof + len(finger_joints)]``."""
        return np.concatenate([self.home_q, self.finger_home])
