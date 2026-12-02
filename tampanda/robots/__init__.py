"""Robot descriptions (joint layout, home posture, gripper geometry)."""

from tampanda.robots.spec import GripperGeometry, HandBoxes, RobotSpec, TabletopLayout
from tampanda.robots.panda import PANDA
from tampanda.robots.piperx import PIPERX

ROBOTS = {spec.name: spec for spec in (PANDA, PIPERX)}


def get_robot(name: str) -> RobotSpec:
    try:
        return ROBOTS[name]
    except KeyError:
        raise ValueError(f"Unknown robot '{name}', expected one of {sorted(ROBOTS)}") from None


__all__ = ["GripperGeometry", "HandBoxes", "RobotSpec", "TabletopLayout", "PANDA", "PIPERX", "ROBOTS", "get_robot"]
