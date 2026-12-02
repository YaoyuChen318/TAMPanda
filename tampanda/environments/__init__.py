"""Environment implementations."""

from tampanda.environments.arm_env import ArmEnvironment
from tampanda.environments.franka_env import FrankaEnvironment
from tampanda.environments.piperx_env import PiperXEnvironment
from tampanda.environments.assets import (
    SCENE_DEFAULT,
    SCENE_SYMBOLIC,
    SCENE_BLOCKS,
    SCENE_MAMO,
    SCENE_TEST,
    SCENE_MJX,
    SCENE_PIPERX,
)



def environment_class(robot):
    """Environment class for a RobotSpec or robot name."""
    name = robot if isinstance(robot, str) else robot.name
    classes = {"panda": FrankaEnvironment, "piperx": PiperXEnvironment}
    if name not in classes:
        raise ValueError(f"No environment class for robot '{name}'")
    return classes[name]


__all__ = [
    "environment_class",
    "ArmEnvironment",
    "FrankaEnvironment",
    "PiperXEnvironment",
    "SCENE_DEFAULT",
    "SCENE_SYMBOLIC",
    "SCENE_BLOCKS",
    "SCENE_MAMO",
    "SCENE_TEST",
    "SCENE_MJX",
    "SCENE_PIPERX",
]
