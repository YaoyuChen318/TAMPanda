"""PiPER X demo: build a tower of three cubes, held by friction only, and record a video.

Usage::

    python examples/piperx_stack_demo.py out.mp4 [--renderer classic]
"""

import argparse

import mujoco
import numpy as np

from tampanda import GraspPlanner, RRTStar
from tampanda.planners import PickPlaceExecutor
from tampanda.rendering import BACKENDS
from tampanda.symbolic.domains.blocks import BlocksDomain, BlocksStateManager, make_blocks_builder

CUBE = 0.04
STARTS = {0: (-0.12, 0.06, 0.3), 1: (-0.11, -0.05, -0.2), 2: (0.02, -0.07, 0.1)}   # x, y, yaw
TOWER = np.array([0.10, 0.02])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", help="mp4 file")
    ap.add_argument("--renderer", choices=BACKENDS, default="filament")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    np.random.seed(args.seed)

    env = make_blocks_builder("piperx").build_env(rate=200.0, ik_solver="dls", gripper_mode="force",
                                                  grip_force=20.0, renderer=args.renderer)
    env.rate.sleep = lambda: None       # the video follows the simulated time
    planner = RRTStar(env)
    planner.max_iterations, planner.step_size, planner.goal_sample_rate = 3000, 0.2, 0.2

    layout = env.spec.layout
    domain = BlocksDomain(model=env.model, working_area=layout.working_area,
                          offset_x=layout.offset_x, offset_y=layout.offset_y,
                          table_body_name="simple_table", table_geom_name="simple_table_surface")
    bounds, table_z = domain.get_working_bounds(), domain.table_height
    centre = np.array([bounds["min_x"] + bounds["max_x"], bounds["min_y"] + bounds["max_y"]]) / 2.0

    state_manager = BlocksStateManager(domain, env)
    for i in range(16):
        state_manager._hide_block(i)
    for i, (x, y, yaw) in STARTS.items():
        env.set_object_pose(f"block_{i}", np.array([*(centre + [x, y]), table_z + CUBE / 2 + 0.001]),
                            np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
    env.reset_velocities()
    env.forward()

    executor = PickPlaceExecutor(env, planner, GraspPlanner(table_z=table_z, robot=env.spec),
                                 grasp_step_size=0.003, lift_step_size=0.003, place_step_size=0.003,
                                 use_attachment=False)

    def camera(t):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [centre[0], 0.6 * centre[1], table_z + 0.13]
        cam.distance, cam.azimuth, cam.elevation = 0.95, 150 + 20 * np.cos(0.12 * t), -20
        return cam

    with env.record(args.output, camera=camera) as rec:
        env.rest(1.0)
        for level, i in enumerate(STARTS):
            name = f"block_{i}"
            ok = executor.pick(name, env.get_object_position(name), np.full(3, CUBE / 2),
                               env.get_object_orientation(name))
            # the default 15 cm approach is above the top-down reach of the arm
            ok = ok and executor.place(
                name, np.array([*(centre + TOWER), table_z + CUBE * (level + 0.5)]),
                target_block_name=f"block_{i - 1}" if level else None, approach_height=0.06)
            if not ok:
                break
        env.rest(1.5)

    on = state_manager.ground_state()["on"]
    done = ok and ("block_1", "block_0") in on and ("block_2", "block_1") in on
    print(f"{'SUCCESS' if done else 'FAILED'}: {rec.n_frames} frames -> {args.output}")


if __name__ == "__main__":
    main()
