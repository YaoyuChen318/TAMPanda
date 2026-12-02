"""Pick the ball and drop it into the bin (blocks-world scene).

Usage::

    mjpython examples/ball_to_bin.py --ik frantik
    mjpython examples/ball_to_bin.py --robot piperx
    python examples/ball_to_bin.py --robot piperx --headless
"""

import argparse
import time

import numpy as np

from tampanda import RRTStar, GraspPlanner
from tampanda.planners import PickPlaceExecutor
from tampanda.symbolic.domains.blocks import BlocksDomain, BlocksStateManager
from tampanda.symbolic.domains.blocks.env_builder import make_blocks_builder

BALL_RADIUS = 0.025
BIN_HEIGHT = 0.07        # outer wall height (bin.xml)
DROP_CLEARANCE = 0.02    # ball bottom above the rim when released


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robot", choices=["panda", "piperx"], default="panda")
    ap.add_argument("--ik", choices=["mink", "frantik", "dls"], default="mink",
                    help="frantik: Panda only; dls: PiPER X only")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    env = make_blocks_builder(args.robot).build_env(rate=200.0, ik_solver=args.ik)
    planner = RRTStar(env)
    planner.max_iterations, planner.step_size, planner.goal_sample_rate = 3000, 0.2, 0.2

    layout = env.spec.layout
    domain = BlocksDomain(
        model=env.model, working_area=layout.working_area, offset_x=layout.offset_x, offset_y=layout.offset_y,
        table_body_name="simple_table", table_geom_name="simple_table_surface",
    )
    state_manager = BlocksStateManager(domain, env)
    for i in range(16):
        state_manager._hide_block(i)

    bounds = domain.get_working_bounds()
    cx = (bounds["min_x"] + bounds["max_x"]) / 2.0
    cy = (bounds["min_y"] + bounds["max_y"]) / 2.0
    table_z = domain.table_height
    env.set_object_pose("ball_0", np.array([cx - 0.12, cy, table_z + BALL_RADIUS + 0.002]))
    env.set_object_pose("bin_0", np.array([cx + 0.12, cy, table_z + 0.001]))
    env.reset_velocities()
    env.forward()

    executor = PickPlaceExecutor(
        env, planner, GraspPlanner(table_z=table_z, robot=env.spec),
        grasp_step_size=0.003, lift_step_size=0.003, place_step_size=0.003,
        use_attachment=True,
    )

    if args.headless:
        env.rate.sleep = lambda: None
        run(env, executor)
        return
    with env.launch_viewer() as viewer:
        run(env, executor)
        print("Close the viewer to exit.")
        while viewer.is_running():
            env.step()
            time.sleep(0.01)


def run(env, executor):
    env.rest(2.0)
    ball = env.get_object_position("ball_0")
    print(f"\nPick ball at {np.round(ball, 3)}")
    if not executor.pick("ball_0", ball, np.full(3, BALL_RADIUS), np.array([1.0, 0, 0, 0])):
        print("Pick failed.")
        return False
    bin_pos = env.get_object_position("bin_0")
    release = np.array([bin_pos[0], bin_pos[1], bin_pos[2] + BIN_HEIGHT + DROP_CLEARANCE + BALL_RADIUS])
    print(f"Drop ball into bin at {np.round(bin_pos, 3)}")
    # PiPER X: joint 4 limits how high a top-down pose can go, so approach from closer
    approach = 0.15 if env.spec.name == "panda" else 0.05
    if not executor.place("ball_0", release, target_block_name="bin_0", approach_height=approach):
        print("Place failed.")
    env.rest(1.5)
    ball, bin_pos = env.get_object_position("ball_0"), env.get_object_position("bin_0")
    inside = np.all(np.abs(ball[:2] - bin_pos[:2]) < 0.05) and ball[2] < bin_pos[2] + BIN_HEIGHT
    print("SUCCESS: ball is in the bin" if inside else f"FAIL: ball at {np.round(ball, 3)}")
    return inside

if __name__ == "__main__":
    main()
