"""Interactive viewer of GraspGen grasps on a YCB object, with the arm frozen at each grasp.

Needs a running GraspGen server (see README_graspGen.md).

Usage::

    python examples/view_graspgen.py power_drill
    python examples/view_graspgen.py mug --seed 3

Keys: N / P next / previous reachable grasp, A toggles the other candidates.
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import benchmark_ycb_grasp as B

from tampanda.perception import MujocoCamera
from tampanda.planners.grasp_planner import filter_reachable
from tampanda.planners.graspgen_planner import HAND_TO_SITE_Z, GraspGenPlanner

# gripper wireframe in the hand frame (fingers along Y, approach along Z), relative to the attachment site
_P = lambda y, z: np.array([0.0, y, z - HAND_TO_SITE_Z])
SEGMENTS = [(_P(0, 0.0), _P(0, 0.058)), (_P(-0.04, 0.058), _P(0.04, 0.058)),
            (_P(-0.04, 0.058), _P(-0.04, 0.1126)), (_P(0.04, 0.058), _P(0.04, 0.1126))]


def add_gripper(scene, cand, rgba, width):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(cand.grasp_quat, dtype=float))
    R = R.reshape(3, 3)
    for a, b in SEGMENTS:
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.asarray(rgba, dtype=np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                             cand.grasp_pos + R @ a, cand.grasp_pos + R @ b)
        scene.ngeom += 1


def main():
    ap = argparse.ArgumentParser(description="View GraspGen grasps on a YCB object.")
    ap.add_argument("object", help="YCB object name, e.g. mustard_bottle")
    ap.add_argument("--seed", type=int, default=0, help="Random placement on the table")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=5556)
    args = ap.parse_args()

    env = B._build_scene([args.object], "frantik")
    B._patch_fast_step(env)
    # hide the mocap IK target box
    target = env.model.body("target").id
    env.model.geom_rgba[env.model.geom_bodyid == target, 3] = 0.0
    B._reset_robot(env)
    pos = B._place_object(env, args.object, np.random.default_rng(args.seed))

    camera = MujocoCamera(env, width=640, height=480)
    pts = camera.get_multi_camera_segmented_pointcloud(
        camera_names=B.CAMERAS, width=640, height=480, total_samples_per_object=2000,
        min_depth=0.10, max_depth=2.0)[args.object][0]

    gg = GraspGenPlanner(host=args.host, port=args.port, table_z=B.TABLE_Z,
                         approach_dist=0.12, lift_height=0.22)
    gg.check_server()
    cands = gg.generate_candidates(pts)
    reach = filter_reachable(cands, env.ik)
    print(f"{args.object}: {len(cands)} candidates after table filter, {len(reach)} reachable")
    if not reach:
        sys.exit("No reachable grasp; try another --seed.")

    state = {"i": 0, "all": True, "dirty": True}

    def key_callback(key):
        if key == ord("N"):
            state["i"] = (state["i"] + 1) % len(reach)
        elif key == ord("P"):
            state["i"] = (state["i"] - 1) % len(reach)
        elif key == ord("A"):
            state["all"] = not state["all"]
        state["dirty"] = True

    q_scene = env.data.qpos.copy()
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=key_callback) as viewer:
        frame = 0
        while viewer.is_running():
            if frame < 5:   # the viewer resets its camera on startup
                with viewer.lock():
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    viewer.cam.lookat[:] = pos
                    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.7, 135, -30
                frame += 1
            if state["dirty"]:
                c = reach[state["i"]]
                env.data.qpos[:] = q_scene
                env.data.qpos[:7] = env.ik.solve_all(c.grasp_pos, c.grasp_quat)[0]
                env.data.qpos[7:9] = 0.04
                mujoco.mj_forward(env.model, env.data)
                print(f"grasp {state['i'] + 1}/{len(reach)}  conf {c.score:.3f}  "
                      f"pos {np.round(c.grasp_pos, 3)}  quat(wxyz) {np.round(c.grasp_quat, 3)}")
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    if state["all"]:
                        for o in cands[:40]:
                            add_gripper(viewer.user_scn, o, (0.2, 0.6, 1.0, 0.5), 0.001)
                    add_gripper(viewer.user_scn, c, (1, 0, 0, 1), 0.003)
                state["dirty"] = False
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
