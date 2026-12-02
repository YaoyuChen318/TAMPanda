"""PiPER X demo: put three random YCB objects into a box, held by friction only.

Grasps come from segmented camera point clouds (AntipodalGraspPlanner); a failed
grasp is retried from the object's new pose.

Usage::

    python examples/ycb_box_demo.py out.mp4 [--seed 1] [--renderer classic]
    python examples/ycb_box_demo.py --ycb banana mug foam_brick      # no video
"""

import argparse
import itertools

import mujoco
import numpy as np

from tampanda import RRTStar
from tampanda.perception import MujocoCamera
from tampanda.planners import PickPlaceExecutor
from tampanda.planners.cartesian import plan_cartesian, tcp_quat
from tampanda.planners.grasp_planner import filter_reachable
from tampanda.planners.pointcloud_grasp_planner import AntipodalGraspPlanner
from tampanda.rendering import BACKENDS
from tampanda.scenes import ArmSceneBuilder, STORAGE_BOX_TEMPLATE, TABLE_SYMBOLIC_TEMPLATE
from tampanda.scenes.assets import YCBDownloader

# fit between the fingers and low enough to be carried over the box wall within the arm's top-down reach
POOL = ["banana", "foam_brick", "gelatin_box", "mug", "potted_meat_can", "tomato_soup_can"]
CAMERAS = ["top_camera", "cam_0", "cam_1", "cam_2", "cam_3"]     # all sides of the objects
TABLE_Z = 0.27
BOX = np.array([0.21, 0.24])
BOX_INNER = np.array([0.100, 0.120])          # half extents
BOX_FLOOR = TABLE_Z + 0.008
SLOTS = [(x, y) for x in (0.0, 0.05, -0.05) for y in (0.06, -0.06, 0.0, 0.1, -0.1)]
CARRY_HEIGHTS = [0.065, 0.085, 0.11]                 # object bottom above the box floor
READY_Q = np.array([1.05, 1.18, -0.98, 1.45, 0.0, 0.0])     # gripper down, between the objects and the box
REGION = ((-0.24, 0.04), (0.15, 0.36))
MIN_GAP = 0.02                                # between the bounding circles of objects


def build(names, renderer):
    b = ArmSceneBuilder("piperx")
    b.add_resource("table", TABLE_SYMBOLIC_TEMPLATE)
    b.add_resource("box", STORAGE_BOX_TEMPLATE)
    b.add_object("table", name="simple_table", pos=[*b.robot.layout.table_pos, 0.0], quat=[0, 0, 0, 1])
    b.add_object("box", name="box", pos=[*BOX, TABLE_Z])
    b.add_camera("top_camera", pos=[-0.10, 0.25, TABLE_Z + 0.9], fovy=50.0, xyaxes="1 0 0 0 1 0")
    for i in range(4):
        b.add_camera_orbit(f"cam_{i}", target=[-0.10, 0.25, TABLE_Z], distance=0.8, elevation=35, azimuth=45 + 90 * i)
    for i, name in enumerate(names):
        YCBDownloader().get(name)
        b.add_resource(f"ycb_{name}", {"type": "ycb", "name": name})
        b.add_object(f"ycb_{name}", name=name, pos=[100.0 + i, 0.0, 0.1])
    env = b.build_env(rate=200.0, ik_solver="dls", gripper_mode="force", grip_force=40.0, renderer=renderer)
    env.rate.sleep = lambda: None             # the video follows the simulated time
    return env


def scatter(env, names, rng):
    """Random non-overlapping upright poses on the table."""
    for _ in range(5000):
        circles, poses = [], []
        for name in names:
            lo, hi = env.get_object_aabb(name)
            yaw, centre = rng.uniform(0, 2 * np.pi), np.array([rng.uniform(*r) for r in REGION])
            c, s = np.cos(yaw), np.sin(yaw)
            origin = centre - np.array([[c, -s], [s, c]]) @ ((lo + hi) / 2)[:2]
            circles.append((centre, np.linalg.norm((hi - lo)[:2]) / 2))
            poses.append((np.array([*origin, TABLE_Z - lo[2] + 0.001]), np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])))
        clear = all(np.linalg.norm(p - q) > r + t + MIN_GAP
                    for i, (p, r) in enumerate(circles) for q, t in circles[:i])
        # the objects stay off the box
        if clear and all(p[0] + r < BOX[0] - BOX_INNER[0] - 0.02 for p, r in circles):
            for name, pose in zip(names, poses):
                env.set_object_pose(name, *pose)
            env.reset_velocities()
            env.forward()
            return
    raise RuntimeError("No free placement found for these objects")


def corners(env, name):
    lo, hi = env.get_object_aabb(name)
    return np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]]
                     for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def in_box(env, name):
    pos, R = env.data.body(name).xpos, env.data.body(name).xmat.reshape(3, 3)
    centre = pos + R @ corners(env, name).mean(axis=0)
    return bool(np.all(np.abs(centre[:2] - BOX) < BOX_INNER) and centre[2] < BOX_FLOOR + 0.12)


def on_floor(env, name):
    pos, R = env.data.body(name).xpos, env.data.body(name).xmat.reshape(3, 3)
    return in_box(env, name) and (pos + corners(env, name) @ R.T)[:, 2].min() < BOX_FLOOR + 0.02


class Demo:
    def __init__(self, env, seed):
        self.env = env
        self.planner = RRTStar(env)
        self.planner.max_iterations, self.planner.step_size, self.planner.goal_sample_rate = 3000, 0.15, 0.15
        self.grasps = AntipodalGraspPlanner(table_z=TABLE_Z, approach_dist=0.07,
                                            n_samples=400, max_candidates=80, seed=seed, robot=env.spec)
        self.executor = PickPlaceExecutor(env, self.planner, use_attachment=False)
        self.camera = MujocoCamera(env, 640, 480, renderer="classic")

    def start_ready(self):
        self.env.data.qpos[:self.env.ndof] = READY_Q
        self.env.data.ctrl[:self.env.ndof] = self.env._compensate_trajectory([READY_Q])[0]
        self.env.forward()

    def go_ready(self):
        path = self.planner.plan(self.env.data.qpos[:self.env.ndof].copy(), READY_Q)
        if path is None:
            return False
        self.env.execute_path(path, self.planner, step_size=0.01)
        self.env.wait_idle(settle_steps=80)
        return True

    def candidates(self, name):
        pts, views = [], []
        for cam in CAMERAS:
            clouds = self.camera.get_segmented_pointcloud(cam, 640, 480, num_samples=2000,
                                                          min_depth=0.10, max_depth=2.0)
            if name in clouds and len(clouds[name][0]):
                pts.append(clouds[name][0])
                views.append(np.tile(self.env.data.cam_xpos[self.env.model.camera(cam).id], (len(pts[-1]), 1)))
        if not pts:
            return []
        pts, views = np.vstack(pts), np.vstack(views)
        idx = np.random.permutation(len(pts))[:2000]
        found = self.grasps.generate_candidates(pts[idx], viewpoints=views[idx])
        found = filter_reachable(found, self.env.ik, max_candidates=20)
        # prefer grasps that can also be held over the box
        return [c for c in found if self.placeable(c, name)][:10]

    def placeable(self, cand, name):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, cand.grasp_quat)
        R, obj = R.reshape(3, 3), self.env.data.body(name)
        local = (corners(self.env, name) @ obj.xmat.reshape(3, 3).T + obj.xpos - cand.grasp_pos) @ R
        return next(self.poses(R, local, [CARRY_HEIGHTS[0]]), None) is not None

    def poses(self, R, local, heights):
        """Reachable TCP poses that hold the object inside the box outline, smallest wrist rotation first."""
        for height in heights:
            for yaw in sorted(np.arange(-4, 4) * np.pi / 4, key=abs):
                c, s = np.cos(yaw), np.sin(yaw)
                Rp = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, Rp.ravel())
                box = local @ Rp.T
                lo, hi = box.min(axis=0), box.max(axis=0)
                room = BOX_INNER - 0.004 - (hi - lo)[:2] / 2
                if np.any(room < 0):
                    continue
                for slot in SLOTS:
                    xy = BOX + np.clip(slot, -room, room) - (lo + hi)[:2] / 2
                    pos = np.array([*xy, BOX_FLOOR + height - lo[2]])
                    qs = self.env.ik.solve_all(pos, quat)
                    if len(qs):
                        yield pos, quat, lo[2], qs

    def pick(self, name):
        z = self.env.get_object_position(name)[2]
        cands = self.candidates(name)
        ok = self.executor.pick(name, None, None, None, candidates=cands)
        return ok and self.env.get_object_position(name)[2] > z + 0.04

    def place(self, name):
        """Carry the held object over the box and lower it as far as the walls and contents allow."""
        env, d = self.env, self.env.data
        R = d.site_xmat[env.tcp_site_id].reshape(3, 3).copy()
        obj = d.body(name)
        rel_pos = R.T @ (obj.xpos - d.site_xpos[env.tcp_site_id])
        rel_mat = R.T @ obj.xmat.reshape(3, 3)
        local = corners(env, name) @ rel_mat.T + rel_pos       # object box in the TCP frame
        env.remove_collision_exception(name)
        env.set_collision_held_body(name, rel_pos, rel_mat)
        try:
            tried = 0
            # spots where the object reaches the box floor first, then on top of the contents
            options = itertools.chain(
                (o for o in self.poses(R, local, CARRY_HEIGHTS[:1]) if self.fits(*o[:3])),
                self.poses(R, local, CARRY_HEIGHTS))
            for above, quat, bottom, qs in options:
                q = next((q for q in qs if env.is_collision_free(q)), None)
                if q is None:
                    continue
                path = self.planner.plan(d.qpos[:env.ndof].copy(), q, max_iterations=1500)
                tried += 1
                if path is None:
                    if tried == 8:
                        break
                    continue
                env.execute_path(path, self.planner, step_size=0.01)
                env.wait_idle(settle_steps=80)
                for height in (0.01, 0.03, 0.05):
                    low = above.copy()
                    low[2] = BOX_FLOOR + height - bottom
                    path = plan_cartesian(env, low, quat)
                    if path is not None and self.can_open(path[-1]):
                        env.execute_path(path, self.planner, step_size=0.003, smooth=False)
                        env.wait_idle(settle_steps=80)
                        break
                return True
            return False
        finally:
            env.clear_collision_held_body()

    def fits(self, above, quat, bottom):
        pos = np.array([*above[:2], BOX_FLOOR + 0.01 - bottom])
        return any(self.env.is_collision_free(q) and self.can_open(q) for q in self.env.ik.solve_all(pos, quat))

    def can_open(self, q):
        """The opened fingers clear the walls and the other objects at configuration ``q``."""
        d, adr = self.env.data, [self.env.model.joint(j).qposadr[0] for j in self.env.spec.finger_joints]
        saved = d.qpos[adr].copy()
        d.qpos[adr] = self.env.spec.finger_home
        free = self.env.is_collision_free(q)
        d.qpos[adr] = saved
        return free

    def release(self, name):
        env = self.env
        env.controller.stop()                  # still busy if the arm was blocked
        env.set_collision_exceptions([name, "box"])
        env.controller.open_gripper()
        self.executor._wait_gripper_open()
        tcp = env.data.site_xpos[env.tcp_site_id].copy()
        for dz in (0.10, 0.07, 0.04):
            path = plan_cartesian(env, tcp + [0, 0, dz], tcp_quat(env))
            if path is not None:
                env.execute_path(path, self.planner, step_size=0.01, smooth=False)
                env.wait_idle(settle_steps=80)
                break

    def store(self, name, attempts=3):
        for k in range(attempts):
            print(f"--- {name}, attempt {k + 1}")
            lifted = self.pick(name)
            if lifted and not self.place(name):
                print("  no placement found")
            self.release(name)
            self.env.rest(0.3)
            stored = in_box(self.env, name)
            if stored:
                self.env.clear_collision_exceptions()
                if self.env.is_collision_free(self.env.data.qpos[:self.env.ndof].copy()):
                    return True                # straight on to the next object
                self.env.set_collision_exceptions([name, "box"])
            self.go_ready()
            self.env.clear_collision_exceptions()
            if stored:
                return True
        return False


def view(t):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.03, 0.16, TABLE_Z + 0.10]
    cam.distance, cam.azimuth, cam.elevation = 1.05, 150 + 15 * np.cos(0.08 * t), -26
    return cam


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output", nargs="?", help="mp4 file (default: no video)")
    ap.add_argument("--renderer", choices=BACKENDS, default="filament")
    ap.add_argument("--ycb", nargs="+", help="objects (default: three random ones)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    names = args.ycb or [str(n) for n in rng.choice(POOL, 3, replace=False)]
    print("objects:", names)

    env = build(names, args.renderer)
    scatter(env, names, rng)
    demo = Demo(env, args.seed)
    demo.start_ready()
    rec = env.record(args.output, camera=view) if args.output else None
    env.rest(1.0)
    for name in names:
        demo.store(name)
    demo.go_ready()
    env.rest(1.5)
    if rec is not None:
        rec.close()
    stored = [n for n in names if in_box(env, n)]
    print(f"RESULT seed {args.seed}: {len(stored)}/{len(names)} in the box {names} "
          f"missing {sorted(set(names) - set(stored))}, {sum(on_floor(env, n) for n in names)} on the floor, t={env.data.time:.0f}s")


if __name__ == "__main__":
    main()
