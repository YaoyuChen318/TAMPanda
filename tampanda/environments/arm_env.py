"""Shared implementation of MuJoCo arm environments (collision checks, objects, execution)."""

import mujoco
try:
    import mujoco.viewer
except ImportError:
    pass
import numpy as np
from typing import Optional, List, Tuple

from tampanda.core.robot_arm_env import RobotArmEnvironment
from tampanda.ik.mink_ik import MinkIK
from tampanda.ik.frantik_ik import FrantikIK
from tampanda.controllers.gripper import ForceGripper
from tampanda.controllers.position_controller import PositionController, ControllerStatus
from tampanda.rendering import VideoRecorder
from tampanda.rendering.renderer import check_backend
from tampanda.utils.rate_limiter import RateLimiter


def _mat2quat(mat: np.ndarray) -> np.ndarray:
    """Convert a 3×3 rotation matrix to a quaternion [w, x, y, z] (Shepperd's method)."""
    trace = mat[0, 0] + mat[1, 1] + mat[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        return np.array([0.25 / s,
                         (mat[2, 1] - mat[1, 2]) * s,
                         (mat[0, 2] - mat[2, 0]) * s,
                         (mat[1, 0] - mat[0, 1]) * s])
    if mat[0, 0] > mat[1, 1] and mat[0, 0] > mat[2, 2]:
        s = 2.0 * np.sqrt(1.0 + mat[0, 0] - mat[1, 1] - mat[2, 2])
        return np.array([(mat[2, 1] - mat[1, 2]) / s, 0.25 * s,
                         (mat[0, 1] + mat[1, 0]) / s,
                         (mat[0, 2] + mat[2, 0]) / s])
    if mat[1, 1] > mat[2, 2]:
        s = 2.0 * np.sqrt(1.0 + mat[1, 1] - mat[0, 0] - mat[2, 2])
        return np.array([(mat[0, 2] - mat[2, 0]) / s,
                         (mat[0, 1] + mat[1, 0]) / s, 0.25 * s,
                         (mat[1, 2] + mat[2, 1]) / s])
    s = 2.0 * np.sqrt(1.0 + mat[2, 2] - mat[0, 0] - mat[1, 1])
    return np.array([(mat[1, 0] - mat[0, 1]) / s,
                     (mat[0, 2] + mat[2, 0]) / s,
                     (mat[1, 2] + mat[2, 1]) / s, 0.25 * s])


class ArmEnvironment(RobotArmEnvironment):
    """Arm + parallel gripper environment driven by a RobotSpec.

    Subclasses set ``spec`` and may override
    ``_configure_collision_geoms`` and ``_compensate_trajectory``.
    Robot-robot contacts are ignored unless ``check_self_collision`` is set.
    ``gripper_mode="force"`` closes the gripper with ``grip_force`` newtons per
    finger (ForceGripper) instead of the position servo.
    ``renderer`` ("classic" or "filament") draws camera RGB images and videos;
    the interactive viewer, depth and segmentation always use the classic one.
    """

    check_self_collision = False

    def __init__(self, path: str, rate: float = 200.0, collision_bodies: Optional[List[str]] = None,
                 ik_solver: str = "mink", gripper_mode: str = "position", grip_force: float = 20.0,
                 renderer: str = "classic"):
        self.renderer = check_backend(renderer)
        self.recorder = None
        self.model = mujoco.MjModel.from_xml_path(path)
        self.data = mujoco.MjData(self.model)
        self._bind_robot()
        self.ik = self._make_ik(ik_solver)
        self.controller = PositionController(
            self.model, self.data, ndof=self.ndof, gripper_ctrl=self.gripper_ctrl,
            gripper_open=self.spec.gripper_open_ctrl, gripper_close=self.spec.gripper_close_ctrl,
        )
        if gripper_mode not in ("position", "force"):
            raise ValueError(f"Unknown gripper_mode '{gripper_mode}', expected 'position' or 'force'")
        self.gripper = ForceGripper(self, force=grip_force) if gripper_mode == "force" else None
        self.controller.gripper = self.gripper
        
        # List of body names to check for collisions
        if collision_bodies is not None:
            self.collision_bodies = collision_bodies
        else:
            self.collision_bodies = list(self.spec.bodies)
        
        # Cache body IDs for fast collision checking (converted to set for O(1) lookup)
        self._collision_body_ids = set(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in self.collision_bodies
        )
        self._collision_exception_ids = set()

        self.collision_exceptions = []

        self._robot_body_ids = set(self.model.body(b).id for b in self.spec.bodies)
        # contacts closer than this to a robot geom count as collisions
        self.collision_clearance = 0.001
        self._configure_collision_geoms()

        n = self.ndof
        self.data.qpos[:len(self.home_qpos)] = self.home_qpos
        self.data.ctrl[:n] = self.spec.home_q
        self.data.ctrl[self.gripper_ctrl] = self.spec.gripper_open_ctrl
        self.ik.update_configuration(self.data.qpos)
        self.initial_ctrl = self.data.ctrl.copy()
        self.initial_qpos = self.data.qpos.copy()
        self.initial_qvel = self.data.qvel.copy()

        self.rate = RateLimiter(frequency=rate, warn=False)
        self.sim_time = 0.0
        self.viewer = None

        # Object attachment state (for kinematic gripper-object coupling)
        self._attached: Optional[dict] = None
        self._ee_site_id: int = self.tcp_site_id

        # Held-body collision state: positions a held object at the EE during
        # every is_collision_free call so RRT* sees it as part of the arm.
        # Separate from _attached (which drives step()); this only affects
        # collision queries and never writes back to step().
        self._collision_held_body: Optional[dict] = None

    def _make_ik(self, ik_solver: str):
        if ik_solver not in self.spec.ik_solvers:
            raise ValueError(f"Unknown ik_solver '{ik_solver}' for {self.spec.name}, "
                             f"expected one of {self.spec.ik_solvers}")
        if ik_solver == "frantik":
            return FrantikIK(self.model, self.data)
        return MinkIK(self.model, self.data, frame_name=self.spec.tcp_site)

    def _configure_collision_geoms(self):
        """Hook to adjust robot geom contact flags or margins after loading."""

    def get_model(self):
        return self.model
    
    def get_data(self):
        return self.data

    def get_ik(self):
        return self.ik
    
    def launch_viewer(self):
        self.sim_time = 0.0
        self.viewer = mujoco.viewer.launch_passive(
            model=self.model,
            data=self.data,
            show_left_ui=False,
            show_right_ui=False
        )
        mujoco.mjv_defaultFreeCamera(self.model, self.viewer.cam)
        mujoco.mj_forward(self.model, self.data)
        return self.viewer

    def record(self, path: str, **kwargs) -> VideoRecorder:
        """Record the simulation to an mp4 until the returned recorder is closed."""
        if self.recorder is not None:
            self.recorder.close()
        self.recorder = VideoRecorder(self, path, **kwargs)
        return self.recorder

    def reset(self):
        self.data.ctrl[:] = self.initial_ctrl
        self.data.qpos[:] = self.initial_qpos
        self.data.qvel[:] = self.initial_qvel
        self.ik.update_configuration(self.data.qpos)
        self.controller.stop()
        if self.gripper is not None:
            self.gripper.open()
        self._attached = None
        self.sim_time = 0.0

    def reset_arm_to_home(self):
        """Reset the arm and fingers to home (gripper open), leaving object poses unchanged.

        The servos are retargeted too; otherwise they pull the arm back to the last commanded pose.
        """
        self.data.qpos[:len(self.home_qpos)] = self.home_qpos
        self.data.qvel[:len(self.home_qpos)] = 0.0
        self.controller.stop()
        self.data.ctrl[:self.ndof] = self._compensate_trajectory([self.home_qpos[:self.ndof]])[0]
        if self.gripper is not None:
            self.gripper.open()
        else:
            self.data.ctrl[self.gripper_ctrl] = self.spec.gripper_open_ctrl
        self.ik.update_configuration(self.data.qpos)
        mujoco.mj_forward(self.model, self.data)

    def step(self):
        if self._attached is not None:
            self._apply_attachment()
        if self.gripper is not None:
            self.gripper.update()
        mujoco.mj_step(self.model, self.data)
        self.sim_time += self.rate.dt
        if self.viewer is not None:
            self.viewer.sync()
        if self.recorder is not None:
            self.recorder.update()
        self.rate.sleep()

    def rest(self, duration: float):
        steps = int(duration / self.rate.dt)
        for _ in range(steps):
            self.step()

    def add_collision_exception(self, body_name: str):
        if body_name not in self.collision_exceptions:
            self.collision_exceptions.append(body_name)
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if body_id >= 0:
                self._collision_exception_ids.add(body_id)

    def remove_collision_exception(self, body_name: str):
        if body_name in self.collision_exceptions:
            self.collision_exceptions.remove(body_name)
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if body_id >= 0:
                self._collision_exception_ids.discard(body_id)
    
    def clear_collision_exceptions(self):
        self.collision_exceptions = []
        self._collision_exception_ids = set()
    
    def set_collision_exceptions(self, body_names: list):
        """Set collision exceptions and update cached IDs."""
        self.collision_exceptions = list(body_names)
        self._collision_exception_ids = set()
        for name in body_names:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id >= 0:
                self._collision_exception_ids.add(body_id)

    def check_collisions(self, model=None, data=None) -> bool:
        """Check the contacts of ``data`` (default: the simulation) for robot collisions."""
        model = self.model if model is None else model
        data = self.data if data is None else data
        if data.ncon == 0:
            return True
            
        for i in range(data.ncon):
            contact = data.contact[i]
            body1 = model.geom_bodyid[contact.geom1]
            body2 = model.geom_bodyid[contact.geom2]

            # Skip if either body is in exceptions (O(1) set lookup)
            if body1 in self._collision_exception_ids or body2 in self._collision_exception_ids:
                continue
            
            # Check if collision involves robot and environment
            b1_is_robot = body1 in self._collision_body_ids
            b2_is_robot = body2 in self._collision_body_ids
            
            if b1_is_robot and b2_is_robot:
                # the held body touching the gripper is not a collision
                if (self.check_self_collision and contact.dist < 0
                        and body1 in self._robot_body_ids and body2 in self._robot_body_ids):
                    return False
                continue
            if not b1_is_robot and not b2_is_robot:
                continue

            if contact.dist < self.collision_clearance:
                return False
                
        return True

    def is_collision_free(self, configuration: np.ndarray) -> bool:
        qpos_save = self.data.qpos.copy()
        qvel_save = self.data.qvel.copy()

        self.data.qpos[:self.ndof] = configuration
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        if self._collision_held_body is not None:
            self._apply_collision_held_body()
            mujoco.mj_forward(self.model, self.data)

        collision_free = self.check_collisions()

        self.data.qpos[:] = qpos_save
        self.data.qvel[:] = qvel_save
        mujoco.mj_forward(self.model, self.data)

        return collision_free

    def is_collision_free_no_restore(self, configuration: np.ndarray) -> bool:
        """Check collision without saving/restoring state. Faster for batch checks."""
        self.data.qpos[:self.ndof] = configuration
        self.data.qvel[:self.ndof] = 0.0
        mujoco.mj_forward(self.model, self.data)
        if self._collision_held_body is not None:
            self._apply_collision_held_body()
            mujoco.mj_forward(self.model, self.data)
        return self.check_collisions()
    
    def is_path_collision_free(self, config1: np.ndarray, config2: np.ndarray, steps: int = 5) -> bool:
        """Check if path between two configs is collision-free. Optimized batch version."""
        qpos_save = self.data.qpos.copy()
        qvel_save = self.data.qvel.copy()
        
        result = True
        for i in range(steps + 1):
            alpha = i / steps
            config = (1 - alpha) * config1 + alpha * config2
            if not self.is_collision_free_no_restore(config):
                result = False
                break
        
        # Restore state once at the end
        self.data.qpos[:] = qpos_save
        self.data.qvel[:] = qvel_save
        mujoco.mj_forward(self.model, self.data)
        
        return result

    def get_object_half_size(self, body_name: str) -> np.ndarray:
        """Return half-extents [hx, hy, hz] for a named body.

        For primitive geoms (box, cylinder, capsule, sphere) the first geom's
        analytic size is returned.  For mesh geoms the AABB is computed from
        mesh vertices.  Visual-only geoms (contype=0, conaffinity=0) are
        skipped so that mesh objects with detailed visual meshes (e.g. YCB
        objects) are measured from their collision geometry, not the visual one.
        All collision mesh AABBs for the body are unioned before returning.
        """
        body_id = self.get_object_id(body_name)

        # First pass: primitives and collision meshes (skip visual-only geoms).
        mesh_aabb_min = None
        mesh_aabb_max = None
        for geom_id in range(self.model.ngeom):
            if self.model.geom_bodyid[geom_id] != body_id:
                continue
            # Skip purely visual geoms (no collision contribution).
            if (self.model.geom_contype[geom_id] == 0 and
                    self.model.geom_conaffinity[geom_id] == 0):
                continue
            # int(): MuJoCo 4 enums do not compare equal to numpy ints inside `in`
            gtype = int(self.model.geom_type[geom_id])
            size  = self.model.geom_size[geom_id]
            if gtype == mujoco.mjtGeom.mjGEOM_BOX:
                return size[:3].copy()
            elif gtype in (mujoco.mjtGeom.mjGEOM_CYLINDER,
                           mujoco.mjtGeom.mjGEOM_CAPSULE):
                return np.array([size[0], size[0], size[1]])
            elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
                return np.array([size[0], size[0], size[0]])
            elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
                verts = self._mesh_verts_in_body(geom_id)
                lo, hi = verts.min(axis=0), verts.max(axis=0)
                mesh_aabb_min = lo if mesh_aabb_min is None else np.minimum(mesh_aabb_min, lo)
                mesh_aabb_max = hi if mesh_aabb_max is None else np.maximum(mesh_aabb_max, hi)

        if mesh_aabb_min is not None:
            return ((mesh_aabb_max - mesh_aabb_min) / 2.0).astype(float)

        # Fallback: accept visual-only geoms (e.g. display objects with no collision).
        for geom_id in range(self.model.ngeom):
            if self.model.geom_bodyid[geom_id] != body_id:
                continue
            gtype = self.model.geom_type[geom_id]
            size  = self.model.geom_size[geom_id]
            if gtype == mujoco.mjtGeom.mjGEOM_MESH:
                verts = self._mesh_verts_in_body(geom_id)
                return ((verts.max(axis=0) - verts.min(axis=0)) / 2.0).astype(float)

        raise ValueError(f"No geom found for body '{body_name}'")

    def _mesh_verts_in_body(self, geom_id: int) -> np.ndarray:
        """Mesh vertices in the body frame (MuJoCo stores them recentred, offset by geom_pos/quat)."""
        m = self.model
        mesh_id = m.geom_dataid[geom_id]
        verts = m.mesh_vert[m.mesh_vertadr[mesh_id]: m.mesh_vertadr[mesh_id] + m.mesh_vertnum[mesh_id]]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[geom_id])
        return verts @ R.reshape(3, 3).T + m.geom_pos[geom_id]

    def get_object_aabb(self, body_name: str):
        """(lo, hi) corners of the body's collision geometry in its own frame."""
        body_id = self.get_object_id(body_name)
        m, pts = self.model, []
        for g in np.flatnonzero(m.geom_bodyid == body_id):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH:
                pts.append(self._mesh_verts_in_body(g))
            else:
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, m.geom_quat[g])
                ext = np.abs(R.reshape(3, 3)) @ m.geom_aabb[g, 3:]
                pts.append(m.geom_pos[g] + np.array([-ext, ext]))
        if not pts:
            raise ValueError(f"No collision geom found for body '{body_name}'")
        pts = np.vstack(pts)
        return pts.min(axis=0), pts.max(axis=0)

    def set_object_pose(self, body_name: str, pos: np.ndarray, quat: np.ndarray = None):
        """
        Set pose of a free body in the scene.
        
        Args:
            body_name: Name of the body
            pos: Position [x, y, z]
            quat: Quaternion [w, x, y, z], defaults to identity
        """
        if quat is None:
            quat = np.array([1, 0, 0, 0])
        
        joint_name = f"{body_name}_freejoint"
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        
        if joint_id >= 0:
            joint_qposadr = self.model.jnt_qposadr[joint_id]
            self.data.qpos[joint_qposadr:joint_qposadr+3] = pos
            self.data.qpos[joint_qposadr+3:joint_qposadr+7] = quat
            self.data.qvel[self.model.jnt_dofadr[joint_id]:self.model.jnt_dofadr[joint_id]+6] = 0
    
    def get_object_pose(self, body_name: str) -> tuple:
        """
        Get pose of a body in the scene.
        
        Args:
            body_name: Name of the body
            
        Returns:
            Tuple of (position, quaternion) or (None, None) if not found
        """
        joint_name = f"{body_name}_freejoint"
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        
        if joint_id >= 0:
            joint_qposadr = self.model.jnt_qposadr[joint_id]
            pos = self.data.qpos[joint_qposadr:joint_qposadr+3].copy()
            quat = self.data.qpos[joint_qposadr+3:joint_qposadr+7].copy()
            return pos, quat
        
        return None, None
    
    def reset_velocities(self):
        """Zero out all velocities in the scene."""
        self.data.qvel[:] = 0
    
    def execute_path(self, path, planner, step_size: float = 0.05, smooth: bool = True):
        """Smooth, interpolate, and execute a planned path with gravity compensation.

        Every waypoint is gravity-compensated so that ctrl never drops between
        trajectory segments (which would cause the arm to sag).  The compensation
        is computed in a single save/restore cycle (O(n) mj_forward calls but no
        repeated state save/restore overhead).

        Args:
            path: List of joint configurations from the planner.
            planner: The RRTStar instance (used for smoothing).
            step_size: Interpolation step size in joint space (radians).
            smooth: False keeps the waypoints, e.g. of a Cartesian straight line.
        """
        smoothed = planner.smooth_path(path) if smooth else path
        waypoints = self.controller.interpolate_linear_path(smoothed, step_size=step_size)
        traj = self._compensate_trajectory(waypoints)
        # Pass uncompensated waypoints separately so the advance condition
        # checks |wp - qpos| < delta rather than |ctrl_ref - qpos| < delta.
        # This makes the advance delta-independent of gravity magnitude.
        self.controller.follow_trajectory(traj, waypoints=waypoints)

    def wait_idle(self, max_steps: int = 5000, settle_steps: int = 200) -> bool:
        """Block until the controller reaches IDLE, then run extra settling steps.

        Each step advances both the controller and the physics simulation.
        Returns True if IDLE was reached within max_steps, False on timeout.
        """
        for _ in range(max_steps):
            self.controller.step()
            self.step()
            if self.controller.get_status() == ControllerStatus.IDLE:
                for _ in range(settle_steps):
                    self.step()
                return True
        self.step()  # one last step so the caller is not stuck
        return False

    def attach_object_to_ee(self, body_name: str):
        """Kinematically attach a free body to the end-effector.

        On every subsequent call to step(), the body is teleported to maintain
        its pose relative to the EE site at the moment of attachment.  This
        prevents slip during lifting without requiring a MuJoCo equality
        constraint defined in the XML.

        Call detach_object() before opening the gripper.
        """
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"Body '{body_name}' not found in model")

        joint_name = f"{body_name}_freejoint"
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Free joint '{joint_name}' not found in model")

        mujoco.mj_forward(self.model, self.data)
        ee_pos = self.data.site_xpos[self._ee_site_id].copy()
        ee_mat = self.data.site_xmat[self._ee_site_id].reshape(3, 3).copy()

        obj_pos = self.data.xpos[body_id].copy()
        obj_mat = self.data.xmat[body_id].reshape(3, 3).copy()

        # Relative pose in EE frame
        rel_pos = ee_mat.T @ (obj_pos - ee_pos)
        rel_mat = ee_mat.T @ obj_mat

        self._attached = {
            "body_name": body_name,
            "joint_id":  joint_id,
            "qadr":      self.model.jnt_qposadr[joint_id],
            "vadr":      self.model.jnt_dofadr[joint_id],
            "rel_pos":   rel_pos,
            "rel_mat":   rel_mat,
        }
        # Automatically register for collision-aware planning so that
        # is_collision_free correctly moves the held body with the arm and
        # treats it as robot geometry (gripper contacts ignored, environment
        # contacts detected).
        self.set_collision_held_body(body_name, rel_pos, rel_mat)

    def detach_object(self):
        """Remove the kinematic attachment set by attach_object_to_ee()."""
        self._attached = None
        self.clear_collision_held_body()

    def set_collision_held_body(self, body_name: str,
                                rel_pos: np.ndarray, rel_mat: np.ndarray):
        """Register a held body for collision-checking purposes.

        Called automatically by ``attach_object_to_ee``; override only when
        you need a different relative offset.

        During every ``is_collision_free`` call the body is teleported to
        ``ee_pos + R_ee @ rel_pos`` so that RRT* sees the carried object at
        the correct position for each candidate arm configuration and can
        detect arm-link vs environment contacts accurately.

        Two things happen:
        1. During every ``is_collision_free`` call the body is teleported to
           ``ee_pos + R_ee @ rel_pos`` so RRT* sees the carried object at the
           correct position for each candidate arm configuration.
        2. The body is added to ``_collision_body_ids`` (treated as robot
           geometry).  This means:
           - held-body vs gripper contacts → "self-collision" → skipped ✓
           - held-body vs table objects / other cylinders → flagged ✓

        Note: at the put approach config the cylinder bottom is 2 mm above the
        table surface (by construction of ``cyl_z``), so no false table contact
        is generated there.

        Args:
            body_name: Free body whose freejoint will be repositioned.
            rel_pos:   Object-centre position in EE frame (e.g. [0,0,offset]).
            rel_mat:   Object orientation relative to EE frame (3×3 rotation).
        """
        joint_name = f"{body_name}_freejoint"
        joint_id   = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Free joint '{joint_name}' not found")
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        self._collision_held_body = {
            "body_id": body_id,
            "qadr":    self.model.jnt_qposadr[joint_id],
            "rel_pos": rel_pos.copy(),
            "rel_mat": rel_mat.copy(),
        }
        if body_id >= 0:
            self._collision_body_ids.add(body_id)

    def clear_collision_held_body(self):
        """Remove the held-body collision registration."""
        if self._collision_held_body is not None:
            body_id = self._collision_held_body.get("body_id", -1)
            if body_id >= 0:
                self._collision_body_ids.discard(body_id)
            self._collision_held_body = None

    def _apply_collision_held_body(self, data=None):
        """Teleport the held body to the current EE pose (call after mj_forward)."""
        h = self._collision_held_body
        if h is None:
            return
        data = self.data if data is None else data
        ee_pos = data.site_xpos[self._ee_site_id]
        ee_mat = data.site_xmat[self._ee_site_id].reshape(3, 3)
        new_pos  = ee_pos + ee_mat @ h["rel_pos"]
        new_mat  = ee_mat @ h["rel_mat"]
        new_quat = _mat2quat(new_mat)
        qadr = h["qadr"]
        data.qpos[qadr:qadr + 3] = new_pos
        data.qpos[qadr + 3:qadr + 7] = new_quat

    def _apply_attachment(self):
        """Update the attached body's pose to track the EE. Called inside step()."""
        a = self._attached
        ee_pos = self.data.site_xpos[self._ee_site_id]
        ee_mat = self.data.site_xmat[self._ee_site_id].reshape(3, 3)

        new_pos  = ee_pos + ee_mat @ a["rel_pos"]
        new_mat  = ee_mat @ a["rel_mat"]
        new_quat = _mat2quat(new_mat)

        qadr = a["qadr"]
        self.data.qpos[qadr:qadr + 3] = new_pos
        self.data.qpos[qadr + 3:qadr + 7] = new_quat
        vadr = a["vadr"]
        self.data.qvel[vadr:vadr + 6] = 0.0

    def _compensate_trajectory(self, traj: list) -> list:
        """Ctrl targets for joint waypoints; identity unless the servos sag under gravity."""
        return [np.asarray(wp, dtype=float).copy() for wp in traj]

    def move_to_compensated(self, goal_q: np.ndarray, step_size: float = 0.01):
        """Interpolate from current qpos to goal_q with per-waypoint gravity compensation.

        IK-friendly equivalent of execute_path: produces a dense trajectory where
        every waypoint is individually compensated, so the arm never sags mid-move.
        The uncompensated waypoints are stored separately in the controller so the
        advance condition is delta-independent of gravity magnitude.

        Args:
            goal_q: Target arm joint configuration.
            step_size: Interpolation step size in joint space (radians).
        """
        start = self.data.qpos[:self.ndof].copy()
        waypoints = self.controller.interpolate_linear_points(start, goal_q, step_size)
        traj = self._compensate_trajectory(waypoints)
        self.controller.follow_trajectory(traj, waypoints=waypoints)

    @classmethod
    def from_scene(cls, builder, rate: float = 200.0,
                   collision_bodies: Optional[List[str]] = None, **kwargs) -> "ArmEnvironment":
        """Build and load an environment from a SceneBuilder.

        Convenience wrapper around ``builder.build_env()`` that loads the
        scene with this environment class.

        Args:
            builder:          A configured SceneBuilder instance.
            rate:             Simulation rate in Hz.
            collision_bodies: Robot body names for collision checking.
        """
        return builder.build_env(env_class=cls, rate=rate, collision_bodies=collision_bodies, **kwargs)

    def close(self):
        """Close the environment and release resources."""
        if self.recorder is not None:
            self.recorder.close()
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
