"""Checks for the PiPER X MuJoCo model: load, self-collision, holding, gripper, TCP.

Usage: python tools/piper_x/verify_model.py tampanda/environments/assets/agilex_piper_x/scene.xml
"""
import sys, numpy as np, mujoco

m = mujoco.MjModel.from_xml_path(sys.argv[1])
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)
name = lambda t, i: mujoco.mj_id2name(m, t, i)
B = mujoco.mjtObj.mjOBJ_BODY

print(f"nq={m.nq} nu={m.nu} nbody={m.nbody} timestep={m.opt.timestep}")
print("contacts at home:", [(name(B, m.geom_bodyid[c.geom1]), name(B, m.geom_bodyid[c.geom2]), round(c.dist, 4)) for c in d.contact[:d.ncon]])

# self-collision over random configs
rng = np.random.default_rng(1)
pairs = {}
arm_ranges = m.jnt_range[:6]
for _ in range(2000):
    d.qpos[:6] = rng.uniform(arm_ranges[:, 0], arm_ranges[:, 1])
    mujoco.mj_forward(m, d)
    for c in d.contact[:d.ncon]:
        p = tuple(sorted((name(B, m.geom_bodyid[c.geom1]), name(B, m.geom_bodyid[c.geom2]))))
        pairs[p] = pairs.get(p, 0) + 1
print("self-contact pairs over 2000 random configs:", sorted(pairs.items(), key=lambda kv: -kv[1])[:12])

# hold home under gravity
mujoco.mj_resetDataKeyframe(m, d, 0)
for _ in range(int(2.0 / m.opt.timestep)):
    mujoco.mj_step(m, d)
err = d.qpos[:6] - m.key_qpos[0, :6]
print("hold home 2 s, joint error (rad):", err.round(4), " max", float(np.abs(err).max().round(4)))

# track a different target
target = np.array([0.6, 1.2, -1.0, 0.4, -0.5, 0.8])
d.ctrl[:6] = target
for _ in range(int(3.0 / m.opt.timestep)):
    mujoco.mj_step(m, d)
print("track target 3 s, joint error (rad):", (d.qpos[:6] - target).round(4))

# gripper
for c in (0.0, 0.05, 0.02):
    d.ctrl[6] = c
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    print(f"gripper ctrl={c}: finger1={d.qpos[6]:.4f} finger2={d.qpos[7]:.4f}")

# TCP site vs finger bodies
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
gb = mujoco.mj_name2id(m, B, "gripper_base")
R = d.xmat[gb].reshape(3, 3)
for b in ("gripper_link1", "gripper_link2"):
    bid = mujoco.mj_name2id(m, B, b)
    print(b, "pos in gripper_base frame:", (R.T @ (d.xpos[bid] - d.xpos[gb])).round(4))
# extent of finger geoms along gripper_base z (to place TCP between fingertips)
for b in ("gripper_link1",):
    bid = mujoco.mj_name2id(m, B, b)
    gid = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid][0]
    mid = m.geom_dataid[gid]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    Rg = d.geom_xmat[gid].reshape(3, 3)
    vw = (Rg @ v.T).T + d.geom_xpos[gid]
    vz = (R.T @ (vw - d.xpos[gb]).T).T
    print("finger1 mesh extent in gripper_base frame: min", vz.min(0).round(4), "max", vz.max(0).round(4))
print("attachment_site in gripper_base frame:", (R.T @ (d.site_xpos[sid] - d.xpos[gb])).round(4))
