![TAMPanda](assets/TAMPanda_banner.svg)

[![License](https://img.shields.io/badge/license-MIT-bf5fcf?style=flat-square&labelColor=0d0d12)](LICENSE)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-bf5fcf?style=flat-square&labelColor=0d0d12)](pyproject.toml)
[![MuJoCo](https://img.shields.io/badge/mujoco-3.x-7eecdf?style=flat-square&labelColor=0d0d12)](https://mujoco.org)

**TAMPanda** is a MuJoCo-based task and motion planning library developed at the Chair of Machine Learning and Reasoning (i6) at RWTH Aachen University. It combines IK, RRT\* motion planning, and PDDL symbolic planning — primarily for the Franka Emika Panda — along with A\* navigation for mobile robots, a programmatic scene builder, and remote asset support. In other words, just another MuJoCo wrapper.

## Features

**Simulation & Control** — MuJoCo environments for the Franka Panda, the AgileX PiPER X and a differential-drive mobile robot; collision detection, gravity compensation, position-based trajectory controller, optional force-controlled gripper (`gripper_mode="force"`)

**Planning** — IK via [MINK](https://github.com/kevinzakka/mink) (default), a built-in analytical Franka solver (`ik_solver="frantik"`) or damped least squares (`ik_solver="dls"`, PiPER X); RRT\* with path smoothing; geometry-aware grasp candidate ranking; A\* navigation with occupancy-grid obstacle inflation

**Manipulation** — `PickPlaceExecutor` for end-to-end pick-and-place with multi-candidate retry and kinematic object attachment; grasp candidates for unseen objects from segmented point clouds: `PointCloudGraspPlanner` (PCA box), `AntipodalGraspPlanner` (6-DOF, Ferrari-Canny ranking) and `GraspGenPlanner` (learned, remote GPU server)

**Symbolic Planning** — grid-based tabletop and blocks-world PDDL domains; `ActionFeasibilityChecker` validates symbolic actions against the continuous planner; parallel dataset generation with BFS and optional W&B logging

**Scene & Assets** — `SceneBuilder` assembles scenes from reusable MJCF templates at runtime with hot-reload; `YCBDownloader` / `GSODownloader` fetch ~80 YCB objects and ~1 030 Google Scanned Objects on demand; `MujocoCamera` for RGB, depth, segmentation, and pointcloud rendering

## Setup

```bash
pip install -e .
```

Dependencies: `mujoco>=3.0.0`, `mink>=0.0.1`, `numpy`, `loop-rate-limiters`, `matplotlib`, `opencv-python`

> **macOS:** The MuJoCo passive viewer requires `mjpython` instead of `python`. Headless scripts run fine with standard `python`.

## Quick Start

### Build a scene

```python
from tampanda import ArmSceneBuilder
from tampanda.scenes import TABLE_SYMBOLIC_TEMPLATE, CYLINDER_THIN_TEMPLATE

builder = ArmSceneBuilder()
builder.add_resource("table",    TABLE_SYMBOLIC_TEMPLATE)
builder.add_resource("cylinder", CYLINDER_THIN_TEMPLATE)
builder.add_resource("can",      {"type": "ycb", "name": "master_chef_can"})
builder.add_object("table",    pos=[0.45,  0.00, 0.00])
builder.add_object("cylinder", pos=[0.40,  0.10, 0.36], rgba=[0.8, 0.3, 0.2, 1.0])
builder.add_object("can",      pos=[0.50, -0.10, 0.33])

env = builder.build_env(rate=200.0)
with env.launch_viewer() as viewer:
    while viewer.is_running():
        env.step()
```

### Pick and place

```python
from tampanda import ArmSceneBuilder, RRTStar, GraspPlanner, PickPlaceExecutor
from tampanda.scenes import TABLE_SYMBOLIC_TEMPLATE, BLOCK_SMALL_TEMPLATE
import numpy as np

builder = ArmSceneBuilder()
builder.add_resource("table", TABLE_SYMBOLIC_TEMPLATE)
builder.add_resource("block", BLOCK_SMALL_TEMPLATE)
builder.add_object("table", pos=[0.75, 0.80, 0.00])
builder.add_object("block", pos=[0.45, 0.40, 0.31], rgba=[0.2, 0.5, 0.9, 1.0], name="block_0")

env      = builder.build_env(rate=200.0)
planner  = RRTStar(env)
executor = PickPlaceExecutor(env, planner, GraspPlanner(table_z=0.27))

with env.launch_viewer() as viewer:
    env.rest(2.0)
    ok = executor.pick("block_0",
                       env.get_object_position("block_0"),
                       env.get_object_half_size("block_0"),
                       env.get_object_orientation("block_0"))
    if ok:
        executor.place("block_0", np.array([0.50, 0.25, 0.31]))
    while viewer.is_running():
        env.step()
```

For interactive walkthroughs see [`notebooks/franka_getting_started.ipynb`](notebooks/franka_getting_started.ipynb) and [`notebooks/mobile_getting_started.ipynb`](notebooks/mobile_getting_started.ipynb).

### Choosing the robot

Robot-specific values (joints, home posture, gripper size, table layout) live in `tampanda/robots/` as a `RobotSpec`. Scene builders, grasp planners and the arm benchmarks take the robot as an argument:

```python
from tampanda import ArmSceneBuilder, GraspPlanner
from tampanda.symbolic.domains.blocks.env_builder import make_blocks_builder

env = make_blocks_builder("piperx").build_env(ik_solver="dls")   # PiperXEnvironment
grasps = GraspPlanner(table_z=0.27, robot=env.spec)
```

The PiPER X stands on a pedestal at table height (z = 0.27); its model and the scripts that generate it are in `tampanda/environments/assets/agilex_piper_x/` and `tools/piper_x/`. Most arm examples and benchmarks accept `--robot piperx`. The tabletop domain relies on horizontal FRONT grasps, which the PiPER X reaches only far from its base, so it is mainly useful with the Panda.

### Rendering and videos

Camera images and videos can be drawn with MuJoCo's Filament renderer (needs `mujoco>=4.0` and Python 3.12). The interactive viewer, depth and segmentation always use the classic renderer.

```python
env = builder.build_env(rate=200.0, renderer="filament")   # default: "classic"
with env.record("out.mp4", width=1920, height=1080, fps=30):
    executor.pick("block_0", ...)
```

## Examples

All examples are in `examples/`. On macOS, use `mjpython` for anything that opens a viewer.

**Arm — control and grasping**
- `basic_ik.py` — IK to a target pose, held in viewer
- `basic_rrt.py` — RRT\* between two joint configurations
- `grasping_ik_planner.py`, `grasping_rrt_planner.py` — geometry-aware grasping with ranked candidates
- `blocks_world_rrt.py` — pick two cubes onto a platform with `PickPlaceExecutor`
- `ball_to_bin.py` — pick a ball and drop it into a bin (`--robot piperx`)

**Arm — symbolic planning (TAMP)**

The tabletop domain connects PDDL task planning to the continuous planner: symbolic actions (pick, put) are validated with IK + RRT\* before being committed to the plan. `demo_pick_put.py` runs the full loop end-to-end.

- `symbolic.py` — grid-based PDDL planning in viewer
- `tabletop_interactive.py` — real-time state grounding and interactive tabletop
- `demo_pick_put.py` — full TAMP execution pipeline
- `scene_builder.py` — programmatic scene construction with hot-reload

**Mobile robot**
- `basic_navigation.py` — A\* through a slalom, Lidar/IMU readout at goal
- `square_drive.py` — drift measurement over multiple square laps

**Perception and assets**
- `camera_headless.py`, `pointcloud_demo.py` — RGB and pointcloud capture
- `object_browser.py` — browse, download, and preview YCB / Google Scanned Objects

**Benchmarks** (all headless) — `benchmark_grasping.py`, `benchmark_cylinder_grasping.py`, `benchmark_feasibility.py`, `benchmark_feasibility_params.py`, `benchmark_parallel_rrt.py`, `benchmark_ycb_grasp.py`

### Learned grasps with GraspGen

[GraspGen](https://github.com/NVlabs/GraspGen) needs a CUDA GPU, so it runs as a server (pretrained Franka weights from `adithyamurali/GraspGenModels`, NVIDIA non-commercial licence); TAMPanda only sends it the object point cloud. On the GPU machine:

```bash
MODELS_DIR=/path/to/GraspGenModels \
SERVER_ARGS="--gripper_config /models/checkpoints/graspgen_franka_panda.yml" \
  docker compose -f docker/compose.serve.yml up --build
# or, without Docker: python client-server/graspgen_server.py --gripper_config .../graspgen_franka_panda.yml
```

Here:

```bash
pip install -e '.[graspgen]'
python examples/benchmark_ycb_grasp.py --planner graspgen --graspgen-host <gpu-host> --ik frantik
```

## Citation

If you use TAMPanda in your research, please cite:

```bibtex
@software{tampanda,
  title  = {{TAMPanda}: Task and Motion Planning for the Franka Emika Panda},
  author = {Swoboda, Daniel},
  year   = {2025},
  url    = {https://github.com/snoato/TAMPanda},
}
```

## Acknowledgements

- [MuJoCo](https://mujoco.org) (Google DeepMind) — physics engine
- [MINK](https://github.com/kevinzakka/mink) (Kevin Zakka) — differential IK library
- [agilexrobotics/agx_arm_urdf](https://github.com/agilexrobotics/agx_arm_urdf) (AgileX) — PiPER X meshes and kinematic parameters (MIT)
- [FRANTIK](https://github.com/CoMMALab/frantik) (CoMMALab) — analytical Franka IK, ported to numpy in `tampanda/ik/frantik_ik.py` (Apache-2.0); algorithm by He & Liu, ICCMA 2021
- [elpis-lab/ycb_dataset](https://github.com/elpis-lab/ycb_dataset) — YCB object assets
- [kevinzakka/mujoco_scanned_objects](https://github.com/kevinzakka/mujoco_scanned_objects) — Google Scanned Objects assets
