# GraspGen in TAMPanda

Learned 6-DOF grasps for unseen objects (mugs, bottles, drills, fruit, …) using the pretrained
[GraspGen](https://github.com/NVlabs/GraspGen) model (Murali et al., ICRA 2026) on the Franka Panda.

> GraspGen's code and weights are released under the **NVIDIA non-commercial licence**.

## How it works

GraspGen needs PyTorch + CUDA with pinned versions, so it runs as a **separate server process** in its
own environment. TAMPanda only talks to it over ZMQ (msgpack) and never imports its code.

```
TAMPanda (.venv)                                        GraspGen server (GraspGen/.venv, GPU)
────────────────                                        ─────────────────────────────────────
MujocoCamera ── segmented object point cloud (N,3) ──▶  diffusion generator + discriminator
                                                         (graspgen_franka_panda.yml)
GraspGenPlanner ◀── grasps (M,4,4) + confidences ─────  port 5556
  ├─ GraspGen frame → MuJoCo hand frame (both ±90° finger orientations)
  ├─ drop grasps whose hand or fingertips reach below the table
  └─ filter_reachable(): FRANTIK IK at grasp and approach poses
PickPlaceExecutor + RRT* ── tries candidates best-first
```

Relevant code:

| File | Role |
|---|---|
| `tampanda/planners/graspgen_planner.py` | `GraspGenClient` (ZMQ) and `GraspGenPlanner` (frame conversion, table filter) |
| `tampanda/planners/grasp_planner.py` | `filter_reachable()` (IK screening, needs FRANTIK) |
| `examples/benchmark_ycb_grasp.py` | YCB pick benchmark, `--planner graspgen` |
| `examples/view_graspgen.py` | Interactive viewer of the grasp poses |
| `tests/test_graspgen_planner.py` | Frame conversion, table filter, protocol round trip |

## Requirements

- NVIDIA GPU with CUDA (tested: RTX 3090, driver 580, CUDA toolkit 12.6 at `/usr/local/cuda-12.6`)
- A CUDA toolkit with `nvcc` (only for building `pointnet2_ops`)
- [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- `git lfs` (for the model weights)

Docker is not required.

## 1. Install the GraspGen server (once)

Its own environment: Python 3.10, `torch==2.1.0+cu121`.

```bash
cd /work/rleap1/yaoyu.chen
git clone https://github.com/NVlabs/GraspGen.git && cd GraspGen
uv python install 3.10 && uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -e .

# nvcc is not on PATH by default; point the build at an installed toolkit
export CUDA_HOME=/usr/local/cuda-12.6 PATH=/usr/local/cuda-12.6/bin:$PATH
./install_uv_pointnet.sh

python tests/test_inference_installation.py     # expect: 4 passed
```

The script targets `TORCH_CUDA_ARCH_LIST="8.6"` (RTX 30xx). For another GPU, edit it or build manually:
`cd pointnet2_ops && TORCH_CUDA_ARCH_LIST="<arch>" uv pip install --no-build-isolation .`

## 2. Download the pretrained weights (once)

```bash
cd /work/rleap1/yaoyu.chen
git lfs install
git clone https://huggingface.co/adithyamurali/GraspGenModels
```

The Franka config is `GraspGenModels/checkpoints/graspgen_franka_panda.yml`
(loads `graspgen_franka_panda_gen.pth` and `graspgen_franka_panda_dis.pth`).

## 3. Start the server

In its own terminal (e.g. tmux), leave it running:

```bash
cd /work/rleap1/yaoyu.chen/GraspGen && source .venv/bin/activate
python client-server/graspgen_server.py \
  --gripper_config /work/rleap1/yaoyu.chen/GraspGenModels/checkpoints/graspgen_franka_panda.yml
```

Ready when the log shows `GraspGen ZMQ server listening on tcp://0.0.0.0:5556`. Each request logs
`Inferred N grasps in … ms`. Use the **franka_panda** config: the server can also serve Robotiq or
suction models, and `GraspGenPlanner` refuses a server with another gripper.

## 4. Set up TAMPanda (once)

Use a virtual environment; the system pip is too old for an editable install.

```bash
cd /work/rleap1/yaoyu.chen/TAMPanda
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -e '.[graspgen,dev]'      # graspgen extra = pyzmq, msgpack, msgpack-numpy
uv pip install quadprog                   # QP solver MINK uses; not pulled in by pyproject.toml

python -m pytest tests/test_graspgen_planner.py -q
```

Run `source .venv/bin/activate` in every new terminal before using TAMPanda.

## 5. Run

Always pass **`--ik frantik`**: the default (MINK) cannot enumerate IK solutions, so reachability
screening is skipped.

**View the grasp poses** (arm frozen at each grasp, no physics):

```bash
python examples/view_graspgen.py mustard_bottle            # --seed N for another placement
```

Red = current grasp, blue = other GraspGen candidates. Keys: `N` / `P` next / previous grasp,
`A` toggle candidates. The terminal prints each grasp's confidence, position and quaternion (wxyz).

**Pick benchmark:**

```bash
python examples/benchmark_ycb_grasp.py --ycb mustard_bottle mug power_drill sugar_box tennis_ball \
  --planner graspgen --ik frantik --trials 3            # add --visualize to watch
```

If the server runs elsewhere, add `--graspgen-host <host> --graspgen-port <port>`.

**In your own code:**

```python
from tampanda.planners.graspgen_planner import GraspGenPlanner

planner = GraspGenPlanner(table_z=<table surface z>)   # host="localhost", port=5556 by default
candidates = planner.generate_candidates(object_points_world)   # (N, 3), segmented object only, metres
candidates = planner.filter_reachable(candidates, env.ik, max_candidates=10)   # env built with ik_solver="frantik"
executor.pick(name, block_pos=pos, half_size=np.zeros(3), block_quat=np.array([1, 0, 0, 0]),
              candidates=candidates)
```

Useful parameters: `num_grasps` (samples, default 200), `topk_num_grasps` (returned, default 100),
`grasp_threshold` (-1 = top-k instead of a confidence threshold), `table_clearance` (default 1 cm).

## Results

Reachable GraspGen grasps per object (3 random placements, FRANTIK screening):

| Group | Objects (reachable grasps) |
|---|---|
| Complex shapes | `power_drill` (32, 22, 16), `hammer` (88, 78, 106), `a_toy_airplane` (108, 48, 104), `pitcher_base` (104, 49, 128), `windex_bottle` (134, 130, 92) |
| Bottles, mug, bowl | `mustard_bottle` (114, 42, 42), `bleach_cleanser` (126, 70, 72), `mug` (138, 100, 186), `bowl` (132, 72, 148) |
| Boxes | `sugar_box` (154, 58, 84), `cracker_box` (88, 48, 100), `foam_brick` (68, 78, 32), `rubiks_cube` (88, 84, 86), `wood_block` (88, 52, 102) |
| Cans | `tomato_soup_can` (116, 64, 120), `potted_meat_can` (96, 82, 64), `master_chef_can` (42, 10, 56) |
| Balls | `tennis_ball` (20, 58, 48), `baseball` (86, 34, 84), `softball` (32, 6, 40), `racquetball` (26, 26, 36), `golf_ball` (20, 12, 14) |
| Fruit | `apple`, `orange`, `lemon`, `peach`, `pear`, `plum`, `strawberry` (6–86) |
| Few or none (flat objects) | `large_clamp`, `extra_large_clamp`, `skillet_lid`, `scissors` (0–14); `pudding_box`, `gelatin_box`, `tuna_fish_can`, `sponge`, `large_marker`, `banana`, `spatula`, `adjustable_wrench`, `medium_clamp`, `padlock` (0–2) |

Pick benchmark, `mustard_bottle` + `mug`, 5 trials each: **10/10** with the default kinematic
attachment.

## Known limitations

- **Physics-only grasping fails.** With `--no-attach` every planner (GraspGen, antipodal, PCA) scores
  0/10 on mustard bottle and mug. The cause is the YCB assets, not GraspGen: masses are too high
  (mug 1.10 kg vs ~0.12 kg real, mustard 1.21 kg vs ~0.60 kg), and the mug's 5-piece convex collision
  shape makes its wall ~2 cm thick, so the finger GraspGen places inside the mug collides with it.
  Results with attachment show that grasps are sensible and reachable, not that friction holds them.
- **Coarse table filter.** Only the hand origin and two fingertip points are checked against
  `table_z + 1 cm`. It removes most grasps on flat objects (clamp, banana, tuna can) and many low side
  grasps on bottles, while the hand body can still clip the object.
- **Ranking ignores the task.** Candidates are tried in GraspGen confidence order, which spans only
  ~0.6–0.95. After filtering, the mustard bottle is often held by its cap, far from the centre of mass.
- **Point cloud outliers.** The segmented cloud can contain stray points (seen on the mug); GraspGen's
  own `remove_outliers` mitigates this.

Possible improvements: request more grasps (`num_grasps≈1000`, `topk_num_grasps≈300`); re-rank by
distance from the grasp centre to the cloud centroid; replace the table filter with a MuJoCo collision
check of the full hand (or GraspGen's scene collision filtering) and a smaller clearance; crop the cloud
before sending; fix YCB masses and the mug collision mesh.

## Troubleshooting

| Message | Cause / fix |
|---|---|
| `ConnectionError: No GraspGen server answered` | Server not running or wrong host/port. Start it (step 3). |
| `GraspGen server serves 'robotiq_2f_140', expected 'franka_panda'` | Restart the server with `graspgen_franka_panda.yml`. |
| `zmq.error.ZMQError: Address already in use` | A server already runs on 5556. Use it, stop it (`pkill -f graspgen_server.py`), or start with `--port 5557` and pass `--graspgen-port 5557`. |
| `build backend is missing the 'build_editable' hook` / `No module named 'mujoco'` | Running with the system Python. `source .venv/bin/activate` (step 4). |
| `warning: Failed to hardlink files` (uv) | Harmless; cache and target are on different filesystems. `export UV_LINK_MODE=copy` silences it. |
| `FutureWarning: Importing from timm.models.layers` / `Object encoder checkpoints not found` | Harmless; the generator and discriminator checkpoints still load. |
| `nvcc` not found while building `pointnet2_ops` | `export CUDA_HOME=/usr/local/cuda-12.6 PATH=$CUDA_HOME/bin:$PATH` |
| No reachable grasp | Object too flat or placed out of reach; try another `--seed`, or pass `--ik frantik` if missing. |
