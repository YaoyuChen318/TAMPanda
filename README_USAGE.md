# Running the examples

Run everything from the repository root. Not every script has every option; check with `--help`.

On macOS, use `mjpython` instead of `python` for anything that opens a viewer.

## Robot

| Robot | Option |
|---|---|
| Franka Panda (default) | `--robot panda` |
| AgileX PiPER X | `--robot piperx` |

```bash
mjpython examples/ball_to_bin.py
mjpython examples/ball_to_bin.py --robot piperx --ik dls
```

## IK solver

| Solver | Panda | PiPER X | Type |
|---|---|---|---|
| `--ik mink` (default) | yes | yes | numerical |
| `--ik frantik` | yes | no | analytical |
| `--ik dls` | no | yes | numerical |

```bash
mjpython examples/basic_ik.py --ik frantik
```

## Filament rendering

Filament draws videos and RGB camera images. The viewer, depth and segmentation always use the classic renderer. It needs `mujoco>=4.0` and Python 3.12.

```bash
# Panda
python examples/blocks_world_rrt.py --record panda.mp4 --renderer filament

# PiPER X (Filament is the default in these two demos)
python examples/piperx_stack_demo.py stack.mp4
python examples/ycb_box_demo.py box.mp4 --seed 309
```

Use `--renderer classic` for the standard look. `ffmpeg` is recommended; without it the videos are softer.

## Grasping YCB objects

```bash
python examples/benchmark_ycb_grasp.py --list-objects
python examples/benchmark_ycb_grasp.py --ycb banana mug --planner antipodal --no-attach --grip-force 40
python examples/benchmark_ycb_grasp.py --ycb banana mug --planner antipodal --no-attach --grip-force 40 \
    --robot piperx --ik dls
```

- `--planner`: `pca` (default), `antipodal`, or `graspgen` (needs a running GraspGen server)
- `--no-attach`: hold the object by friction instead of welding it to the hand
- `--grip-force`: force-controlled gripper, N per finger
- `--visualize`: open the viewer

## In your own code

```python
from tampanda import ArmSceneBuilder

builder = ArmSceneBuilder("piperx")             # or "panda"
# ... add a table and objects ...
env = builder.build_env(
    ik_solver="dls",                            # "mink", or "frantik" for Panda
    gripper_mode="force", grip_force=40.0,      # default: "position"
    renderer="filament",                        # default: "classic"
)

with env.record("out.mp4"):
    ...                                         # every env.step() is recorded
```

## Known limitations

- `blocks_world_rrt.py --robot piperx` fails to place the cubes; use `piperx_stack_demo.py`.
- PiPER X reaches only about 18 cm above the table with the gripper pointing down.
