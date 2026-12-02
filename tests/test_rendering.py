"""Renderer backends and video recording."""

import shutil

import cv2
import mujoco
import numpy as np
import pytest

from tampanda.perception import MujocoCamera
from tampanda.rendering import make_renderer
from tampanda.symbolic.domains.blocks import make_blocks_builder


def filament_available():
    try:
        import tampanda.rendering.filament  # noqa: F401
    except ImportError:
        return False
    return True


needs_filament = pytest.mark.skipif(not filament_available(), reason="needs mujoco>=4 and Python>=3.12")
BACKENDS = ["classic", pytest.param("filament", marks=needs_filament)]


def make_env(robot="piperx", **kwargs):
    env = make_blocks_builder(robot).build_env(rate=200.0, **kwargs)
    env.rate.sleep = lambda: None
    mujoco.mj_forward(env.model, env.data)
    return env


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        make_env(renderer="vulkan")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ["panda", "piperx"])
def test_render_rgb(name, backend):
    """Both backends draw a non-uniform image that follows the robot."""
    env = make_env(name)
    r = make_renderer(env.model, 240, 320, backend)
    r.update_scene(env.data)
    before = r.render()
    assert before.shape == (240, 320, 3) and before.dtype == np.uint8 and before.std() > 10
    env.data.qpos[0] += 1.0
    mujoco.mj_forward(env.model, env.data)
    r.update_scene(env.data)
    after = r.render()
    assert np.abs(after.astype(int) - before).mean() > 0.5
    r.close()


@needs_filament
def test_backends_share_the_view():
    """The same camera gives the same image edges in both renderers."""
    env = make_env()
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.5, 0, 0.3], 1.5, 140, -25
    images = []
    for backend in ("classic", "filament"):
        r = make_renderer(env.model, 240, 320, backend)
        r.update_scene(env.data, cam)
        gray = cv2.cvtColor(r.render(), cv2.COLOR_RGB2GRAY).astype(float)
        images.append(cv2.Canny(gray.astype(np.uint8), 60, 150) > 0)
        r.close()
    near = cv2.dilate(images[0].astype(np.uint8), np.ones((5, 5))) > 0
    chance = near.mean()
    assert near[images[1]].mean() > chance + 0.3


@needs_filament
def test_unknown_camera_rejected():
    env = make_env()
    r = make_renderer(env.model, 120, 160, "filament")
    with pytest.raises(ValueError):
        r.update_scene(env.data, "no_such_camera")
    r.close()


@needs_filament
def test_camera_depth_stays_classic():
    """Only RGB changes with the backend."""
    env = make_env(renderer="filament")
    assert env.model.ncam > 0
    name = env.model.camera(0).name
    fil, cla = MujocoCamera(env, 160, 120), MujocoCamera(env, 160, 120, renderer="classic")
    assert fil.render_rgb(name).shape == cla.render_rgb(name).shape
    assert np.array_equal(fil.render_depth(name), cla.render_depth(name))
    assert not np.array_equal(fil.render_rgb(name), cla.render_rgb(name))


@pytest.mark.parametrize("ffmpeg", [True, False])
@pytest.mark.parametrize("backend", BACKENDS)
def test_record_video(tmp_path, backend, ffmpeg, monkeypatch):
    """One second of simulated time gives fps frames, and recording leaves the physics unchanged."""
    if not ffmpeg:
        monkeypatch.setattr("shutil.which", lambda name: None)
    elif shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = tmp_path / "out.mp4"
    env, ref = make_env(renderer=backend), make_env()
    for e in (env, ref):
        e.data.ctrl[0] += 0.3
    with env.record(path, width=320, height=240, fps=20) as rec:
        for e in (env, ref):
            while e.data.time < 1.0 - 1e-9:
                e.step()
    assert env.recorder is None and abs(rec.n_frames - 20) <= 1
    assert np.array_equal(env.data.qpos, ref.data.qpos)
    cap = cv2.VideoCapture(str(path))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == rec.n_frames
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (320, 240)
