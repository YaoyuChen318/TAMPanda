"""Video recording of a running environment."""

import copy
import os
import shutil
import subprocess
from typing import Optional

import cv2
import mujoco

from tampanda.rendering.renderer import make_renderer


def _without_markers(model: mujoco.MjModel) -> mujoco.MjModel:
    """Copy of the model with sites and mocap bodies (IK targets) made invisible."""
    model = copy.deepcopy(model)
    model.site_matid[:] = -1
    model.site_rgba[:, 3] = 0.0
    mocap = model.body_mocapid[model.geom_bodyid] >= 0
    model.geom_matid[mocap] = -1
    model.geom_rgba[mocap, 3] = 0.0
    return model


class _FfmpegWriter:
    """H.264 through the ffmpeg binary."""

    def __init__(self, path, fps, size):
        self._proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)

    def write(self, rgb):
        self._proc.stdin.write(rgb.tobytes())

    def close(self):
        self._proc.stdin.close()
        if self._proc.wait() != 0:
            raise IOError("ffmpeg failed to write the video")


class _OpenCVWriter:
    """Fallback without ffmpeg; mp4v is visibly softer."""

    def __init__(self, path, fps, size):
        self._writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            raise IOError(f"Cannot open {path} for writing")

    def write(self, rgb):
        self._writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        self._writer.release()


class VideoRecorder:
    """Writes one frame per ``1 / fps`` seconds of simulated time (``data.time``).

    ``camera`` is a camera name or id, an MjvCamera, or a function of the simulated time
    returning one.  ``env.step()`` calls ``update()`` while the recorder is attached, see ``env.record()``.
    """

    def __init__(self, env, path: str, camera=-1, width: int = 1920, height: int = 1080,
                 fps: float = 30.0, renderer: Optional[str] = None):
        self.env = env
        self.camera = camera
        self.fps = fps
        self.n_frames = 0
        self._next_time = env.data.time
        self._renderer = make_renderer(_without_markers(env.model), height, width, renderer or env.renderer)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        writer = _FfmpegWriter if shutil.which("ffmpeg") else _OpenCVWriter
        try:
            self._writer = writer(str(path), fps, (width, height))
        except IOError:
            self._renderer.close()
            raise

    def update(self):
        # half a timestep of slack, so that round-off does not delay a frame
        if self.env.data.time < self._next_time - 0.5 * self.env.model.opt.timestep:
            return
        camera = self.camera(self.env.data.time) if callable(self.camera) else self.camera
        self._renderer.update_scene(self.env.data, camera)
        self._writer.write(self._renderer.render())
        self.n_frames += 1
        self._next_time += 1.0 / self.fps

    def close(self):
        if self._writer is None:
            return
        writer, self._writer = self._writer, None
        if self.env.recorder is self:
            self.env.recorder = None
        self._renderer.close()
        writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
