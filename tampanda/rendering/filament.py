"""Filament offscreen renderer with the RGB interface of ``mujoco.Renderer``."""

import cv2
import mujoco
import numpy as np

try:
    from mujoco import mjrf
    import mujoco.studio.window  # noqa: F401  registers the Filament materials
    from mujoco.rendering.filament.model_scene import ModelScene
    from mujoco.rendering.filament.renderer import Renderer, View
except ImportError as e:
    raise ImportError("The Filament renderer needs mujoco>=4.0 and Python>=3.12") from e


class FilamentRenderer:
    """Must be used from the thread that created it.

    Frames are drawn ``supersample`` times larger and averaged down; Filament's
    own FXAA blurs thin edges.
    """

    def __init__(self, model: mujoco.MjModel, height: int = 480, width: int = 640, supersample: int = 2):
        self.model = model
        self._size = (width, height)
        self._buffer = np.zeros((height * supersample, width * supersample, 3), np.uint8)
        self._renderer = Renderer(mjrf.Context(mjrf.ContextConfig()))
        self._scene = ModelScene(self._renderer.context, model, self._renderer.scene("scene"))
        self._renderer.target("rgb", self._buffer)
        self._camera = None

    def update_scene(self, data: mujoco.MjData, camera=-1):
        """``camera`` is a camera name, a camera id (-1: free camera) or an MjvCamera."""
        if not isinstance(camera, mujoco.MjvCamera):
            camera = self._named_camera(camera)
        self._camera = mujoco.mjv_camera2GLCamera(self.model, data, camera)
        self._scene.update(data)

    def _named_camera(self, camera) -> mujoco.MjvCamera:
        if isinstance(camera, str):
            name, camera = camera, mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if camera < 0:
                raise ValueError(f"Camera '{name}' not found in the model.")
        if not -1 <= camera < self.model.ncam:
            raise ValueError(f"Camera id {camera} out of range.")
        cam = mujoco.MjvCamera()
        if camera < 0:
            mujoco.mjv_defaultFreeCamera(self.model, cam)
        else:
            cam.type, cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, camera
        return cam

    def render(self) -> np.ndarray:
        if self._camera is None:
            raise RuntimeError("update_scene() must be called before render()")
        self._renderer.render([View(scene="scene", target="rgb", camera=self._camera)])
        if self._buffer.shape[1::-1] == self._size:
            return self._buffer.copy()
        return cv2.resize(self._buffer, self._size, interpolation=cv2.INTER_AREA)

    def close(self):
        self._scene = self._renderer = None
