"""Offscreen rendering with MuJoCo's classic (OpenGL) or Filament renderer."""

from tampanda.rendering.renderer import BACKENDS, make_renderer
from tampanda.rendering.video import VideoRecorder

__all__ = ["BACKENDS", "make_renderer", "VideoRecorder"]
