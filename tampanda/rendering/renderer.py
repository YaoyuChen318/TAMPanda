"""Selection of the offscreen RGB renderer."""

import mujoco

BACKENDS = ("classic", "filament")


def check_backend(backend: str) -> str:
    if backend not in BACKENDS:
        raise ValueError(f"Unknown renderer '{backend}', expected one of {BACKENDS}")
    return backend


def make_renderer(model: mujoco.MjModel, height: int, width: int, backend: str = "classic"):
    """Return an RGB renderer with ``update_scene(data, camera)``, ``render()`` and ``close()``."""
    if check_backend(backend) == "filament":
        from tampanda.rendering.filament import FilamentRenderer
        return FilamentRenderer(model, height, width)
    # the classic framebuffer size is a model setting (640x480 by default)
    vis = model.vis.global_
    vis.offwidth, vis.offheight = max(vis.offwidth, width), max(vis.offheight, height)
    return mujoco.Renderer(model, height=height, width=width)
