"""Hi3D v1.0 — geometry refinement for ComfyUI (ysc build).

Self-contained: vendored official sparc3d source under hi3d_sparc3d/.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# ComfyUI ships a CUDA 13 torch build while spconv's Windows wheel is CUDA 12.
# Register the pip CUDA 12 runtime directories before spconv's extension loads.
if os.name == "nt":
    _site = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages")
    for _sub in (("nvidia", "cuda_runtime", "bin"), ("nvidia", "cuda_nvrtc", "bin"), ("torch", "lib")):
        _dir = os.path.join(_site, *_sub)
        if os.path.isdir(_dir):
            try:
                os.add_dll_directory(_dir)
            except OSError:
                pass
            os.environ["PATH"] = _dir + os.pathsep + os.environ.get("PATH", "")

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
