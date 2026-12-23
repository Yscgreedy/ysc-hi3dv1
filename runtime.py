"""Pipeline lifecycle for Hi3D v1.0 inside ComfyUI.

Building, caching and releasing live in pipeline_factory.py, the progress ticks in
run_progress.py.  What stays here is the node-facing surface: where the weights are,
how a ComfyUI image and mesh turn into what the pipeline reads, and the one call
that runs it.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from .backend import weights
from .pipeline_factory import (  # noqa: F401  re-exported for the tests and the node
    _CACHE,
    PipelineBuilder,
    PipelineConfig,
    _drop_backends,
)
from .run_progress import RunProgress

_RUN_LOCK = threading.Lock()

def default_root():
    import folder_paths

    if "hi3d" in folder_paths.folder_names_and_paths:
        for candidate in folder_paths.get_folder_paths("hi3d"):
            if (Path(candidate) / "hi3d/model_index.json").is_file():
                return Path(candidate)
    base = Path(folder_paths.models_dir)
    if (base / "Hi3D/hi3d/model_index.json").is_file():
        return base / "Hi3D"
    return base


def resolve_root(value):
    text = (value or "").strip()
    if not text:
        return default_root().resolve()
    root = Path(text).expanduser()
    if not root.is_absolute():
        import folder_paths

        root = Path(folder_paths.models_dir) / root
    if (root / "model_index.json").is_file() and root.name.lower() == "hi3d":
        root = root.parent
    return root.resolve()


def image_to_pil(image, mask=None):
    from PIL import Image

    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] not in (3, 4):
        raise ValueError("Hi3D needs a single RGB/RGBA reference image (1xHxWx3/4)")
    pixels = image[0].detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image[0])
    if not np.isfinite(pixels).all():
        raise ValueError("reference image contains invalid values")
    pil = Image.fromarray((np.clip(pixels, 0, 1) * 255).round().astype("uint8")).convert("RGBA")
    if mask is not None:
        m = mask.detach().cpu().numpy() if hasattr(mask, "detach") else np.asarray(mask)
        if m.ndim == 3:
            m = m[0]
        alpha = Image.fromarray(((1 - np.clip(m, 0, 1)) * 255).round().astype("uint8"))
        if alpha.size != pil.size:
            alpha = alpha.resize(pil.size, Image.Resampling.BILINEAR)
        pil.putalpha(Image.fromarray(np.minimum(np.asarray(pil.getchannel("A")), np.asarray(alpha))))
    return pil


def mesh_arrays(mesh):
    vertices, faces = mesh.vertices, mesh.faces
    if hasattr(vertices, "detach"):
        vertices = vertices.detach().cpu().numpy()
    if hasattr(faces, "detach"):
        faces = faces.detach().cpu().numpy()
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    if vertices.ndim == 3:
        if len(vertices) != 1 or len(faces) != 1:
            raise ValueError("Hi3D refines one object per execution")
        vertices, faces = vertices[0], faces[0]
        v_counts = getattr(mesh, "vertex_counts", None)
        if v_counts is not None:
            n = int(np.asarray(v_counts).reshape(-1)[0])
            if not 0 < n <= len(vertices):
                raise ValueError("invalid vertex count on the batch tensor")
            vertices = vertices[:n]
        f_counts = getattr(mesh, "face_counts", None)
        if f_counts is not None:
            n = int(np.asarray(f_counts).reshape(-1)[0])
            if not 0 < n <= len(faces):
                raise ValueError("invalid face count on the batch tensor")
            faces = faces[:n]
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError("coarse mesh vertices must be a non-empty Nx3 array")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("coarse mesh must be triangulated")
    if not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("coarse mesh face indices must be integers")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("coarse mesh face index out of range")
    vertices = np.asarray(vertices, dtype=np.float32)
    if not np.isfinite(vertices).all():
        raise ValueError("coarse mesh vertices contain invalid values")
    return vertices, np.asarray(faces, dtype=np.int64)


def to_mesh_value(mesh):
    import torch

    try:
        from comfy_api.latest._util.geometry_types import MESH
    except ImportError:
        from types import SimpleNamespace

        MESH = SimpleNamespace
    return MESH(
        vertices=torch.as_tensor(np.asarray(mesh.vertices, dtype=np.float32)).unsqueeze(0),
        faces=torch.as_tensor(np.asarray(mesh.faces, dtype=np.int64)).unsqueeze(0),
    )

class Pipeline:
    """The object a node holds: a config, the pipeline it produced, and refine()."""

    def __init__(self, root, layout="auto", sparse_backend="auto", attention_backend="sdpa",
                 accel_mode="off", offload=True, keep_loaded=False, scheduler_name="heun",
                 token_scale=1.0, face_target=1000000, weight_dtype="fp16"):
        root = Path(root)
        self.config = PipelineConfig(
            root=root,
            layout=weights.detect_layout(root) if layout == "auto" else layout,
            sparse_backend=sparse_backend,
            attention_backend=attention_backend,
            accel_mode=accel_mode,
            offload=bool(offload),
            keep_loaded=bool(keep_loaded),
            scheduler_name=scheduler_name,
            token_scale=float(token_scale),
            face_target=int(face_target),
            weight_dtype=str(weight_dtype or "fp16"),
        )
        self._builder = PipelineBuilder(self.config)
        self._pipe = None

    def _cache_key(self):
        return self._builder.cache_key()

    def _load(self, interrupt):
        """The cached pipeline, or a build.  _build stays overridable for tests."""
        return self._builder.load(interrupt, self._build)

    def _build(self, key, interrupt):
        self._pipe = self._builder.build(key, interrupt)
        return self._pipe

    def release(self):
        pipe, self._pipe = self._pipe, None
        self._builder.release(pipe)

    def refine(self, image, coarse, resolution, steps, seed,
               start_resolution="auto", preserve_coarse_transform=False,
               min_component_ratio=0.005, cfg_min_t=0.7):
        import torch
        import comfy.model_management as mm

        if not torch.cuda.is_available():
            raise RuntimeError("Hi3D needs an NVIDIA CUDA device")
        device = mm.get_torch_device()
        if torch.cuda.get_device_capability(device)[0] < 8:
            raise RuntimeError("Hi3D needs compute capability 8.0 or newer")
        start_res_arg = None if start_resolution in ("auto", None, "") else int(start_resolution)
        if start_res_arg == 128 and int(resolution) < 1024:
            raise ValueError("start_resolution=128 requires resolution >= 1024")
        progress = RunProgress(steps, resolution, start_res_arg)
        interrupt = progress.interrupt
        config = self.config

        coarse_transform = None
        if preserve_coarse_transform:
            c_verts = np.asarray(coarse.vertices, dtype=np.float64)
            c_min, c_max = c_verts.min(axis=0), c_verts.max(axis=0)
            c_center = 0.5 * (c_min + c_max)
            c_extent = float((c_max - c_min).max())

        with _RUN_LOCK, torch.cuda.device(device):
            interrupt()
            mm.unload_all_models()
            mm.soft_empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            from hi3d_sparc3d.pipelines import sparc3d_pipeline as sp

            saved_budgets, saved_faces = sp.PASS_BUDGETS, sp.TARGET_FACE_COUNTS
            sp.PASS_BUDGETS = tuple(int(v * config.token_scale) for v in saved_budgets)
            sp.TARGET_FACE_COUNTS = (config.face_target,) * 3
            timings = {}
            peak_mb = {}
            overall_peak = 0.0
            originals = {}
            started = time.perf_counter()
            pipe = None
            try:
                pipe = self._load(interrupt)
                self._pipe = pipe
                pipe.progress_callback = progress
                for name in ("_adaptive_voxelize", "_sample_latents", "_decode_latents", "_extract_mesh", "_postprocess_mesh"):
                    original = getattr(pipe, name)
                    originals[name] = original

                    def timed(*args, _name=name, _fn=original, **kwargs):
                        nonlocal overall_peak
                        torch.cuda.reset_peak_memory_stats(device)
                        t0 = time.perf_counter()
                        out = _fn(*args, **kwargs)
                        timings[_name] = round(timings.get(_name, 0.0) + time.perf_counter() - t0, 2)
                        stage_peak = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
                        peak_mb[_name] = max(peak_mb.get(_name, 0.0), stage_peak)
                        overall_peak = max(overall_peak, stage_peak)
                        return out

                    setattr(pipe, name, timed)
                result = pipe(
                    image,
                    coarse,
                    resolution=resolution,
                    num_inference_steps=steps,
                    seed=seed,
                    start_resolution=start_res_arg,
                    cfg_min_t=float(cfg_min_t),
                    component_face_ratio=float(min_component_ratio),
                )
                interrupt()
                overall_peak = max(overall_peak, round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1))
                if preserve_coarse_transform and c_extent > 0.0:
                    r_verts = np.asarray(result.mesh.vertices, dtype=np.float64)
                    r_min, r_max = r_verts.min(axis=0), r_verts.max(axis=0)
                    r_center = 0.5 * (r_min + r_max)
                    r_extent = float((r_max - r_min).max())
                    if r_extent > 0.0:
                        scale_factor = c_extent / r_extent
                        result.mesh.vertices = (r_verts - r_center) * scale_factor + c_center
                        coarse_transform = {
                            "center": [round(float(v), 6) for v in c_center],
                            "extent": round(c_extent, 6),
                            "scale_factor": round(scale_factor, 6),
                        }
                report = {
                    "status": "succeeded",
                    "layout": config.layout,
                    "sparse": config.sparse_backend,
                    "attention": config.attention_backend,
                    "accel": config.accel_mode,
                    "scheduler": config.scheduler_name,
                    "weight_dtype": config.weight_dtype,
                    "resolution": result.resolution,
                    "start_resolution": 64 if start_res_arg is None else start_res_arg,
                    "steps": steps,
                    "seed": int(seed),
                    "cfg_min_t": float(cfg_min_t),
                    "min_component_ratio": float(min_component_ratio),
                    "preserve_coarse_transform": bool(preserve_coarse_transform),
                    "vertices": int(len(result.mesh.vertices)),
                    "faces": int(len(result.mesh.faces)),
                    "seconds": round(time.perf_counter() - started, 2),
                    "peak_allocated_mb": overall_peak,
                    "offload": config.offload,
                    "torch": torch.__version__,
                    "token_scale": config.token_scale,
                    "face_target": config.face_target,
                    "stage_seconds": timings,
                    "stage_peak_mb": peak_mb,
                }
                if coarse_transform is not None:
                    report["coarse_transform"] = coarse_transform
                print("[Hi3D] " + json.dumps(report, ensure_ascii=False), flush=True)
                return result.mesh, report
            finally:
                if pipe is not None:
                    for name, original in originals.items():
                        setattr(pipe, name, original)
                    pipe.progress_callback = None
                sp.PASS_BUDGETS, sp.TARGET_FACE_COUNTS = saved_budgets, saved_faces
                if not config.keep_loaded:
                    self.release()
                mm.soft_empty_cache()
