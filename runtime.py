"""Pipeline lifecycle for Hi3D v1.0 inside ComfyUI."""
from __future__ import annotations

import gc
import json
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .backend import accel, attention, offload, quant, sparse, weights

PASS_COUNT = {512: 1, 1024: 2, 1536: 3}

_CACHE = {}
_CACHE_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()


def _drop_backends():
    """Undo the process-wide backend swaps once no cached pipeline still needs them.

    attention.py rewrites the model attention hooks and sparse.py replaces spconv in
    sys.modules; both stay live while a cached pipeline can still run, because the
    1024 transformer is built lazily during the run and binds whatever is live then.
    """
    with _CACHE_LOCK:
        if _CACHE:
            return
    sparse.uninstall()
    attention.restore()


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
        for attr, count in (("vertex_counts", len(vertices)), ("face_counts", len(faces))):
            counts = getattr(mesh, attr, None)
            if counts is not None:
                n = int(np.asarray(counts).reshape(-1)[0])
                if not 0 < n <= count:
                    raise ValueError("invalid vertex/face count on the batch tensor")
                vertices, faces = vertices[:n], faces[:n]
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
    def __init__(self, root, layout="auto", sparse_backend="auto", attention_backend="sdpa",
                 accel_mode="off", offload=True, keep_loaded=False, scheduler_name="heun",
                 token_scale=1.0, face_target=1000000, weight_dtype="fp16"):
        self.root = Path(root)
        self.layout = weights.detect_layout(self.root) if layout == "auto" else layout
        self.sparse_backend = sparse_backend
        self.attention_backend = attention_backend
        self.accel_mode = accel_mode
        self.offload = bool(offload)
        self.keep_loaded = bool(keep_loaded)
        self.scheduler_name = scheduler_name
        self.token_scale = float(token_scale)
        self.face_target = int(face_target)
        self.weight_dtype = str(weight_dtype or "fp16")
        self._pipe = None
        self._key = None

    def _install_backend(self):
        changed = False
        if self.sparse_backend == "torch":
            changed = sparse.install(force=True)
        else:
            # "spconv" and "auto" both want the real module; an earlier run in this
            # process may have left the pure-PyTorch shim in sys.modules.
            changed = sparse.uninstall()
            try:
                import spconv  # noqa: F401
            except ImportError:
                if self.sparse_backend == "spconv":
                    print("[Hi3D] spconv unavailable; using the pure-PyTorch sparse backend", flush=True)
                changed = sparse.install(force=True) or changed
        if changed:
            # Cached pipelines were built against the other backend's modules.
            with _CACHE_LOCK:
                _CACHE.clear()

    def _cache_key(self):
        """Identity of a loaded pipeline; its attention backend is part of it."""
        return (
            str(self.root), self.layout, self.sparse_backend, self.attention_backend,
            self.accel_mode, self.offload, self.scheduler_name, self.weight_dtype,
        )

    def _load(self, interrupt):
        self._install_backend()
        attention.install(self.attention_backend)
        key = self._cache_key()
        with _CACHE_LOCK:
            cached = _CACHE.get(key)
            if cached is not None:
                print("[Hi3D] reuse cached pipeline", flush=True)
                self._pipe = cached
                return cached
        try:
            return self._build(key, interrupt)
        except BaseException:
            _drop_backends()
            raise

    def _build(self, key, interrupt):
        import torch
        import comfy.model_management as mm
        from hi3d_sparc3d.pipelines.sparc3d_pipeline import Sparc3DPipeline

        require = weights.missing(self.root, self.layout)
        if require:
            raise FileNotFoundError("Hi3D weights incomplete: " + ", ".join(require[:4]))
        device = mm.get_torch_device()
        print(f"[Hi3D] loading ({self.layout} layout, sparse={self.sparse_backend}, attention={self.attention_backend}, dtype={self.weight_dtype})", flush=True)
        started = time.perf_counter()
        cache_root = Path(tempfile.gettempdir()) / "hi3d_encoders"
        cache_root.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode(False), torch.no_grad(), torch.random.fork_rng(devices=[]):
            transformer, load_1024, vae, conditioner, scheduler = weights.load_components(self.root, self.layout, cache_root, self.scheduler_name)
            if self.weight_dtype == "fp8_e4m3fn":
                quant.quantize_transformer_blocks(transformer)
                raw_load_1024 = load_1024

                def load_1024_fp8():
                    m = raw_load_1024()
                    quant.quantize_transformer_blocks(m)
                    return m

                load_1024 = load_1024_fp8
            interrupt()
            pipe = Sparc3DPipeline(
                transformer_512=transformer,
                vae=vae,
                conditioner=conditioner,
                scheduler=scheduler,
                transformer_1024_loader=load_1024,
            )
            if self.accel_mode not in ("off", "", None) and not accel.ensure_msvc():
                print("[Hi3D] torch.compile needs cl.exe (MSVC) on PATH; falling back", flush=True)
                self.accel_mode = "off"
            if self.accel_mode not in ("off", "", None):
                transformer, vae, conditioner = accel.compile_modules(
                    [transformer, vae, conditioner], self.accel_mode
                )
                pipe.transformer_512 = transformer
                pipe.vae = vae
                pipe.conditioner = conditioner
            interrupt()
            if self.offload:
                offload.PhaseOffload(pipe, device).install()
            else:
                pipe.to(device)
        print(f"[Hi3D] ready in {time.perf_counter() - started:.1f}s", flush=True)
        with _CACHE_LOCK:
            _CACHE[key] = pipe
        self._pipe = pipe
        return pipe

    def release(self):
        pipe, self._pipe = self._pipe, None
        if pipe is None:
            return
        with _CACHE_LOCK:
            for key in [k for k, v in _CACHE.items() if v is pipe]:
                _CACHE.pop(key, None)
        try:
            from accelerate.hooks import remove_hook_from_module

            for module in (pipe.conditioner, pipe.transformer_512, pipe._transformer_1024, pipe.vae):
                if module is not None:
                    remove_hook_from_module(module, recurse=True)
                    module.cpu()
        except Exception as error:
            print("[Hi3D] release warning: " + str(error), flush=True)
        del pipe
        gc.collect()
        _drop_backends()

    def refine(self, image, coarse, resolution, steps, seed,
               start_resolution="auto", preserve_coarse_transform=False,
               min_component_ratio=0.005, cfg_min_t=0.7):
        import torch
        import comfy.model_management as mm
        from comfy.utils import ProgressBar

        if not torch.cuda.is_available():
            raise RuntimeError("Hi3D needs an NVIDIA CUDA device")
        device = mm.get_torch_device()
        if torch.cuda.get_device_capability(device)[0] < 8:
            raise RuntimeError("Hi3D needs compute capability 8.0 or newer")
        start_res_arg = None if start_resolution in ("auto", None, "") else int(start_resolution)
        if start_res_arg == 128 and int(resolution) < 1024:
            raise ValueError("start_resolution=128 requires resolution >= 1024")
        effective_passes = PASS_COUNT[resolution] - (1 if start_res_arg == 128 else 0)
        total = steps * effective_passes
        bar = ProgressBar(total)
        bar.update_absolute(0, total)
        interrupt = mm.throw_exception_if_processing_interrupted

        def on_progress(event):
            interrupt()
            bar.update_absolute(event.pass_index * steps + event.step, total)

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
            sp.PASS_BUDGETS = tuple(int(v * self.token_scale) for v in saved_budgets)
            sp.TARGET_FACE_COUNTS = (self.face_target,) * 3
            timings = {}
            peak_mb = {}
            overall_peak = 0.0
            originals = {}
            started = time.perf_counter()
            try:
                pipe = self._load(interrupt)
                pipe.progress_callback = on_progress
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
                    "layout": self.layout,
                    "sparse": self.sparse_backend,
                    "attention": self.attention_backend,
                    "accel": self.accel_mode,
                    "scheduler": self.scheduler_name,
                    "weight_dtype": self.weight_dtype,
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
                    "offload": self.offload,
                    "torch": torch.__version__,
                    "token_scale": self.token_scale,
                    "face_target": self.face_target,
                    "stage_seconds": timings,
                    "stage_peak_mb": peak_mb,
                }
                if coarse_transform is not None:
                    report["coarse_transform"] = coarse_transform
                print("[Hi3D] " + json.dumps(report, ensure_ascii=False), flush=True)
                return result.mesh, report
            finally:
                for name, original in originals.items():
                    setattr(pipe, name, original)
                if self._pipe is not None:
                    self._pipe.progress_callback = None
                sp.PASS_BUDGETS, sp.TARGET_FACE_COUNTS = saved_budgets, saved_faces
                if not self.keep_loaded:
                    self.release()
                mm.soft_empty_cache()