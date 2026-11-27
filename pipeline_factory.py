"""Building, caching and releasing the Hi3D pipeline.

The pipeline is expensive to build (~1.5 min), pins its own sparse and attention
backend, and has to be released before the backends can be restored.  Everything
that touches that lifecycle lives here; runtime.py only decides when to call it.
"""
from __future__ import annotations

import gc
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .backend import accel, attention, offload, quant, sparse, weights


@dataclass
class PipelineConfig:
    """Everything that decides which pipeline gets built and how it runs."""

    root: Path
    layout: str
    sparse_backend: str = "auto"
    attention_backend: str = "sdpa"
    accel_mode: str = "off"
    offload: bool = True
    keep_loaded: bool = False
    scheduler_name: str = "heun"
    token_scale: float = 1.0
    face_target: int = 1000000
    weight_dtype: str = "fp16"

    def cache_key(self):
        """Identity of a loaded pipeline; its attention backend is part of it."""
        return (
            str(self.root), self.layout, self.sparse_backend, self.attention_backend,
            self.accel_mode, self.offload, self.scheduler_name, self.weight_dtype,
        )


_CACHE = {}
_CACHE_LOCK = threading.Lock()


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


class PipelineBuilder:
    """One config, the pipeline it produces, and the backends that pipeline needs."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def cache_key(self):
        return self.config.cache_key()

    def load(self, interrupt, build):
        """A cached pipeline, or a freshly built one.  `build` is the caller's."""
        self._install_backend()
        attention.install(self.config.attention_backend)
        key = self.cache_key()
        with _CACHE_LOCK:
            cached = _CACHE.get(key)
            if cached is not None:
                print("[Hi3D] reuse cached pipeline", flush=True)
                return cached
        try:
            return build(key, interrupt)
        except BaseException:
            _drop_backends()
            raise

    def _install_backend(self):
        config = self.config
        changed = False
        if config.sparse_backend == "torch":
            changed = sparse.install(force=True)
        else:
            # "spconv" and "auto" both want the real module; an earlier run in this
            # process may have left the pure-PyTorch shim in sys.modules.
            changed = sparse.uninstall()
            try:
                import spconv  # noqa: F401
            except ImportError:
                if config.sparse_backend == "spconv":
                    print("[Hi3D] spconv unavailable; using the pure-PyTorch sparse backend", flush=True)
                changed = sparse.install(force=True) or changed
        if changed:
            # Cached pipelines were built against the other backend's modules.
            with _CACHE_LOCK:
                _CACHE.clear()

    def build(self, key, interrupt):
        import torch
        import comfy.model_management as mm
        from hi3d_sparc3d.pipelines.sparc3d_pipeline import Sparc3DPipeline

        config = self.config
        require = weights.missing(config.root, config.layout)
        if require:
            raise FileNotFoundError("Hi3D weights incomplete: " + ", ".join(require[:4]))
        device = mm.get_torch_device()
        print(f"[Hi3D] loading ({config.layout} layout, sparse={config.sparse_backend}, attention={config.attention_backend}, dtype={config.weight_dtype})", flush=True)
        started = time.perf_counter()
        cache_root = Path(tempfile.gettempdir()) / "hi3d_encoders"
        cache_root.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode(False), torch.no_grad(), torch.random.fork_rng(devices=[]):
            transformer, load_1024, vae, conditioner, scheduler = weights.load_components(
                config.root, config.layout, cache_root, config.scheduler_name)
            if config.weight_dtype == "fp8_e4m3fn":
                quant.quantize_transformer_blocks(transformer)
                raw_load_1024 = load_1024

                def load_1024_fp8():
                    module = raw_load_1024()
                    quant.quantize_transformer_blocks(module)
                    return module

                load_1024 = load_1024_fp8
            interrupt()
            pipe = Sparc3DPipeline(
                transformer_512=transformer,
                vae=vae,
                conditioner=conditioner,
                scheduler=scheduler,
                transformer_1024_loader=load_1024,
            )
            if config.accel_mode not in ("off", "", None) and not accel.ensure_msvc():
                print("[Hi3D] torch.compile needs cl.exe (MSVC) on PATH; falling back", flush=True)
                config.accel_mode = "off"
            if config.accel_mode not in ("off", "", None):
                transformer, vae, conditioner = accel.compile_modules(
                    [transformer, vae, conditioner], config.accel_mode
                )
                pipe.transformer_512 = transformer
                pipe.vae = vae
                pipe.conditioner = conditioner
            interrupt()
            if config.offload:
                offload.PhaseOffload(pipe, device).install()
            else:
                pipe.to(device)
        print(f"[Hi3D] ready in {time.perf_counter() - started:.1f}s", flush=True)
        with _CACHE_LOCK:
            _CACHE[key] = pipe
        return pipe

    def release(self, pipe) -> None:
        """Drop one pipeline, its cache entries and the backends only it needed."""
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
