"""Phase-level offload: keep only the module in use on the GPU.

Unlike accelerate hooks this never runs inside a traced forward, so
torch.compile stays usable, and weights are moved once per phase instead of
once per forward.
"""
from __future__ import annotations

import functools


class PhaseOffload:
    def __init__(self, pipe, device):
        self.pipe = pipe
        self.device = device
        self._installed = False

    def _move(self, module, to_gpu):
        if module is None:
            return
        import torch

        module.to(self.device if to_gpu else "cpu")
        if not to_gpu and self.device.type == "cuda":
            torch.cuda.empty_cache()

    def install(self):
        if self._installed:
            return
        pipe = self.pipe
        original_sample = pipe._sample_latents
        original_decode = pipe._decode_latents
        original_call = pipe.conditioner.forward

        @functools.wraps(original_sample)
        def sample_latents(transformer, *args, **kwargs):
            self._move(transformer, True)
            try:
                return original_sample(transformer, *args, **kwargs)
            finally:
                self._move(transformer, False)

        @functools.wraps(original_decode)
        def decode_latents(latents, *args, **kwargs):
            self._move(pipe.vae, True)
            try:
                return original_decode(latents, *args, **kwargs)
            finally:
                self._move(pipe.vae, False)

        @functools.wraps(original_call)
        def conditioner_forward(*args, **kwargs):
            self._move(pipe.conditioner, True)
            try:
                return original_call(*args, **kwargs)
            finally:
                self._move(pipe.conditioner, False)

        pipe._sample_latents = sample_latents
        pipe._decode_latents = decode_latents
        pipe.conditioner.forward = conditioner_forward
        pipe._device = self.device
        pipe._phase_offload = True
        self._installed = True