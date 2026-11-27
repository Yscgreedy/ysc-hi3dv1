"""Weight-only FP8 (E4M3) linear quantization for Hi3D transformer blocks."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

_FP8_MAX = 448.0


class FP8Linear(nn.Module):
    """Linear layer storing weights in float8_e4m3fn with per-row scales."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "weight_fp8",
            torch.empty((self.out_features, self.in_features), dtype=torch.float8_e4m3fn),
        )
        self.register_buffer(
            "weight_scale",
            torch.ones((self.out_features, 1), dtype=torch.float32),
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros((self.out_features,), dtype=torch.float16), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "FP8Linear":
        target_cls = FP8SparseLinear if linear.__class__.__name__ == "SparseLinear" else cls
        mod = target_cls(linear.in_features, linear.out_features, bias=linear.bias is not None)
        with torch.no_grad():
            w = linear.weight.detach().float()
            amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
            scale = amax / _FP8_MAX
            w_fp8 = (w / scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
            mod.weight_fp8.copy_(w_fp8)
            mod.weight_scale.copy_(scale)
            if linear.bias is not None:
                mod.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        return mod

    def forward_tensor(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_fp8.to(x.dtype) * self.weight_scale.to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None and self.bias.dtype != x.dtype else self.bias
        return F.linear(x, w, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_tensor(x)


class FP8SparseLinear(FP8Linear):
    """FP8 linear layer preserving SparseTensor coordinates and caches."""

    def forward(self, input):
        return input.replace(self.forward_tensor(input.feats))


def quantize_transformer_blocks(transformer: nn.Module) -> int:
    """Replace nn.Linear / SparseLinear layers inside ``transformer.blocks`` with FP8Linear."""
    blocks = getattr(transformer, "blocks", None)
    if blocks is None:
        return 0
    replaced = 0

    def _replace(parent: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and not isinstance(child, FP8Linear):
                setattr(parent, name, FP8Linear.from_linear(child))
                replaced += 1
            else:
                _replace(child)

    _replace(blocks)
    return replaced
