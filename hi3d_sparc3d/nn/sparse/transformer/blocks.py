"""Feed-forward building block for the sparse transformer."""

# Adapted from Microsoft TRELLIS under the MIT License.
# Modified for SPARC3D to retain the sparse feed-forward path only.

from __future__ import annotations

import torch
from torch import nn

from ..basic import SparseTensor
from ..linear import SparseLinear
from ..nonlinearity import SparseGELU

_FFN_CHUNK_ROWS = 16384


def _apply_linear(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if hasattr(layer, "forward_tensor"):
        return layer.forward_tensor(x)
    return nn.Linear.forward(layer, x)


class SparseFeedForwardNet(nn.Module):
    """Two-layer sparse MLP with tanh-approximated GELU."""

    def __init__(self, channels: int, mlp_ratio: float = 4.0):
        """
        Args:
            channels: Input and output channels.
            mlp_ratio: Hidden width as a multiple of ``channels``.
        """
        super().__init__()
        hidden_channels = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            SparseLinear(channels, hidden_channels),
            SparseGELU(approximate="tanh"),
            SparseLinear(hidden_channels, channels),
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        """Transform sparse features with the MLP."""
        feats = x.feats
        n = feats.shape[0]
        if n <= _FFN_CHUNK_ROWS:
            return self.mlp(x)
        lin1, act, lin2 = self.mlp[0], self.mlp[1], self.mlp[2]
        out = torch.empty_like(feats)
        for start in range(0, n, _FFN_CHUNK_ROWS):
            end = min(start + _FFN_CHUNK_ROWS, n)
            h = _apply_linear(lin1, feats[start:end])
            h = nn.GELU.forward(act, h)
            out[start:end] = _apply_linear(lin2, h)
        return x.replace(out)
