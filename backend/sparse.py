"""Pure-PyTorch replacement for the parts of spconv Hi3D actually uses.

Only submanifold 3x3x3 sparse convolution is needed. The weight layout matches
spconv's [out, kx, ky, kz, in] tensor: flattened kernel index
(sx + 1) * 9 + (sy + 1) * 3 + (sz + 1) for the source offset (sx, sy, sz)
relative to the output voxel. That ordering was verified against
spconv-cu126 on GPU, so checkpoints load unchanged.

Neighbour tables are built once per coordinate set and cached on the sparse
tensor, which is what makes the per-convolution cost acceptable.
"""
from __future__ import annotations

import sys
import types

import torch
from torch import nn

KERNEL = 3
OFFSETS = [(sx, sy, sz) for sx in (-1, 0, 1) for sy in (-1, 0, 1) for sz in (-1, 0, 1)]


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, indice_dict=None):
        self.features = features
        self.indices = indices.to(torch.int32)
        self.spatial_shape = [int(v) for v in spatial_shape]
        self.batch_size = int(batch_size)
        self.indice_dict = {} if indice_dict is None else indice_dict

    @property
    def shape(self):
        return (self.batch_size, *self.spatial_shape, self.features.shape[1])

    @property
    def dtype(self):
        return self.features.dtype

    @property
    def device(self):
        return self.features.device

    def replace_feature(self, feats):
        return SparseConvTensor(feats, self.indices, self.spatial_shape, self.batch_size, self.indice_dict)

    def find_indice_pair(self, key):
        return self.indice_dict.get(key)


def _linear_keys(coords, spatial_shape):
    depth, height, width = spatial_shape
    return (
        ((coords[:, 0].long() * depth + coords[:, 1].long()) * height + coords[:, 2].long()) * width
        + coords[:, 3].long()
    )


def neighbour_pairs(indices, spatial_shape):
    """Return per-offset (source rows, target rows) for a submanifold 3x3x3 stencil."""
    total = indices.shape[0]
    keys = _linear_keys(indices, spatial_shape)
    order = torch.argsort(keys)
    sorted_keys = keys[order]
    depth, height, width = spatial_shape
    batch = indices[:, 0].long()
    x, y, z = indices[:, 1].long(), indices[:, 2].long(), indices[:, 3].long()
    pairs = []
    for sx, sy, sz in OFFSETS:
        if sx == 0 and sy == 0 and sz == 0:
            pairs.append(None)
            continue
        nx, ny, nz = x + sx, y + sy, z + sz
        valid = (nx >= 0) & (nx < depth) & (ny >= 0) & (ny < height) & (nz >= 0) & (nz < width)
        rows = torch.nonzero(valid, as_tuple=False).squeeze(1)
        if rows.numel() == 0:
            pairs.append(None)
            continue
        nkeys = ((batch[rows] * depth + nx[rows]) * height + ny[rows]) * width + nz[rows]
        pos = torch.searchsorted(sorted_keys, nkeys).clamp(max=total - 1)
        hit = sorted_keys[pos] == nkeys
        if not bool(hit.any()):
            pairs.append(None)
            continue
        pairs.append((order[pos[hit]].contiguous(), rows[hit].contiguous()))
    return pairs


def _get_pairs(tensor):
    cached = tensor.indice_dict.get("subm3")
    if cached is None or cached[0] != tensor.indices.shape[0]:
        cached = (tensor.indices.shape[0], neighbour_pairs(tensor.indices, tensor.spatial_shape))
        tensor.indice_dict["subm3"] = cached
    return cached[1]


def submanifold_conv(features, pairs, weight):
    out = features @ weight[:, 1, 1, 1, :].transpose(0, 1)
    for slot, (sx, sy, sz) in enumerate(OFFSETS):
        pair = pairs[slot]
        if pair is None:
            continue
        src, dst = pair
        out.index_add_(0, dst, features[src] @ weight[:, sx + 1, sy + 1, sz + 1, :].transpose(0, 1))
    return out


class SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None,
                 dilation=1, groups=1, bias=True, indice_key=None, algo=None, **kwargs):
        super().__init__()
        k = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        if k != KERNEL:
            raise ValueError("Hi3D only uses 3x3x3 submanifold convolutions")
        if stride not in (1, (1, 1, 1)) or dilation not in (1, (1, 1, 1)) or groups != 1:
            raise ValueError("submanifold convolution requires stride=1 / dilation=1 / groups=1")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (k, k, k)
        self.indice_key = indice_key
        self.weight = nn.Parameter(torch.empty(out_channels, k, k, k, in_channels))
        nn.init.kaiming_uniform_(self.weight.reshape(out_channels, -1), a=5 ** 0.5)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, tensor):
        feats = tensor.features
        weight = self.weight.to(feats.dtype) if self.weight.dtype != feats.dtype else self.weight
        bias = self.bias
        if bias is not None and bias.dtype != feats.dtype:
            bias = bias.to(feats.dtype)
        out = submanifold_conv(feats, _get_pairs(tensor), weight)
        if bias is not None:
            out = out + bias
        return tensor.replace_feature(out)


class _ConvAlgo:
    Native = "Native"
    MaskImplicitGemm = "MaskImplicitGemm"


def _unsupported(*args, **kwargs):
    raise NotImplementedError("the pure-PyTorch sparse backend does not provide this spconv API")


_MODULE_NAMES = (
    "spconv",
    "spconv.pytorch",
    "spconv.pytorch.ops",
    "spconv.pytorch.core",
)

_INSTALLED = False
_REAL_MODULES = None


def _reset_upstream() -> None:
    """Drop the vendored conv base class so the next model binds the live backend.

    hi3d_sparc3d.ops.sparse_backend keeps the class it derived from whichever spconv
    module was importable when it first built a convolution. Swapping sys.modules
    without clearing that cache pairs a shim tensor with a real spconv convolution
    (or the reverse); the mismatch surfaces later as "'SparseConvTensor' object has
    no attribute 'is_quantized'" inside cumm.
    """
    try:
        from hi3d_sparc3d.ops import sparse_backend as upstream
    except Exception:
        return
    upstream._spconv_conv_class = None


def installed() -> bool:
    """Return whether this shim currently stands in for spconv."""
    return _INSTALLED


def uninstall() -> bool:
    """Put the real spconv modules back when this shim replaced them."""
    global _INSTALLED, _REAL_MODULES
    if not _INSTALLED:
        return False
    for name, module in (_REAL_MODULES or {}).items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module
    _REAL_MODULES = None
    _INSTALLED = False
    _reset_upstream()
    return True


def install(force=False):
    """Install this shim as the spconv module (always when force=True)."""
    global _INSTALLED, _REAL_MODULES
    if not force and not _INSTALLED:
        try:
            import spconv  # noqa: F401
            return False
        except Exception:
            pass
    if _INSTALLED:
        return False
    _REAL_MODULES = {name: sys.modules.get(name) for name in _MODULE_NAMES}
    module = types.ModuleType("spconv")
    pytorch = types.ModuleType("spconv.pytorch")
    ops = types.ModuleType("spconv.pytorch.ops")
    core = types.ModuleType("spconv.pytorch.core")
    pytorch.SubMConv3d = SubMConv3d
    pytorch.SparseConvTensor = SparseConvTensor
    pytorch.ConvAlgo = _ConvAlgo
    ops.get_indice_pairs = _unsupported
    core.IndiceData = object
    core.SparseConvTensor = SparseConvTensor
    pytorch.ops = ops
    pytorch.core = core
    module.pytorch = pytorch
    module.SubMConv3d = SubMConv3d
    module.SparseConvTensor = SparseConvTensor
    module.ConvAlgo = _ConvAlgo
    sys.modules["spconv"] = module
    sys.modules["spconv.pytorch"] = pytorch
    sys.modules["spconv.pytorch.ops"] = ops
    sys.modules["spconv.pytorch.core"] = core
    _INSTALLED = True
    _reset_upstream()
    return True