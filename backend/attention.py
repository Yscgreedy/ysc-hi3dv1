"""Attention backend selection for Hi3D transformers."""
from __future__ import annotations

import torch


class SDPACompat:
    """Fused SDPA path that mimics flash-attn packed varlen calls."""

    BACKENDS = None

    @classmethod
    def _context(cls, q):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        if cls.BACKENDS is not None:
            return sdpa_kernel(cls.BACKENDS)
        if q.is_cuda:
            return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
        return sdpa_kernel([SDPBackend.MATH])

    @classmethod
    def _run(cls, q, k, v, scale=None):
        import torch.nn.functional as F

        with cls._context(q):
            return F.scaled_dot_product_attention(
                q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                dropout_p=0.0, scale=scale,
            )[0].transpose(0, 1)

    @classmethod
    def flash_attn_varlen_func(cls, q, k, v, cu_q, cu_k, max_q, max_k, dropout_p=0.0,
                               softmax_scale=None, causal=False, **kw):
        if dropout_p or causal or kw:
            raise ValueError("Hi3D attention only uses plain packed varlen calls")
        if cu_q.shape[0] == 2 and cu_k.shape[0] == 2:
            return cls._run(q, k, v, scale=softmax_scale)
        qs, ks = cu_q.tolist(), cu_k.tolist()
        return torch.cat(
            [cls._run(q[a:b], k[c:d], v[c:d], scale=softmax_scale) for a, b, c, d in zip(qs, qs[1:], ks, ks[1:])]
        )

    @classmethod
    def flash_attn_varlen_qkvpacked_func(cls, qkv, cu_seqlens, max_seqlen, dropout_p=0.0,
                                         softmax_scale=None, causal=False, **kw):
        if dropout_p or causal or kw:
            raise ValueError("Hi3D attention only uses plain packed varlen calls")
        if cu_seqlens.shape[0] == 2:
            return cls._run(*qkv.unbind(1), scale=softmax_scale)
        spans = cu_seqlens.tolist()
        lengths = [b - a for a, b in zip(spans, spans[1:])]
        if lengths and len(set(lengths)) == 1 and lengths[0] and len(lengths) > 1:
            import torch.nn.functional as F

            packed = qkv.reshape(len(lengths), lengths[0], 3, *qkv.shape[2:])
            q, k, v = [packed[:, :, i].transpose(1, 2) for i in range(3)]
            with cls._context(q):
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=softmax_scale)
            return out.transpose(1, 2).reshape(-1, *qkv.shape[2:])
        return torch.cat([cls._run(*qkv[a:b].unbind(1), scale=softmax_scale) for a, b in zip(spans, spans[1:])])

    @classmethod
    def flash_attn_varlen_kvpacked_func(cls, q, kv, cu_q, cu_k, max_q, max_k, dropout_p=0.0,
                                        softmax_scale=None, causal=False, **kw):
        if dropout_p or causal or kw:
            raise ValueError("Hi3D attention only uses plain packed varlen calls")
        if cu_q.shape[0] == 2 and cu_k.shape[0] == 2:
            return cls._run(q, *kv.unbind(1), scale=softmax_scale)
        qs, ks = cu_q.tolist(), cu_k.tolist()
        return torch.cat(
            [cls._run(q[a:b], *kv[c:d].unbind(1), scale=softmax_scale) for a, b, c, d in zip(qs, qs[1:], ks, ks[1:])]
        )


class SageCompat(SDPACompat):
    """SageAttention (INT8 QK) packed varlen path, with SDPA fallback."""

    _warned = False

    @classmethod
    def _sage(cls, q, k, v, cu_q, cu_k, max_q, max_k, scale):
        from sageattention import sageattn_varlen

        if q.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError('sageattention needs fp16/bf16')
        kwargs = {} if scale is None else {'sm_scale': scale}
        return sageattn_varlen(
            q.contiguous(), k.contiguous(), v.contiguous(),
            cu_q.to(torch.int32), cu_k.to(torch.int32), int(max_q), int(max_k),
            is_causal=False, **kwargs,
        )

    @classmethod
    def flash_attn_varlen_func(cls, q, k, v, cu_q, cu_k, max_q, max_k, dropout_p=0.0,
                               softmax_scale=None, causal=False, **kw):
        if dropout_p or causal or kw:
            raise ValueError("Hi3D attention only uses plain packed varlen calls")
        try:
            return cls._sage(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale)
        except Exception as error:
            if not cls._warned:
                print('[Hi3D] sageattention unavailable here, falling back to SDPA: ' + str(error)[:200], flush=True)
                cls._warned = True
            return SDPACompat.flash_attn_varlen_func(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p, softmax_scale, causal, **kw)

    @classmethod
    def flash_attn_varlen_qkvpacked_func(cls, qkv, cu_seqlens, max_seqlen, dropout_p=0.0,
                                         softmax_scale=None, causal=False, **kw):
        if dropout_p or causal or kw:
            raise ValueError("Hi3D attention only uses plain packed varlen calls")
        try:
            return cls._sage(qkv[:, 0], qkv[:, 1], qkv[:, 2], cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, softmax_scale)
        except Exception as error:
            if not cls._warned:
                print('[Hi3D] sageattention unavailable here, falling back to SDPA: ' + str(error)[:200], flush=True)
                cls._warned = True
            return SDPACompat.flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p, softmax_scale, causal, **kw)

    @classmethod
    def flash_attn_varlen_kvpacked_func(cls, q, kv, cu_q, cu_k, max_q, max_k, dropout_p=0.0,
                                        softmax_scale=None, causal=False, **kw):
        if dropout_p or causal or kw:
            raise ValueError("Hi3D attention only uses plain packed varlen calls")
        try:
            return cls._sage(q, kv[:, 0], kv[:, 1], cu_q, cu_k, max_q, max_k, softmax_scale)
        except Exception as error:
            if not cls._warned:
                print('[Hi3D] sageattention unavailable here, falling back to SDPA: ' + str(error)[:200], flush=True)
                cls._warned = True
            return SDPACompat.flash_attn_varlen_kvpacked_func(q, kv, cu_q, cu_k, max_q, max_k, dropout_p, softmax_scale, causal, **kw)

class SDPAMath(SDPACompat):
    """Math-only fallback, useful for debugging numerics."""

    @classmethod
    def _context(cls, q):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel([SDPBackend.MATH])


def available():
    names = ["sdpa", "math"]
    try:
        import sageattention  # noqa: F401
        names.insert(0, "sage")
    except Exception:
        pass
    try:
        import flash_attn  # noqa: F401
        names.insert(0, "flash")
    except Exception:
        pass
    return names


def resolve(name):
    if name == "auto":
        avail = available()
        name = "flash" if "flash" in avail else ("sage" if "sage" in avail else "sdpa")
    if name == "sage":
        try:
            import sageattention  # noqa: F401
        except Exception as error:
            print("[Hi3D] sageattention missing, using sdpa: " + str(error)[:160], flush=True)
            return SDPACompat, "sdpa"
        return SageCompat, "sage"
    if name == "flash":
        import flash_attn

        return flash_attn, name
    if name == "sdpa":
        return SDPACompat, name
    if name == "math":
        return SDPAMath, name
    raise ValueError("unknown attention backend: " + str(name))


_ORIGINAL = None
"""Functions the model modules were imported with, kept from the first install."""

_APPLIED = None
"""Implementation currently bound to the hooks; re-installing it rewrites nothing."""


def install(name):
    """Point the model attention hooks at the requested backend.

    ``resolve`` keeps its behaviour: a missing flash-attn or sageattention still
    resolves or falls back exactly as before. The first call records the functions
    the model modules were imported with, so :func:`restore` can hand the process back.
    """
    global _ORIGINAL, _APPLIED
    from hi3d_sparc3d.models.autoencoders import blocks
    from hi3d_sparc3d.nn.sparse.attention import full_attn

    impl, resolved = resolve(name)
    if _APPLIED is impl:
        return resolved
    if _ORIGINAL is None:
        _ORIGINAL = (full_attn._flash_attn, blocks._flash_attn)
    full_attn._flash_attn = lambda: impl
    blocks._flash_attn = lambda: impl
    _APPLIED = impl
    return resolved


def restore():
    """Undo :func:`install`, putting the hooks back on their imported functions.

    Returns:
        Whether an install was in effect.
    """
    global _ORIGINAL, _APPLIED
    if _ORIGINAL is None:
        return False
    from hi3d_sparc3d.models.autoencoders import blocks
    from hi3d_sparc3d.nn.sparse.attention import full_attn

    full_attn._flash_attn, blocks._flash_attn = _ORIGINAL
    _ORIGINAL = None
    _APPLIED = None
    return True
