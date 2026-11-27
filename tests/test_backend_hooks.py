"""Check the reversible backend hooks behind the Hi3D pipeline.

No weights, no GPU: the attention hooks, the spconv shim and the pipeline cache key
are exercised directly. Run with the ComfyUI python:

    & <ComfyUI>/python/python.exe ComfyUI/custom_nodes/ysc-hi3dv1/tests/test_backend_hooks.py
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# Import runtime.py as part of a package so its relative imports resolve without
# running the plugin __init__, which needs ComfyUI itself.
PACKAGE = types.ModuleType("hi3d_node")
PACKAGE.__path__ = [str(REPO)]
sys.modules["hi3d_node"] = PACKAGE

from hi3d_node.backend import attention, sparse  # noqa: E402
from hi3d_sparc3d.models.autoencoders import blocks  # noqa: E402
from hi3d_sparc3d.nn.sparse.attention import full_attn  # noqa: E402
from hi3d_sparc3d.ops import sparse_backend  # noqa: E402

runtime = importlib.import_module("hi3d_node.runtime")


def report(label, detail=""):
    print(("[ok] " + label + (": " + detail if detail else "")), flush=True)


def expect(error, call):
    """Return the exception ``call`` raised, failing when it returns quietly."""
    try:
        call()
    except error as raised:
        return raised
    raise AssertionError("expected " + error.__name__)


def check_attention_hooks():
    original_attn, original_blocks = full_attn._flash_attn, blocks._flash_attn

    assert attention.install("sdpa") == "sdpa"
    assert full_attn._flash_attn() is attention.SDPACompat
    assert blocks._flash_attn() is attention.SDPACompat

    applied_attn, applied_blocks = full_attn._flash_attn, blocks._flash_attn
    assert attention.install("sdpa") == "sdpa"
    assert full_attn._flash_attn is applied_attn, "repeat install rewrote the hook"
    assert blocks._flash_attn is applied_blocks, "repeat install rewrote the hook"
    report("install(sdpa) binds both hooks and repeats without rewriting")

    resolved = attention.install("sage")
    assert resolved in ("sage", "sdpa"), resolved
    expected = attention.SageCompat if resolved == "sage" else attention.SDPACompat
    assert full_attn._flash_attn() is expected
    assert blocks._flash_attn() is expected
    report("install(sage) switches both hooks", "resolved=" + resolved)

    if "flash" in attention.available():
        assert attention.install("flash") == "flash"
        assert full_attn._flash_attn().__name__ == "flash_attn"
        assert blocks._flash_attn().__name__ == "flash_attn"
        report("install(flash) binds the real flash-attn module")
    else:
        expect(ImportError, lambda: attention.install("flash"))
        report("install(flash) without the wheel raises as resolve did")

    attention.install("math")
    expect(ValueError, lambda: attention.install("bogus"))
    assert full_attn._flash_attn() is attention.SDPAMath, "failed install changed the hook"
    report("install(unknown) raises without touching the hooks")

    assert attention.restore() is True
    assert full_attn._flash_attn is original_attn
    assert blocks._flash_attn is original_blocks
    assert attention.restore() is False
    assert full_attn._flash_attn is original_attn
    report("restore() puts the imported functions back", "second restore is a no-op")

    attention.install("sdpa")
    attention.restore()
    assert full_attn._flash_attn is original_attn, "restore captured a patched hook"
    report("install/restore round trip keeps the first originals")


def check_sparse_shim():
    names = sparse._MODULE_NAMES
    before = {name: sys.modules.get(name) for name in names}
    assert sparse.installed() is False

    stale = object()
    sparse_backend._spconv_conv_class = stale
    assert sparse.install(force=True) is True
    assert sparse.installed() is True
    assert sparse_backend._spconv_conv_class is None, "vendored conv cache survived install"
    assert sys.modules["spconv"].SubMConv3d is sparse.SubMConv3d
    assert sys.modules["spconv"].SparseConvTensor is sparse.SparseConvTensor
    assert sys.modules["spconv.pytorch"].ConvAlgo is sparse._ConvAlgo
    assert sys.modules["spconv.pytorch.ops"].get_indice_pairs is sparse._unsupported
    assert sys.modules["spconv.pytorch.core"].SparseConvTensor is sparse.SparseConvTensor
    assert sparse.install(force=True) is False, "install is not idempotent"
    report("install(force=True) replaces all four names and clears the conv cache")

    assert sparse.uninstall() is True
    for name, module in before.items():
        assert sys.modules.get(name) is module, name + " was not restored"
    assert sparse.installed() is False
    assert sparse.uninstall() is False
    report("uninstall() restores the four names", "missing originals are dropped")

    try:
        import spconv  # noqa: F401
    except ImportError:
        report("install() without a real spconv leaves the shim in place")
        return
    assert sparse.install() is False
    assert sparse.installed() is False
    report("install() is a no-op while the real spconv is importable")


def check_build_time_capture():
    """SerializedAttention pins the implementation when it is constructed.

    That is why the backend is part of the cache key: the VAE half of a pipeline
    keeps the implementation it was built with, while the transformer half resolves
    at call time, so a cached pipeline may only be reused under its own backend.
    """
    original = full_attn._flash_attn
    attention.install("sdpa")
    sdpa_module = blocks.SerializedAttention(channels=64, num_heads=4, patch_size=48)
    assert sdpa_module._flash_attn is attention.SDPACompat
    assert full_attn._flash_attn() is attention.SDPACompat
    report("one build sees the same implementation on both sides")

    attention.install("math")
    math_module = blocks.SerializedAttention(channels=64, num_heads=4, patch_size=48)
    assert math_module._flash_attn is attention.SDPAMath
    assert sdpa_module._flash_attn is attention.SDPACompat, "construction-time capture changed"
    attention.restore()
    assert full_attn._flash_attn is original
    report("a rebuilt module follows the new backend, the old one stays pinned")


def check_cache_key():
    def key(backend):
        return runtime.Pipeline(REPO / "models", layout="folder", attention_backend=backend)._cache_key()

    sdpa, sage = key("sdpa"), key("sage")
    assert sdpa != sage
    assert len(sdpa) == len(sage)
    assert [a != b for a, b in zip(sdpa, sage)] == [False, False, False, True, False, False, False, False]
    assert key("sdpa") == sdpa
    report("cache key separates attention backends", str(sdpa[3]) + " != " + str(sage[3]))


def check_backend_lifecycle():
    original_attn = full_attn._flash_attn

    # A cached pipeline keeps its own backend installed even if another load
    # switched the hooks in between.
    pipe = runtime.Pipeline(REPO / "models", layout="folder", sparse_backend="spconv", attention_backend="sdpa")
    cached = object()
    runtime._CACHE[pipe._cache_key()] = cached
    attention.install("math")
    assert pipe._load(lambda: None) is cached
    assert full_attn._flash_attn() is attention.SDPACompat, "cache hit left the previous backend"
    runtime._CACHE.pop(pipe._cache_key())
    attention.restore()
    report("a cache hit reinstalls the pipeline backend before reuse")

    def boom(self, key, interrupt):
        raise RuntimeError("build failed")

    failing = runtime.Pipeline(REPO / "models", layout="folder", sparse_backend="torch", attention_backend="sage")
    failing._build = types.MethodType(boom, failing)
    reason = expect(RuntimeError, lambda: failing._load(lambda: None))
    assert str(reason) == "build failed"
    assert sparse.installed() is False, "shim left installed after a failed build"
    assert full_attn._flash_attn is original_attn, "hooks left installed after a failed build"
    report("a failed build restores both backends")

    # A cached pipeline must keep the swaps live: the 1024 transformer is built
    # lazily during the run.
    attention.install("sdpa")
    sparse.install(force=True)
    runtime._CACHE["probe"] = object()
    runtime._drop_backends()
    assert sparse.installed() is True
    assert full_attn._flash_attn() is attention.SDPACompat
    runtime._CACHE.pop("probe")
    runtime._drop_backends()
    assert sparse.installed() is False
    assert full_attn._flash_attn is original_attn
    report("_drop_backends() waits for the last cached pipeline")


def main():
    assert not runtime._CACHE
    check_attention_hooks()
    check_sparse_shim()
    check_build_time_capture()
    check_cache_key()
    check_backend_lifecycle()
    sparse.uninstall()
    attention.restore()
    print("all backend hook checks passed", flush=True)


if __name__ == "__main__":
    main()
