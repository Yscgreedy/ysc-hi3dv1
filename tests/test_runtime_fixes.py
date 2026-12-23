"""Regression tests for runtime/lifecycle fixes and optional-dependency cleanup.

Run with:
    python tests/test_runtime_fixes.py
"""
from __future__ import annotations

import importlib
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

PACKAGE = types.ModuleType("hi3d_node")
PACKAGE.__path__ = [str(REPO)]
sys.modules["hi3d_node"] = PACKAGE

runtime = importlib.import_module("hi3d_node.runtime")
pipeline_factory = importlib.import_module("hi3d_node.pipeline_factory")
weights = importlib.import_module("hi3d_node.backend.weights")


def report(label: str) -> None:
    print("[ok] " + label, flush=True)


def check_mesh_arrays_batched_counts() -> None:
    # Case 1: V < F (3 valid vertices padded to 5, 4 valid faces padded to 6)
    verts_pad = np.zeros((1, 5, 3), dtype=np.float32)
    verts_pad[0, :3] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    faces_pad = np.zeros((1, 6, 3), dtype=np.int64)
    faces_pad[0, :4] = [[0, 1, 2], [0, 2, 1], [1, 2, 0], [2, 1, 0]]
    mesh = types.SimpleNamespace(
        vertices=verts_pad,
        faces=faces_pad,
        vertex_counts=np.array([3]),
        face_counts=np.array([4]),
    )
    v, f = runtime.mesh_arrays(mesh)
    assert v.shape == (3, 3), v.shape
    assert f.shape == (4, 3), f.shape
    report("mesh_arrays slices V and F independently when V < F")

    # Case 2: V > F (4 valid vertices padded to 6, 2 valid faces padded to 5)
    verts_pad2 = np.zeros((1, 6, 3), dtype=np.float32)
    verts_pad2[0, :4] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    faces_pad2 = np.zeros((1, 5, 3), dtype=np.int64)
    faces_pad2[0, :2] = [[0, 1, 2], [0, 1, 3]]
    mesh2 = types.SimpleNamespace(
        vertices=verts_pad2,
        faces=faces_pad2,
        vertex_counts=np.array([4]),
        face_counts=np.array([2]),
    )
    v2, f2 = runtime.mesh_arrays(mesh2)
    assert v2.shape == (4, 3), v2.shape
    assert f2.shape == (2, 3), f2.shape
    report("mesh_arrays slices V and F independently when V > F")

    # Case 3: invalid count raises ValueError
    bad = types.SimpleNamespace(
        vertices=verts_pad2,
        faces=faces_pad2,
        vertex_counts=np.array([10]),
        face_counts=np.array([2]),
    )
    try:
        runtime.mesh_arrays(bad)
    except ValueError:
        report("mesh_arrays rejects out-of-range vertex_counts")
    else:
        raise AssertionError("expected ValueError for invalid vertex_counts")


def check_release_without_accelerate() -> None:
    class DummyModule:
        def __init__(self) -> None:
            self.moved_to_cpu = False

        def cpu(self) -> None:
            self.moved_to_cpu = True

    modules = {
        "conditioner": DummyModule(),
        "transformer_512": DummyModule(),
        "_transformer_1024": DummyModule(),
        "vae": DummyModule(),
    }
    pipe = types.SimpleNamespace(**modules)
    builder = pipeline_factory.PipelineBuilder(
        pipeline_factory.PipelineConfig(root=REPO, layout="comfy")
    )

    sentinel = object()
    prev = sys.modules.get("accelerate", sentinel)
    sys.modules["accelerate"] = None  # force ImportError if imported
    try:
        builder.release(pipe)
    finally:
        if prev is sentinel:
            sys.modules.pop("accelerate", None)
        else:
            sys.modules["accelerate"] = prev

    for name, mod in modules.items():
        assert mod.moved_to_cpu, f"{name} was not moved to CPU without accelerate"
    report("PipelineBuilder.release moves all modules to CPU without accelerate")


def check_stage_encoder_rebuilds_missing_config() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        weights_file = tmp_path / "model.safetensors"
        weights_file.write_bytes(b"0123456789")
        cache_root = tmp_path / "cache"
        cfg = {"hidden_size": 16}

        staged = weights._stage_encoder(weights_file, cfg, "dino", cache_root)
        assert (staged / "model.safetensors").is_file()
        assert (staged / "config.json").is_file()

        # Simulate an incomplete cache dir missing config.json
        (staged / "config.json").unlink()
        staged_again = weights._stage_encoder(weights_file, cfg, "dino", cache_root)
        assert staged_again == staged
        assert (staged_again / "config.json").is_file(), "missing config.json was not rebuilt"
    report("weights._stage_encoder rebuilds staged dir when config.json is missing")


def main() -> int:
    check_mesh_arrays_batched_counts()
    check_release_without_accelerate()
    check_stage_encoder_rebuilds_missing_config()
    print("all runtime fix checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
