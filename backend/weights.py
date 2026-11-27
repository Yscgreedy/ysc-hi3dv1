"""Weight discovery and loading for the two supported layouts."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

FOLDER_LAYOUT = "folder"
COMFY_LAYOUT = "comfy"

COMPONENTS = {
    "transformer_512": ("diffusion_models", "hi3d_transformer_512.safetensors"),
    "transformer_1024": ("diffusion_models", "hi3d_transformer_1024.safetensors"),
    "vae": ("vae", "hi3d_sparse_vae.safetensors"),
    "dino": ("clip_vision", "hi3d_dino_vitl14.safetensors"),
    "clip": ("clip_vision", "hi3d_clip_vitl14.safetensors"),
}


def models_dir():
    import folder_paths

    return Path(folder_paths.models_dir)


def sidecar(path):
    return Path(str(path) + ".hi3d.json")


def read_sidecar(path):
    data = sidecar(path)
    if not data.is_file():
        raise FileNotFoundError("missing Hi3D sidecar config: " + str(data))
    with data.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def comfy_paths(root=None):
    base = Path(root) if root else models_dir()
    return {name: base / sub / filename for name, (sub, filename) in COMPONENTS.items()}


def detect_layout(root):
    root = Path(root)
    if (root / "hi3d/model_index.json").is_file() and (root / "dino/model.safetensors").is_file():
        return FOLDER_LAYOUT
    if (root / "hi3d/model_index.json").is_file():
        return FOLDER_LAYOUT
    return COMFY_LAYOUT


def missing(root, layout):
    root = Path(root)
    if layout == FOLDER_LAYOUT:
        wanted = [
            "hi3d/model_index.json",
            "hi3d/scheduler/scheduler_config.json",
            "hi3d/vae/config.json",
            "hi3d/vae/model.safetensors",
            "hi3d/transformer_512/config.json",
            "hi3d/transformer_512/model.safetensors",
            "hi3d/transformer_1024/config.json",
            "hi3d/transformer_1024/model.safetensors",
            "dino/config.json",
            "dino/model.safetensors",
            "clip/config.json",
            "clip/model.safetensors",
        ]
        return [rel for rel in wanted if not (root / rel).is_file()]
    absent = []
    for name, path in comfy_paths(root).items():
        if not path.is_file():
            absent.append(str(path))
        elif not sidecar(path).is_file():
            absent.append(str(sidecar(path)))
    return absent


def _stage_encoder(weights_path, config, tag, cache_root):
    """Expose one safetensors file as a transformers-style directory."""
    weights_path = Path(weights_path)
    stat = weights_path.stat()
    key = f"{tag}-{int(stat.st_mtime)}-{stat.st_size}"
    target = Path(cache_root) / key
    model_file = target / "model.safetensors"
    if model_file.is_file() and model_file.stat().st_size == stat.st_size:
        return target
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    try:
        os.link(weights_path, model_file)
    except OSError:
        shutil.copyfile(weights_path, model_file)
    with (target / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False)
    return target


def load_components(root, layout, cache_root, scheduler_name="heun"):
    """Return transformer_512, transformer_1024 loader, vae, conditioner and scheduler."""
    root = Path(root)
    if layout == FOLDER_LAYOUT:
        from hi3d_sparc3d.pipelines import loader as upstream

        transformer = upstream.load_transformer(root / "hi3d", "transformer_512")
        vae = upstream.load_vae(root / "hi3d")
        conditioner = upstream.load_conditioner(
            cache_dir=None,
            local_files_only=True,
            dino_model_id=root / "dino",
            clip_model_id=root / "clip",
        )
        scheduler = _build_scheduler(scheduler_name, upstream._read_json(root / "hi3d/scheduler/scheduler_config.json"))
        load_1024 = lambda: upstream.load_transformer(root / "hi3d", "transformer_1024")
        return transformer, load_1024, vae, conditioner, scheduler

    from safetensors.torch import load_file
    from hi3d_sparc3d.models.autoencoders.config import load_sparconv_vae
    from hi3d_sparc3d.models.conditioners.image import ImageConditioner
    from hi3d_sparc3d.models.transformers import Sparc3DTransformer, Sparc3DTransformerConfig
    from hi3d_sparc3d.schedulers.flow_match_heun import FlowMatchHeunScheduler

    paths = comfy_paths(root)
    meta_512 = read_sidecar(paths["transformer_512"])
    meta_1024 = read_sidecar(paths["transformer_1024"])
    meta_vae = read_sidecar(paths["vae"])

    def build_transformer(path, meta):
        model = Sparc3DTransformer(Sparc3DTransformerConfig.from_dict(meta["config"]))
        model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
        return model.to("cpu").eval()

    transformer = build_transformer(paths["transformer_512"], meta_512)
    load_1024 = lambda: build_transformer(paths["transformer_1024"], meta_1024)
    vae = load_sparconv_vae(paths["vae"], meta_vae["config"], device="cpu")
    scheduler_cfg = dict(meta_512.get("scheduler", {"num_inference_steps": 25, "sigma_min": 0.002, "time_rescale_factor": 2.0}))
    scheduler_cfg.pop("_class_name", None)
    scheduler = _build_scheduler(scheduler_name, scheduler_cfg)
    dino_dir = _stage_encoder(paths["dino"], read_sidecar(paths["dino"])["config"], "dino", cache_root)
    clip_dir = _stage_encoder(paths["clip"], read_sidecar(paths["clip"])["config"], "clip", cache_root)
    conditioner = ImageConditioner(
        cache_dir=None,
        local_files_only=True,
        dino_model_id=dino_dir,
        clip_model_id=clip_dir,
    ).to("cpu").eval()
    return transformer, load_1024, vae, conditioner, scheduler


def _build_scheduler(name, cfg):
    from hi3d_sparc3d.schedulers.flow_match_euler import FlowMatchEulerScheduler
    from hi3d_sparc3d.schedulers.flow_match_heun import FlowMatchHeunScheduler

    values = dict(cfg)
    values.pop("_class_name", None)
    values = {k: v for k, v in values.items() if k in ("num_inference_steps", "sigma_min", "time_rescale_factor")}
    cls = FlowMatchEulerScheduler if name == "euler" else FlowMatchHeunScheduler
    return cls(**values)

def pack(source_root, target_models, reuse_encoders=True):
    """Lay the folder-layout weights out in ComfyUI standard model folders."""
    source_root = Path(source_root)
    target_models = Path(target_models)
    paths = comfy_paths(target_models)
    written = []

    def link(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
        written.append(str(dst))

    def dump(obj, path):
        with path.open("w", encoding="utf-8") as handle:
            json.dump(obj, handle, ensure_ascii=False, indent=1)

    scheduler = json.loads((source_root / "hi3d/scheduler/scheduler_config.json").read_text(encoding="utf-8"))
    for name in ("transformer_512", "transformer_1024"):
        config = json.loads((source_root / f"hi3d/{name}/config.json").read_text(encoding="utf-8"))
        link(source_root / f"hi3d/{name}/model.safetensors", paths[name])
        meta = {"kind": name, "config": config, "source": "t8star/Hi3d-Comfy"}
        if name == "transformer_512":
            meta["scheduler"] = scheduler
        dump(meta, sidecar(paths[name]))

    vae_cfg = json.loads((source_root / "hi3d/vae/config.json").read_text(encoding="utf-8"))
    link(source_root / "hi3d/vae/model.safetensors", paths["vae"])
    dump({"kind": "vae", "config": vae_cfg}, sidecar(paths["vae"]))

    for enc in ("dino", "clip"):
        cfg = json.loads((source_root / f"{enc}/config.json").read_text(encoding="utf-8"))
        link(source_root / f"{enc}/model.safetensors", paths[enc])
        dump({"kind": enc, "config": cfg}, sidecar(paths[enc]))
    return written