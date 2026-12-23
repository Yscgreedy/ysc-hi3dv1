"""ComfyUI nodes for Hi3D v1.0 geometry refinement."""
from __future__ import annotations

import json
from pathlib import Path

from . import runtime
from .backend import weights

MESH_SUFFIXES = {".glb", ".gltf", ".ply", ".stl", ".obj"}


class Hi3Dv1Loader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_root": ("STRING", {"default": "", "tooltip": "folder 布局填 ComfyUI/models/Hi3D（或留空自动找）。comfy 布局填 models 根目录，留空即默认。"}),
                "layout": (["auto", "folder", "comfy"], {"default": "auto", "tooltip": "folder = models/Hi3D/{hi3d,dino,clip}；comfy = diffusion_models / vae / clip_vision 标准目录。"}),
                "sparse_backend": (["auto", "spconv", "torch"], {"default": "auto", "tooltip": "torch = 纯 PyTorch 子流形卷积，不再需要 CUDA 12 的 spconv。"}),
                "attention": (["auto", "sage", "flash", "sdpa", "math"], {"default": "auto", "tooltip": "sage = SageAttention INT8（算子级约 2.6x）；flash 需要 flash-attn；sdpa 是安全回退。"}),
                "token_budget": (["100%", "75%", "50%"], {"default": "100%", "tooltip": "稀疏 token 预算缩放；越低越快，细节越少。"}),
                "face_target": (["1M", "500k", "300k", "raw"], {"default": "1M", "tooltip": "输出面数上限；raw 跳过 pyfqmr 抽面（适合下游重拓扑）。"}),
                "scheduler": (["heun", "euler"], {"default": "heun", "tooltip": "heun 官方二阶；euler 少一次前向，约快 30-40%。"}),
                "accel": (["off", "default", "reduce-overhead", "max-autotune"], {"default": "off", "tooltip": "torch.compile。reduce-overhead 会尝试 CUDA graph，仅在关闭 cpu_offload 时有意义。"}),
                "cpu_offload": ("BOOLEAN", {"default": True, "tooltip": "逐模块上显存，8GB 卡必需。"}),
                "keep_loaded": ("BOOLEAN", {"default": False, "tooltip": "连续出图保留模型，省一次约 40s 的加载。"}),
            },
            "optional": {
                "weight_dtype": (["fp16", "fp8_e4m3fn"], {"default": "fp16", "tooltip": "Transformer Block 权重量化；fp8_e4m3fn 省约 1.8GB 显存，8GB 卡跑 1024 推荐。"}),
            },
        }

    RETURN_TYPES = ("HI3D_PIPE",)
    RETURN_NAMES = ("model",)
    FUNCTION = "build"
    CATEGORY = "YSC/Hi3D"

    def build(self, model_root="", layout="auto", sparse_backend="auto", attention="auto",
              scheduler="heun", token_budget="100%", face_target="1M", accel="off",
              cpu_offload=True, keep_loaded=False, weight_dtype="fp16"):
        root = runtime.resolve_root(model_root)
        resolved_layout = weights.detect_layout(root) if layout == "auto" else layout
        if resolved_layout == weights.COMFY_LAYOUT and root.name.lower() == "hi3d" and (root / "hi3d").is_dir():
            root = root.parent
        absent = weights.missing(root, resolved_layout)
        if absent:
            raise FileNotFoundError("Hi3D 权重不完整（" + resolved_layout + "）：" + ", ".join(absent[:4]))
        return (runtime.Pipeline(root, resolved_layout, sparse_backend, attention, accel,
                                 bool(cpu_offload), bool(keep_loaded), scheduler,
                                 float(token_budget.rstrip("%")) / 100.0,
                                 {"1M": 1000000, "500k": 500000, "300k": 300000, "raw": 0}[face_target],
                                 weight_dtype=weight_dtype),)

    @classmethod
    def IS_CHANGED(cls, model_root="", layout="auto", sparse_backend="auto", attention="auto",
                   token_budget="100%", face_target="1M", scheduler="heun", accel="off",
                   cpu_offload=True, keep_loaded=False, weight_dtype="fp16"):
        root = runtime.resolve_root(model_root)
        return "|".join(map(str, (
            root, layout, sparse_backend, attention, token_budget,
            face_target, scheduler, accel, bool(cpu_offload), bool(keep_loaded), weight_dtype
        )))


class Hi3Dv1CoarseMesh:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        root = Path(folder_paths.get_input_directory())
        files = sorted(
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in MESH_SUFFIXES
        )
        return {"required": {"mesh_file": (files or ["put a coarse mesh in ComfyUI/input/"], {"tooltip": "GLB / GLTF / PLY / STL / OBJ"})}}

    RETURN_TYPES = ("MESH",)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "load"
    CATEGORY = "YSC/Hi3D"

    @classmethod
    def _path(cls, mesh_file):
        import folder_paths

        root = Path(folder_paths.get_input_directory()).resolve()
        path = Path(folder_paths.get_annotated_filepath(mesh_file)).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() not in MESH_SUFFIXES or not path.is_file():
            raise ValueError("请选择 ComfyUI/input 下的 GLB / GLTF / PLY / STL / OBJ 粗模")
        return path

    def load(self, mesh_file):
        import trimesh

        path = self._path(mesh_file)
        scene = trimesh.load(path, force="mesh", process=False, resolver={}, allow_remote=False, skip_materials=True)
        if isinstance(scene, trimesh.Scene):
            scene = scene.to_geometry() if hasattr(scene, "to_geometry") else scene.dump(concatenate=True)
        if not isinstance(scene, trimesh.Trimesh):
            raise ValueError("文件里没有可用的三角网格")
        vertices, faces = runtime.mesh_arrays(scene)
        del scene
        return (runtime.to_mesh_value(trimesh.Trimesh(vertices, faces, process=False)),)

    @classmethod
    def IS_CHANGED(cls, mesh_file):
        try:
            stat = cls._path(mesh_file).stat()
        except (ValueError, OSError):
            return ""
        return f"{stat.st_size}|{stat.st_mtime_ns}"

    @classmethod
    def VALIDATE_INPUTS(cls, mesh_file):
        try:
            cls._path(mesh_file)
            return True
        except ValueError as error:
            return str(error)


class Hi3Dv1Refine:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("HI3D_PIPE",),
                "image": ("IMAGE",),
                "mesh": ("MESH",),
                "resolution": ([512, 1024, 1536], {"default": 512}),
                "steps": ("INT", {"default": 25, "min": 1, "max": 100}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 53 - 1}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "1 = 透明；参考图自带 alpha 也会保留。"}),
                "start_resolution": (["auto", "64", "128"], {"default": "auto", "tooltip": "128 = 跳过 512 pass 直接在 1024 精修（要求 resolution >= 1024 且粗模轮廓准确）。"}),
                "preserve_coarse_transform": ("BOOLEAN", {"default": False, "tooltip": "把输出网格还原到输入粗模的中心与尺度，便于直接对齐多视图烘焙。"}),
                "min_component_ratio": ("FLOAT", {"default": 0.005, "min": 0.0, "max": 0.5, "step": 0.001, "tooltip": "连通块保留面数比例下限；0.0 保留所有细小部件。"}),
                "cfg_min_t": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.01, "step": 0.05, "tooltip": "启用双倍 CFG 的最小时间阈值；提高可减少 NFE 加速采样。"}),
            },
        }

    RETURN_TYPES = ("MESH", "STRING")
    RETURN_NAMES = ("refined_mesh", "report_json")
    FUNCTION = "refine"
    CATEGORY = "YSC/Hi3D"

    def refine(self, model, image, mesh, resolution, steps, seed, mask=None,
               start_resolution="auto", preserve_coarse_transform=False,
               min_component_ratio=0.005, cfg_min_t=0.7):
        import trimesh

        pil = runtime.image_to_pil(image, mask)
        vertices, faces = runtime.mesh_arrays(mesh)
        refined, report = model.refine(
            pil,
            trimesh.Trimesh(vertices, faces, process=False),
            int(resolution),
            int(steps),
            int(seed),
            start_resolution=start_resolution,
            preserve_coarse_transform=bool(preserve_coarse_transform),
            min_component_ratio=float(min_component_ratio),
            cfg_min_t=float(cfg_min_t),
        )
        return (runtime.to_mesh_value(refined), json.dumps(report, ensure_ascii=False))


class Hi3Dv1PackLayout:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source_root": ("STRING", {"default": "Hi3D", "tooltip": "含 hi3d/、dino/、clip/ 的目录（相对 models）。"}),
            "dry_run": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "pack"
    CATEGORY = "YSC/Hi3D"
    OUTPUT_NODE = True

    def pack(self, source_root, dry_run=True):
        import folder_paths

        base = Path(folder_paths.models_dir)
        source = Path(source_root)
        if not source.is_absolute():
            source = base / source
        if dry_run:
            lines = [str(p) for p in weights.comfy_paths(base).values()]
            return ("将写入：\n" + "\n".join(lines),)
        written = weights.pack(source, base)
        return ("已写入 %d 个文件：\n%s" % (len(written), "\n".join(written)),)


NODE_CLASS_MAPPINGS = {
    "Hi3Dv1Loader": Hi3Dv1Loader,
    "Hi3Dv1CoarseMesh": Hi3Dv1CoarseMesh,
    "Hi3Dv1Refine": Hi3Dv1Refine,
    "Hi3Dv1PackLayout": Hi3Dv1PackLayout,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Hi3Dv1Loader": "Hi3D v1.0 · 模型加载",
    "Hi3Dv1CoarseMesh": "Hi3D v1.0 · 粗模",
    "Hi3Dv1Refine": "Hi3D v1.0 · 几何精修",
    "Hi3Dv1PackLayout": "Hi3D v1.0 · 迁移到标准模型目录",
}