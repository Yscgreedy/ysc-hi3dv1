# ysc-hi3dv1

在 ComfyUI 里跑 Hi3D v1.0 几何精修：给一张参考图和同一物体的粗模，输出细节更多的网格。
官方 SPARC3D 推理实现以源码形式内置在 `hi3d_sparc3d/`（独立包名，不与其他插件的 `sparc3d` 冲突）。

> 许可 / License：**本仓自有代码 MIT**（`LICENSE`）；MIT **不覆盖** `hi3d_sparc3d/`
> （Hi3D Open License Agreement v1.0）与模型权重。完整清单见 `THIRD_PARTY_NOTICES.md`。

## 安装 / Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Yscgreedy/ysc-hi3dv1.git
cd ysc-hi3dv1
pip install -r requirements.txt
```

准备好模型权重后重启 ComfyUI；依赖说明见下文"前置条件"。

## 简介

四个节点包住整条链路：加载模型（产出可复用的 `HI3D_PIPE`）、从 `ComfyUI/input` 读粗模、
参考图 + 粗模跑精修（返回网格和一份 JSON 运行报告）、把 folder 布局的权重铺进 ComfyUI 标准模型目录。

权重有两种布局：ComfyUI 标准目录（`comfy`）和原始目录树 `models/Hi3D/{hi3d,dino,clip}`（`folder`），
`auto` 按目录内容自动识别。稀疏卷积可以走 spconv，也可以走插件自带的纯 PyTorch 实现，后者不吃 CUDA 12 运行时。

## 前置条件 / Requirements

### 硬件与运行环境

- NVIDIA GPU，compute capability ≥ 8.0，CUDA 可用（不满足时精修节点启动前就报错）。
- 8GB 显存能跑 512；1024 会把显存顶到共享内存，见"已知限制"。
- torch 由 ComfyUI 提供，插件不自己装；其余依赖见 `requirements.txt`。
- Windows 上 `__init__.py` 会把 `site-packages` 下的 `nvidia/cuda_runtime/bin`、`nvidia/cuda_nvrtc/bin`、
  `torch/lib` 加进 DLL 搜索路径，供 spconv 扩展加载。

### 权重（comfy 布局，默认）

`layout = comfy`（`auto` 默认解析到它）时，权重直接放 ComfyUI 标准目录：

```text
<ComfyUI>/models/diffusion_models/hi3d_transformer_512.safetensors   (+ .hi3d.json)
<ComfyUI>/models/diffusion_models/hi3d_transformer_1024.safetensors  (+ .hi3d.json)
<ComfyUI>/models/vae/hi3d_sparse_vae.safetensors                     (+ .hi3d.json)
<ComfyUI>/models/clip_vision/hi3d_dino_vitl14.safetensors            (+ .hi3d.json)
<ComfyUI>/models/clip_vision/hi3d_clip_vitl14.safetensors            (+ .hi3d.json)
```

`.hi3d.json` 是同名 sidecar，存原始 config（transformer 结构 / vae 结构 / 编码器 config / scheduler）。
加载时按 sidecar 直接构造模型再 `load_state_dict(strict=True)`，所以 comfy 布局不需要原来的 `hi3d/` 目录树。
缺权重或缺 sidecar 时，加载节点会直接列出前几个缺失路径。

### 权重（folder 布局）

原始目录树仍可用：`<ComfyUI>/models/Hi3D/{hi3d,dino,clip}`，
其中 `hi3d/` 需要 `model_index.json`、`scheduler/`、`vae/`、`transformer_512/`、`transformer_1024/`。

### 依赖

必需：`torch`、`triton-windows`（Windows）/ `triton`、`numpy`、`scipy`、`trimesh`、`transformers`、
`accelerate`、`safetensors`、`huggingface-hub`、`Pillow`、`pyfqmr`。

`requirements.txt` 另外固定了 `spconv-cu126` 和 cu12 的 `nvidia-cuda-runtime` / `nvidia-cuda-nvrtc`：
只有 `sparse_backend=spconv`（或 `auto` 且装得上 spconv）才用得到，选 `torch` 时不依赖它们。

## 节点 / Nodes

| 节点 | 作用 | 输入 → 输出 |
|---|---|---|
| Hi3D v1.0 · 模型加载 | 解析权重布局、挑后端，产出可复用管线 | `model_root`/`layout`/`attention`/`sparse_backend`/`accel`/`cpu_offload` 等 → `HI3D_PIPE`（`model`） |
| Hi3D v1.0 · 粗模 | 从 `ComfyUI/input` 读粗模 | `mesh_file` → `MESH`（`mesh`） |
| Hi3D v1.0 · 几何精修 | 参考图 + 粗模 → 精修网格 + JSON 报告 | `model`/`image`/`mesh`/`resolution`/`steps`/`seed`（+ 可选 4 项） → `MESH`（`refined_mesh`）、`STRING`（`report_json`） |
| Hi3D v1.0 · 迁移到标准模型目录 | 把 folder 布局铺到标准目录（硬链接，零拷贝） | `source_root`/`dry_run` → `STRING`（`report`），输出节点 |

类名依次为 `Hi3Dv1Loader`、`Hi3Dv1CoarseMesh`、`Hi3Dv1Refine`、`Hi3Dv1PackLayout`，节点分类 `YSC/Hi3D`。

### 模型加载（`Hi3Dv1Loader`）

| 参数 | 取值 | 说明 |
|---|---|---|
| `model_root` | 字符串，默认空 | folder 布局填 `<ComfyUI>/models/Hi3D`；comfy 布局填 models 根目录。留空自动找；填了 `models/Hi3D` 也会上溯到 `models` |
| `layout` | `auto` / `folder` / `comfy` | `auto` 依据 `hi3d/model_index.json` 判断 |
| `sparse_backend` | `auto` / `spconv` / `torch` | `torch` = 纯 PyTorch 子流形卷积，不再需要 spconv / CUDA 12 |
| `attention` | `auto` / `sage` / `flash` / `sdpa` / `math` | 见"注意力后端" |
| `token_budget` | `100%` / `75%` / `50%` | 缩放稀疏 token 预算，越低越快、细节越少 |
| `face_target` | `1M` / `500k` / `300k` / `raw` | 输出面数上限；`raw` 跳过 pyfqmr 抽面 |
| `scheduler` | `heun` / `euler` | `euler` 少一次前向，约快 30~40% |
| `accel` | `off` / `default` / `reduce-overhead` / `max-autotune` | torch.compile，见"加速与显存" |
| `cpu_offload` | 布尔，默认 true | 阶段级 offload，8GB 卡必需 |
| `keep_loaded` | 布尔，默认 false | 连续出图时保留模型，省一次加载 |
| `weight_dtype` | `fp16` / `fp8_e4m3fn` | 可选；fp8 只量化 transformer blocks 里的线性层 |

### 粗模（`Hi3Dv1CoarseMesh`）

`mesh_file` 的候选项来自 `ComfyUI/input` 下所有 `.glb/.gltf/.ply/.stl/.obj`；
实际读文件时会再校验一次是否仍在 input 目录内、后缀是否受支持。

### 几何精修（`Hi3Dv1Refine`）

| 参数 | 取值 | 说明 |
|---|---|---|
| `model` | `HI3D_PIPE` | 接加载节点 |
| `image` | `IMAGE` | 必须单张，1×H×W×3/4；自带 alpha 会保留 |
| `mesh` | `MESH` | 粗模，必须是三角网格 |
| `resolution` | `512` / `1024` / `1536` | 对应 1 / 2 / 3 段精修，默认 512 |
| `steps` | 1–100，默认 25 | 每段步数 |
| `seed` | 0–2^53-1，默认 0 | 采样种子 |
| `mask` | `MASK`（可选） | 1 = 透明，与参考图 alpha 取较小值（更透明的一方生效） |
| `start_resolution` | `auto` / `64` / `128` | `128` 跳过 512 pass，直接进 1024；要求 `resolution ≥ 1024` 且粗模轮廓准 |
| `preserve_coarse_transform` | 布尔，默认 false | 输出还原到粗模的中心与尺度，便于多视图烘焙对齐 |
| `min_component_ratio` | 0–0.5，默认 0.005 | 连通块保留的面数比例下限；0 保留所有细小部件 |
| `cfg_min_t` | 0–1.01，默认 0.7 | 启动双倍 CFG 的最小时间阈值，提高可减少 NFE |

输出 `refined_mesh` 是 MESH，`report_json` 是字符串形式的运行报告（布局/后端/参数/`vertices`/`faces`/`seconds`/
`peak_allocated_mb`/`stage_seconds`/`stage_peak_mb`；开启 `preserve_coarse_transform` 时多一个 `coarse_transform`）。

### 迁移到标准模型目录（`Hi3Dv1PackLayout`）

`source_root` 默认 `Hi3D`（相对 `models` 解析，也可给绝对路径），`dry_run` 默认 true：
true 时只把目标路径列出来，false 才真正建硬链接并写 sidecar。

## 用法 / Usage

### 工作流

1. `LoadImage` 载入参考图（单张；PNG 的 alpha 会被保留，也可以单独接 `mask`）。
2. `Hi3D v1.0 · 模型加载`：`layout=auto`，8GB 卡保持 `cpu_offload=true`、`accel=off`。
3. `Hi3D v1.0 · 粗模`：先把粗模放进 `<ComfyUI>/input/`，再在节点里选。
4. `Hi3D v1.0 · 几何精修` → `SaveGLB`。

现成模板见仓库内 [workflows/Hi3D-v1-ysc.json](workflows/Hi3D-v1-ysc.json)，就是上面这条链（LoadImage → 加载 → 粗模 → 精修 → SaveGLB），拖进 ComfyUI 即可使用。

### 迁移到标准模型目录

1. 先在节点里用 `dry_run=true` 跑一次，确认会写入哪些路径。
2. 改 `dry_run=false` 执行。迁移用硬链接，同盘不占额外空间；跨盘或文件系统不支持硬链接时自动退回复制。
3. 原 `models/Hi3D` 可以保留，folder 布局仍然能用。

命令行等价写法（路径按本机填）：

```powershell
& <python.exe> -c "import sys; sys.path[:0]=[r'<ComfyUI>', r'<ComfyUI>/custom_nodes/ysc-hi3dv1']; from backend import weights; weights.pack(r'<ComfyUI>/models/Hi3D', r'<ComfyUI>/models')"
```

### 注意力后端

`attention`：`auto` / `sage` / `flash` / `sdpa` / `math`

- `auto`：能导入 flash-attn 就用 `flash`，否则有 sageattention 用 `sage`，都没有用 `sdpa`
- `flash`：需要可导入的 flash-attn（Linux 或自编译 Windows 轮子）
- `sage`：SageAttention INT8，实测 `sageattention 2.2.0+cu130torch2.9.1.post5` 自带 `sageattn_varlen`；
  fp32 或不支持的形状会回退 sdpa，只提示一次
- `sdpa`：PyTorch fused SDPA，Windows 默认路径
- `math`：纯 math 后端，用于排查数值问题

实现是官方 `flash_attn_varlen_*` 接口的等价替换，模型侧不需要改。

### 加速与显存

- `cpu_offload` 是阶段级 offload（`backend/offload.py`）：采样、decode、编码器各自上显存，做完搬回 CPU。
  不是 accelerate 的逐 forward hook，所以权重只在阶段切换时搬一次。
- `accel` 走 torch.compile。Windows 上 Triton 编 C launcher 要 `cl.exe`，插件会自己找 `VsDevCmd.bat` 导入 MSVC 环境；
  找不到或编译失败就打印原因并回落到 `off`。
- `reduce-overhead` 会尝试 CUDA graph，只在关闭 `cpu_offload` 时有意义（节点 tooltip 原话）；
  代码里两者没有互斥检查，要自己分开用。
- 8GB 显存实测：`accel=off` + `cpu_offload=true` 是 512/2 步 72 s；
  关掉 offload 后同一配置退到 211 s（权重常驻 7.6GB，显存压力反而更慢）。

### 稀疏卷积后端

`sparse_backend`：`auto` / `spconv` / `torch`

Hi3D 只用到子流形 3×3×3 稀疏卷积，插件自带纯 PyTorch 实现（`backend/sparse.py`）：

- 权重布局与 spconv 一致（`[out, kx, ky, kz, in]`，偏移索引 `(sx+1)*9+(sy+1)*3+(sz+1)`），已在 GPU 上标定
- 邻接表按坐标集缓存，conv 只做 gather + matmul + index_add
- 数值：fp32 单层 maxdiff 1.4e-6；端到端 512/2 步与 spconv 结果 chamfer mean 0.011（单位半径物体，约 0.6%）

`auto` 和 `spconv` 都会尽量用真 spconv；`spconv` 装不上时提示一次并改用纯 PyTorch 实现。

### 后端钩子的生命周期

`attention` 和 `sparse_backend` 都是进程级钩子：前者改的是模型模块里的 `_flash_attn`，
后者替换 `sys.modules` 里的 `spconv` 四个名字。两者都由管线生命周期托管：

- 缓存键包含 attention 后端，换后端就是一次 cache miss，不会复用按旧后端建好的管线；
- 缓存命中也先重装一次后端的钩子，缓存中的管线只在它自己的后端下运行；
- 最后一个缓存管线 `release()` 时还原钩子（`attention.restore()` + `sparse.uninstall()`），
  加载失败也走同一条还原路径；
- `keep_loaded=true` 期间钩子保持安装，因为 1024 transformer 是运行中懒加载的。

### 实测（RTX 4060 Laptop 8GB）

端到端耗时，512 / 25 步与 1024 / 25 步：

| 配置 | 512 / 25 步 | 1024 / 25 步 |
|---|---|---|
| 原方案（accelerate offload + heun） | 225 s | 23 分 04 秒 |
| 阶段 offload + heun | 146 s | — |
| 阶段 offload + euler | **97 s** | **15 分 08 秒** |
| 阶段 offload + euler + 15 步 | — | 12 分 18 秒 |
| 阶段 offload + euler + 15 步 + token 75% + 500k 面 | — | **9 分 57 秒** |

1024 / 15 步、token 75% 的阶段占比（`stage_seconds`）：采样 470 s（79%）、decode 26 s、提取 23 s、抽面 22 s。
所以 1024 的瓶颈是采样本身（两段 × 步数 × 前向），不是 decode / 提取；降步数与换 euler 最有效，
token / face 预算只收尾 10~20%。

1024 的收益被 8GB 显存卡住：阶段 offload 让 transformer 常驻后 PyTorch 峰值分配 8244MB，
超过物理显存后会走共享内存，所以只快了 1.5 倍而不是 2 倍多。

SageAttention（`attention=sage`）：

| 场景 | sdpa | sage | 结论 |
|---|---|---|---|
| 单算子：80k tokens, 22 头, D=96 | 4.37 s | 1.66 s | 2.64x |
| 单算子：110k tokens | 8.83 s | 3.34 s | 2.64x |
| 端到端 512 / 25 步 | 97.2 s | **84.5 s** | 1.15x，chamfer 差 0.011 |
| 端到端 1024 / 15 步 / token 75% | 592 s | 745 s | 更慢，显存被挤爆 |

1024 上 sage 反而慢，是因为 INT8 kernel 还要额外 workspace，而 8GB 已经被 8.2GB 的峰值占用顶到共享内存。
显存 ≥16GB 时 1024 用 sage 应该能拿到接近算子的 2.6x；8GB 建议 512 用 sage、1024 用 sdpa。

稀疏后端（512 / 2 步对比；25 步的耗时见上表）：

| 配置 | 512 / 2 步 | 备注 |
|---|---|---|
| spconv + offload | 89 s | 需要 cu126 轮子 + CUDA 12 DLL |
| torch 后端 + offload | 72 s | 无 CUDA 12 依赖 |
| torch 后端 + 不 offload | 211 s | 7.6GB 常驻，显存压力 |

1024 / 25 步（spconv + offload）实测 23 分 04 秒，峰值显存约 3.3GB。

## 已知限制 / Known limits

- 只支持 NVIDIA CUDA，且 compute capability ≥ 8.0。
- 一次只处理一个物体：参考图必须是 1×H×W×3/4，粗模批大小必须是 1。
- 粗模必须是三角网格，面索引为整数且不越界。
- 输出网格默认按顶点均值居中并归一化到最大半径 1.0；需要跟粗模同一坐标系时开 `preserve_coarse_transform`。
- 8GB 显存跑 1024 会溢到共享内存（峰值分配 8244MB），收益打折；512 是这块卡的舒适区。
- 1024 上 sage 比 sdpa 慢（INT8 kernel 的额外 workspace 顶不住 8GB），显存够了才值得开。
- `accel` 需要 `cl.exe`（MSVC），没有就回落 `off`；`reduce-overhead` 与 `cpu_offload` 同时开没有意义。
- `start_resolution=128` 要求 `resolution ≥ 1024`，否则直接报错。
- `weight_dtype=fp8_e4m3fn` 只量化 transformer blocks 的线性层，其它模块仍是 fp16。
- `token_budget` / `face_target` 是进程级改写：精修时临时替换 `sparc3d_pipeline.PASS_BUDGETS` 与
  `TARGET_FACE_COUNTS`，跑完还原，所以同一进程里并发执行会互相影响（插件内有运行锁避免这种情况）。

## 许可与致谢 / License

- **自有代码 MIT**：`__init__.py`、`nodes.py`、`runtime.py`、`pipeline_factory.py`、
  `run_progress.py`、`backend/` 与本文档，全文见 `LICENSE`。**MIT 不覆盖** `hi3d_sparc3d/`
  与模型权重。
- `hi3d_sparc3d/`：Hi3D v1.0 官方发布的 SPARC3D 推理实现（上游目录 `sparc3d/`），按
  **Hi3D Open License Agreement v1.0** 使用；全文见 `licenses/LICENSE`，Schedule 2 将其列为
  "Included" 材料，原始声明须原样保留。
- `licenses/NOTICE`、`licenses/THIRD_PARTY_LICENSES.md`、`licenses/AUTHORS`：上游版权声明、
  第三方清单（Microsoft TRELLIS / Pointcept PTv3 / O-CNN 为 MIT，NVIDIA FlexiCubes 为 Apache-2.0，
  全文另见 `hi3d_sparc3d/ops/flexicubes/LICENSE.txt`）与作者列表。
- 模型权重不随插件分发：Hi3D v1.0 权重按 Hi3D 协议在
  https://huggingface.co/hi3d-official/Hi3Dv1.0 获取；把它集成进商用产品或服务时，按协议第 7 节
  需显著展示 "Powered by Hi3D 1.0"。
- 编码器权重（DINOv2、CLIP ViT-L/14）与粗模阶段（Hunyuan3D-2mini）各自归属上游，见
  `THIRD_PARTY_NOTICES.md`。
