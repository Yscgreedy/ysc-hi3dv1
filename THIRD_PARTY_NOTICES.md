# Third-party notices

## This pack's own code — MIT

`LICENSE` covers the ComfyUI glue written for this pack: `__init__.py`,
`nodes.py`, `runtime.py`, `pipeline_factory.py`, `run_progress.py` and
`backend/`. It does **not** cover `hi3d_sparc3d/` or any model weights.

## `hi3d_sparc3d/` — Hi3D Open License Agreement v1.0

- Vendored from the Hi3D v1.0 source release
  (https://github.com/hi3d-official/Hi3Dv1.0); upstream directory `sparc3d/` is
  kept here as `hi3d_sparc3d/`.
- Full text: `licenses/LICENSE` (Licensor: OCEANO HK HOLDING LIMITED). Its
  Schedule 2 lists this subtree as "Included" material, and the original notices
  must be preserved unchanged.
- `licenses/NOTICE`, `licenses/AUTHORS` and `licenses/THIRD_PARTY_LICENSES.md`
  are the upstream notices, kept verbatim.
- Integrating the pack into a commercial product or service requires visibly
  crediting "Powered by Hi3D 1.0" (Agreement §7).

## Third-party components inside `hi3d_sparc3d/`

| Component | License | Covered part |
| --- | --- | --- |
| Microsoft TRELLIS | MIT | sparse transformer and its building blocks |
| Pointcept / Point Transformer V3 | MIT | `Point` structure and sparse PTv3 decoder |
| O-CNN (`ocnn-pytorch`) | MIT | Z-order (Morton) encoding |
| NVIDIA FlexiCubes | Apache-2.0 | dual marching cubes; full text in `hi3d_sparc3d/ops/flexicubes/LICENSE.txt` |

## Model weights — not distributed here

- Hi3D v1.0 second-stage weights: Hi3D Open License Agreement v1.0 (Schedule 2
  lists the eight files in https://huggingface.co/hi3d-official/Hi3Dv1.0).
- Image encoders are loaded separately: DINOv2 (`facebook/dinov2-large`, weights
  under the DINOv2 licence) and CLIP ViT-L/14
  (`openai/clip-vit-large-patch14`).
- The coarse stage is external. This pack consumes a coarse mesh; it does not
  call Hunyuan3D-2mini (Tencent Hunyuan 3D 2.0 Community License) itself.
