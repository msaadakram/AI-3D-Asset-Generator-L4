# Commercial Licensing Audit & Compliance Report

**Audit Date**: 2026-12-25  
**Target Use Case**: Mobile game 3D asset production (internal studio pipeline vs. research evaluation)  
**Policy**: Never claim that all downloadable models are commercially unrestricted. Every repository, checkpoint, and dependency below was inspected directly against its official repository `LICENSE`, `NOTICE`, `MODEL_LICENSE`, `THIRD_PARTY_NOTICES.md`, and Hugging Face model metadata.

---

## 1. Component-by-Component License Matrix

| Component | Source / Repo ID | Verified License | Commercial Game Asset Production? | Restrictions / Required Actions | Mode Status (`commercial_safe`) |
|---|---|---|---|---|---|
| **Direct3D-V3 Source Code** | `DreamTechAI/Direct3D-V3` | **MIT** | **YES** | Retain copyright & MIT notice. | Allowed |
| **Direct3D-V3 1.1 Weights** (`shape_512/1024/1536`, `texture_1024`) | `wushuang98/Direct3D-V3-1.1` | **MIT** | **YES** | Retain copyright & MIT notice. | Allowed |
| **DINOv3 ViT-H+ Encoder** (required by Direct3D-V3 1.1) | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | **Meta DINOv3 License** (`gated=manual`) | **CONDITIONAL** | Requires Meta access approval & compliance with DINOv3 License Agreement. | Requires explicit approval flag (`allow_dinov3=True`) |
| **VecShape Code & Weights** | `DreamTechAI/VecShape` / `wushuang98/VecShape` | **MIT** + **Tencent Hunyuan FlashVDM Community License** (adapted decoder/grid code) | **CONDITIONAL** | **Excluded territories: EU, UK, South Korea**. Commercial license from Tencent required if >1M MAU. Prohibited from training competing AI models. | Blocked by default unless user confirms territory & MAU compliance (`allow_flashvdm_terms=True`) or supplies external coarse mesh (`--coarse-mesh`) |
| **DINOv2-Large** (used by VecShape) | `facebook/dinov2-large` | **Apache-2.0** | **YES** | Retain Apache-2.0 notice. | Allowed |
| **Qwen-Image-2.1-Turbo** (Direct3D-V3 optional normal-map enhancer) | `Qwen/Qwen-Image-2.1-Turbo` | **Qwen Research License Agreement** | **NO (Non-Commercial Only)** | Strictly research/evaluation only unless commercial license obtained from `model-business@notice.qwencloud.com`. | **BLOCKED** (`--no-enhance` forced) |
| **SUPRA-Tex Source Code** | `Supra-3D/SUPRA-Tex` | **MIT** + third-party MIT/Apache-2.0/MPL-2.0/DINOv3 notices | **YES** (for MIT/Apache parts) | Comply with `THIRD_PARTY_NOTICES.md`. Note `deployment/runtime/naf` contains DINOv3 RoPE (not used in our mesh-texturing path). | Allowed |
| **SUPRA-Tex Completion Weights** | `supra3d/supra-tex/completion` | **MIT** (HF `completion/LICENSE`) / **SUPRA-Tex Model License v1.0** (repo `MODEL_LICENSE`) | **YES (Internal Studio Assets)** / **NO (Paid Inference API)** | `MODEL_LICENSE` §4(a) expressly allows internal business use to generate finished 3D assets for games/clients; §3 prohibits selling weights or offering commercial hosted inference APIs. | Allowed for local/internal asset production; hosted public commercial API blocked |
| **SUPRA-Tex Material Adapter** | `supra3d/supra-tex/material` | **Qwen Research License Agreement** (HF `material/LICENSE`) | **NO (Non-Commercial Only)** | Strictly non-commercial research/evaluation only without separate Alibaba/Qwen commercial agreement. | **BLOCKED** |
| **Qwen-Image-2.1 Base Model** (SUPRA-Tex Material Frontend) | `Qwen/Qwen-Image-2.1` | **Qwen Research License Agreement** | **NO (Non-Commercial Only)** | Strictly non-commercial research/evaluation only. | **BLOCKED** |
| **TRELLIS.2-4B Sparse VAEs** (used by SUPRA-Tex Completion) | `microsoft/TRELLIS.2-4B` | **MIT** | **YES** | Retain Microsoft MIT copyright notice. | Allowed |
| **MoGe-2 Camera & Depth Estimator** | `Ruicheng/moge-2-vitl-normal` | **CC-BY-NC-SA-4.0** | **NO (Non-Commercial Only)** | Non-commercial ShareAlike weight license (`Ruicheng/moge-2-vitl-normal` HF metadata). | **BLOCKED** (replaced with analytical pinhole camera in `commercial_safe` mode) |
| **BiRefNet Foreground Segmentation** | `ZhengPeng7/BiRefNet` | **MIT** | **YES** | Public ungated replacement for gated `briaai/RMBG-2.0` (which has non-commercial CC-BY-NC terms). | Allowed |
| **RMBG-2.0** | `briaai/RMBG-2.0` | **BRIA Non-Commercial / Custom** (`gated=auto`) | **NO** | Replaced by MIT `ZhengPeng7/BiRefNet`. | **BLOCKED** |
| **Sprint3D Student Weights** (optional SUPRA-Tex fast route) | Alaya Lab Sprint3D | **CC BY-NC 4.0** | **NO (Non-Commercial Only)** | Never downloaded or enabled by default. | **BLOCKED** |
| **CuMesh / FlexGEMM / O-Voxel** | JeffreyXiang / Microsoft | **MIT** | **YES** | Retain upstream MIT notices. | Allowed |
| **nvdiffrast** | `NVlabs/nvdiffrast` | **NVIDIA Source Code License (Non-Commercial)** | **NO (Non-Commercial Only)** | Wait: NVlabs `nvdiffrast` uses NVIDIA Source Code License-NC (non-commercial research/evaluation only)! Commercial studios must either obtain an NVIDIA license or perform UV rasterization/baking via **Blender (GPL)** / CPU/Vulkan baker instead of `nvdiffrast`. | **FLAGGED & BLOCKED in strict commercial mode** (Blender Cycles/Workbench baker provided as commercial-safe baking fallback!) |
| **FlashAttention-2** | `Dao-AILab/flash-attention` | **BSD-3-Clause** | **YES** | Retain BSD-3-Clause notice. | Allowed |
| **Blender 4.0.2 (Headless CLI)** | Blender Foundation | **GPL-3.0** | **YES (Output Assets Owned by User)** | Blender's GPL applies to Blender itself, **not** to 3D models/textures exported by Blender. Safe for commercial game asset pipelines when invoked as an external CLI subprocess. | Allowed |

---

## 2. Critical Legal Findings Highlighted for Mobile Game Studios

1. **SUPRA-Tex Material Adapter (`supra3d/supra-tex/material`) and `Qwen/Qwen-Image-2.1`**:
   - Governed by the **Qwen Research License Agreement** (`Release Date: September 20, 2026`), Section 2(a): *"FOR NON-COMMERCIAL PURPOSES ONLY"*.
   - **Action**: Automatically blocked in `commercial_safe` mode unless `commercial_waivers.qwen_commercial_license = true` is explicitly supplied by a licensee who has obtained written permission from `model-business@notice.qwencloud.com`.
2. **MoGe-2 (`Ruicheng/moge-2-vitl-normal`)**:
   - The `moge` Python code is MIT, but the pretrained checkpoint on Hugging Face is licensed under **CC-BY-NC-SA-4.0** (Non-Commercial).
   - **Action**: Blocked in `commercial_safe` mode; replaced with deterministic silhouette-calibrated pinhole camera estimation (no NC model weights).
3. **VecShape (`DreamTechAI/VecShape`)**:
   - Contains code adapted from **Tencent Hunyuan FlashVDM**, which imposes **EU / UK / South Korea territorial exclusions** and a **1M MAU commercial threshold**.
   - **Action**: Flagged in `commercial_safe` mode; supports supplying an externally created/licensed `--coarse-mesh` to bypass VecShape completely, or requires explicit `allow_flashvdm_terms=True` acknowledgment.
4. **NVlabs `nvdiffrast`**:
   - Licensed under the **NVIDIA Source Code License (Non-Commercial)**. Both `SUPRA-Tex` (`mesh_export.py`) and `Direct3D-V3` (`texture/bake.py`) import `nvdiffrast` for GPU rasterization during baking.
   - **Action**: Clearly flagged in `LICENSE_REPORT.md` and `src/licensing.py`. Strict commercial mode enforces Blender-based baking (`blender_optimizer.py`) or requires an explicit NVIDIA commercial license waiver (`allow_nvdiffrast_nc=True`).
5. **SUPRA-Tex Completion (`MODEL_LICENSE` v1.0) vs. Hosted APIs**:
   - Even with commercial material maps, `MODEL_LICENSE` §3(b) forbids offering third-party commercial hosted APIs/SaaS around SUPRA-Tex weights, while §4(a) explicitly permits **internal studio use to produce finished game assets**.

---

## 3. Operating Modes Implemented in `src/licensing.py`

1. **`research` mode**:
   - Enables the complete Direct3D-V3 1.1 + VecShape + Qwen-Image-2.1 Material Adapter + MoGe-2 + SUPRA-Tex 3D Completion + Blender pipeline.
   - Stamps every asset metadata file and ZIP package with `license_mode: "research"` and `commercial_use_permitted: false` plus full attribution notices.
2. **`commercial_safe` mode**:
   - Enforces hard pre-flight blocks on all Non-Commercial components (`Qwen-Image-2.1`, `Qwen-Image-2.1-Turbo`, `supra-tex/material`, `MoGe-2`, `RMBG-2.0`, `Sprint3D`).
   - Requires explicit waiver flags for conditional components (`DINOv3`, `VecShape/FlashVDM`, `nvdiffrast`) or routes to strictly permissible paths (external coarse mesh + user-supplied or procedural/Direct3D-V3 MIT albedo + Blender headless baking).
   - Stamps every output package with exact component provenance, license audit JSON, and required third-party notices.

*Disclaimer: This audit is a technical compliance aid based on official repository license files as of 2026-12-25 and does not constitute legal advice. Studios should have legal counsel review final shipping pipelines.*
