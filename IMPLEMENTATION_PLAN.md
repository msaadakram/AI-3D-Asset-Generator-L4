# Implementation Plan: AI 3D Asset Generation System for NVIDIA L4 (24 GB) on Google Colab

## 1. Verified Runtime Environment (Observed on Target L4 Instance)

| Component | Observed Value |
|---|---|
| GPU | NVIDIA L4 (Ada Lovelace, SM 8.9, 58 SMs) |
| Total VRAM | 23,034 MiB (22.03 GiB usable via `torch.cuda.mem_get_info`) |
| NVIDIA Driver | 580.82.07 |
| CUDA Toolkit (`nvcc`) | 13.0 (`V13.0.88`, `/usr/local/cuda-13.0`) |
| System RAM | 53.0 GiB total (~50.6 GiB available), 0 swap |
| CPU | 12 vCPUs (`x86_64`) |
| Local SSD (`/content`) | 235.7 GB total (~234.2 GB free) |
| OS | Linux 6.6.159+ (Ubuntu 24.04 Noble), GCC 13.3.0 |
| Python | 3.13.18 (default Colab kernel), Python 3.12.3 also present, `uv` installed |
| PyTorch | `2.14.1+cu130`, `torchvision 0.29.1+cu130`, BF16 natively supported |
| Blender (apt) | `4.0.2+dfsg-1ubuntu8` available via Ubuntu Noble `apt` |

---

## 2. Official Models, Checkpoints & Architecture Verification

### 2.1 Primary Geometry Engine: Direct3D-V3 1.1 + VecShape
- **Repositories**:
  - `https://github.com/DreamTechAI/Direct3D-V3` (MIT)
  - `https://github.com/DreamTechAI/VecShape` (MIT + FlashVDM Community License for adapted decoder/grid files)
- **Checkpoints**:
  - `wushuang98/VecShape` (`dit/model.safetensors` 14.02 GB, `vae_decoder/model.safetensors` 2.22 GB; image encoder `facebook/dinov2-large` Apache-2.0, ungated).
  - `wushuang98/Direct3D-V3-1.1` (`shape_transformers_512/1024/1536` 5.67 GB FP32 each -> ~2.83 GB BF16 each; `texture_transformers_1024` 5.86 GB FP32; MIT, ungated).
  - **Gated dependency**: `facebook/dinov3-vith16plus-pretrain-lvd1689m` (manual gate, Meta DINOv3 License). Requires user-provided approved `HF_TOKEN` via environment variable or Google Colab Secret (`HF_TOKEN`).
  - **Optional normal-map enhancement**: `Qwen/Qwen-Image-2.1-Turbo` (Qwen Research License — **non-commercial only**). Disabled automatically in `commercial_safe` mode (`--no-enhance`).
- **CUDA Extensions**:
  - `FlashAttention-2` (Ada SM 8.9 only via `FLASH_ATTN_CUDA_ARCHS="89"`, `CXXFLAGS="-std=c++20"`). FlashAttention-3 is strictly disabled (Hopper-only).
  - `direct3d/third_party/voxelization` (`cudavoxelize`)
  - `direct3d/third_party/fill_holes`
  - `direct3d/third_party/texture_voxelization` + `nvdiffrast` + `xatlas`

### 2.2 Primary Texture Engine: SUPRA-Tex
- **Repository**: `https://github.com/Supra-3D/SUPRA-Tex` (MIT source + third-party notices)
- **Checkpoints**:
  - `supra3d/supra-tex` (`completion/` 7.99 GB safetensors; `material/` 128 MB LoRA adapter).
  - `microsoft/TRELLIS.2-4B` (4 sparse shape/tex VAEs, MIT, ungated).
  - `Qwen/Qwen-Image-2.1` (~30.86 GB base model for material frontend; Qwen Research License — **non-commercial only**).
  - `Ruicheng/moge-2-vitl-normal` (camera + depth estimation; CC-BY-NC-SA-4.0 — **non-commercial only**).
  - `ZhengPeng7/BiRefNet` (MIT, ungated foreground segmentation — used in place of gated `briaai/RMBG-2.0`).
- **CUDA Extensions**:
  - `CuMesh` (pinned `ef40f3ae`, `--extended-lambda`)
  - `FlexGEMM` (pinned `b1965ad0`, autotune cache redirected)
  - `nvdiffrast` (pinned `253ac4fc`)
  - `o-voxel` from `TRELLIS.2` (pinned `5565d240`, `--extended-lambda` + half operator flags)
- **Integration Boundary (Passing Real Direct3D-V3 Geometry into SUPRA-Tex)**:
  - Direct3D-V3 outputs vertices in `[-0.5, +0.5]^3` via `sparse_mc_infer`.
  - SUPRA-Tex `texturing.py` accepts `geometry.npz` (`verts` float32 `[N,3]` in `[-0.5, 0.5]^3`, `faces` int64 `[M,3]`), `camera.json` (`camera_angle_x`, `distance`, `mesh_scale`), `condition_rgba.png` (square RGBA), `albedo.png` (1024x1024 sRGB), `mra.png` (1024x1024 R=metallic, G=roughness, B=coverage), and optional `image_depth.npy`.
  - Our `mesh_alignment.py` guarantees canonical bounding-box fit `[-0.48, +0.48]^3`, axis alignment (+Y up, front facing +Z camera), silhouette IoU search (optimizing rotation/scale against `condition_rgba.png` alpha mask so IoU >= 0.90), and floaters cleanup before passing the exact Direct3D-V3 mesh into SUPRA-Tex completion.

---

## 3. 24 GB L4 VRAM Management & Optimization Architecture

### 3.1 Process-Isolated Sequential Staging
To guarantee **100% deterministic CUDA memory reclamation** (including cuBLAS/cuDNN/CUDA extension caches and allocator fragmentation) on a single 22.03 GiB L4:
- Each heavy stage runs in a **dedicated subprocess worker** (`scripts/worker_mesh.py`, `scripts/worker_material.py`, `scripts/worker_texture.py`) managed by `src/memory_manager.py`:
  1. **Stage A (Preprocessing)**: BiRefNet RGBA foreground cutout + square canonical crop (CPU/GPU < 2 GiB VRAM, released immediately).
  2. **Stage B1 (Coarse Geometry — VecShape)**: Load `wushuang98/VecShape` in BF16 (~8.1 GB weights), generate coarse mesh, save `coarse.obj`, exit worker -> **0 MiB VRAM**.
  3. **Stage B2 (Refined Geometry — Direct3D-V3 1.1)**: Stage-wise denoiser loading! Instead of pushing all 3×5.67 GB denoisers to CUDA at once, load **only stages <= target resolution** and move each stage denoiser (`512`, `1024`, `1536`) to CUDA one at a time (~2.83 GB BF16 active weights + DINOv3 encoder offloaded back to CPU immediately after encoding), save `highres_mesh.glb` + `highres_mesh.obj`, exit worker -> **0 MiB VRAM**.
  4. **Stage C (Camera & Reference Material Frontend)**:
     - Research mode: MoGe-2 camera/depth + SUPRA-Tex Qwen-Image-2.1 material adapter with `SUPRATEX_LOW_VRAM=1` (layer-by-layer block offload across our 50.6 GiB system RAM -> peak ~12–15 GiB VRAM).
     - Commercial-safe mode: Blocks non-commercial Qwen/MoGe-2/FlashVDM components unless explicitly authorized; provides canonical pinhole camera estimation + commercial-safe PBR map frontend (or Direct3D-V3 1.1 MIT albedo where authorized) with explicit provenance tags.
     - Save `albedo.png`, `mra.png`, `camera.json`, `condition_rgba.png`, `image_depth.npy`, exit worker -> **0 MiB VRAM**.
  5. **Stage D (SUPRA-Tex 3D Completion & Chunked Baking)**:
     - Align Direct3D-V3 mesh to `camera.json` + `condition_rgba.png` -> write `geometry.npz`.
     - Run `texturing.py` with `SUPRATEX_LOW_VRAM=1` (sequential `shape_enc` -> `tex_enc` -> `InterleavedFlowTransformer` 25-step Euler -> layer-offloaded `shape_dec` -> layer-offloaded `tex_dec` -> chunked BVH + trilinear baking `_bake_in_chunks`).
     - Export `textured_highres.glb` (native 1024/2048/4096 atlas), exit worker -> **0 MiB VRAM**.
  6. **Stage E (Blender 4.0.2 Headless Game Optimization)**:
     - Clean duplicates/degenerates, fix normals, preserve high-res mesh separately, decimate to polygon budget, validate/pack UVs, rebake PBR textures (base color, metallic, roughness, tangent-space normal, AO) from high-res to low-poly, set bottom-center pivot, normalize scale & Unity orientation, optionally generate LOD0/LOD1/LOD2 + convex hull collision mesh, export GLB/GLTF/FBX/OBJ/PLY, render 4-view preview images (front/back/left/right).

### 3.2 L4-Specific CUDA Optimizations
- `torch.backends.cuda.matmul.allow_tf32 = True`, `torch.backends.cudnn.allow_tf32 = True`, `torch.set_float32_matmul_precision("high")`.
- `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:256"`.
- Native BF16 (`torch.bfloat16`) autocast & inference mode (`torch.inference_mode()`), FP16 where VAE checkpoints require FP16.
- FlashAttention-2 compiled specifically for Ada SM 8.9 (`FLASH_ATTN_CUDA_ARCHS="89"`); PyTorch SDPA fallback verified and benchmarked side-by-side. FlashAttention-3 explicitly forbidden on SM 8.9.
- `torch.compile` optional flag (`compile_mode: null | reduce-overhead | default`) benchmarked cleanly without forcing recompilation thrash on dynamic sparse token counts.
- Automatic OOM recovery controller: retries with smaller baking chunks, attention slicing/SDPA fallback, aggressive `gc.collect()` + `torch.cuda.empty_cache()`, lower `max_tokens` ONLY with explicit `allow_quality_fallback=True` user authorization (never silently degrades quality).

---

## 4. Quality Profiles (Verified Against Model Capabilities)

| Setting | Fast (`configs/fast.yaml`) | Balanced (`configs/balanced.yaml`, Default) | Ultra (`configs/ultra.yaml`) |
|---|---|---|---|
| Direct3D-V3 Mesh Resolution | 512 | 1024 | 1536 |
| Native SUPRA-Tex Voxel Resolution | 1024 (SUPRA-Tex ABI fixed at 1024) | 1024 | 1024 |
| Native Export Texture Atlas | 1024 | 2048 | 4096 |
| Optional Upscaling | Off (native 1K) | Off (native 2K) | Off (native 4K; `--refine` optional) |
| Direct3D-V3 `max_tokens` | 120,000 | 180,000 | 180,000 (stage-offloaded) |
| Low-VRAM Sequential Offload | Enabled | Enabled | Aggressive (per-stage offload + small bake chunks) |
| PBR Materials | BaseColor, Metallic, Roughness (+ baked Normal/AO) | BaseColor, Metallic, Roughness (+ baked Normal/AO) | BaseColor, Metallic, Roughness (+ baked Normal/AO) |

---

## 5. Commercial Licensing Enforcement

Two explicit operating modes (`LICENSE_MODE = "research"` vs `"commercial_safe"`):
- **Commercial-Safe Mode** blocks:
  - `Qwen/Qwen-Image-2.1` & `supra3d/supra-tex/material` (Qwen Research License — non-commercial only)
  - `Qwen/Qwen-Image-2.1-Turbo` (Qwen Research License — non-commercial only)
  - `Ruicheng/moge-2-vitl-normal` (CC-BY-NC-SA-4.0 — non-commercial only)
  - `Sprint3D` student weights (CC BY-NC 4.0)
  - Flags `VecShape` (FlashVDM Community License: EU/UK/KR excluded, >1M MAU requires Tencent license) and `DINOv3` (Meta DINOv3 custom license) and `SUPRA-Tex MODEL_LICENSE` (internal studio asset generation permitted; paid hosted inference APIs prohibited) with explicit acknowledgment checks.
- Detailed matrix and legal notices saved in `LICENSE_REPORT.md`.

---

## 6. Execution Milestones

1. **Plan, License Report & Project Skeleton** (`IMPLEMENTATION_PLAN.md`, `LICENSE_REPORT.md`, configs, directories).
2. **Environment & CUDA Extensions**: Install Blender 4.0.2, Python deps, compile Direct3D-V3 extensions (`cudavoxelize`, `fill_holes`, `texture_voxelization`), FlashAttention-2 (sm_89), and SUPRA-Tex extensions (`CuMesh`, `FlexGEMM`, `nvdiffrast`, `o-voxel`). Verify imports & kernels on L4.
3. **Model Caching & Standalone Tests**: Download checkpoints into `/content/AI-3D-Asset-Generator-L4/cache/hf`, test VecShape, Direct3D-V3, BiRefNet, MoGe-2, Qwen Material Adapter, and SUPRA-Tex Completion independently on L4.
4. **Core Engine Modules (`src/`)**: Implement `gpu_manager.py`, `memory_manager.py`, `storage_manager.py`, `licensing.py`, `preprocessing.py`, `mesh_engine.py`, `mesh_alignment.py`, `material_frontend.py`, `texture_engine.py`, `blender_optimizer.py`, `asset_validator.py`, `preview_renderer.py`, `pipeline.py`, and isolated subprocess workers.
5. **Interfaces (`api/`, `mcp/`, `client/`)**: FastAPI async server + single-GPU job queue + auth + optional ngrok, Python SDK + CLI (`client.py`), MCP server (`mcp/server.py`), lightweight Gradio UI (`client/gradio_app.py`), Unity C# validation script (`scripts/unity_validate.cs`).
6. **Google Colab Notebook**: Build & verify all 19 cells in `Direct3D_V3_1_1_SUPRA_Tex_L4_Colab.ipynb` (also saved to `notebooks/Direct3D_SUPRA_L4.ipynb` and pushed live to the open Colab notebook).
7. **End-to-End Sample Generation, Visual Inspection, Benchmarks & Tests**: Generate and visually inspect diverse assets (stylized character, vehicle, building, tree, obstacle, complex textured object), record real L4 benchmarks in JSON/CSV (cold vs warm, Fast/Balanced/Ultra), and run automated pytest suite.
