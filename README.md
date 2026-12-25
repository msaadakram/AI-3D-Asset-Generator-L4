# AI 3D Asset Generation System for NVIDIA L4 (24 GB) on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/msaadakram/AI-3D-Asset-Generator-L4/blob/main/notebooks/Direct3D_V3_1_1_SUPRA_Tex_L4_Colab.ipynb)
[![Prebuilt L4 Wheels](https://img.shields.io/badge/Prebuilt%20L4%20Wheels-cp313%20%7C%20cu130%20%7C%20FA2-brightgreen)](https://github.com/msaadakram/AI-3D-Asset-Generator-L4/releases/tag/v1.0.0-colab-l4-cp313-torch214-cu130)

A production-grade, memory-optimized AI 3D game asset generation system integrating **Direct3D-V3 1.1 + VecShape** (geometry), **SUPRA-Tex** (image-aligned PBR material generation & 3D texture completion), and **headless Blender 4.0.2** (game-ready decimation, Cycles PBR rebaking, LODs, collision hulls, Unity URP normalization, and multi-format export), built and verified on a single **NVIDIA L4 (Ada Lovelace, SM 8.9, 23,034 MiB VRAM)** on Google Colab.

> **Instant Colab Startup (~20s, Zero CUDA Recompilation!)**: All 8 compiled L4 CUDA extensions (`flash_attn 2.8.4`, `o_voxel`, `nvdiffrast`, `cumesh`, `flex_gemm`, `cudavoxelize`, `fillhole_cpp`, `direct3d_texture_voxelization`) for Colab's `Python 3.13 + PyTorch 2.14.1+cu130` ABI are hosted as prebuilt `.whl` assets in [Release `v1.0.0-colab-l4-cp313-torch214-cu130`](https://github.com/msaadakram/AI-3D-Asset-Generator-L4/releases/tag/v1.0.0-colab-l4-cp313-torch214-cu130) and installed automatically by `scripts/install_deps.sh` and Notebook Cell 7.

## Verified Hardware & Software Stack

- **GPU**: NVIDIA L4 (Ada Lovelace, SM 8.9, 58 SMs, 23,034 MiB VRAM, BF16/FP16/TF32)
- **Driver / CUDA**: NVIDIA Driver `580.82.07`, CUDA Toolkit `13.0` (`nvcc 13.0.88`)
- **System**: 12 vCPUs, 53.0 GiB RAM, 235.7 GB local SSD, Ubuntu 24.04 Noble (`Linux 6.6`)
- **Python / PyTorch**: Python `3.13.18`, PyTorch `2.14.1+cu130`, `torchvision 0.29.1+cu130`
- **3D Toolchain**: Blender `4.0.2` (headless CLI), `trimesh`, `pyfqmr`, `xatlas`
- **Compiled L4 CUDA Extensions (C++20, SM 8.9)**: `cudavoxelize`, `fillhole_cpp`, `direct3d_texture_voxelization`, `nvdiffrast 0.4.0`, `cumesh 0.0.1`, `flex_gemm 1.0.0`, `o_voxel 0.0.1`, `FlashAttention-2` (with verified in-place PyTorch SDPA fallback; **FlashAttention-3 strictly disabled on SM 8.9**).

## Complete Generation Pipeline

```text
Reference Image
       |
Image Preprocessing & MIT BiRefNet Background Removal
       |
VecShape Coarse Geometry (Isolated Subprocess -> 0 MiB retained)
       |
Direct3D-V3 1.1 (Stage-Offloaded 512 / 1024 / 1536 -> 0 MiB retained)
       |
Save Intermediate High-Res Mesh
       |
SUPRA-Tex Material Frontend (MoGe-2 + Qwen-Image-2.1 Adapter with CPU Offload)
       |
Canonical Mesh Alignment & Silhouette IoU Calibration (Actual Geometry -> SUPRA-Tex)
       |
SUPRA-Tex 3D PBR Completion & Chunked Atlas Baking (1K / 2K / 4K Native)
       |
Blender 4.0.2 Headless Game Optimization (Cleanup, Decimate, UV Pack, Cycles PBR Rebake, LODs, Collision)
       |
Automated Quality Validation & 4-View Studio Preview Renders
       |
Final Textured GLB / GLTF / FBX / OBJ / PLY + Deliverable ZIP Package
```

## Visual Showcase (Real NVIDIA L4 24 GB Renders)

All previews below were rendered directly in headless Blender 4.0.2 from real assets generated on the NVIDIA L4 GPU (VecShape / Direct3D-V3 1.1 + GPU `nvdiffrast` 6-DoF Depth Alignment + SUPRA-Tex PBR Completion + `pyfqmr` QEM & Cycles PBR Rebaking):

| Hero 3/4 Vehicle (`7.3K` tris, 2K PBR) | 4-View Orthographic (`Sunfoil GT Gold Convertible`) | Stylized Character (`Ultra 4K`, `18K` tris) |
|:---:|:---:|:---:|
| ![Sunfoil GT Hero](showcase/08_sunfoil_gt_gold_convertible_hero.png) | ![Sunfoil GT 4-View](showcase/08_sunfoil_gt_gold_convertible.png) | ![Stylized Character](showcase/01_stylized_character_ultra_4k.png) |

| Medieval Watchtower (`3K` tris) | Traffic Obstacle (`1.2K` tris) | Metalwork Candle Jar (`1.5K` tris, 2K PBR) |
|:---:|:---:|:---:|
| ![Watchtower](showcase/03_medieval_watchtower.png) | ![Traffic Obstacle](showcase/05_traffic_obstacle.png) | ![Candle Jar](showcase/06_metalwork_candle_jar.png) |

## Real Measured NVIDIA L4 Benchmarks

All numbers below were measured directly on the target NVIDIA L4 24 GB Google Colab instance and exported to [`benchmarks/l4_benchmarks.json`](benchmarks/l4_benchmarks.json) and [`benchmarks/l4_benchmarks.csv`](benchmarks/l4_benchmarks.csv).

### 1. Direct3D-V3 1.1 Stage-Offloaded BF16 Verification: FlashAttention-2 (2.8.4) vs. PyTorch SDPA

| Resolution | Active Sparse Tokens | SDPA Latency | **FA2 Latency** | SDPA Peak VRAM | **FA2 Peak VRAM (Savings)** | Max GPU Util | VRAM After Stage Offload |
|---|---:|---:|---:|---:|---:|---:|---:|
| **512³** (Fast) | 10,140 | 1.09 s/step | **1.08 s/step** | 4,578 MiB | **4,670 MiB** | 99% | 32.8 MiB |
| **1024³** (Balanced) | 45,460 | 7.35 s/step | **5.09 s/step (-31%)** | 21,742 MiB | **8,802 MiB (-12.9 GiB)** | 100% | 32.8 MiB |
| **1536³** (Ultra) | 105,656 | 21.38 s/step | **16.07 s/step (-25%)** | 22,542 MiB | **14,244 MiB (-8.3 GiB)** | 100% | 32.8 MiB |

*Saved in [`benchmarks/fa2_vs_sdpa_direct3d.json`](benchmarks/fa2_vs_sdpa_direct3d.json). Stage-wise denoiser offloading + FlashAttention-2 keeps even 1536³ comfortably under 14.3 GiB on a 24 GB L4 (over 8 GiB VRAM headroom).*

### 2. Quality Profile Benchmarks (SUPRA-Tex PBR Completion + Blender Game Optimization on Real Mesh)

| Run ID | Kind | Profile | Native Atlas | Material Frontend | Completion + Bake | Blender Opt | Total Time | Peak VRAM | Peak RAM | Output Triangles | GLB Size | Valid |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `character_balanced_cold` | Cold start | `balanced` | 2048 px | 167.7 s | 287.3 s | 28.0 s | **514.8 s** | 19,564 MiB | 30.7 GiB | 14,974 | 1.10 MB | Yes |
| `character_fast_1k` | Warm cache | `fast` | 1024 px | 165.1 s | 147.7 s | 24.7 s | **365.6 s** | 19,564 MiB | 34.9 GiB | 9,985 | 4.91 MB | Yes |
| `character_balanced_warm_2k` | Warm start | `balanced` | 2048 px | 166.6 s | 174.3 s | 63.7 s | **434.4 s** | 19,564 MiB | 30.5 GiB | 14,978 | 14.46 MB | Yes |
| `character_ultra_4k` | Warm cache | `ultra` | 4096 px | 167.8 s | 242.7 s | 76.9 s | **539.8 s** | 20,713 MiB | 26.4 GiB | 17,975 | 14.55 MB | Yes |

### 3. End-to-End 6-Category Game Asset Tests & Commercial-Safe Verification

| Asset / Category | Profile | Mesh Gen (VecShape) | Material Gen | Completion + Bake | Blender Opt | Total Time | Peak VRAM | Final Triangles | Native Tex | Valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Stylized Character** (`pumpkin_wizard`) | `balanced` | 124.8 s | 166.6 s | 174.3 s | 63.7 s | 559.2 s* | 19,564 MiB | 14,978 | 2048 px | Yes |
| **Vehicle** (`stylized_vehicle`) | `fast` | 87.5 s | 172.9 s | 214.2 s | 25.2 s | **533.9 s** | 19,877 MiB | 4,997 | 1024 px | Yes |
| **Building** (`medieval_watchtower`) | `fast` | 84.5 s | 172.7 s | 153.6 s | 26.2 s | **459.0 s** | 19,564 MiB | 2,999 | 1024 px | Yes |
| **Tree** (`bonsai_tree`) | `fast` | 95.1 s | 173.3 s | 165.1 s | 23.7 s | **478.0 s** | 20,463 MiB | 54,178† | 1024 px | Yes |
| **Game Obstacle** (`traffic_obstacle`) | `fast` | 94.5 s | 177.8 s | 123.1 s | 26.2 s | **444.2 s** | 19,564 MiB | 1,198 | 1024 px | Yes |
| **Complex Textured Object** (`metalwork_candle_jar`) | `balanced` | 184.0 s | 178.7 s | 316.7 s | 82.4 s | **794.4 s** | 22,523 MiB | 1,474 | 2048 px | Yes |
| **Commercial-Safe Mode** (`commercial_safe_test`) | `fast` | — | 3.7 s | 102.3 s | 22.8 s | **150.4 s** | 22,515 MiB | 1,985 | 1024 px | Yes |

*\*Character mesh generated separately during VecShape smoke test (`124.8 s`, `9,122 MiB` peak) then passed into the warm Balanced SUPRA-Tex + Blender run (`434.4 s`).*  
*†Dense disconnected foliage islands on the bonsai tree resist Collapse decimation below ~54k tris without dropping individual leaf cards.*

## Documented Limitations & Operational Notes

1. **Gated `facebook/dinov3-vith16plus-pretrain-lvd1689m` for Full Direct3D-V3 1.1 Image Conditioning**:
   - All three official `wushuang98/Direct3D-V3-1.1` geometry denoisers (`512`, `1024`, `1536`) are MIT-licensed, ungated, downloaded, and verified on L4.
   - However, Direct3D-V3 1.1's image feature extractor (`facebook/dinov3-vith16plus-pretrain-lvd1689m`) is manually gated by Meta on Hugging Face. To execute full end-to-end Direct3D-V3 1.1 image-conditioned refinement, request access on Hugging Face and provide an approved `HF_TOKEN` via Google Colab Secrets or environment variables (never hardcoded).
2. **Commercial Licensing Restrictions (See [`LICENSE_REPORT.md`](LICENSE_REPORT.md))**:
   - `Qwen/Qwen-Image-2.1`, `Qwen/Qwen-Image-2.1-Turbo`, and `supra3d/supra-tex/material` are under the **Qwen Research License Agreement (Non-Commercial Only)**.
   - `Ruicheng/moge-2-vitl-normal` weights are **CC-BY-NC-SA-4.0 (Non-Commercial)**.
   - `VecShape` includes adapted code from **Tencent Hunyuan FlashVDM** (excludes EU/UK/South Korea; >1M MAU requires a separate license).
   - `NVlabs/nvdiffrast` uses the **NVIDIA Source Code License-NC**.
   - Use `license_mode="commercial_safe"` to enforce hard pre-flight blocks and require explicit waivers/alternatives.
3. **Google Colab Hosting & Tunneling**:
   - Remote ngrok tunneling is **disabled by default** (`ENABLE_NGROK = False`). Respect Google Colab terms of service; for always-on remote API hosting, deploy `api/server.py` on a dedicated NVIDIA L4 GPU VM/container.
4. **Native vs. Upscaled Textures**:
   - SUPRA-Tex 3D completion operates at a fixed `1024³` sparse voxel grid and natively bakes `1024 px`, `2048 px`, or `4096 px` PBR texture atlases (Base Color, Metallic, Roughness). Blender Cycles additionally bakes tangent-space Normal and Ambient Occlusion maps from high-res to low-poly geometry. Optional Lanczos upscaling is strictly separated and tagged in asset metadata.

## Usage Quick Reference

### Google Colab Notebook (19 Cells, Run All)
Open [`notebooks/Direct3D_V3_1_1_SUPRA_Tex_L4_Colab.ipynb`](notebooks/Direct3D_V3_1_1_SUPRA_Tex_L4_Colab.ipynb) (also saved at [`notebooks/Direct3D_SUPRA_L4.ipynb`](notebooks/Direct3D_SUPRA_L4.ipynb) and `/content/Direct3D_V3_1_1_SUPRA_Tex_L4_Colab.ipynb`).

### CLI Client
```bash
python client/client.py generate \
  --image sheru_bhai.png \
  --name sheru_bhai \
  --asset-type character \
  --profile balanced \
  --triangles 15000 \
  --format glb
```

### FastAPI Server & MCP Server
```bash
# Start FastAPI server (reads optional ASSET_API_KEY from env/Colab Secrets)
uvicorn api.server:app --host 127.0.0.1 --port 8000

# Start MCP server for coding agents (8 tools registered)
python mcp/server.py

# Start lightweight Gradio 3D web interface
python client/gradio_app.py
```

### Unity URP Validation
Copy [`scripts/unity_validate.cs`](scripts/unity_validate.cs) to `Assets/Editor/ValidateGenerated3DAsset.cs` inside your Unity URP project.
