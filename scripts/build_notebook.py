#!/usr/bin/env python3
"""Generate the reproducible 19-cell Google Colab notebook (Run All compatible, idempotent, zero secrets)."""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(code: str, title: str | None = None) -> dict:
    lines = []
    if title:
        lines.append(f"# @title {title}\n")
    lines.extend([line + "\n" for line in code.splitlines()])
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


CELL_SPECS: list[tuple[str, str]] = [
    (
        "1. GPU and System Information",
        """import os, platform, shutil, sys
import torch

print('=== Hardware & Runtime Verification ===')
print('OS:', platform.platform())
print('Python:', sys.version.split()[0], f'({sys.executable})')
print('PyTorch:', torch.__version__, '| CUDA runtime:', torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA GPU required (select NVIDIA L4 runtime in Colab).'

props = torch.cuda.get_device_properties(0)
free_b, total_b = torch.cuda.mem_get_info(0)
print(f'GPU: {props.name} | Compute Capability: {props.major}.{props.minor} | SMs: {props.multi_processor_count}')
print(f'VRAM: {total_b/1024**3:.2f} GiB total | {free_b/1024**3:.2f} GiB free | BF16: {torch.cuda.is_bf16_supported()}')
if (props.major, props.minor) == (8, 9):
    print('Confirmed NVIDIA Ada Lovelace (SM 8.9) — FlashAttention-3 disabled; using FA2/SDPA + BF16 + TF32.')

total_d, used_d, free_d = shutil.disk_usage('/content')
mem = {}
with open('/proc/meminfo') as f:
    for line in f:
        k, v = line.split(':', 1)
        mem[k] = int(v.strip().split()[0]) / (1024**2)
print(f'System RAM: {mem.get("MemTotal", 0):.1f} GiB total | {mem.get("MemAvailable", 0):.1f} GiB available')
print(f'Local SSD (/content): {total_d/1024**3:.1f} GB total | {free_d/1024**3:.1f} GB free')
""",
    ),
    (
        "2. User Configuration & Secrets",
        """import os
from pathlib import Path

# --- Configurable Generation Settings ---
PROFILE = "balanced"             # "fast" (512/1K) | "balanced" (1024/2K, default) | "ultra" (1536/4K)
ASSET_NAME = "sample_asset"
ASSET_TYPE = "character"         # character | enemy | vehicle | building | obstacle | tree | prop
TARGET_TRIANGLES = 15000         # Override polygon budget (or None for asset_type default)
OUTPUT_FORMAT = "glb"            # glb | gltf | fbx | obj | ply
SEED = 42
LICENSE_MODE = "research"        # "research" (full Qwen+SUPRA-Tex) | "commercial_safe" (blocks NC models)
ATTENTION_BACKEND = "auto"       # "auto" (FA2->SDPA) | "flash_attn" | "sdpa" (never FA3 on L4!)
CPU_OFFLOAD = "auto"             # "auto" | "on" | "off"
ENABLE_NGROK = False             # Keep disabled by default; requires NGROK_AUTHTOKEN secret
ENABLE_DRIVE_CACHE = False       # Optional persistent Hugging Face cache on Google Drive
DRIVE_CACHE_DIR = "/content/drive/MyDrive/AI-3D-Asset-Generator-L4/cache"
PROJECT_ROOT = Path("/content/AI-3D-Asset-Generator-L4")
CACHE_DIR = PROJECT_ROOT / "cache" / "hf"

# Load secrets safely from Google Colab Secrets (values are NEVER printed or stored in notebook source)
try:
    from google.colab import userdata
    for key in ("HF_TOKEN", "ASSET_API_KEY", "NGROK_AUTHTOKEN"):
        try:
            val = userdata.get(key)
            if val and not os.environ.get(key):
                os.environ[key] = val
            print(f'Secret {key}: {"CONFIGURED" if os.environ.get(key) else "NOT SET"}')
        except Exception as e:
            print(f'Secret {key}: NOT SET ({type(e).__name__})')
except Exception:
    for key in ("HF_TOKEN", "ASSET_API_KEY", "NGROK_AUTHTOKEN"):
        print(f'Env {key}: {"CONFIGURED" if os.environ.get(key) else "NOT SET"}')

print(f'Selected profile: {PROFILE} | license_mode: {LICENSE_MODE} | cache: {CACHE_DIR}')
""",
    ),
    (
        "3. Environment Preparation & Auto-Clone Project Repo",
        """import os, subprocess, sys
from pathlib import Path

REPO_URL = "https://github.com/msaadakram/AI-3D-Asset-Generator-L4.git"
if not (PROJECT_ROOT / "src" / "pipeline.py").is_file():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(PROJECT_ROOT)], check=True)

os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(CACHE_DIR / "hub")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:256"
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
os.environ["FLASH_ATTN_CUDA_ARCHS"] = "80"
os.environ["FLEX_GEMM_AUTOTUNE_CACHE_PATH"] = str(PROJECT_ROOT / "cache" / "flex_gemm_autotune.json")

if ENABLE_DRIVE_CACHE:
    from google.colab import drive
    drive.mount("/content/drive")
    Path(DRIVE_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    print("Google Drive persistent cache enabled:", DRIVE_CACHE_DIR)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.storage_manager import StorageManager
storage = StorageManager(cache_dir=CACHE_DIR, drive_cache_dir=DRIVE_CACHE_DIR if ENABLE_DRIVE_CACHE else None)
print("Storage inventory:", storage.cache_inventory())
""",
    ),
    (
        "4. Idempotent Dependency & Blender 4.0.2 Installation",
        """import shutil, subprocess

if not shutil.which("blender"):
    subprocess.run("DEBIAN_FRONTEND=noninteractive apt-get update -qq && apt-get install -y -qq blender python3-numpy ninja-build libgl1 libegl1 libgles2 xvfb libeigen3-dev", shell=True, check=True)
print(subprocess.check_output(["blender", "--version"], text=True).splitlines()[0])

missing = []
for mod, pkg in [
    ("trimesh", "trimesh"), ("pyfqmr", "pyfqmr"), ("kornia", "kornia"),
    ("xatlas", "xatlas"), ("plyfile", "plyfile"), ("ftfy", "ftfy"),
    ("easydict", "easydict"), ("modelscope", "modelscope"), ("av", "av"),
    ("diffusers", "diffusers"), ("peft", "peft"), ("timm", "timm"),
    ("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("gradio", "gradio"),
    ("pyngrok", "pyngrok"), ("httpx", "httpx"), ("mcp", "mcp"),
]:
    try:
        __import__(mod)
    except ImportError:
        missing.append(pkg)
if missing:
    subprocess.run(["pip", "install", "-q", "--no-input", *missing], check=True)
print("Python dependencies verified (missing installed:", missing, ")")
""",
    ),
    (
        "5. Official Repository Cloning (Direct3D-V3, VecShape, SUPRA-Tex)",
        """import subprocess
from pathlib import Path

third_party = PROJECT_ROOT / "third_party"
third_party.mkdir(parents=True, exist_ok=True)
repos = {
    "Direct3D-V3": "https://github.com/DreamTechAI/Direct3D-V3.git",
    "VecShape": "https://github.com/DreamTechAI/VecShape.git",
    "SUPRA-Tex": "https://github.com/Supra-3D/SUPRA-Tex.git",
}
for name, url in repos.items():
    dst = third_party / name
    if not (dst / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", url, str(dst)], check=True)
    commit = subprocess.check_output(["git", "-C", str(dst), "rev-parse", "--short", "HEAD"], text=True).strip()
    print(f"Verified {name} @ {commit} ({dst})")
""",
    ),
    (
        "6. Model Checkpoint Downloading & Integrity Verification",
        """from src.storage_manager import StorageManager, resolve_hf_token

storage = StorageManager(cache_dir=CACHE_DIR, drive_cache_dir=DRIVE_CACHE_DIR if ENABLE_DRIVE_CACHE else None)
print("Disk space:", storage.check_disk_space(20.0))

# Download ungated official checkpoints with resumable SSD caching & safetensors header checks
vec_dir = storage.ensure_snapshot("wushuang98/VecShape", required_disk_gb=18.0)
print("VecShape cached:", vec_dir)

d3d_patterns = ["config.json", "model_index.json", "LICENSE", "shape_transformers_512/*"]
if PROFILE in ("balanced", "ultra"):
    d3d_patterns.append("shape_transformers_1024/*")
if PROFILE == "ultra":
    d3d_patterns.append("shape_transformers_1536/*")
d3d_dir = storage.ensure_snapshot("wushuang98/Direct3D-V3-1.1", allow_patterns=d3d_patterns, required_disk_gb=18.0)
print("Direct3D-V3 1.1 cached:", d3d_dir)

biref_dir = storage.ensure_snapshot("ZhengPeng7/BiRefNet", required_disk_gb=1.0)
print("BiRefNet (MIT) cached:", biref_dir)

supra_dir = storage.ensure_snapshot(
    "supra3d/supra-tex",
    allow_patterns=["pipeline.json", "completion/*", "material/*"],
    required_disk_gb=10.0,
)
print("SUPRA-Tex cached:", supra_dir)

trellis_dir = storage.ensure_snapshot(
    "microsoft/TRELLIS.2-4B",
    revision="af44b45f2e35a493886929c6d786e563ec68364d",
    allow_patterns=["ckpts/shape_enc_next_dc_f16c32_fp16.*", "ckpts/tex_enc_next_dc_f16c32_fp16.*", "ckpts/shape_dec_next_dc_f16c32_fp16.*", "ckpts/tex_dec_next_dc_f16c32_fp16.*"],
    required_disk_gb=6.0,
)
print("TRELLIS.2-4B VAEs cached:", trellis_dir)

if LICENSE_MODE == "research":
    moge_dir = storage.ensure_snapshot("Ruicheng/moge-2-vitl-normal", revision="cb0e8bbd6b1e243589717c78e750b1ba4c093acf", allow_patterns=["model.pt", "README.md", "LICENSE*"], required_disk_gb=2.0, verify_safetensors=False)
    print("MoGe-2 cached:", moge_dir)
    qwen_dir = storage.ensure_snapshot(
        "Qwen/Qwen-Image-2.1",
        revision="d26bb61231c349cf6b7896fa83353113880e1ba3",
        allow_patterns=["processor/*", "vae/*", "text_encoder/*", "transformer/*", "LICENSE*"],
        required_disk_gb=35.0,
    )
    print("Qwen-Image-2.1 base cached:", qwen_dir)

if resolve_hf_token():
    try:
        dino_dir = storage.ensure_snapshot("facebook/dinov3-vith16plus-pretrain-lvd1689m", required_disk_gb=3.0)
        print("DINOv3 ViT-H+ (gated) cached:", dino_dir)
    except Exception as exc:
        print("DINOv3 access pending/unavailable:", exc)
else:
    print("NOTE: Set HF_TOKEN in Colab Secrets with approved access to facebook/dinov3-vith16plus-pretrain-lvd1689m to run full Direct3D-V3 1.1 refinement.")
""",
    ),
    (
        "7. Fast Prebuilt CUDA Extensions Install (Zero Rebuild on Colab L4)",
        """import subprocess

# Downloads prebuilt L4 CUDA wheels from GitHub Releases (~15-20s vs 90+ min build), with automatic source fallback.
subprocess.run(["bash", str(PROJECT_ROOT / "scripts" / "install_deps.sh")], check=True)

import torch
for mod in ("flash_attn", "cudavoxelize", "fillhole_cpp", "direct3d_texture_voxelization", "nvdiffrast.torch", "cumesh", "flex_gemm", "o_voxel", "vecshape", "supratex"):
    try:
        __import__(mod)
        print(f"  [OK] {mod}")
    except Exception as exc:
        print(f"  [WARN] {mod}: {exc}")
""",
    ),
    (
        "8. Attention Backend Verification (FA2 / SDPA; FA3 Blocked on L4)",
        """from src.gpu_manager import configure_l4_cuda, probe_attention_backends, resolve_attention_backend, warmup_gpu

backends = probe_attention_backends()
print("Detected attention backends:", backends)
assert backends["flash_attn_3"] is False, "FA3 must not be enabled on Ada Lovelace L4"

cuda_cfg = configure_l4_cuda(enable_tf32=True, attention_backend=ATTENTION_BACKEND, precision="bf16")
print("Active L4 CUDA config:", cuda_cfg)
print(f"GPU BF16 + SDPA warmup completed in {warmup_gpu():.3f}s")
""",
    ),
    (
        "9. GPU Memory Manager & License Guard Initialization",
        """from src.config import load_profile
from src.licensing import LicenseGuard
from src.memory_manager import L4MemoryManager, release_gpu_memory

cfg = load_profile(
    PROFILE,
    {
        "license_mode": LICENSE_MODE,
        "cache_dir": str(CACHE_DIR),
        "drive_cache_dir": DRIVE_CACHE_DIR if ENABLE_DRIVE_CACHE else None,
        "target_triangles": TARGET_TRIANGLES,
        "asset_type": ASSET_TYPE,
        "output_format": OUTPUT_FORMAT,
        "seed": SEED,
        "attention_backend": ATTENTION_BACKEND,
        "cpu_offload": CPU_OFFLOAD,
    },
)
mem_mgr = L4MemoryManager(
    min_headroom_gb=cfg.memory.min_vram_headroom_gb,
    max_oom_retries=cfg.memory.max_oom_retries,
    allow_quality_reduction=cfg.memory.allow_quality_reduction_on_oom,
    subprocess_isolation=True,
)
print("Pre-flight resources:", mem_mgr.check_resources("init"))
print("Post-cleanup VRAM:", release_gpu_memory())
""",
    ),
    (
        "10. Direct3D-V3 1.1 + VecShape Mesh Generation Stage",
        """from pathlib import Path
from src.preprocessing import preprocess_reference_image
from src.pipeline import WORKER_MESH
from src.storage_manager import resolve_hf_token

sample_img = PROJECT_ROOT / "third_party" / "SUPRA-Tex" / "assets" / "metalwork_candle_jar.png"
stage_dir = PROJECT_ROOT / "outputs" / "notebook_demo"
prep = preprocess_reference_image(sample_img, stage_dir / "preprocess", cache_dir=CACHE_DIR)
print("Preprocessed:", prep)

coarse_obj = stage_dir / "geometry" / "coarse_vecshape.obj"
vec_res = mem_mgr.run_isolated_worker(
    "vecshape",
    WORKER_MESH,
    {"stage": "vecshape", "profile": PROFILE, "overrides": {"seed": SEED, "cache_dir": str(CACHE_DIR)}, "image_path": prep["direct3d_rgba"], "output_path": str(coarse_obj)},
    stage_dir / "logs",
)
print(f"VecShape coarse mesh: {vec_res.payload['faces']:,} faces in {vec_res.elapsed_s}s | Peak VRAM: {vec_res.telemetry['peak_vram_mib']} MiB | Post-exit VRAM: {vec_res.vram_after_mib} MiB")

ACTIVE_MESH_PATH = Path(vec_res.payload["coarse_mesh_path"])
if resolve_hf_token():
    d3d_glb = stage_dir / "geometry" / "direct3d_v3_highres.glb"
    d3d_res = mem_mgr.run_isolated_worker(
        "direct3d_v3",
        WORKER_MESH,
        {"stage": "direct3d", "profile": PROFILE, "overrides": {"seed": SEED, "cache_dir": str(CACHE_DIR)}, "image_path": prep["direct3d_rgba"], "coarse_mesh_path": str(coarse_obj), "output_path": str(d3d_glb)},
        stage_dir / "logs",
    )
    ACTIVE_MESH_PATH = Path(d3d_res.payload["mesh_path"])
    print(f"Direct3D-V3 1.1 mesh: {d3d_res.payload['faces']:,} faces in {d3d_res.elapsed_s}s | Peak VRAM: {d3d_res.telemetry['peak_vram_mib']} MiB")
else:
    print("Direct3D-V3 1.1 refinement skipped (HF_TOKEN not configured for gated DINOv3 ViT-H+); passing VecShape coarse mesh forward.")
""",
    ),
    (
        "11. SUPRA-Tex Material Frontend, Alignment & 3D PBR Completion",
        """from src.mesh_alignment import align_mesh_to_supratex
from src.pipeline import WORKER_MATERIAL, WORKER_TEXTURE

mat_dir = stage_dir / "material_stage"
mat_res = mem_mgr.run_isolated_worker(
    "material_frontend",
    WORKER_MATERIAL,
    {
        "profile": PROFILE,
        "overrides": {"license_mode": LICENSE_MODE, "cache_dir": str(CACHE_DIR), "low_vram": True},
        "condition_rgba": prep["condition_rgba"],
        "condition_rgb": prep["condition_rgb"],
        "output_dir": str(mat_dir),
        "low_vram": True,
    },
    stage_dir / "logs",
)
print("Material frontend complete:", mat_res.elapsed_s, "s | Peak VRAM:", mat_res.telemetry["peak_vram_mib"], "MiB")

align = align_mesh_to_supratex(ACTIVE_MESH_PATH, mat_dir / "condition_rgba.png", mat_dir / "camera.json", mat_dir)
print(f"Mesh aligned: orientation={align['selected_orientation']} | silhouette_iou={align['silhouette_iou']}")

tex_glb = stage_dir / "supratex_textured" / f"{ASSET_NAME}_supratex.glb"
tex_res = mem_mgr.run_isolated_worker(
    "supratex_completion",
    WORKER_TEXTURE,
    {
        "profile": PROFILE,
        "overrides": {"license_mode": LICENSE_MODE, "cache_dir": str(CACHE_DIR), "low_vram": True},
        "input_dir": str(mat_dir),
        "output_glb": str(tex_glb),
        "material_source": mat_res.payload["material_source"],
        "low_vram": True,
    },
    stage_dir / "logs",
)
print(f"SUPRA-Tex completed GLB: {tex_res.payload['faces']:,} faces, {tex_res.payload['native_texture_resolution']}px in {tex_res.elapsed_s}s | Peak VRAM: {tex_res.telemetry['peak_vram_mib']} MiB")
""",
    ),
    (
        "12. Complete End-to-End Pipeline Integration",
        """from src.pipeline import AssetGenerationPipeline
from src.storage_manager import resolve_hf_token

pipeline = AssetGenerationPipeline(cfg)
print("AssetGenerationPipeline ready. Example end-to-end call:")
print("  result = pipeline.generate(reference_image, asset_name='hero', asset_type='character')")
""",
    ),
    (
        "13. Blender 4.0.2 Headless Game-Ready Optimization & Validation",
        """from src.blender_optimizer import optimize_with_blender
from src.asset_validator import validate_asset

opt_dir = stage_dir / "game_ready"
blender_res = optimize_with_blender(
    input_mesh=tex_glb,
    output_dir=opt_dir,
    asset_name=ASSET_NAME,
    target_triangles=TARGET_TRIANGLES or 15000,
    bake_texture_resolution=cfg.texture.native_atlas_resolution,
    export_formats=["glb", "fbx", "obj", "ply"],
    generate_lods=True,
    generate_collision=True,
    render_previews=True,
)
FINAL_ASSET_PATH = blender_res["exported_files"][OUTPUT_FORMAT]
val = validate_asset(FINAL_ASSET_PATH, max_triangles=TARGET_TRIANGLES, textures_dir=opt_dir / "textures_baked")
print(f"Optimized asset: {FINAL_ASSET_PATH} | tris={val['triangle_count']:,} | valid={val['valid']} | UVs={val['uv']['has_uvs']}")
""",
    ),
    (
        "14. Asynchronous FastAPI Server Startup",
        """import threading, time, httpx, uvicorn
from api.server import app

API_PORT = 8000
def _serve():
    uvicorn.run(app, host="127.0.0.1", port=API_PORT, log_level="warning")

if not getattr(app.state, "_notebook_started", False):
    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    app.state._notebook_started = True
    time.sleep(2.0)

r = httpx.get(f"http://127.0.0.1:{API_PORT}/health", timeout=10.0)
print("FastAPI /health:", r.json())
print(f"Local Swagger UI: http://127.0.0.1:{API_PORT}/docs")
""",
    ),
    (
        "15. Optional ngrok HTTPS Tunnel (Disabled by Default)",
        """from api.tunnel import start_ngrok_tunnel

tunnel_info = start_ngrok_tunnel(port=8000, enabled=ENABLE_NGROK)
for k, v in tunnel_info.items():
    print(f"{k}: {v}")
""",
    ),
    (
        "16. Interactive 3D & Multi-View Preview",
        """from IPython.display import display, Image as IPyImage

sheet = blender_res.get("previews", {}).get("sheet")
if sheet:
    display(IPyImage(filename=sheet))
print("To launch lightweight Gradio interactive 3D UI: run `python /content/AI-3D-Asset-Generator-L4/client/gradio_app.py`")
""",
    ),
    (
        "17. NVIDIA L4 Performance Benchmarks Summary",
        """import json
from pathlib import Path

bench_json = PROJECT_ROOT / "benchmarks" / "l4_benchmarks.json"
if bench_json.is_file():
    data = json.loads(bench_json.read_text())
    for row in data.get("runs", []):
        print(row)
else:
    print("Run `python scripts/run_benchmarks.py --image <img.png>` to populate JSON & CSV benchmarks.")
""",
    ),
    (
        "18. Automated Pytest Suite Verification",
        """import subprocess

res = subprocess.run(["pytest", "-v", str(PROJECT_ROOT / "tests" / "test_system.py")], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
print(res.stdout[-3000:])
assert res.returncode == 0, res.stderr
""",
    ),
    (
        "19. Final Asset Package & Download",
        """import zipfile
from pathlib import Path

zip_out = stage_dir / f"{ASSET_NAME}_package.zip"
with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(opt_dir.rglob("*")):
        if p.is_file():
            zf.write(p, arcname=str(p.relative_to(opt_dir)))
print(f"Final asset package ready: {zip_out} ({zip_out.stat().st_size / 1024**2:.2f} MB)")
try:
    from google.colab import files
    print("Uncomment `files.download(str(zip_out))` to trigger browser download.")
except ImportError:
    pass
""",
    ),
]


def build_notebook() -> dict:
    cells = [
        md_cell(
            "# AI 3D Asset Generation System for NVIDIA L4 (24 GB) on Google Colab\n\n"
            "Combines **Direct3D-V3 1.1 + VecShape** geometry generation, **SUPRA-Tex** PBR material synthesis & 3D texture completion, "
            "and **headless Blender 4.0.2** game-ready optimization (Unity URP compatible).\n\n"
            "- **Hardware target**: Single NVIDIA L4 (Ada Lovelace, SM 8.9, 24 GB VRAM, BF16/FP16/TF32).\n"
            "- **VRAM safety**: Isolated sequential worker staging + CPU offload (`SUPRATEX_LOW_VRAM=1`).\n"
            "- **Commercial licensing**: Switch `LICENSE_MODE = \"commercial_safe\"` in Cell 2 to enforce commercial compliance (see `LICENSE_REPORT.md`)."
        )
    ]
    for title, code in CELL_SPECS:
        cells.append(code_cell(code, title=title))

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "provenance": []},
        },
        "cells": cells,
    }


def main() -> None:
    nb = build_notebook()
    targets = [
        PROJECT_ROOT / "notebooks" / "Direct3D_V3_1_1_SUPRA_Tex_L4_Colab.ipynb",
        PROJECT_ROOT / "notebooks" / "Direct3D_SUPRA_L4.ipynb",
        Path("/content/Direct3D_V3_1_1_SUPRA_Tex_L4_Colab.ipynb"),
    ]
    content = json.dumps(nb, indent=2) + "\n"
    for dst in targets:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
        print(f"Wrote notebook: {dst} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
