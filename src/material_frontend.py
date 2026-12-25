"""SUPRA-Tex Material Frontend: MoGe-2 camera/depth + Qwen-Image-2.1 PBR adapter (research) & commercial-safe path."""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import PipelineConfig, SUPRATEX_REPO_DIR
from .licensing import LicenseGuard
from .memory_manager import release_gpu_memory
from .mesh_alignment import estimate_analytical_camera
from .storage_manager import StorageManager

logger = logging.getLogger(__name__)


def _generate_commercial_safe_reference_maps(
    condition_rgba_path: Path,
    output_dir: Path,
    user_albedo_path: Path | None = None,
    user_mra_path: Path | None = None,
) -> tuple[Path, Path, str]:
    """Produce canonical 1024x1024 albedo.png and mra.png without non-commercial Qwen weights."""
    with Image.open(condition_rgba_path) as img:
        rgba = img.convert("RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
    coverage = rgba.getchannel("A")
    albedo_dst = output_dir / "albedo.png"
    mra_dst = output_dir / "mra.png"

    if user_albedo_path and user_albedo_path.is_file():
        with Image.open(user_albedo_path) as a_img:
            a_img.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(albedo_dst)
        source_tag = "user_supplied_commercial_maps"
    else:
        rgba.convert("RGB").save(albedo_dst)
        source_tag = "commercial_safe_reference_albedo_heuristic_mr"

    if user_mra_path and user_mra_path.is_file():
        with Image.open(user_mra_path) as m_img:
            m_rgb = m_img.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
            r, g, _ = m_rgb.split()
            Image.merge("RGB", (r, g, coverage)).save(mra_dst)
    else:
        # Neutral PBR dielectric heuristic (metallic=0.05, roughness=0.55) with true foreground coverage
        arr = np.zeros((1024, 1024, 3), dtype=np.uint8)
        arr[..., 0] = 13   # ~0.05 metallic (dielectric default)
        arr[..., 1] = 140  # ~0.55 roughness
        arr[..., 2] = np.asarray(coverage, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(mra_dst)

    return albedo_dst, mra_dst, source_tag


def run_material_frontend(
    condition_rgba_path: str | Path,
    condition_rgb_path: str | Path,
    output_dir: str | Path,
    *,
    cfg: PipelineConfig,
    user_albedo_path: str | Path | None = None,
    user_mra_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run camera estimation + reference PBR material generation for SUPRA-Tex completion.

    In `research` mode:
      - Runs MoGe-2 (`Ruicheng/moge-2-vitl-normal`) for camera.json + image_depth.npy
      - Runs official SUPRA-Tex Qwen-Image-2.1 + LoRA material adapter (`supra3d/supra-tex/material`)
        with `SUPRATEX_LOW_VRAM=1` block-by-block CPU offload for 24 GB L4.
    In `commercial_safe` mode:
      - Blocks Qwen and MoGe-2 unless explicitly waived in `cfg.commercial_waivers`.
      - Uses analytical pinhole camera + user-supplied or commercial-safe reference PBR maps.
    """
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cond_rgba = Path(condition_rgba_path).expanduser().resolve()
    cond_rgb = Path(condition_rgb_path).expanduser().resolve()

    # Copy canonical condition images into stage directory
    dst_rgba = out_dir / "condition_rgba.png"
    dst_rgb = out_dir / "condition_rgb.png"
    if cond_rgba != dst_rgba:
        shutil.copy2(cond_rgba, dst_rgba)
    if cond_rgb != dst_rgb:
        shutil.copy2(cond_rgb, dst_rgb)

    guard = LicenseGuard(mode=cfg.license_mode, waivers=cfg.commercial_waivers)
    storage = StorageManager(cache_dir=cfg.cache_dir, drive_cache_dir=cfg.drive_cache_dir)

    use_qwen_and_moge = cfg.license_mode == "research" or (
        cfg.commercial_waivers.get("qwen_commercial_license", False)
        and cfg.commercial_waivers.get("moge2_commercial_license", False)
    )

    camera_path = out_dir / "camera.json"
    depth_path = out_dir / "image_depth.npy"
    timings: dict[str, float] = {}

    if not use_qwen_and_moge:
        t0 = time.perf_counter()
        camera = estimate_analytical_camera(dst_rgba)
        camera_path.write_text(json.dumps(camera, indent=2) + "\n", encoding="utf-8")
        albedo_p, mra_p, source_tag = _generate_commercial_safe_reference_maps(
            dst_rgba,
            out_dir,
            Path(user_albedo_path) if user_albedo_path else None,
            Path(user_mra_path) if user_mra_path else None,
        )
        timings["total_s"] = round(time.perf_counter() - t0, 3)
        return {
            "output_dir": str(out_dir),
            "camera_json": str(camera_path),
            "image_depth_npy": None,
            "albedo_png": str(albedo_p),
            "mra_png": str(mra_p),
            "material_source": source_tag,
            "camera_source": "analytical_pinhole",
            "timings": timings,
        }

    # Validate research/waived components explicitly
    guard.validate_components(["moge2", "qwen_image_21_base", "supratex_material_adapter"])

    # 1. MoGe-2 camera + depth estimation
    t_moge0 = time.perf_counter()
    moge_dir = storage.ensure_snapshot(
        cfg.texture.moge_repo_id,
        revision="cb0e8bbd6b1e243589717c78e750b1ba4c093acf",
        allow_patterns=["model.pt", "README.md", "LICENSE*"],
        required_disk_gb=2.0,
        verify_safetensors=False,
    )
    from supratex.frontend.camera import estimate as estimate_moge_camera

    if depth_path.exists():
        depth_path.unlink()
    camera = estimate_moge_camera(
        dst_rgb,
        moge_dir,
        resolution_level=9,
        device="cuda",
        depth_output=depth_path if cfg.texture.use_depth_prefilter else None,
    )
    camera_path.write_text(json.dumps(camera, indent=2) + "\n", encoding="utf-8")
    release_gpu_memory()
    timings["moge2_camera_s"] = round(time.perf_counter() - t_moge0, 3)

    # 2. SUPRA-Tex Qwen-Image-2.1 PBR material adapter (with CPU offload for 24 GB L4)
    t_qwen0 = time.perf_counter()
    qwen_base_dir = storage.ensure_snapshot(
        cfg.texture.qwen_base_repo_id,
        revision="d26bb61231c349cf6b7896fa83353113880e1ba3",
        allow_patterns=["processor/*", "vae/*", "text_encoder/*", "transformer/*", "LICENSE*", "README.md"],
        required_disk_gb=35.0,
        verify_safetensors=True,
    )
    adapter_root = storage.ensure_snapshot(
        cfg.texture.supratex_repo_id,
        allow_patterns=["material/*"],
        required_disk_gb=1.0,
        verify_safetensors=True,
    )
    adapter_dir = adapter_root / "material"

    os.environ["SUPRATEX_LOW_VRAM"] = "1" if cfg.memory.low_vram else "0"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from supratex.frontend.qwen_image import run as run_qwen_material

    qwen_work = out_dir / "qwen_material"
    if qwen_work.exists():
        shutil.rmtree(qwen_work)

    albedo_out, mra_out = run_qwen_material(
        runtime=SUPRATEX_REPO_DIR / "deployment" / "runtime" / "qwen",
        base_model=qwen_base_dir,
        model_source=adapter_dir,
        condition=dst_rgba,
        output=qwen_work,
        local_files_only=True,
        device="cuda:0",
    )
    albedo_dst = out_dir / "albedo.png"
    mra_dst = out_dir / "mra.png"
    shutil.copy2(albedo_out, albedo_dst)
    shutil.copy2(mra_out, mra_dst)
    release_gpu_memory()
    timings["qwen_material_s"] = round(time.perf_counter() - t_qwen0, 3)
    timings["total_s"] = round(timings["moge2_camera_s"] + timings["qwen_material_s"], 3)

    return {
        "output_dir": str(out_dir),
        "camera_json": str(camera_path),
        "image_depth_npy": str(depth_path) if depth_path.is_file() else None,
        "albedo_png": str(albedo_dst),
        "mra_png": str(mra_dst),
        "material_source": "supratex_qwen_image_21_adapter_ai_generated",
        "camera_source": "moge2_vitl_normal",
        "timings": timings,
    }
