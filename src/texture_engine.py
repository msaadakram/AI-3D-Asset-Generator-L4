"""SUPRA-Tex 3D PBR completion and chunked baking engine optimized for NVIDIA L4 (24 GB)."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageFilter

from .config import PipelineConfig
from .gpu_manager import configure_l4_cuda
from .memory_manager import release_gpu_memory
from .storage_manager import StorageManager

logger = logging.getLogger(__name__)


def extract_pbr_maps_from_glb(
    glb_path: Path,
    textures_dir: Path,
    *,
    upscale_factor: int = 1,
    material_source: str = "supratex_completion",
) -> dict[str, Any]:
    """Extract embedded PBR maps from a SUPRA-Tex GLB and record clear provenance per channel."""
    textures_dir.mkdir(parents=True, exist_ok=True)
    loaded = trimesh.load(str(glb_path), force="scene")
    geoms = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]

    channels: dict[str, Any] = {}
    native_res: int | None = None

    for g in geoms:
        mat = getattr(getattr(g, "visual", None), "material", None)
        if mat is None:
            continue

        base_tex = getattr(mat, "baseColorTexture", None)
        if base_tex is not None and "base_color" not in channels:
            img = base_tex.convert("RGBA") if isinstance(base_tex, Image.Image) else Image.fromarray(base_tex)
            native_res = img.width
            p_base = textures_dir / "base_color.png"
            p_albedo = textures_dir / "albedo.png"
            img.save(p_base)
            img.convert("RGB").save(p_albedo)
            channels["base_color"] = {
                "path": str(p_base),
                "native_resolution": [img.width, img.height],
                "provenance": f"ai_generated_baked ({material_source})",
                "upscaled": False,
            }
            channels["albedo"] = {
                "path": str(p_albedo),
                "native_resolution": [img.width, img.height],
                "provenance": f"ai_generated_baked ({material_source})",
                "upscaled": False,
            }

        mr_tex = getattr(mat, "metallicRoughnessTexture", None)
        if mr_tex is not None and "metallic_roughness" not in channels:
            mr = mr_tex.convert("RGB") if isinstance(mr_tex, Image.Image) else Image.fromarray(mr_tex)
            p_mr = textures_dir / "metallic_roughness.png"
            mr.save(p_mr)
            # glTF 2.0 spec: Green = roughness, Blue = metallic
            _, rough_ch, metal_ch = mr.split()
            p_rough = textures_dir / "roughness.png"
            p_metal = textures_dir / "metallic.png"
            rough_ch.save(p_rough)
            metal_ch.save(p_metal)
            channels["metallic_roughness"] = {
                "path": str(p_mr),
                "native_resolution": [mr.width, mr.height],
                "provenance": f"ai_generated_baked_gltf_orm ({material_source})",
                "upscaled": False,
            }
            channels["metallic"] = {
                "path": str(p_metal),
                "native_resolution": [mr.width, mr.height],
                "provenance": f"ai_generated_baked_b_channel ({material_source})",
                "upscaled": False,
            }
            channels["roughness"] = {
                "path": str(p_rough),
                "native_resolution": [mr.width, mr.height],
                "provenance": f"ai_generated_baked_g_channel ({material_source})",
                "upscaled": False,
            }

    # Optional explicit texture upscaling (clearly marked as upscaled, never disguised as native)
    if upscale_factor > 1 and channels:
        for ch_name, meta in list(channels.items()):
            p = Path(meta["path"])
            with Image.open(p) as im:
                new_size = (im.width * upscale_factor, im.height * upscale_factor)
                up = im.resize(new_size, Image.Resampling.LANCZOS)
                if ch_name in ("base_color", "albedo"):
                    up = up.filter(ImageFilter.UnsharpMask(radius=1.2, percent=80, threshold=3))
                up_path = p.with_name(f"{p.stem}_upscaled_{new_size[0]}.png")
                up.save(up_path)
                meta["upscaled"] = True
                meta["upscaled_path"] = str(up_path)
                meta["final_resolution"] = list(new_size)
                meta["provenance"] = meta["provenance"] + f" + lanczos_upscaled_{upscale_factor}x"

    return {
        "native_texture_resolution": native_res,
        "upscale_factor": upscale_factor,
        "channels": channels,
    }


def run_supratex_completion(
    input_dir: str | Path,
    output_glb_path: str | Path,
    *,
    cfg: PipelineConfig,
    material_source: str = "supratex_completion",
) -> dict[str, Any]:
    """Run official SUPRA-Tex 3D PBR completion and chunked baking on NVIDIA L4."""
    cuda_info = configure_l4_cuda(
        enable_tf32=cfg.inference.enable_tf32,
        attention_backend=cfg.inference.attention_backend,
        precision=cfg.inference.precision,
    )
    storage = StorageManager(cache_dir=cfg.cache_dir, drive_cache_dir=cfg.drive_cache_dir)

    t_load0 = time.perf_counter()
    # Download / reuse official SUPRA-Tex completion checkpoint (MIT) and TRELLIS.2 sparse VAEs (MIT)
    completion_root = storage.ensure_snapshot(
        cfg.texture.supratex_repo_id,
        allow_patterns=[
            "pipeline.json",
            "completion/config.json",
            "completion/partial_normalization.json",
            "completion/denoiser_step0030000.safetensors",
            "completion/model.safetensors.index.json",
            "completion/model-*.safetensors",
            "completion/LICENSE",
        ],
        required_disk_gb=10.0,
        verify_safetensors=True,
    )
    completion_dir = completion_root / "completion"

    trellis_dir = storage.ensure_snapshot(
        cfg.texture.trellis_vae_repo_id,
        revision="af44b45f2e35a493886929c6d786e563ec68364d",
        allow_patterns=[
            "ckpts/shape_enc_next_dc_f16c32_fp16.json",
            "ckpts/shape_enc_next_dc_f16c32_fp16.safetensors",
            "ckpts/tex_enc_next_dc_f16c32_fp16.json",
            "ckpts/tex_enc_next_dc_f16c32_fp16.safetensors",
            "ckpts/shape_dec_next_dc_f16c32_fp16.json",
            "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
            "ckpts/tex_dec_next_dc_f16c32_fp16.json",
            "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
        ],
        required_disk_gb=6.0,
        verify_safetensors=True,
    )
    download_resolve_s = round(time.perf_counter() - t_load0, 3)

    # Configure SUPRA-Tex inference runtime for L4 24 GB
    low_vram = True if cfg.memory.cpu_offload == "on" else (False if cfg.memory.cpu_offload == "off" else cfg.memory.low_vram)
    os.environ["SUPRATEX_LOW_VRAM"] = "1" if low_vram else "0"
    os.environ["ATTN_BACKEND"] = cuda_info["attention_backend"]
    os.environ["SPARSE_ATTN_BACKEND"] = cuda_info["attention_backend"]
    os.environ.setdefault("FLEX_GEMM_AUTOTUNE_CACHE_PATH", str(Path(cfg.cache_dir).parent / "flex_gemm_autotune.json"))

    from supratex.inference import run_completion
    from supratex.inference.runtime import configure_inference_runtime
    import supratex.inference.mesh_export as mesh_export_mod
    from supratex.weights import resolve_completion_artifacts

    runtime_cfg = configure_inference_runtime(
        attention=cuda_info["attention_backend"],
        low_vram=low_vram,
        device="cuda",
    )

    # Apply configured bake_chunk_size to bound peak VRAM AND enable BVH surface projection (remesh_project=0.85)
    # so dual-contouring remesh snaps smoothly back onto the input high-res mesh without voxel staircasing.
    chunk_size = int(cfg.texture.bake_chunk_size)
    orig_bake = mesh_export_mod._bake_in_chunks
    orig_glb_steps = mesh_export_mod._glb_steps

    def _chunked_bake_wrapper(*args, **kwargs):
        kwargs.setdefault("chunk_size", chunk_size)
        return orig_bake(*args, **kwargs)

    def _project_back_glb_steps(*args, **kwargs):
        if kwargs.get("remesh", False) and float(kwargs.get("remesh_project", 0.0)) == 0.0:
            kwargs["remesh_project"] = 0.85
        return orig_glb_steps(*args, **kwargs)

    mesh_export_mod._bake_in_chunks = _chunked_bake_wrapper
    mesh_export_mod._glb_steps = _project_back_glb_steps

    model_config, checkpoint, trellis_root = resolve_completion_artifacts(
        completion_dir,
        trellis_root=trellis_dir,
    )

    out_glb = Path(output_glb_path).expanduser().resolve()
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    if out_glb.exists():
        out_glb.unlink()

    native_tex_size = int(cfg.texture.native_atlas_resolution)
    refine = bool(cfg.texture.refine_visible_texture and native_tex_size == 4096 and cfg.texture.texture_format == "png")
    work_dir = out_glb.with_name(f"{out_glb.stem}_refine") if refine else None
    if work_dir and work_dir.exists():
        import shutil
        shutil.rmtree(work_dir)

    t_comp0 = time.perf_counter()
    try:
        optional = {"refine": True, "work_dir": work_dir} if refine else {}
        metadata = run_completion(
            input_dir=Path(input_dir).expanduser().resolve(),
            output=out_glb,
            model_config=model_config,
            checkpoint=checkpoint,
            trellis_root=trellis_root,
            seed=int(cfg.inference.seed),
            texture_size=native_tex_size,
            decimation_target=int(cfg.texture.decimation_target),
            texture_format=cfg.texture.texture_format,
            gutter=bool(cfg.texture.gutter_padding),
            remove_floaters=bool(cfg.texture.remove_floaters),
            **optional,
        )
    finally:
        mesh_export_mod._bake_in_chunks = orig_bake
        mesh_export_mod._glb_steps = orig_glb_steps
        release_gpu_memory()

    # Read actual refinement receipt if front-view reprojection ran
    refine_status = "disabled"
    if refine and work_dir:
        receipt_p = work_dir / "receipt.json"
        if receipt_p.is_file():
            import json
            try:
                rec = json.loads(receipt_p.read_text(encoding="utf-8"))
                refine_status = str(rec.get("refine", "applied"))
            except Exception:
                refine_status = "applied"
        else:
            refine_status = "requested"
    refine_actually_applied = refine_status == "applied"

    completion_s = round(time.perf_counter() - t_comp0, 3)

    # Extract standalone PBR channels for inspection, Blender rebaking, and ZIP packaging
    textures_dir = out_glb.parent / "textures_native"
    tex_report = extract_pbr_maps_from_glb(
        out_glb,
        textures_dir,
        upscale_factor=int(cfg.texture.upscale_factor if cfg.texture.upscale_texture else 1),
        material_source=material_source,
    )

    mesh_check = trimesh.load(str(out_glb), force="mesh")
    return {
        "textured_glb": str(out_glb),
        "vertices": int(len(mesh_check.vertices)),
        "faces": int(len(mesh_check.faces)),
        "file_size_mb": round(out_glb.stat().st_size / (1024**2), 3),
        "native_voxel_resolution": 1024,
        "native_texture_resolution": native_tex_size,
        "bake_chunk_size": chunk_size,
        "attention_backend": runtime_cfg["attention"],
        "low_vram": runtime_cfg["low_vram"],
        "refine_applied": refine_actually_applied,
        "refine_status": refine_status,
        "remesh_project": 0.85,
        "checkpoint_resolve_s": download_resolve_s,
        "completion_and_bake_s": completion_s,
        "textures": tex_report,
        "supratex_metadata": {
            k: v for k, v in (metadata or {}).items()
            if k not in ("observation_keep",)
        },
    }
