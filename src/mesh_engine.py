"""Direct3D-V3 1.1 + VecShape geometry engine with L4 stage-wise VRAM offloading and SDPA fallback."""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import numpy as np
import trimesh
from PIL import Image

from .config import DIRECT3D_REPO_DIR, PipelineConfig, SUPPORTED_MESH_RESOLUTIONS
from .gpu_manager import configure_l4_cuda
from .memory_manager import release_gpu_memory
from .storage_manager import StorageManager, resolve_hf_token

logger = logging.getLogger(__name__)


def _ensure_direct3d_importable() -> None:
    repo_str = str(DIRECT3D_REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def _install_sdpa_fallback_for_direct3d() -> None:
    """Provide exact PyTorch SDPA fallback for Direct3D-V3 sparse attention when FA2 is disabled/unavailable."""
    import types

    injected_shim = False
    if "flash_attn" not in sys.modules:
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            sys.modules["flash_attn"] = types.ModuleType("flash_attn")
            injected_shim = True

    import direct3d.models.sparse_atten as sa
    if injected_shim:
        sys.modules.pop("flash_attn", None)

    def sdpa_varlen_cross(q, kv, layout, layout_kv=None):
        # q: [N_q, H, D], kv: [B, S_kv, 2, H, D] or packed
        if layout_kv is None:
            k = kv[:, :, 0]  # [B, S_kv, H, D]
            v = kv[:, :, 1]
            outs = []
            for i, sl in enumerate(layout):
                qi = q[sl].unsqueeze(0).transpose(1, 2)  # [1, H, Lq, D]
                ki = k[i : i + 1].transpose(1, 2)        # [1, H, Skv, D]
                vi = v[i : i + 1].transpose(1, 2)
                oi = F.scaled_dot_product_attention(qi, ki, vi)
                outs.append(oi.transpose(1, 2).squeeze(0))
            return torch.cat(outs, dim=0).reshape(q.shape[0], -1)
        outs = []
        for sl_q, sl_kv in zip(layout, layout_kv):
            qi = q[sl_q].unsqueeze(0).transpose(1, 2)
            ki = kv[sl_kv, 0].unsqueeze(0).transpose(1, 2)
            vi = kv[sl_kv, 1].unsqueeze(0).transpose(1, 2)
            oi = F.scaled_dot_product_attention(qi, ki, vi)
            outs.append(oi.transpose(1, 2).squeeze(0))
        return torch.cat(outs, dim=0).reshape(q.shape[0], -1)

    def sdpa_windowed_self(qkv, window_size, partition):
        fwd_indices, bwd_indices, seq_lens = partition
        H = qkv.shape[2]
        C = qkv.shape[3]
        qkv_feats = qkv[fwd_indices]  # [M, 3, H, C]
        if all(sl == window_size for sl in seq_lens):
            B = len(seq_lens)
            N = window_size
            qkv_b = qkv_feats.reshape(B, N, 3, H, C)
            q = qkv_b[:, :, 0].transpose(1, 2)
            k = qkv_b[:, :, 1].transpose(1, 2)
            v = qkv_b[:, :, 2].transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B * N, H, C)
        else:
            out = torch.empty((qkv_feats.shape[0], H, C), device=qkv_feats.device, dtype=qkv_feats.dtype)
            offset = 0
            for sl in seq_lens:
                chunk = qkv_feats[offset : offset + sl]
                q = chunk[:, 0].unsqueeze(0).transpose(1, 2)
                k = chunk[:, 1].unsqueeze(0).transpose(1, 2)
                v = chunk[:, 2].unsqueeze(0).transpose(1, 2)
                out[offset : offset + sl] = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).squeeze(0)
                offset += sl
        return out[bwd_indices]

    sa.sparse_scaled_dot_product_attention = sdpa_varlen_cross
    sa.sparse_windowed_scaled_dot_product_self_attention = sdpa_windowed_self
    logger.info("Activated PyTorch SDPA fallback for Direct3D-V3 sparse attention.")


def _install_sdpa_fallback_for_vecshape() -> None:
    """Provide PyTorch SDPA fallback for VecShape's flash_attn_func calls when FA2 is unavailable/disabled."""
    import types

    def _sdpa_flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
        # flash_attn_func expects [B, S, H, D]; PyTorch SDPA expects [B, H, S, D]
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
        return out.transpose(1, 2)

    injected_shim = False
    if "flash_attn" not in sys.modules:
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            shim = types.ModuleType("flash_attn")
            shim.flash_attn_func = _sdpa_flash_attn_func  # type: ignore[attr-defined]
            sys.modules["flash_attn"] = shim
            injected_shim = True

    import vecshape.models.vecset_dit as vdit
    import vecshape.models.decoder as vdec
    if injected_shim:
        sys.modules.pop("flash_attn", None)

    vdit.flash_attn_func = _sdpa_flash_attn_func
    vdec.flash_attn_func = _sdpa_flash_attn_func
    logger.info("Activated PyTorch SDPA fallback for VecShape attention.")


def generate_vecshape_coarse_mesh(
    image_path: str | Path,
    output_obj_path: str | Path,
    *,
    model_id: str = "wushuang98/VecShape",
    cache_dir: str | Path | None = None,
    seed: int = 42,
    num_latents: int = 4096,
    steps: int = 50,
    guidance_scale: float = 5.0,
    attention_backend: str = "auto",
    device: str = "cuda",
) -> dict[str, Any]:
    """Generate a Stage-1 coarse 3D mesh with official VecShape, then release all GPU memory."""
    cuda_info = configure_l4_cuda(enable_tf32=True, attention_backend=attention_backend, precision="bf16")
    if cuda_info["attention_backend"] == "sdpa":
        _install_sdpa_fallback_for_vecshape()
    storage = StorageManager(cache_dir=cache_dir) if cache_dir else StorageManager()
    local_vec_dir = storage.ensure_snapshot(model_id, required_disk_gb=1.0, verify_safetensors=False)
    t_load0 = time.perf_counter()
    from vecshape import VecShapePipeline

    pipe = VecShapePipeline.from_pretrained(str(local_vec_dir), local_files_only=True).to(device)
    load_s = round(time.perf_counter() - t_load0, 3)

    t_inf0 = time.perf_counter()
    try:
        with torch.inference_mode():
            shape = pipe(
                image=str(image_path),
                num_latents=int(num_latents),
                num_inference_steps=int(steps),
                guidance_scale=float(guidance_scale),
                seed=int(seed),
            )
    finally:
        del pipe
        release_gpu_memory()

    inf_s = round(time.perf_counter() - t_inf0, 3)
    mesh = trimesh.Trimesh(vertices=shape.vertices, faces=shape.faces, process=False)
    # VecShape marching cubes frequently outputs inverted (inward-facing) winding; fix via signed volume / normals
    try:
        v_np = np.asarray(mesh.vertices, dtype=np.float64)
        f_np = np.asarray(mesh.faces, dtype=np.int64)
        # Signed volume of closed/mostly-closed surface: negative => inward-facing winding
        v0, v1, v2 = v_np[f_np[:, 0]], v_np[f_np[:, 1]], v_np[f_np[:, 2]]
        signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        if signed_vol < 0.0:
            mesh.faces = f_np[:, [0, 2, 1]]
            logger.info("Corrected inverted VecShape face winding (signed_vol=%.4f -> outward).", signed_vol)
    except Exception as exc:
        logger.debug("Skipped VecShape winding check: %s", exc)
    out_path = Path(output_obj_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_path))
    return {
        "coarse_mesh_path": str(out_path),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "attention_backend": cuda_info["attention_backend"],
        "load_time_s": load_s,
        "inference_time_s": inf_s,
        "model_id": model_id,
    }


def generate_direct3d_v3_mesh(
    reference_image_path: str | Path,
    coarse_mesh_path: str | Path,
    output_mesh_path: str | Path,
    *,
    cfg: PipelineConfig,
    background_removed: bool = True,
) -> dict[str, Any]:
    """Run Direct3D-V3 1.1 with stage-wise L4 VRAM offloading (loads only needed resolutions <= target)."""
    _ensure_direct3d_importable()
    cuda_info = configure_l4_cuda(
        enable_tf32=cfg.inference.enable_tf32,
        attention_backend=cfg.inference.attention_backend,
        precision=cfg.inference.precision,
    )
    if cuda_info["attention_backend"] == "sdpa":
        _install_sdpa_fallback_for_direct3d()

    storage = StorageManager(cache_dir=cfg.cache_dir, drive_cache_dir=cfg.drive_cache_dir)
    resolve_hf_token()

    resolution = int(cfg.geometry.mesh_resolution)
    if resolution not in SUPPORTED_MESH_RESOLUTIONS:
        raise ValueError(f"Unsupported Direct3D-V3 resolution {resolution}; choose from {SUPPORTED_MESH_RESOLUTIONS}")
    active_stages = tuple(r for r in SUPPORTED_MESH_RESOLUTIONS if r <= resolution)
    dtype = torch.bfloat16 if cfg.inference.precision == "bf16" else torch.float16

    t_load0 = time.perf_counter()
    from direct3d.pipeline import Direct3DV3Pipeline
    from direct3d.utils.image import prepare_image
    from direct3d.utils.mesh import export_mesh, load_coarse

    try:
        # Load ONLY the geometry stages needed (never waste VRAM/RAM on unused 1536 or texture_1024 stages)
        pipe = Direct3DV3Pipeline(
            cfg.geometry.direct3d_model_id,
            image_encoder=cfg.geometry.image_encoder_override,
            torch_dtype=dtype,
            revision=None,
            local_files_only=False,
            stages=active_stages,
            checkpoint=None,
            texture_resolution=None,
        )
    except Exception as exc:
        msg = str(exc)
        if "dinov3" in msg.lower() or "gated" in msg.lower() or "401" in msg or "403" in msg:
            raise RuntimeError(
                "Direct3D-V3 1.1 requires Meta's gated DINOv3 ViT-H+ checkpoint "
                "(facebook/dinov3-vith16plus-pretrain-lvd1689m). "
                "Request access on Hugging Face, then set HF_TOKEN in Google Colab Secrets or environment "
                "variables (never hardcoded in source) and rerun."
            ) from exc
        raise
    load_s = round(time.perf_counter() - t_load0, 3)

    device = torch.device("cuda", torch.cuda.current_device())
    pipe.device = device

    t_inf0 = time.perf_counter()
    stage_timings: dict[str, float] = {}
    try:
        mesh = load_coarse(coarse_mesh_path)
        with Image.open(reference_image_path) as img:
            img.load()
            foreground = img.convert("RGBA") if background_removed else pipe.remove_background(img)

        pixels = prepare_image(foreground)
        vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device=device)
        faces = torch.tensor(mesh.faces, dtype=torch.int32, device=device)
        generator = torch.Generator(device=device).manual_seed(int(cfg.inference.seed))

        with torch.inference_mode():
            for stage in active_stages:
                t_s0 = time.perf_counter()
                config_s, denoiser = pipe._denoisers[stage]
                sampling = config_s["sampling"].copy()
                sampling["time_shift"] = float(cfg.geometry.time_shift)
                if stage in cfg.geometry.direct3d_steps:
                    sampling["steps"] = int(cfg.geometry.direct3d_steps[stage])
                if stage in cfg.geometry.direct3d_guidance_scale:
                    sampling["guidance_scale"] = float(cfg.geometry.direct3d_guidance_scale[stage])

                # Stage-wise L4 offload: move ONLY this stage's denoiser (~2.83 GB BF16) to CUDA
                denoiser.to(device)
                if cfg.inference.torch_compile and hasattr(torch, "compile"):
                    try:
                        denoiser = torch.compile(denoiser, mode="default")
                        pipe._denoisers[stage] = (config_s, denoiser)
                    except Exception as comp_exc:
                        logger.warning("torch.compile skipped for Direct3D stage %d: %s", stage, comp_exc)

                try:
                    vertices, faces = pipe._generate_stage(
                        vertices,
                        faces,
                        pixels,
                        stage,
                        sampling,
                        generator,
                        None,
                        int(cfg.geometry.max_tokens),
                        None,
                    )
                finally:
                    if cfg.geometry.stage_wise_offload:
                        denoiser.to("cpu")
                        pipe._denoisers[stage] = (config_s, denoiser)
                        torch.cuda.empty_cache()

                stage_timings[f"stage_{stage}_s"] = round(time.perf_counter() - t_s0, 3)
                logger.info("Direct3D-V3 1.1 stage %d complete: %d faces in %.2fs", stage, len(faces), stage_timings[f"stage_{stage}_s"])

        final_mesh = export_mesh(vertices, faces, cfg.geometry.target_highres_faces)
    finally:
        del pipe
        release_gpu_memory()

    inf_s = round(time.perf_counter() - t_inf0, 3)
    out_path = Path(output_mesh_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_mesh.export(str(out_path))

    return {
        "mesh_path": str(out_path),
        "model_id": cfg.geometry.direct3d_model_id,
        "resolution": resolution,
        "active_stages": list(active_stages),
        "vertices": int(len(final_mesh.vertices)),
        "faces": int(len(final_mesh.faces)),
        "attention_backend": cuda_info["attention_backend"],
        "precision": cfg.inference.precision,
        "load_time_s": load_s,
        "inference_time_s": inf_s,
        "stage_timings": stage_timings,
    }
