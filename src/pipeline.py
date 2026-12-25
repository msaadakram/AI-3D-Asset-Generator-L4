"""End-to-end automated AI 3D asset generation pipeline (Direct3D-V3 1.1 + SUPRA-Tex + Blender on NVIDIA L4)."""
from __future__ import annotations

import json
import logging
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from .asset_validator import save_validation_report, validate_asset
from .blender_optimizer import optimize_with_blender
from .config import PROJECT_ROOT, PipelineConfig, load_profile
from .gpu_manager import hardware_report_dict
from .licensing import LicenseGuard
from .memory_manager import L4MemoryManager, release_gpu_memory
from .mesh_alignment import align_mesh_to_supratex
from .preprocessing import preprocess_reference_image

logger = logging.getLogger(__name__)

WORKER_MESH = PROJECT_ROOT / "scripts" / "worker_mesh.py"
WORKER_MATERIAL = PROJECT_ROOT / "scripts" / "worker_material.py"
WORKER_TEXTURE = PROJECT_ROOT / "scripts" / "worker_texture.py"


def _package_asset_zip(asset_dir: Path, zip_path: Path) -> str:
    """Create a complete deliverable ZIP archive with high-res, optimized, PBR maps, previews, metadata & license."""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_p in sorted(asset_dir.rglob("*")):
            if not file_p.is_file() or file_p == zip_path:
                continue
            # Exclude bulky temporary worker logs/subfolders from final game package
            rel = file_p.relative_to(asset_dir)
            if rel.parts[0] in ("stage_logs", "material_stage") and rel.suffix in (".log", ".npy"):
                continue
            zf.write(file_p, arcname=str(rel))
    return str(zip_path)


class AssetGenerationPipeline:
    """Orchestrates sequential L4-optimized Direct3D-V3 1.1 + SUPRA-Tex + Blender asset creation."""

    def __init__(self, cfg: PipelineConfig | None = None):
        self.cfg = cfg or load_profile("balanced")
        self.memory = L4MemoryManager(
            min_headroom_gb=self.cfg.memory.min_vram_headroom_gb,
            max_oom_retries=self.cfg.memory.max_oom_retries,
            allow_quality_reduction=self.cfg.memory.allow_quality_reduction_on_oom,
            subprocess_isolation=self.cfg.memory.subprocess_isolation,
        )

    def _config_overrides_dict(self) -> dict[str, Any]:
        return {
            "license_mode": self.cfg.license_mode,
            "commercial_waivers": self.cfg.commercial_waivers,
            "cache_dir": self.cfg.cache_dir,
            "drive_cache_dir": self.cfg.drive_cache_dir,
            "mesh_resolution": self.cfg.geometry.mesh_resolution,
            "max_tokens": self.cfg.geometry.max_tokens,
            "use_qwen_normal_enhance": self.cfg.geometry.use_qwen_normal_enhance,
            "texture_resolution": self.cfg.texture.target_texture_resolution,
            "native_atlas_resolution": self.cfg.texture.native_atlas_resolution,
            "upscale_texture": self.cfg.texture.upscale_texture,
            "upscale_factor": self.cfg.texture.upscale_factor,
            "refine_visible_texture": self.cfg.texture.refine_visible_texture,
            "bake_chunk_size": self.cfg.texture.bake_chunk_size,
            "completion_steps": self.cfg.texture.completion_steps,
            "seed": self.cfg.inference.seed,
            "attention_backend": self.cfg.inference.attention_backend,
            "precision": self.cfg.inference.precision,
            "torch_compile": self.cfg.inference.torch_compile,
            "cpu_offload": self.cfg.memory.cpu_offload,
            "low_vram": self.cfg.memory.low_vram,
            "optimization_level": self.cfg.memory.optimization_level,
            "allow_quality_reduction_on_oom": self.cfg.memory.allow_quality_reduction_on_oom,
            "target_triangles": self.cfg.optimization.target_triangles,
            "asset_type": self.cfg.optimization.default_asset_type,
            "output_format": self.cfg.optimization.output_format,
            "enable_blender": self.cfg.optimization.enable_blender,
            "generate_lods": self.cfg.optimization.generate_lods,
            "generate_collision": self.cfg.optimization.generate_collision,
            "unity_compatible": self.cfg.optimization.unity_compatible,
        }

    def generate(
        self,
        reference_image: str | Path,
        asset_name: str,
        *,
        asset_type: str | None = None,
        existing_mesh: str | Path | None = None,
        coarse_mesh: str | Path | None = None,
        user_albedo_path: str | Path | None = None,
        user_mra_path: str | Path | None = None,
        output_root: str | Path | None = None,
        export_formats: list[str] | None = None,
        progress_cb: Callable[[str, float, str], None] | None = None,
        skip_direct3d_refinement: bool = False,
    ) -> dict[str, Any]:
        """Run the full 3D asset generation pipeline with sequential L4 VRAM isolation."""
        t_start = time.perf_counter()

        def _notify(stage: str, pct: float, msg: str) -> None:
            logger.info("[%.0f%%] %s: %s", pct * 100.0, stage, msg)
            if progress_cb:
                progress_cb(stage, pct, msg)

        safe_name = "".join(c if (c.isalnum() or c in "-_") else "_" for c in asset_name).strip("_") or "asset"
        out_root = Path(output_root or self.cfg.output_dir).expanduser().resolve()
        asset_dir = out_root / f"{safe_name}_{int(time.time())}"
        asset_dir.mkdir(parents=True, exist_ok=True)
        stage_logs = asset_dir / "stage_logs"
        stage_logs.mkdir(parents=True, exist_ok=True)

        # 0. Pre-flight License Enforcement
        components = ["birefnet", "supratex_code", "supratex_completion", "trellis2_vaes", "nvdiffrast"]
        if existing_mesh is None:
            if coarse_mesh is None:
                components.extend(["vecshape", "dinov2_large"])
            if not skip_direct3d_refinement:
                components.extend(["direct3d_v3_code", "direct3d_v3_weights", "dinov3_vith16plus"])
            if self.cfg.geometry.use_qwen_normal_enhance:
                components.append("qwen_image_21_turbo")
        if self.cfg.license_mode == "research":
            components.extend(["moge2", "qwen_image_21_base", "supratex_material_adapter"])
        if self.cfg.optimization.enable_blender:
            components.append("blender_cli")

        guard = LicenseGuard(mode=self.cfg.license_mode, waivers=self.cfg.commercial_waivers)
        license_audit = guard.validate_components(components)
        lic_json, lic_txt = guard.write_asset_license_package(asset_dir, license_audit)

        metrics: dict[str, Any] = {
            "asset_name": safe_name,
            "asset_type": asset_type or self.cfg.optimization.default_asset_type,
            "profile": self.cfg.profile,
            "license_mode": self.cfg.license_mode,
            "hardware": hardware_report_dict(),
            "stages": {},
        }

        # 1. Image Preprocessing & Background Removal
        _notify("preprocessing", 0.05, "Running image preprocessing and BiRefNet foreground segmentation")
        prep_dir = asset_dir / "preprocess"
        t_prep0 = time.perf_counter()
        prep = preprocess_reference_image(
            reference_image,
            prep_dir,
            birefnet_repo_id=self.cfg.texture.birefnet_repo_id,
            cache_dir=self.cfg.cache_dir,
        )
        metrics["stages"]["preprocessing"] = {"elapsed_s": round(time.perf_counter() - t_prep0, 3), **prep}

        # 2. Geometry Stage (VecShape -> Direct3D-V3 1.1) — unless retexturing an existing mesh
        geo_dir = asset_dir / "geometry"
        geo_dir.mkdir(parents=True, exist_ok=True)
        overrides = self._config_overrides_dict()

        if existing_mesh is not None:
            highres_geo_path = Path(existing_mesh).expanduser().resolve()
            metrics["stages"]["geometry"] = {"source": "existing_mesh", "mesh_path": str(highres_geo_path), "elapsed_s": 0.0}
            _notify("geometry", 0.35, f"Using supplied existing mesh: {highres_geo_path.name}")
        else:
            # 2a. Coarse Geometry (VecShape)
            if coarse_mesh is None:
                _notify("vecshape", 0.12, "Generating Stage-1 coarse geometry with VecShape (isolated L4 worker)")
                self.memory.check_resources("vecshape", required_vram_gb=10.0)
                coarse_out = geo_dir / f"{safe_name}_coarse.obj"
                vec_res = self.memory.run_isolated_worker(
                    "vecshape",
                    WORKER_MESH,
                    {
                        "stage": "vecshape",
                        "profile": self.cfg.profile,
                        "overrides": overrides,
                        "image_path": prep["direct3d_rgba"],
                        "output_path": str(coarse_out),
                        "low_vram": self.cfg.memory.low_vram,
                        "attention_backend": self.cfg.inference.attention_backend,
                    },
                    stage_logs,
                )
                coarse_path = Path(vec_res.payload["coarse_mesh_path"])
                metrics["stages"]["vecshape"] = {
                    "elapsed_s": vec_res.elapsed_s,
                    "telemetry": vec_res.telemetry,
                    "vram_after_mib": vec_res.vram_after_mib,
                    **vec_res.payload,
                }
            else:
                coarse_path = Path(coarse_mesh).expanduser().resolve()
                metrics["stages"]["vecshape"] = {"source": "supplied_coarse_mesh", "coarse_mesh_path": str(coarse_path), "elapsed_s": 0.0}

            # 2b. Refined High-Res Geometry (Direct3D-V3 1.1)
            if skip_direct3d_refinement:
                highres_geo_path = coarse_path
                metrics["stages"]["direct3d_v3"] = {"skipped": True, "reason": "explicit_skip_direct3d_refinement"}
            else:
                _notify("direct3d_v3", 0.22, f"Refining geometry with Direct3D-V3 1.1 ({self.cfg.geometry.mesh_resolution}^3, stage-offloaded)")
                self.memory.check_resources("direct3d_v3", required_vram_gb=8.0)
                d3d_out = geo_dir / f"{safe_name}_direct3d_highres.glb"
                d3d_res = self.memory.run_isolated_worker(
                    "direct3d_v3",
                    WORKER_MESH,
                    {
                        "stage": "direct3d",
                        "profile": self.cfg.profile,
                        "overrides": overrides,
                        "image_path": prep["direct3d_rgba"],
                        "coarse_mesh_path": str(coarse_path),
                        "output_path": str(d3d_out),
                        "background_removed": True,
                        "low_vram": self.cfg.memory.low_vram,
                        "attention_backend": self.cfg.inference.attention_backend,
                    },
                    stage_logs,
                )
                highres_geo_path = Path(d3d_res.payload["mesh_path"])
                metrics["stages"]["direct3d_v3"] = {
                    "elapsed_s": d3d_res.elapsed_s,
                    "telemetry": d3d_res.telemetry,
                    "vram_after_mib": d3d_res.vram_after_mib,
                    **d3d_res.payload,
                }

        # Guaranteed 0 MiB geometry VRAM before material stage
        release_gpu_memory()

        # 3. SUPRA-Tex Material Frontend (Camera + Reference PBR Maps)
        _notify("material_frontend", 0.42, "Generating reference PBR materials & camera (isolated L4 worker)")
        self.memory.check_resources("material_frontend", required_vram_gb=10.0, required_ram_gb=16.0)
        mat_dir = asset_dir / "material_stage"
        mat_res = self.memory.run_isolated_worker(
            "material_frontend",
            WORKER_MATERIAL,
            {
                "profile": self.cfg.profile,
                "overrides": overrides,
                "condition_rgba": prep["condition_rgba"],
                "condition_rgb": prep["condition_rgb"],
                "output_dir": str(mat_dir),
                "user_albedo_path": str(user_albedo_path) if user_albedo_path else None,
                "user_mra_path": str(user_mra_path) if user_mra_path else None,
                "low_vram": self.cfg.memory.low_vram,
                "attention_backend": self.cfg.inference.attention_backend,
            },
            stage_logs,
        )
        metrics["stages"]["material_frontend"] = {
            "elapsed_s": mat_res.elapsed_s,
            "telemetry": mat_res.telemetry,
            "vram_after_mib": mat_res.vram_after_mib,
            **mat_res.payload,
        }

        # 4. Mesh Alignment (Pass actual Direct3D-V3 geometry into SUPRA-Tex canonical frame)
        _notify("mesh_alignment", 0.56, "Aligning Direct3D-V3 mesh coordinates & camera silhouette for SUPRA-Tex")
        t_align0 = time.perf_counter()
        align_report = align_mesh_to_supratex(
            mesh_path=highres_geo_path,
            condition_rgba_path=mat_dir / "condition_rgba.png",
            camera_json_path=mat_dir / "camera.json",
            output_dir=mat_dir,
            auto_search_orientation=True,
            auto_search_scale=True,
        )
        metrics["stages"]["mesh_alignment"] = {"elapsed_s": round(time.perf_counter() - t_align0, 3), **align_report}

        # 5. SUPRA-Tex 3D PBR Completion & Chunked Texture Baking
        _notify("supratex_completion", 0.62, f"Running SUPRA-Tex 3D PBR completion & {self.cfg.texture.native_atlas_resolution}px baking")
        self.memory.check_resources("supratex_completion", required_vram_gb=10.0, required_ram_gb=14.0)
        tex_dir = asset_dir / "supratex_textured"
        tex_glb = tex_dir / f"{safe_name}_supratex_highres.glb"
        tex_res = self.memory.run_isolated_worker(
            "supratex_completion",
            WORKER_TEXTURE,
            {
                "profile": self.cfg.profile,
                "overrides": overrides,
                "input_dir": str(mat_dir),
                "output_glb": str(tex_glb),
                "material_source": mat_res.payload.get("material_source", "supratex_completion"),
                "low_vram": self.cfg.memory.low_vram,
                "attention_backend": self.cfg.inference.attention_backend,
                "bake_chunk_size": self.cfg.texture.bake_chunk_size,
            },
            stage_logs,
        )
        metrics["stages"]["supratex_completion"] = {
            "elapsed_s": tex_res.elapsed_s,
            "telemetry": tex_res.telemetry,
            "vram_after_mib": tex_res.vram_after_mib,
            **tex_res.payload,
        }

        # 6. Headless Blender Game-Ready Optimization & Multi-Format Export
        primary_output_path = Path(tex_res.payload["textured_glb"])
        blender_report = None
        if self.cfg.optimization.enable_blender:
            _notify("blender_optimization", 0.84, "Running headless Blender cleanup, decimation, PBR rebaking & preview renders")
            target_tris = self.cfg.resolve_target_triangles(asset_type)
            formats = export_formats or list({self.cfg.optimization.output_format, "glb", "fbx", "obj", "ply"})
            opt_dir = asset_dir / "game_ready"
            blender_report = optimize_with_blender(
                input_mesh=primary_output_path,
                output_dir=opt_dir,
                asset_name=safe_name,
                asset_type=asset_type,
                target_triangles=target_tris,
                alignment_rotation_matrix=align_report.get("rotation_matrix"),
                bake_texture_resolution=self.cfg.texture.native_atlas_resolution,
                export_formats=formats,
                normalize_scale_meters=self.cfg.optimization.normalize_scale_meters,
                bake_normal_map=self.cfg.optimization.bake_normal_map,
                bake_ao_map=self.cfg.optimization.bake_ao_map,
                generate_lods=self.cfg.optimization.generate_lods,
                generate_collision=self.cfg.optimization.generate_collision,
                render_previews=True,
            )
            metrics["stages"]["blender_optimization"] = blender_report
            preferred_fmt = self.cfg.optimization.output_format.lower()
            if preferred_fmt in blender_report["exported_files"]:
                primary_output_path = Path(blender_report["exported_files"][preferred_fmt])
            elif "glb" in blender_report["exported_files"]:
                primary_output_path = Path(blender_report["exported_files"]["glb"])

        # 7. Quality Validation
        _notify("validation", 0.94, "Validating geometry, UVs, and PBR textures")
        val_report = validate_asset(
            primary_output_path,
            max_triangles=self.cfg.resolve_target_triangles(asset_type) if self.cfg.optimization.enable_blender else None,
            require_uvs=True,
            require_textures=True,
            textures_dir=(asset_dir / "game_ready" / "textures_baked") if self.cfg.optimization.enable_blender else (tex_dir / "textures_native"),
        )
        save_validation_report(val_report, asset_dir / "validation_report.json")
        metrics["validation"] = val_report

        # 8. Summarize Benchmarks, Metadata & Package ZIP
        total_s = round(time.perf_counter() - t_start, 3)
        stage_peaks = [
            st.get("telemetry", {}).get("peak_vram_mib", 0.0)
            for st in metrics["stages"].values()
            if isinstance(st, dict)
        ]
        metrics["summary"] = {
            "total_time_s": total_s,
            "peak_vram_mib": max(stage_peaks) if stage_peaks else 0.0,
            "primary_asset": str(primary_output_path),
            "highres_textured_glb": str(tex_res.payload["textured_glb"]),
            "license_info": str(lic_json),
            "third_party_notices": str(lic_txt),
            "valid": val_report["valid"],
            "vertices": val_report["vertex_count"],
            "triangles": val_report["triangle_count"],
            "native_texture_resolution": tex_res.payload["native_texture_resolution"],
            "previews": blender_report.get("previews", {}) if blender_report else {},
        }

        meta_path = asset_dir / "metadata.json"
        meta_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        zip_path = asset_dir / f"{safe_name}_package.zip"
        _package_asset_zip(asset_dir, zip_path)
        metrics["summary"]["package_zip"] = str(zip_path)
        meta_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        _notify("complete", 1.0, f"Asset ready: {primary_output_path.name} ({total_s:.1f}s)")
        return metrics
