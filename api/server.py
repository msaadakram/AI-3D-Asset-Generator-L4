"""Asynchronous FastAPI server for NVIDIA L4 3D Asset Generation (Direct3D-V3 1.1 + SUPRA-Tex + Blender)."""
from __future__ import annotations

import hmac
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from src.blender_optimizer import convert_mesh_format, optimize_with_blender
from src.config import (
    ASSET_POLYGON_BUDGETS,
    DEFAULT_OUTPUT_DIR,
    SUPPORTED_OUTPUT_FORMATS,
    list_profiles,
    load_profile,
)
from src.gpu_manager import hardware_report_dict, query_nvidia_smi
from src.licensing import COMPONENT_LICENSES, CommercialLicenseViolationError
from src.pipeline import AssetGenerationPipeline
from src.storage_manager import StorageManager

from .jobs import SingleGPUJobQueue
from .schemas import HealthResponse, JobStatusResponse, JobSubmittedResponse

UPLOAD_ROOT = DEFAULT_OUTPUT_DIR / "_api_uploads"
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)


def _resolve_api_key() -> str | None:
    """Read ASSET_API_KEY from environment or Colab Secrets (never hardcoded or logged)."""
    val = os.environ.get("ASSET_API_KEY")
    if val and val.strip():
        return val.strip()
    try:
        from google.colab import userdata  # type: ignore
        sec = userdata.get("ASSET_API_KEY")
        if sec and sec.strip():
            os.environ["ASSET_API_KEY"] = sec.strip()
            return sec.strip()
    except Exception:
        pass
    return None


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    expected = _resolve_api_key()
    if not expected:
        # Local notebook execution without auth key configured
        return
    supplied = x_api_key
    if not supplied and authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key. Provide X-API-Key or Bearer token.")


async def _save_upload(upload: UploadFile, dest_dir: Path, fallback_name: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_name = Path(upload.filename or fallback_name).name
    safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in raw_name) or fallback_name
    out = dest_dir / safe
    with out.open("wb") as f:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return out


def create_app() -> FastAPI:
    app = FastAPI(
        title="AI 3D Asset Generator L4 API",
        description="Direct3D-V3 1.1 + SUPRA-Tex + Blender 4.0.2 game-ready 3D asset pipeline optimized for NVIDIA L4 (24 GB).",
        version="1.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    job_queue = SingleGPUJobQueue()
    app.state.job_queue = job_queue

    @app.exception_handler(CommercialLicenseViolationError)
    async def _license_error_handler(_req, exc: CommercialLicenseViolationError):
        return JSONResponse(status_code=403, content={"error": "commercial_license_violation", "blocked": exc.blocked, "detail": str(exc)})

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health():
        hw = hardware_report_dict()
        active, queued = job_queue.counts()
        return HealthResponse(
            status="ok",
            version="1.0.0",
            cuda_available=hw["cuda_available"],
            gpu_name=hw["gpu_name"],
            active_jobs=active,
            queued_jobs=queued,
        )

    @app.get("/gpu/status", tags=["System"], dependencies=[Depends(verify_api_key)])
    async def gpu_status():
        hw = hardware_report_dict()
        live = query_nvidia_smi()
        active, queued = job_queue.counts()
        return {
            "hardware": hw,
            "live_telemetry": live,
            "queue": {"active_jobs": active, "queued_jobs": queued},
        }

    @app.get("/models", tags=["System"], dependencies=[Depends(verify_api_key)])
    async def list_models():
        storage = StorageManager()
        return {
            "primary_geometry": {
                "direct3d_v3": "wushuang98/Direct3D-V3-1.1",
                "vecshape": "wushuang98/VecShape",
                "resolutions": [512, 1024, 1536],
            },
            "primary_texture": {
                "supratex": "supra3d/supra-tex",
                "trellis2_vaes": "microsoft/TRELLIS.2-4B",
                "qwen_base": "Qwen/Qwen-Image-2.1",
                "birefnet": "ZhengPeng7/BiRefNet",
            },
            "cache": storage.cache_inventory(),
            "licenses": {k: v.license_name for k, v in COMPONENT_LICENSES.items()},
        }

    @app.get("/profiles", tags=["System"], dependencies=[Depends(verify_api_key)])
    async def get_profiles():
        return {
            "default": "balanced",
            "profiles": list_profiles(),
            "polygon_budgets": ASSET_POLYGON_BUDGETS,
            "output_formats": list(SUPPORTED_OUTPUT_FORMATS),
        }

    @app.post("/generate", response_model=JobSubmittedResponse, tags=["Generation"], dependencies=[Depends(verify_api_key)])
    async def generate_asset(
        image: UploadFile = File(..., description="Reference RGB or RGBA image"),
        existing_mesh: UploadFile | None = File(default=None, description="Optional existing mesh for retexturing"),
        asset_name: str = Form("asset"),
        asset_type: str = Form("character"),
        profile: str = Form("balanced"),
        mesh_resolution: int | None = Form(None),
        texture_resolution: int | None = Form(None),
        target_triangles: int | None = Form(None),
        seed: int = Form(42),
        output_format: str = Form("glb"),
        license_mode: str = Form("research"),
        enable_blender: bool = Form(True),
        generate_lods: bool = Form(True),
        generate_collision: bool = Form(True),
        cpu_offload: str = Form("auto"),
        upscale_texture: bool = Form(False),
        skip_direct3d_refinement: bool = Form(False),
    ):
        req_dir = UPLOAD_ROOT / uuid.uuid4().hex[:10]
        img_path = await _save_upload(image, req_dir, "reference.png")
        mesh_path = await _save_upload(existing_mesh, req_dir, "existing.glb") if existing_mesh else None

        overrides = {
            "mesh_resolution": mesh_resolution,
            "texture_resolution": texture_resolution,
            "target_triangles": target_triangles,
            "asset_type": asset_type,
            "seed": seed,
            "output_format": output_format,
            "license_mode": license_mode,
            "enable_blender": enable_blender,
            "generate_lods": generate_lods,
            "generate_collision": generate_collision,
            "cpu_offload": cpu_offload,
            "upscale_texture": upscale_texture,
        }
        cfg = load_profile(profile, overrides)

        def _work(progress_cb):
            pipe = AssetGenerationPipeline(cfg)
            return pipe.generate(
                reference_image=img_path,
                asset_name=asset_name,
                asset_type=asset_type,
                existing_mesh=mesh_path,
                progress_cb=progress_cb,
                skip_direct3d_refinement=skip_direct3d_refinement,
            )

        rec, qpos = job_queue.submit("generate", asset_name, _work)
        return JobSubmittedResponse(
            job_id=rec.job_id,
            job_type=rec.job_type,
            status=rec.status,
            queue_position=qpos,
            status_url=f"/jobs/{rec.job_id}",
            logs_url=f"/jobs/{rec.job_id}/logs",
            download_url=f"/jobs/{rec.job_id}/download",
        )

    @app.post("/generate/mesh", response_model=JobSubmittedResponse, tags=["Generation"], dependencies=[Depends(verify_api_key)])
    async def generate_mesh_only(
        image: UploadFile = File(...),
        asset_name: str = Form("mesh_asset"),
        profile: str = Form("balanced"),
        mesh_resolution: int | None = Form(None),
        seed: int = Form(42),
        license_mode: str = Form("research"),
        skip_direct3d_refinement: bool = Form(False),
    ):
        req_dir = UPLOAD_ROOT / uuid.uuid4().hex[:10]
        img_path = await _save_upload(image, req_dir, "reference.png")
        cfg = load_profile(profile, {"mesh_resolution": mesh_resolution, "seed": seed, "license_mode": license_mode})

        def _work(progress_cb):
            from src.pipeline import WORKER_MESH
            from src.preprocessing import preprocess_reference_image
            from src.memory_manager import L4MemoryManager

            out_dir = DEFAULT_OUTPUT_DIR / f"{asset_name}_mesh_{uuid.uuid4().hex[:6]}"
            out_dir.mkdir(parents=True, exist_ok=True)
            progress_cb("preprocessing", 0.1, "Removing background with BiRefNet")
            prep = preprocess_reference_image(img_path, out_dir / "preprocess", cache_dir=cfg.cache_dir)
            mem = L4MemoryManager(min_headroom_gb=cfg.memory.min_vram_headroom_gb)
            progress_cb("vecshape", 0.3, "Running VecShape Stage-1 coarse mesh")
            coarse = out_dir / f"{asset_name}_coarse.obj"
            vec = mem.run_isolated_worker(
                "vecshape",
                WORKER_MESH,
                {"stage": "vecshape", "profile": cfg.profile, "overrides": {"seed": seed, "cache_dir": cfg.cache_dir}, "image_path": prep["direct3d_rgba"], "output_path": str(coarse)},
                out_dir / "logs",
            )
            final_mesh = coarse
            d3d_payload = None
            if not skip_direct3d_refinement:
                progress_cb("direct3d_v3", 0.65, f"Running Direct3D-V3 1.1 ({cfg.geometry.mesh_resolution}^3)")
                d3d_out = out_dir / f"{asset_name}_direct3d.glb"
                d3d = mem.run_isolated_worker(
                    "direct3d_v3",
                    WORKER_MESH,
                    {"stage": "direct3d", "profile": cfg.profile, "overrides": {"mesh_resolution": cfg.geometry.mesh_resolution, "seed": seed, "cache_dir": cfg.cache_dir}, "image_path": prep["direct3d_rgba"], "coarse_mesh_path": str(coarse), "output_path": str(d3d_out)},
                    out_dir / "logs",
                )
                final_mesh = d3d_out
                d3d_payload = d3d.payload
            return {"summary": {"primary_asset": str(final_mesh)}, "vecshape": vec.payload, "direct3d_v3": d3d_payload}

        rec, qpos = job_queue.submit("generate_mesh", asset_name, _work)
        return JobSubmittedResponse(
            job_id=rec.job_id, job_type=rec.job_type, status=rec.status, queue_position=qpos,
            status_url=f"/jobs/{rec.job_id}", logs_url=f"/jobs/{rec.job_id}/logs", download_url=f"/jobs/{rec.job_id}/download",
        )

    @app.post("/generate/texture", response_model=JobSubmittedResponse, tags=["Generation"], dependencies=[Depends(verify_api_key)])
    async def generate_texture_only(
        image: UploadFile = File(...),
        mesh: UploadFile = File(...),
        asset_name: str = Form("textured_asset"),
        asset_type: str = Form("character"),
        profile: str = Form("balanced"),
        texture_resolution: int | None = Form(None),
        target_triangles: int | None = Form(None),
        seed: int = Form(42),
        output_format: str = Form("glb"),
        license_mode: str = Form("research"),
        enable_blender: bool = Form(True),
    ):
        req_dir = UPLOAD_ROOT / uuid.uuid4().hex[:10]
        img_path = await _save_upload(image, req_dir, "reference.png")
        mesh_path = await _save_upload(mesh, req_dir, "input_mesh.glb")
        cfg = load_profile(
            profile,
            {
                "texture_resolution": texture_resolution,
                "target_triangles": target_triangles,
                "asset_type": asset_type,
                "seed": seed,
                "output_format": output_format,
                "license_mode": license_mode,
                "enable_blender": enable_blender,
            },
        )

        def _work(progress_cb):
            return AssetGenerationPipeline(cfg).generate(
                reference_image=img_path,
                asset_name=asset_name,
                asset_type=asset_type,
                existing_mesh=mesh_path,
                progress_cb=progress_cb,
            )

        rec, qpos = job_queue.submit("generate_texture", asset_name, _work)
        return JobSubmittedResponse(
            job_id=rec.job_id, job_type=rec.job_type, status=rec.status, queue_position=qpos,
            status_url=f"/jobs/{rec.job_id}", logs_url=f"/jobs/{rec.job_id}/logs", download_url=f"/jobs/{rec.job_id}/download",
        )

    @app.post("/optimize", response_model=JobSubmittedResponse, tags=["Optimization"], dependencies=[Depends(verify_api_key)])
    async def optimize_mesh_endpoint(
        mesh: UploadFile = File(...),
        asset_name: str = Form("optimized_asset"),
        target_triangles: int = Form(15000),
        bake_texture_resolution: int = Form(2048),
        output_format: str = Form("glb"),
        generate_lods: bool = Form(True),
        generate_collision: bool = Form(True),
    ):
        req_dir = UPLOAD_ROOT / uuid.uuid4().hex[:10]
        mesh_path = await _save_upload(mesh, req_dir, "input.glb")

        def _work(progress_cb):
            progress_cb("blender_optimization", 0.25, f"Optimizing mesh to {target_triangles} triangles")
            out_dir = DEFAULT_OUTPUT_DIR / f"{asset_name}_opt_{uuid.uuid4().hex[:6]}"
            res = optimize_with_blender(
                mesh_path,
                out_dir,
                asset_name=asset_name,
                target_triangles=target_triangles,
                bake_texture_resolution=bake_texture_resolution,
                export_formats=list({output_format.lower(), "glb", "fbx", "obj", "ply"}),
                generate_lods=generate_lods,
                generate_collision=generate_collision,
                render_previews=True,
            )
            primary = res["exported_files"].get(output_format.lower()) or res["exported_files"].get("glb")
            return {"summary": {"primary_asset": primary, "previews": res.get("previews", {})}, "blender": res}

        rec, qpos = job_queue.submit("optimize", asset_name, _work)
        return JobSubmittedResponse(
            job_id=rec.job_id, job_type=rec.job_type, status=rec.status, queue_position=qpos,
            status_url=f"/jobs/{rec.job_id}", logs_url=f"/jobs/{rec.job_id}/logs", download_url=f"/jobs/{rec.job_id}/download",
        )

    @app.post("/convert", response_model=JobSubmittedResponse, tags=["Optimization"], dependencies=[Depends(verify_api_key)])
    async def convert_asset_endpoint(
        mesh: UploadFile = File(...),
        asset_name: str = Form("converted_asset"),
        target_format: str = Form("fbx"),
    ):
        fmt = target_format.lower().lstrip(".")
        if fmt not in SUPPORTED_OUTPUT_FORMATS:
            raise HTTPException(status_code=400, detail=f"Unsupported format {fmt!r}; supported: {SUPPORTED_OUTPUT_FORMATS}")
        req_dir = UPLOAD_ROOT / uuid.uuid4().hex[:10]
        mesh_path = await _save_upload(mesh, req_dir, "input.glb")

        def _work(progress_cb):
            progress_cb("convert", 0.4, f"Converting mesh to .{fmt}")
            out_dir = DEFAULT_OUTPUT_DIR / f"{asset_name}_conv_{uuid.uuid4().hex[:6]}"
            out_dir.mkdir(parents=True, exist_ok=True)
            res = convert_mesh_format(mesh_path, out_dir / f"{asset_name}.{fmt}", fmt)
            return {"summary": {"primary_asset": res["output_file"]}, "conversion": res}

        rec, qpos = job_queue.submit("convert", asset_name, _work)
        return JobSubmittedResponse(
            job_id=rec.job_id, job_type=rec.job_type, status=rec.status, queue_position=qpos,
            status_url=f"/jobs/{rec.job_id}", logs_url=f"/jobs/{rec.job_id}/logs", download_url=f"/jobs/{rec.job_id}/download",
        )

    @app.get("/jobs/{job_id}", response_model=JobStatusResponse, tags=["Jobs"], dependencies=[Depends(verify_api_key)])
    async def get_job_status(job_id: str):
        rec = job_queue.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return JobStatusResponse(**rec.to_dict())

    @app.get("/jobs/{job_id}/logs", tags=["Jobs"], dependencies=[Depends(verify_api_key)])
    async def get_job_logs(job_id: str):
        rec = job_queue.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {"job_id": job_id, "status": rec.status, "logs": rec.logs}

    @app.get("/jobs/{job_id}/preview", tags=["Jobs"], dependencies=[Depends(verify_api_key)])
    async def get_job_preview(job_id: str, view: str = Query("sheet", description="sheet | front | back | left | right")):
        rec = job_queue.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        if rec.status != "completed" or not rec.result:
            raise HTTPException(status_code=409, detail=f"Preview unavailable; job status is {rec.status}")
        previews = rec.result.get("summary", {}).get("previews", {})
        target = previews.get(view) or previews.get("sheet") or previews.get("front")
        if not target or not Path(target).is_file():
            raise HTTPException(status_code=404, detail=f"Preview view '{view}' not found for job {job_id}")
        return FileResponse(target, media_type="image/png", filename=Path(target).name)

    @app.get("/jobs/{job_id}/download", tags=["Jobs"], dependencies=[Depends(verify_api_key)])
    async def download_job_asset(job_id: str, package: bool = Query(False, description="Download full ZIP package instead of primary mesh")):
        rec = job_queue.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        if rec.status != "completed" or not rec.result:
            raise HTTPException(status_code=409, detail=f"Download unavailable; job status is {rec.status}")
        summary = rec.result.get("summary", {})
        target = summary.get("package_zip") if package else summary.get("primary_asset")
        if not target or not Path(target).is_file():
            target = summary.get("primary_asset")
        if not target or not Path(target).is_file():
            raise HTTPException(status_code=404, detail=f"Output file missing for job {job_id}")
        return FileResponse(target, filename=Path(target).name)

    @app.delete("/jobs/{job_id}", tags=["Jobs"], dependencies=[Depends(verify_api_key)])
    async def cancel_job(job_id: str):
        rec = job_queue.cancel(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {"job_id": job_id, "status": rec.status, "message": rec.message}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("ASSET_API_HOST", "127.0.0.1")
    port = int(os.environ.get("ASSET_API_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="info")
