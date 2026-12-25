"""Automated test suite covering L4 hardware, licensing, OOM recovery, alignment, Blender, FastAPI, auth, and MCP."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.server import create_app
from src.asset_validator import validate_asset
from src.blender_optimizer import convert_mesh_format, optimize_with_blender
from src.config import ASSET_POLYGON_BUDGETS, list_profiles, load_profile
from src.gpu_manager import configure_l4_cuda, inspect_hardware, resolve_attention_backend, warmup_gpu
from src.licensing import CommercialLicenseViolationError, LicenseGuard
from src.memory_manager import L4MemoryManager, OOMRecoveryExhaustedError, release_gpu_memory
from src.mesh_alignment import align_mesh_to_supratex, estimate_analytical_camera


def _make_sample_rgba(path: Path) -> Path:
    img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    arr = np.zeros((512, 512, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:512, 0:512]
    mask = ((xx - 256) ** 2 + (yy - 256) ** 2) <= 175**2
    arr[mask] = [210, 80, 45, 255]
    Image.fromarray(arr, mode="RGBA").save(path)
    return path


def _make_sample_textured_glb(path: Path, subdivisions: int = 3) -> Path:
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=0.45)
    # Attach simple spherical UV + solid base color image
    v = mesh.vertices
    u = 0.5 + np.arctan2(v[:, 0], v[:, 2]) / (2 * np.pi)
    v_coord = 0.5 - np.arcsin(np.clip(v[:, 1] / np.linalg.norm(v, axis=1), -1.0, 1.0)) / np.pi
    uv = np.column_stack([u, v_coord])
    tex = Image.new("RGB", (256, 256), (180, 110, 60))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=tex, metallicFactor=0.2, roughnessFactor=0.6)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    mesh.export(str(path))
    return path


def test_hardware_and_l4_cuda_configuration():
    hw = inspect_hardware()
    assert hw.cuda_available is True
    assert hw.bf16_supported is True
    assert hw.vram_total_mib > 20000
    assert hw.ram_total_gib > 16
    cfg = configure_l4_cuda(enable_tf32=True, attention_backend="auto", precision="bf16")
    assert cfg["attention_backend"] in ("flash_attn", "sdpa")
    assert warmup_gpu() >= 0.0
    # Strictly block FlashAttention-3 on Ada Lovelace L4 (compute cap 8.9 != 9.0)
    with pytest.raises(ValueError, match="FlashAttention-3"):
        resolve_attention_backend("flash_attn_3")


def test_profiles_and_polygon_budgets():
    profiles = list_profiles()
    assert set(profiles.keys()) == {"fast", "balanced", "ultra"}
    assert load_profile("fast").geometry.mesh_resolution == 512
    assert load_profile("balanced").geometry.mesh_resolution == 1024
    assert load_profile("ultra").geometry.mesh_resolution == 1536
    assert load_profile("balanced").resolve_target_triangles("character") == ASSET_POLYGON_BUDGETS["character"]["default"]
    assert load_profile("balanced", {"target_triangles": 4200}).resolve_target_triangles("character") == 4200


def test_commercial_licensing_blocks_restricted_models():
    guard_comm = LicenseGuard(mode="commercial_safe")
    with pytest.raises(CommercialLicenseViolationError) as exc_info:
        guard_comm.validate_components(["direct3d_v3_weights", "supratex_material_adapter", "qwen_image_21_base", "moge2"])
    blocked_names = {b["component"] for b in exc_info.value.blocked}
    assert "supratex_material_adapter" in blocked_names
    assert "qwen_image_21_base" in blocked_names
    assert "moge2" in blocked_names

    # Pure MIT/Apache studio pipeline passes commercial_safe mode cleanly
    audit = guard_comm.validate_components(["direct3d_v3_code", "direct3d_v3_weights", "birefnet", "trellis2_vaes", "supratex_completion", "blender_cli"])
    assert audit["commercial_use_permitted"] is True

    # Research mode permits full pipeline while accurately marking commercial_use_permitted=False
    guard_res = LicenseGuard(mode="research")
    res_audit = guard_res.validate_components(["direct3d_v3_weights", "supratex_material_adapter", "moge2"])
    assert res_audit["commercial_use_permitted"] is False


def test_oom_recovery_non_destructive_and_no_silent_quality_drop():
    mgr = L4MemoryManager(max_oom_retries=3, allow_quality_reduction=False)
    calls = {"n": 0, "seen": []}

    def flaky_stage(**kwargs):
        calls["n"] += 1
        calls["seen"].append(dict(kwargs))
        if calls["n"] < 3:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory simulated")
        return {"ok": True, "attention": kwargs.get("attention_backend"), "chunk": kwargs.get("bake_chunk_size")}

    res = mgr.run_callable_with_oom_recovery(
        "sim_oom",
        flaky_stage,
        {"low_vram": False, "bake_chunk_size": 262144, "attention_backend": "flash_attn"},
    )
    assert res.success is True
    assert res.attempts == 3
    assert len(res.recovery_actions) == 2
    assert res.payload["attention"] == "sdpa"
    assert res.payload["chunk"] == 32768

    # Exhausting retries without allow_quality_reduction raises OOMRecoveryExhaustedError
    def always_oom(**kwargs):
        raise torch.cuda.OutOfMemoryError("Persistent CUDA out of memory")

    with pytest.raises(OOMRecoveryExhaustedError):
        mgr.run_callable_with_oom_recovery("always_oom", always_oom, {"bake_chunk_size": 65536})

    stats = release_gpu_memory()
    assert stats["vram_allocated_mib"] < 256.0


def test_mesh_alignment_and_iou(tmp_path: Path):
    rgba = _make_sample_rgba(tmp_path / "condition_rgba.png")
    cam = estimate_analytical_camera(rgba)
    cam_path = tmp_path / "camera.json"
    cam_path.write_text(json.dumps(cam), encoding="utf-8")
    glb = _make_sample_textured_glb(tmp_path / "sphere.glb", subdivisions=2)

    report = align_mesh_to_supratex(glb, rgba, cam_path, tmp_path / "aligned")
    assert report["silhouette_iou"] > 0.75
    assert Path(report["geometry_npz"]).is_file()
    data = np.load(report["geometry_npz"])
    assert data["verts"].min() >= -0.5 and data["verts"].max() <= 0.5


def test_blender_optimization_validation_and_conversion(tmp_path: Path):
    glb = _make_sample_textured_glb(tmp_path / "raw_sphere.glb", subdivisions=4)
    opt_dir = tmp_path / "opt"
    res = optimize_with_blender(
        glb,
        opt_dir,
        asset_name="test_orb",
        target_triangles=600,
        bake_texture_resolution=512,
        export_formats=["glb", "fbx", "obj", "ply"],
        generate_lods=True,
        generate_collision=True,
        render_previews=True,
        preview_resolution=256,
    )
    assert res["optimized_triangles"] <= 700
    assert Path(res["exported_files"]["glb"]).is_file()
    assert Path(res["exported_files"]["fbx"]).is_file()
    assert Path(res["exported_files"]["obj"]).is_file()
    assert Path(res["exported_files"]["ply"]).is_file()
    assert Path(res["collision"]["path"]).is_file()
    assert len(res["lods"]) == 2
    assert Path(res["previews"]["sheet"]).is_file()

    val = validate_asset(res["exported_files"]["glb"], max_triangles=700, textures_dir=opt_dir / "textures_baked")
    assert val["valid"] is True
    assert val["uv"]["has_uvs"] is True

    conv = convert_mesh_format(res["exported_files"]["glb"], tmp_path / "conv" / "orb.obj", "obj")
    assert Path(conv["output_file"]).is_file()


def test_fastapi_endpoints_auth_queue_and_error_handling(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_API_KEY", "test-secret-key-123")
    app = create_app()
    client = TestClient(app)

    # Health is public
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # Protected endpoints require API key
    assert client.get("/gpu/status").status_code == 401
    headers = {"X-API-Key": "test-secret-key-123"}
    assert client.get("/gpu/status", headers=headers).status_code == 200
    assert client.get("/models", headers=headers).status_code == 200
    assert client.get("/profiles", headers=headers).status_code == 200

    # Optimize endpoint runs end-to-end async job + download + preview
    glb = _make_sample_textured_glb(tmp_path / "api_orb.glb", subdivisions=3)
    with glb.open("rb") as f:
        sub = client.post(
            "/optimize",
            headers=headers,
            data={"asset_name": "api_orb", "target_triangles": "400", "bake_texture_resolution": "512", "output_format": "glb"},
            files={"mesh": ("api_orb.glb", f, "model/gltf-binary")},
        )
    assert sub.status_code == 200
    job_id = sub.json()["job_id"]

    # Poll until completed
    for _ in range(120):
        st = client.get(f"/jobs/{job_id}", headers=headers).json()
        if st["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.5)
    assert st["status"] == "completed", st
    assert client.get(f"/jobs/{job_id}/logs", headers=headers).status_code == 200
    assert client.get(f"/jobs/{job_id}/preview", headers=headers).status_code == 200
    dl = client.get(f"/jobs/{job_id}/download", headers=headers)
    assert dl.status_code == 200 and len(dl.content) > 1000

    # Invalid format handled cleanly
    with glb.open("rb") as f:
        bad = client.post("/convert", headers=headers, data={"target_format": "invalid_ext"}, files={"mesh": ("api_orb.glb", f)})
    assert bad.status_code == 400

    # Job cancellation on unknown job returns 404
    assert client.delete("/jobs/nonexistent", headers=headers).status_code == 404


def test_mcp_server_tools_registered():
    import importlib.util

    spec = importlib.util.spec_from_file_location("local_mcp_server", PROJECT_ROOT / "mcp" / "server.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mcp_server = mod.mcp_server

    tool_names = set(mcp_server._tool_manager._tools.keys())
    expected = {
        "generate_3d_asset",
        "generate_mesh",
        "generate_texture",
        "optimize_mesh",
        "convert_asset",
        "get_gpu_status",
        "get_job_status",
        "download_asset",
    }
    assert expected.issubset(tool_names)
