#!/usr/bin/env python3
"""Model Context Protocol (MCP) server for coding-agent 3D asset generation on NVIDIA L4."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent


def _import_mcp_server_cls():
    """Import MCPServer (mcp 2.x) or FastMCP (mcp 1.x) without colliding with local `mcp/` directory."""
    saved_path = list(sys.path)
    saved_mods = {k: v for k, v in sys.modules.items() if k == "mcp" or k.startswith("mcp.")}
    try:
        sys.path = [p for p in sys.path if Path(p or ".").resolve() not in (PROJECT_ROOT, THIS_DIR)]
        for k in list(saved_mods):
            mod = saved_mods[k]
            mod_file = getattr(mod, "__file__", "") or ""
            if str(THIS_DIR) in mod_file or mod_file == "":
                sys.modules.pop(k, None)
        try:
            from mcp.server.mcpserver import MCPServer  # type: ignore
            return MCPServer
        except ImportError:
            from mcp.server.fastmcp import FastMCP  # type: ignore
            return FastMCP
    finally:
        sys.path = saved_path


MCPServerCls = _import_mcp_server_cls()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from client.sdk import AssetGeneratorClient

mcp_server = MCPServerCls("ai-3d-asset-generator-l4")


def _client() -> AssetGeneratorClient:
    return AssetGeneratorClient(
        base_url=os.environ.get("ASSET_API_URL", "http://127.0.0.1:8000"),
        api_key=os.environ.get("ASSET_API_KEY"),
    )


@mcp_server.tool()
def generate_3d_asset(
    image_path: str,
    name: str = "asset",
    asset_type: str = "character",
    profile: str = "balanced",
    triangles: int | None = None,
    mesh_resolution: int | None = None,
    texture_resolution: int | None = None,
    seed: int = 42,
    output_format: str = "glb",
    license_mode: str = "research",
    download_to: str | None = None,
) -> dict[str, Any]:
    """Submit a reference image and generate a complete PBR-textured, game-optimized 3D asset."""
    return _client().generate(
        image=image_path,
        name=name,
        asset_type=asset_type,
        profile=profile,
        triangles=triangles,
        mesh_resolution=mesh_resolution,
        texture_resolution=texture_resolution,
        seed=seed,
        fmt=output_format,
        license_mode=license_mode,
        wait=True,
        download_to=download_to,
    )


@mcp_server.tool()
def generate_mesh(
    image_path: str,
    name: str = "mesh_asset",
    profile: str = "balanced",
    mesh_resolution: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a 3D mesh from a reference image using VecShape + Direct3D-V3 1.1."""
    return _client().generate_mesh(
        image=image_path, name=name, profile=profile, mesh_resolution=mesh_resolution, seed=seed, wait=True
    )


@mcp_server.tool()
def generate_texture(
    image_path: str,
    mesh_path: str,
    name: str = "textured_asset",
    profile: str = "balanced",
    texture_resolution: int | None = None,
    triangles: int | None = None,
    output_format: str = "glb",
) -> dict[str, Any]:
    """Generate PBR textures on an existing 3D mesh using SUPRA-Tex and optimize with Blender."""
    return _client().generate_texture(
        image=image_path,
        mesh=mesh_path,
        name=name,
        profile=profile,
        texture_resolution=texture_resolution,
        triangles=triangles,
        fmt=output_format,
        wait=True,
    )


@mcp_server.tool()
def optimize_mesh(
    mesh_path: str,
    name: str = "optimized_asset",
    triangles: int = 15000,
    output_format: str = "glb",
) -> dict[str, Any]:
    """Run headless Blender mesh cleanup, decimation, PBR rebaking, LODs, and Unity normalization."""
    return _client().optimize_mesh(mesh=mesh_path, name=name, triangles=triangles, fmt=output_format, wait=True)


@mcp_server.tool()
def convert_asset(mesh_path: str, target_format: str = "fbx", name: str = "converted_asset") -> dict[str, Any]:
    """Convert a 3D asset between GLB, GLTF, FBX, OBJ, and PLY formats."""
    return _client().convert_asset(mesh=mesh_path, name=name, target_format=target_format, wait=True)


@mcp_server.tool()
def get_gpu_status() -> dict[str, Any]:
    """Query live NVIDIA L4 VRAM, utilization, temperature, power, and queue status."""
    return _client().gpu_status()


@mcp_server.tool()
def get_job_status(job_id: str) -> dict[str, Any]:
    """Check progress, logs status, and outputs for a submitted 3D generation job."""
    return _client().get_job(job_id)


@mcp_server.tool()
def download_asset(job_id: str, output_path: str, package: bool = False) -> dict[str, Any]:
    """Download the completed 3D model (or full ZIP package) for a finished job."""
    path = _client().download_asset(job_id, output_path, package=package)
    return {"job_id": job_id, "downloaded_path": str(path)}


if __name__ == "__main__":
    mcp_server.run()
