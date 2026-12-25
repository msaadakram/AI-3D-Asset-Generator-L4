"""Automated 3D asset geometry, UV, and PBR material quality validation."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image


def validate_asset(
    mesh_path: str | Path,
    *,
    max_triangles: int | None = None,
    require_uvs: bool = True,
    require_textures: bool = True,
    textures_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run comprehensive geometry, UV, material, and game-readiness checks on a 3D asset."""
    path = Path(mesh_path).expanduser().resolve()
    if not path.is_file():
        return {"valid": False, "errors": [f"File not found: {path}"], "warnings": []}

    errors: list[str] = []
    warnings: list[str] = []

    try:
        scene_or_mesh = trimesh.load(str(path), force="scene")
        geoms = list(scene_or_mesh.geometry.values()) if isinstance(scene_or_mesh, trimesh.Scene) else [scene_or_mesh]
        mesh = trimesh.load(str(path), force="mesh")
    except Exception as exc:
        return {"valid": False, "errors": [f"Failed to load mesh: {exc}"], "warnings": []}

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    v_count = int(len(verts))
    f_count = int(len(faces))

    if v_count == 0 or f_count == 0:
        errors.append("Mesh has zero vertices or triangles.")
    if not np.isfinite(verts).all():
        errors.append("Mesh contains NaN or Inf vertex coordinates.")
    if f_count > 0 and (faces.min() < 0 or faces.max() >= v_count):
        errors.append("Face indices out of vertex array bounds.")

    # Degenerate face check
    degenerate_faces = 0
    if f_count > 0 and v_count > 0:
        tri = verts[faces]
        areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        degenerate_faces = int((areas < 1e-12).sum())
        if degenerate_faces > max(10, int(0.01 * f_count)):
            warnings.append(f"Detected {degenerate_faces} degenerate zero-area triangles.")

    # Bounding box & pivot check
    if v_count > 0:
        vmin = verts.min(axis=0)
        vmax = verts.max(axis=0)
        extents = vmax - vmin
        max_extent = float(extents.max())
        min_y = float(vmin[1])
    else:
        vmin = vmax = extents = np.zeros(3)
        max_extent = min_y = 0.0

    if max_triangles is not None and f_count > int(max_triangles * 1.15):
        warnings.append(f"Triangle count ({f_count}) exceeds budget target ({max_triangles}).")

    # UV validation
    uv_info: dict[str, Any] = {"has_uvs": False}
    uv_arrays = []
    embedded_textures: dict[str, list[int]] = {}
    for g in geoms:
        vis = getattr(g, "visual", None)
        uv = getattr(vis, "uv", None)
        if uv is not None and len(uv) > 0:
            uv_arr = np.asarray(uv, dtype=np.float64)
            uv_arrays.append(uv_arr)
        mat = getattr(vis, "material", None)
        if mat is not None:
            for attr in ("baseColorTexture", "metallicRoughnessTexture", "normalTexture", "occlusionTexture"):
                tex = getattr(mat, attr, None)
                if tex is not None and isinstance(tex, Image.Image):
                    embedded_textures[attr] = [tex.width, tex.height]

    if uv_arrays:
        all_uv = np.vstack(uv_arrays)
        uv_finite = bool(np.isfinite(all_uv).all())
        u_min, v_min = float(np.nanmin(all_uv[:, 0])), float(np.nanmin(all_uv[:, 1]))
        u_max, v_max = float(np.nanmax(all_uv[:, 0])), float(np.nanmax(all_uv[:, 1]))
        out_of_range = bool(u_min < -0.05 or v_min < -0.05 or u_max > 1.05 or v_max > 1.05)
        uv_info = {
            "has_uvs": True,
            "uv_count": int(len(all_uv)),
            "finite": uv_finite,
            "u_range": [round(u_min, 4), round(u_max, 4)],
            "v_range": [round(v_min, 4), round(v_max, 4)],
            "out_of_unit_square": out_of_range,
        }
        if not uv_finite:
            errors.append("UV coordinates contain NaN or Inf values.")
        if out_of_range:
            warnings.append(f"UV coordinates extend outside [0, 1]: U={uv_info['u_range']}, V={uv_info['v_range']}.")
    elif require_uvs:
        errors.append("Mesh has no UV coordinates.")

    # External texture directory & PBR map integrity checks
    external_textures: dict[str, list[int]] = {}
    texture_quality: dict[str, Any] = {}
    if textures_dir and Path(textures_dir).is_dir():
        for png in sorted(Path(textures_dir).glob("*.png")):
            try:
                with Image.open(png) as im:
                    external_textures[png.name] = [im.width, im.height]
                    arr = np.asarray(im.convert("RGB"))
                    if png.name == "normal.png":
                        inv_z_pct = float((arr[:, :, 2] < 128).mean() * 100.0)
                        texture_quality["normal_inverted_z_pct"] = round(inv_z_pct, 2)
                        if inv_z_pct > 2.0:
                            warnings.append(f"Normal map has {inv_z_pct:.1f}% inverted-Z pixels.")
                    elif png.name == "ao.png":
                        black_ao_pct = float((arr.mean(axis=-1) < 5).mean() * 100.0)
                        ao_mean = float(arr.mean())
                        texture_quality["ao_black_pct"] = round(black_ao_pct, 2)
                        texture_quality["ao_mean_255"] = round(ao_mean, 1)
                        if black_ao_pct > 20.0:
                            warnings.append(f"AO map has {black_ao_pct:.1f}% pitch-black pixels.")
                        if ao_mean < 165.0:
                            warnings.append(f"AO map is unusually dark (mean={ao_mean:.1f}/255); check face winding.")
                    elif png.name == "base_color.png":
                        black_bc_pct = float((arr.sum(axis=-1) == 0).mean() * 100.0)
                        texture_quality["base_color_black_pct"] = round(black_bc_pct, 2)
            except Exception:
                warnings.append(f"Could not read texture PNG: {png.name}")

    if require_textures and not embedded_textures and not external_textures:
        errors.append("No embedded or external PBR textures found.")

    return {
        "valid": len(errors) == 0,
        "path": str(path),
        "file_size_mb": round(path.stat().st_size / (1024**2), 3),
        "vertex_count": v_count,
        "triangle_count": f_count,
        "degenerate_faces": degenerate_faces,
        "is_watertight": bool(getattr(mesh, "is_watertight", False)),
        "bbox_min": [round(float(x), 4) for x in vmin],
        "bbox_max": [round(float(x), 4) for x in vmax],
        "extents": [round(float(x), 4) for x in extents],
        "max_extent": round(max_extent, 4),
        "bottom_y": round(min_y, 4),
        "uv": uv_info,
        "embedded_textures": embedded_textures,
        "external_textures": external_textures,
        "texture_quality": texture_quality,
        "errors": errors,
        "warnings": warnings,
    }


def save_validation_report(report: dict[str, Any], path: str | Path) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return dst
