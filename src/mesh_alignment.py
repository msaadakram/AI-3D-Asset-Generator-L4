"""Camera alignment, coordinate normalization, and silhouette IoU calibration between Direct3D-V3 and SUPRA-Tex."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageFilter


def estimate_analytical_camera(condition_rgba: Path, fov_deg: float = 40.0) -> dict[str, Any]:
    """Commercial-safe analytical canonical pinhole camera matching SUPRA-Tex's camera.json schema."""
    with Image.open(condition_rgba) as img:
        w, h = img.size
        alpha = np.asarray(img.convert("RGBA").getchannel("A"), dtype=np.uint8)
    fg = np.argwhere(alpha > 127)
    if fg.size:
        extent_px = max(float(fg[:, 0].max() - fg[:, 0].min()), float(fg[:, 1].max() - fg[:, 1].min()))
        fill_ratio = max(0.35, min(0.95, extent_px / float(max(w, h))))
    else:
        fill_ratio = 0.85

    camera_angle_x = math.radians(fov_deg)
    # Place canonical object (diameter ~0.92 in [-0.5, 0.5]^3) so projected size matches fill_ratio
    half_extent = 0.46
    distance = half_extent / (fill_ratio * math.tan(camera_angle_x / 2.0))
    return {
        "camera_angle_x": float(camera_angle_x),
        "distance": float(distance),
        "mesh_scale": 1.0,
        "image_width": int(w),
        "image_height": int(h),
        "camera_estimator": "analytical_pinhole_commercial_safe",
    }


def _rotation_matrix_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _project_silhouette(
    verts: np.ndarray,
    camera: dict[str, Any],
    grid_res: int = 256,
    mesh_scale_override: float | None = None,
) -> np.ndarray:
    """Fast rasterized vertex/surface silhouette using SUPRA-Tex's exact canonical camera projection."""
    angle_x = float(camera["camera_angle_x"])
    scale = float(mesh_scale_override if mesh_scale_override is not None else camera.get("mesh_scale", 1.0))
    dist = float(camera["distance"]) * scale
    focal = 16.0 / math.tan(angle_x / 2.0) * grid_res / 32.0

    # SUPRA-Tex canonical camera sits at (0, 0, +dist), looking down -Z, +Y up, +X right
    z_cam = dist - verts[:, 2]
    valid = z_cam > 1e-4
    x_px = (verts[valid, 0] * focal / z_cam[valid]) + (grid_res / 2.0)
    y_px = (-verts[valid, 1] * focal / z_cam[valid]) + (grid_res / 2.0)

    xi = np.floor(x_px).astype(np.int32)
    yi = np.floor(y_px).astype(np.int32)
    inside = (xi >= 0) & (xi < grid_res) & (yi >= 0) & (yi < grid_res)

    splat = np.zeros((grid_res, grid_res), dtype=np.uint8)
    splat[yi[inside], xi[inside]] = 255
    # 5x5 morphological closing fills small gaps between dense vertices at 256x256
    closed = Image.fromarray(splat).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    return np.asarray(closed) > 0


def _compute_iou(sil: np.ndarray, fg: np.ndarray) -> tuple[float, float, float]:
    inter = float((sil & fg).sum())
    union = float((sil | fg).sum())
    iou = inter / max(union, 1.0)
    geo_in_img = inter / max(float(sil.sum()), 1.0)
    img_cov = inter / max(float(fg.sum()), 1.0)
    return iou, geo_in_img, img_cov


def _sample_surface_points(mesh: trimesh.Trimesh, max_points: int = 80_000) -> np.ndarray:
    """Sample dense surface points so silhouette projection is solid even on coarse meshes."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) >= max_points:
        idx = np.linspace(0, len(verts) - 1, max_points, dtype=np.int64)
        return verts[idx]
    try:
        pts, _ = trimesh.sample.sample_surface(mesh, count=max_points)
        return np.vstack([verts, np.asarray(pts, dtype=np.float64)])
    except Exception:
        return verts


def normalize_vertices_to_unit_cube(
    vertices: np.ndarray,
    target_extent: float = 0.92,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Center and uniformly scale vertices to fit strictly within SUPRA-Tex's [-0.5, 0.5]^3 AABB."""
    v = np.asarray(vertices, dtype=np.float64)
    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    center = (vmin + vmax) * 0.5
    extent = float((vmax - vmin).max())
    if not math.isfinite(extent) or extent <= 1e-9:
        raise ValueError("Mesh has degenerate zero bounding extent.")
    scale = target_extent / extent
    norm_v = (v - center) * scale
    return norm_v, {
        "original_min": vmin.tolist(),
        "original_max": vmax.tolist(),
        "original_center": center.tolist(),
        "uniform_scale": float(scale),
        "target_extent": float(target_extent),
    }


def align_mesh_to_supratex(
    mesh_path: str | Path,
    condition_rgba_path: str | Path,
    camera_json_path: str | Path,
    output_dir: str | Path,
    *,
    auto_search_orientation: bool = True,
    auto_search_scale: bool = True,
    target_extent: float = 0.92,
) -> dict[str, Any]:
    """Align a Direct3D-V3 (or user) mesh to SUPRA-Tex canonical coordinates & camera.

    Writes:
      - geometry.npz (`verts` float32 [N,3] in [-0.5, 0.5]^3, `faces` int64 [M,3])
      - camera.json (with calibrated `mesh_scale`)
      - alignment_report.json (exact transformation matrix & verified silhouette IoU)
    """
    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise ValueError(f"Invalid or empty mesh at {mesh_path}")

    camera = json.loads(Path(camera_json_path).read_text(encoding="utf-8"))
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prepare 256x256 foreground alpha mask
    grid_res = 256
    with Image.open(condition_rgba_path) as img:
        alpha = np.asarray(
            img.convert("RGBA").getchannel("A").resize((grid_res, grid_res), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
    fg_mask = alpha > 127

    verts_norm, norm_info = normalize_vertices_to_unit_cube(mesh.vertices, target_extent=target_extent)
    norm_mesh = trimesh.Trimesh(vertices=verts_norm, faces=np.asarray(mesh.faces, dtype=np.int64), process=False)
    sample_pts = _sample_surface_points(norm_mesh, max_points=60_000)

    # Candidate canonical orientations: Direct3D-V3 / VecShape is Y-up (identity or yaw 0/90/180/270),
    # plus Z-up -> Y-up conversions for arbitrary external meshes.
    candidates: list[tuple[str, tuple[float, float, float]]] = [("identity", (0.0, 0.0, 0.0))]
    if auto_search_orientation:
        candidates.extend(
            [
                ("yaw_90", (0.0, 90.0, 0.0)),
                ("yaw_180", (0.0, 180.0, 0.0)),
                ("yaw_270", (0.0, 270.0, 0.0)),
                ("zup_to_yup_0", (-90.0, 0.0, 0.0)),
                ("zup_to_yup_90", (-90.0, 90.0, 0.0)),
                ("zup_to_yup_180", (-90.0, 180.0, 0.0)),
                ("zup_to_yup_270", (-90.0, 270.0, 0.0)),
                ("zup_pos_0", (90.0, 0.0, 0.0)),
                ("zup_pos_180", (90.0, 180.0, 0.0)),
            ]
        )

    best = {"name": "identity", "euler_deg": (0.0, 0.0, 0.0), "R": np.eye(3), "iou": -1.0, "geo_in": 0.0, "img_cov": 0.0, "mesh_scale": float(camera.get("mesh_scale", 1.0))}
    coarse_scales = [0.85, 0.95, 1.0, 1.08, 1.18] if auto_search_scale else [float(camera.get("mesh_scale", 1.0))]

    for name, euler in candidates:
        R = _rotation_matrix_xyz(*euler)
        rot_pts = sample_pts @ R.T
        for sc in coarse_scales:
            sil = _project_silhouette(rot_pts, camera, grid_res=grid_res, mesh_scale_override=sc)
            iou, geo_in, img_cov = _compute_iou(sil, fg_mask)
            # Small preference for identity/yaw_0 on near-ties
            score = iou + (0.002 if name == "identity" else 0.0)
            if score > best["iou"]:
                best = {
                    "name": name,
                    "euler_deg": euler,
                    "R": R,
                    "iou": iou,
                    "geo_in": geo_in,
                    "img_cov": img_cov,
                    "mesh_scale": sc,
                }

    # Fine mesh_scale, small yaw (-12..+12 deg), and small screen-space translation (tx, ty) refinement
    R_best = best["R"]
    best_yaw_delta = 0.0
    best_shift = np.zeros(3, dtype=np.float64)
    if auto_search_scale:
        center_sc = best["mesh_scale"]
        # 1. Refine scale
        rot_pts = sample_pts @ R_best.T
        for sc in np.linspace(max(0.55, center_sc - 0.16), min(1.80, center_sc + 0.16), 21):
            sil = _project_silhouette(rot_pts, camera, grid_res=grid_res, mesh_scale_override=float(sc))
            iou, geo_in, img_cov = _compute_iou(sil, fg_mask)
            if iou > best["iou"]:
                best["iou"], best["geo_in"], best["img_cov"], best["mesh_scale"] = iou, geo_in, img_cov, float(sc)

        # 2. Refine fine yaw around Y (-12..+12 deg)
        for dyaw in (-12.0, -8.0, -4.0, 4.0, 8.0, 12.0):
            R_cand = _rotation_matrix_xyz(0.0, dyaw, 0.0) @ R_best
            sil = _project_silhouette(sample_pts @ R_cand.T, camera, grid_res=grid_res, mesh_scale_override=best["mesh_scale"])
            iou, geo_in, img_cov = _compute_iou(sil, fg_mask)
            if iou > best["iou"] + 0.003:
                best["iou"], best["geo_in"], best["img_cov"] = iou, geo_in, img_cov
                best_yaw_delta = dyaw

        if best_yaw_delta != 0.0:
            R_best = _rotation_matrix_xyz(0.0, best_yaw_delta, 0.0) @ R_best
            rot_pts = sample_pts @ R_best.T

        # 3. Refine small 2D centering offset (tx, ty) within [-0.04, +0.04]
        for dx in (-0.03, -0.015, 0.0, 0.015, 0.03):
            for dy in (-0.03, -0.015, 0.0, 0.015, 0.03):
                if dx == 0.0 and dy == 0.0:
                    continue
                shift = np.array([dx, dy, 0.0], dtype=np.float64)
                sil = _project_silhouette(rot_pts + shift, camera, grid_res=grid_res, mesh_scale_override=best["mesh_scale"])
                iou, geo_in, img_cov = _compute_iou(sil, fg_mask)
                if iou > best["iou"] + 0.002:
                    best["iou"], best["geo_in"], best["img_cov"] = iou, geo_in, img_cov
                    best_shift = shift

    # Apply best rotation + shift and re-verify bounds strictly inside [-0.495, 0.495]^3
    aligned_verts = ((verts_norm @ R_best.T) + best_shift).astype(np.float32)
    max_abs = float(np.abs(aligned_verts).max())
    if max_abs > 0.495:
        clamp_scale = 0.49 / max_abs
        aligned_verts = (aligned_verts * clamp_scale).astype(np.float32)
    else:
        clamp_scale = 1.0

    faces = np.asarray(mesh.faces, dtype=np.int64)
    geometry_npz = out_dir / "geometry.npz"
    np.savez_compressed(geometry_npz, verts=aligned_verts, faces=faces)

    calibrated_camera = dict(camera)
    calibrated_camera["mesh_scale"] = round(float(best["mesh_scale"]), 5)
    out_camera_path = out_dir / "camera.json"
    out_camera_path.write_text(json.dumps(calibrated_camera, indent=2) + "\n", encoding="utf-8")

    report = {
        "source_mesh": str(mesh_path),
        "geometry_npz": str(geometry_npz),
        "camera_json": str(out_camera_path),
        "vertex_count": int(len(aligned_verts)),
        "face_count": int(len(faces)),
        "selected_orientation": best["name"],
        "euler_deg": list(best["euler_deg"]),
        "rotation_matrix": R_best.tolist(),
        "normalization": norm_info,
        "clamp_scale": float(clamp_scale),
        "calibrated_mesh_scale": calibrated_camera["mesh_scale"],
        "silhouette_iou": round(float(best["iou"]), 4),
        "geometry_inside_image": round(float(best["geo_in"]), 4),
        "image_covered_by_geometry": round(float(best["img_cov"]), 4),
        "aligned_bbox_min": aligned_verts.min(axis=0).tolist(),
        "aligned_bbox_max": aligned_verts.max(axis=0).tolist(),
    }
    report_path = out_dir / "alignment_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
