"""Camera alignment, coordinate normalization, and 7-DoF GPU nvdiffrast (FOV + pose + depth) calibration between Direct3D-V3 and SUPRA-Tex."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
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
    """Fast CPU rasterized vertex/surface silhouette using SUPRA-Tex's exact canonical camera projection."""
    angle_x = float(camera["camera_angle_x"])
    scale = float(mesh_scale_override if mesh_scale_override is not None else camera.get("mesh_scale", 1.0))
    dist = float(camera["distance"]) * scale
    focal = 16.0 / math.tan(angle_x / 2.0) * grid_res / 32.0

    z_cam = dist - verts[:, 2]
    valid = z_cam > 1e-4
    x_px = (verts[valid, 0] * focal / z_cam[valid]) + (grid_res / 2.0)
    y_px = (-verts[valid, 1] * focal / z_cam[valid]) + (grid_res / 2.0)

    xi = np.floor(x_px).astype(np.int32)
    yi = np.floor(y_px).astype(np.int32)
    inside = (xi >= 0) & (xi < grid_res) & (yi >= 0) & (yi < grid_res)

    splat = np.zeros((grid_res, grid_res), dtype=np.uint8)
    splat[yi[inside], xi[inside]] = 255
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


_GPU_ALIGN_HELPER = r'''
import json, math, sys
from pathlib import Path
import numpy as np
import torch
import nvdiffrast.torch as nvdr
from PIL import Image

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
npz = np.load(req["proxy_npz"])
pv = npz["verts"].astype(np.float32)
pf = npz["faces"].astype(np.int32)
cam = req["camera"]
cond_path = Path(req["condition_rgba"])
depth_path = Path(req["depth_npy"]) if req.get("depth_npy") else None
depth_ref = np.load(depth_path) if (depth_path and depth_path.is_file()) else None

device = torch.device("cuda")
glctx = nvdr.RasterizeCudaContext()
pv_t = torch.tensor(pv, dtype=torch.float32, device=device)
pf_t = torch.tensor(pf, dtype=torch.int32, device=device)

def make_targets(G):
    with Image.open(cond_path) as im:
        rgba = np.asarray(im.convert("RGBA").resize((G, G), Image.Resampling.BILINEAR))
    fg_t = torch.tensor(rgba[:, :, 3] > 127, dtype=torch.bool, device=device)
    if depth_ref is not None:
        d_clean = np.nan_to_num(depth_ref, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        d = np.asarray(Image.fromarray(d_clean).resize((G, G), Image.Resampling.BILINEAR), dtype=np.float32)
        d_t = torch.tensor(d, dtype=torch.float32, device=device)
        dv_t = fg_t & (d_t > 1e-4)
        d_t = torch.where(dv_t, d_t, torch.zeros_like(d_t))
    else:
        d_t = torch.zeros((G, G), dtype=torch.float32, device=device)
        dv_t = torch.zeros((G, G), dtype=torch.bool, device=device)
    return fg_t, d_t, dv_t

init_fov_deg = math.degrees(float(cam["camera_angle_x"]))
base_dist = float(cam["distance"])

def rot_batch(poses, base_R):
    arr = np.deg2rad(np.array(poses, dtype=np.float32))
    rx, ry, rz = arr[:, 0], arr[:, 1], arr[:, 2]
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    B = len(poses)
    Rx = np.zeros((B, 3, 3), np.float32); Rx[:, 0, 0] = 1; Rx[:, 1, 1] = cx; Rx[:, 1, 2] = -sx; Rx[:, 2, 1] = sx; Rx[:, 2, 2] = cx
    Ry = np.zeros((B, 3, 3), np.float32); Ry[:, 1, 1] = 1; Ry[:, 0, 0] = cy; Ry[:, 0, 2] = sy; Ry[:, 2, 0] = -sy; Ry[:, 2, 2] = cy
    Rz = np.zeros((B, 3, 3), np.float32); Rz[:, 2, 2] = 1; Rz[:, 0, 0] = cz; Rz[:, 0, 1] = -sz; Rz[:, 1, 0] = sz; Rz[:, 1, 1] = cz
    return torch.tensor((Rz @ Rx @ Ry) @ base_R[None, :, :], dtype=torch.float32, device=device)

def eval_batch(params, base_R, G, fg_t, d_t, dv_t):
    # params: (pitch, yaw, roll, fov_deg, dist_scale, tx, ty)
    R = rot_batch([(p[0], p[1], p[2]) for p in params], base_R)
    fov = torch.tensor([math.radians(p[3]) for p in params], dtype=torch.float32, device=device)[:, None]
    tan_h = torch.tan(fov * 0.5)
    sc = torch.tensor([p[4] for p in params], dtype=torch.float32, device=device)[:, None]
    tx = torch.tensor([p[5] for p in params], dtype=torch.float32, device=device)[:, None]
    ty = torch.tensor([p[6] for p in params], dtype=torch.float32, device=device)[:, None]
    dist = base_dist * sc
    vr = torch.matmul(pv_t[None, :, :], R.transpose(1, 2))
    x = vr[:, :, 0] + tx
    y = vr[:, :, 1] + ty
    z_cam = dist - vr[:, :, 2]
    near, far = 0.05, 50.0
    pos_clip = torch.stack([x / tan_h, -y / tan_h, (z_cam * (far + near) - 2.0 * far * near) / (far - near), z_cam], dim=-1).contiguous()
    rast, _ = nvdr.rasterize(glctx, pos_clip, pf_t, resolution=[G, G])
    sil = rast[:, :, :, 3] > 0
    inter = (sil & fg_t[None]).sum(dim=(1, 2)).float()
    union = (sil | fg_t[None]).sum(dim=(1, 2)).float().clamp(min=1.0)
    iou = inter / union
    geo_in = inter / sil.sum(dim=(1, 2)).float().clamp(min=1.0)
    img_cov = inter / fg_t.sum().float().clamp(min=1.0)
    if depth_ref is not None:
        z_img, _ = nvdr.interpolate(z_cam.unsqueeze(-1).contiguous(), rast, pf_t)
        z_img = torch.where(sil, z_img[:, :, :, 0], torch.zeros_like(z_img[:, :, :, 0]))
        both = sil & dv_t[None]
        bf = both.float()
        cnt = bf.sum(dim=(1, 2)).clamp(min=1.0)
        zm_mean = (z_img * bf).sum(dim=(1, 2)) / cnt
        zr_mean = (d_t[None] * bf).sum(dim=(1, 2)) / cnt
        dzm = (z_img - zm_mean[:, None, None]) * bf
        dzr = (d_t[None] - zr_mean[:, None, None]) * bf
        denom = ((dzm * dzm).sum(dim=(1, 2)).sqrt() * (dzr * dzr).sum(dim=(1, 2)).sqrt()).clamp(min=1e-6)
        dcorr = torch.where(cnt > 50, (dzm * dzr).sum(dim=(1, 2)) / denom, torch.full_like(cnt, -1.0))
    else:
        dcorr = torch.zeros_like(iou)
    return iou.cpu().numpy(), dcorr.cpu().numpy(), geo_in.cpu().numpy(), img_cov.cpu().numpy()

fg128, d128, dv128 = make_targets(128)
ys, xs = np.where(fg128.cpu().numpy())
cx_img = float((xs.mean() / 128.0 - 0.5) * 2.0) if len(xs) else 0.0
cy_img = float(-(ys.mean() / 128.0 - 0.5) * 2.0) if len(ys) else 0.0

bases = [
    ("yup", np.eye(3, dtype=np.float32)),
    ("zup_to_yup", np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)),
]
w_depth_coarse = 0.35 if depth_ref is not None else 0.0
tan_init = math.tan(math.radians(init_fov_deg) * 0.5)

# Stage 1: Coarse full 360 yaw x pitch x scale at initial FOV (plus telephoto 25 deg probe)
best_coarse = (-9.0, "yup", bases[0][1], [0.0, 0.0, 0.0, init_fov_deg, 1.0, 0.0, 0.0])
for bname, bR in bases:
    grid = []
    for fov_d in sorted({round(init_fov_deg, 1), 25.0}):
        s_ratio = tan_init / math.tan(math.radians(fov_d) * 0.5)
        for y in range(0, 360, 10):
            for p in range(-15, 30, 5):
                for mult in (0.78, 0.90, 1.02, 1.14):
                    sc = mult * s_ratio
                    tx0 = cx_img * base_dist * sc * math.tan(math.radians(fov_d) * 0.5)
                    ty0 = cy_img * base_dist * sc * math.tan(math.radians(fov_d) * 0.5)
                    grid.append((float(p), float(y), 0.0, float(fov_d), float(sc), tx0, ty0))
    ious, dcorrs = [], []
    for i in range(0, len(grid), 256):
        io, dc, _, _ = eval_batch(grid[i:i+256], bR, 128, fg128, d128, dv128)
        ious.append(io); dcorrs.append(dc)
    ious = np.concatenate(ious); dcorrs = np.concatenate(dcorrs)
    bonus = 0.015 if bname == "yup" else 0.0
    scores = ious + w_depth_coarse * np.clip(dcorrs, -1.0, 1.0) + bonus
    k = int(np.argmax(scores))
    if float(scores[k]) > best_coarse[0]:
        best_coarse = (float(scores[k]), bname, bR, list(grid[k]))

_, best_bname, best_bR, best_p = best_coarse
fg256, d256, dv256 = make_targets(256)

# Stage 2: 7-DoF coordinate refinement (pitch, yaw, roll, FOV, scale, tx, ty) at 256x256
# Weight depth correlation strongly (0.45) + geo_in (0.08) so internal features (windshield/wheels/faces) lock cleanly!
w_depth_fine = 0.45 if depth_ref is not None else 0.0
w_geoin = 0.08
for step_ang, step_fov, step_sc, step_sh in (
    (4.0, 6.0, 0.06, 0.025),
    (2.0, 3.0, 0.025, 0.012),
    (0.8, 1.5, 0.010, 0.005),
    (0.3, 0.6, 0.004, 0.002),
):
    for _ in range(2):
        # Optimize pitch, yaw, FOV, scale jointly
        c1 = []
        for dp in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for df in (-1, 0, 1):
                    nfov = max(18.0, min(58.0, best_p[3] + df * step_fov))
                    # Keep projected size roughly invariant as FOV shifts
                    fov_scale_comp = math.tan(math.radians(best_p[3]) * 0.5) / math.tan(math.radians(nfov) * 0.5)
                    for ds in (-1, 0, 1):
                        nsc = max(0.35, min(2.40, best_p[4] * fov_scale_comp + ds * step_sc))
                        c1.append((best_p[0] + dp * step_ang, best_p[1] + dy * step_ang, best_p[2], nfov, nsc, best_p[5], best_p[6]))
        io, dc, gi, _ = eval_batch(c1, best_bR, 256, fg256, d256, dv256)
        best_p = list(c1[int(np.argmax(io + w_depth_fine * np.clip(dc, -1.0, 1.0) + w_geoin * gi))])

        # Optimize roll, tx, ty jointly
        c2 = [
            (
                best_p[0], best_p[1],
                max(-8.0, min(8.0, best_p[2] + dr * (step_ang * 0.4))),
                best_p[3], best_p[4],
                max(-0.12, min(0.12, best_p[5] + dtx * step_sh)),
                max(-0.12, min(0.12, best_p[6] + dty * step_sh)),
            )
            for dr in (-2, -1, 0, 1, 2) for dtx in (-2, -1, 0, 1, 2) for dty in (-2, -1, 0, 1, 2)
        ]
        io2, dc2, gi2, _ = eval_batch(c2, best_bR, 256, fg256, d256, dv256)
        best_p = list(c2[int(np.argmax(io2 + w_depth_fine * np.clip(dc2, -1.0, 1.0) + w_geoin * gi2))])

io, dc, gi, ic = eval_batch([tuple(best_p)], best_bR, 256, fg256, d256, dv256)
R_final = rot_batch([(best_p[0], best_p[1], best_p[2])], best_bR)[0].cpu().numpy()

out = {
    "base_axis": best_bname,
    "pitch_deg": round(float(best_p[0]), 3),
    "yaw_deg": round(float(best_p[1]) % 360.0, 3),
    "roll_deg": round(float(best_p[2]), 3),
    "fov_deg": round(float(best_p[3]), 3),
    "camera_angle_x": round(float(math.radians(best_p[3])), 6),
    "mesh_scale": round(float(best_p[4]), 5),
    "shift_xyz": [round(float(best_p[5]), 5), round(float(best_p[6]), 5), 0.0],
    "rotation_matrix": R_final.astype(float).tolist(),
    "iou": round(float(io[0]), 4),
    "depth_correlation": round(float(dc[0]), 4) if depth_ref is not None else None,
    "geo_in": round(float(gi[0]), 4),
    "img_cov": round(float(ic[0]), 4),
    "solver": "gpu_nvdiffrast_7dof_fov_depth",
}
Path(req["result_json"]).write_text(json.dumps(out, indent=2), encoding="utf-8")
'''


def _try_gpu_nvdiffrast_alignment(
    verts_norm: np.ndarray,
    faces: np.ndarray,
    condition_rgba_path: Path,
    camera: dict[str, Any],
    depth_npy_path: Path | None,
) -> dict[str, Any] | None:
    """Run 7-DoF GPU nvdiffrast (FOV + pose + depth) alignment in an isolated subprocess (0 MiB retained)."""
    if len(faces) < 200:
        return None
    try:
        import pyfqmr  # noqa: F401
    except Exception:
        return None

    with tempfile.TemporaryDirectory(prefix="l4_align_") as td:
        tdir = Path(td)
        if len(faces) > 18_000:
            import pyfqmr

            simp = pyfqmr.Simplify()
            simp.setMesh(np.asarray(verts_norm, dtype=np.float64), np.asarray(faces, dtype=np.int32))
            simp.simplify_mesh(target_count=15_000, aggressiveness=7, preserve_border=False, verbose=0)
            pv, pf, _ = simp.getMesh()
        else:
            pv, pf = verts_norm, faces

        proxy_npz = tdir / "proxy.npz"
        np.savez(proxy_npz, verts=np.asarray(pv, dtype=np.float32), faces=np.asarray(pf, dtype=np.int32))
        req_json = tdir / "req.json"
        res_json = tdir / "res.json"
        script_py = tdir / "align_gpu.py"
        script_py.write_text(_GPU_ALIGN_HELPER, encoding="utf-8")
        req_json.write_text(
            json.dumps(
                {
                    "proxy_npz": str(proxy_npz),
                    "camera": camera,
                    "condition_rgba": str(condition_rgba_path),
                    "depth_npy": str(depth_npy_path) if (depth_npy_path and depth_npy_path.is_file()) else None,
                    "result_json": str(res_json),
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, str(script_py), str(req_json)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if proc.returncode == 0 and res_json.is_file():
            return json.loads(res_json.read_text(encoding="utf-8"))
    return None


def align_mesh_to_supratex(
    mesh_path: str | Path,
    condition_rgba_path: str | Path,
    camera_json_path: str | Path,
    output_dir: str | Path,
    *,
    auto_search_orientation: bool = True,
    auto_search_scale: bool = True,
    target_extent: float = 0.92,
    depth_npy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Align a Direct3D-V3 (or user) mesh to SUPRA-Tex canonical coordinates & camera (7-DoF FOV + pose + depth)."""
    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise ValueError(f"Invalid or empty mesh at {mesh_path}")

    camera = json.loads(Path(camera_json_path).read_text(encoding="utf-8"))
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cond_path = Path(condition_rgba_path).expanduser().resolve()

    if depth_npy_path is None:
        for candidate_d in (out_dir / "image_depth.npy", Path(camera_json_path).parent / "image_depth.npy"):
            if candidate_d.is_file():
                depth_npy_path = candidate_d
                break
    else:
        depth_npy_path = Path(depth_npy_path)

    verts_norm, norm_info = normalize_vertices_to_unit_cube(mesh.vertices, target_extent=target_extent)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    # Guarantee outward-facing face winding BEFORE passing to SUPRA-Tex o_voxel dual contouring!
    # Inverted winding (e.g., VecShape's raw output) causes o_voxel to create double-walled hollow shells.
    try:
        v0, v1, v2 = verts_norm[faces[:, 0]], verts_norm[faces[:, 1]], verts_norm[faces[:, 2]]
        signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        if signed_vol < -1e-6:
            faces = faces[:, [0, 2, 1]].copy()
    except Exception:
        pass

    gpu_res = None
    if auto_search_orientation and auto_search_scale:
        gpu_res = _try_gpu_nvdiffrast_alignment(verts_norm, faces, cond_path, camera, depth_npy_path)

    calibrated_angle_x = float(camera["camera_angle_x"])
    if gpu_res is not None:
        R_best = np.asarray(gpu_res["rotation_matrix"], dtype=np.float64)
        best_shift = np.asarray(gpu_res["shift_xyz"], dtype=np.float64)
        calibrated_angle_x = float(gpu_res["camera_angle_x"])
        best = {
            "name": f"{gpu_res['base_axis']}_y{gpu_res['yaw_deg']:.1f}_p{gpu_res['pitch_deg']:.1f}_fov{gpu_res['fov_deg']:.1f}",
            "euler_deg": [gpu_res["pitch_deg"], gpu_res["yaw_deg"], gpu_res["roll_deg"]],
            "fov_deg": gpu_res["fov_deg"],
            "iou": gpu_res["iou"],
            "depth_correlation": gpu_res.get("depth_correlation"),
            "geo_in": gpu_res["geo_in"],
            "img_cov": gpu_res["img_cov"],
            "mesh_scale": gpu_res["mesh_scale"],
            "solver": gpu_res["solver"],
        }
    else:
        grid_res = 256
        with Image.open(cond_path) as img:
            alpha = np.asarray(
                img.convert("RGBA").getchannel("A").resize((grid_res, grid_res), Image.Resampling.NEAREST),
                dtype=np.uint8,
            )
        fg_mask = alpha > 127
        norm_mesh = trimesh.Trimesh(vertices=verts_norm, faces=faces, process=False)
        sample_pts = _sample_surface_points(norm_mesh, max_points=60_000)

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

        best = {
            "name": "identity",
            "euler_deg": [0.0, 0.0, 0.0],
            "fov_deg": round(math.degrees(calibrated_angle_x), 2),
            "R": np.eye(3),
            "iou": -1.0,
            "depth_correlation": None,
            "geo_in": 0.0,
            "img_cov": 0.0,
            "mesh_scale": float(camera.get("mesh_scale", 1.0)),
            "solver": "cpu_silhouette_fallback",
        }
        coarse_scales = [0.85, 0.95, 1.0, 1.08, 1.18] if auto_search_scale else [float(camera.get("mesh_scale", 1.0))]
        for name, euler in candidates:
            R = _rotation_matrix_xyz(*euler)
            rot_pts = sample_pts @ R.T
            for sc in coarse_scales:
                sil = _project_silhouette(rot_pts, camera, grid_res=grid_res, mesh_scale_override=sc)
                iou, geo_in, img_cov = _compute_iou(sil, fg_mask)
                score = iou + (0.002 if name == "identity" else 0.0)
                if score > best["iou"]:
                    best.update(
                        {"name": name, "euler_deg": list(euler), "R": R, "iou": iou, "geo_in": geo_in, "img_cov": img_cov, "mesh_scale": sc}
                    )
        R_best = best["R"]
        best_shift = np.zeros(3, dtype=np.float64)
        if auto_search_scale:
            center_sc = best["mesh_scale"]
            rot_pts = sample_pts @ R_best.T
            for sc in np.linspace(max(0.55, center_sc - 0.16), min(1.80, center_sc + 0.16), 21):
                sil = _project_silhouette(rot_pts, camera, grid_res=grid_res, mesh_scale_override=float(sc))
                iou, geo_in, img_cov = _compute_iou(sil, fg_mask)
                if iou > best["iou"]:
                    best["iou"], best["geo_in"], best["img_cov"], best["mesh_scale"] = iou, geo_in, img_cov, float(sc)

    aligned_verts = ((verts_norm @ R_best.T) + best_shift).astype(np.float32)
    max_abs = float(np.abs(aligned_verts).max())
    if max_abs > 0.495:
        clamp_scale = 0.49 / max_abs
        aligned_verts = (aligned_verts * clamp_scale).astype(np.float32)
    else:
        clamp_scale = 1.0

    geometry_npz = out_dir / "geometry.npz"
    np.savez_compressed(geometry_npz, verts=aligned_verts, faces=faces)

    calibrated_camera = dict(camera)
    calibrated_camera["camera_angle_x"] = round(float(calibrated_angle_x), 6)
    calibrated_camera["mesh_scale"] = round(float(best["mesh_scale"]), 5)
    out_camera_path = out_dir / "camera.json"
    out_camera_path.write_text(json.dumps(calibrated_camera, indent=2) + "\n", encoding="utf-8")

    report = {
        "source_mesh": str(mesh_path),
        "geometry_npz": str(geometry_npz),
        "camera_json": str(out_camera_path),
        "vertex_count": int(len(aligned_verts)),
        "face_count": int(len(faces)),
        "solver": best.get("solver", "cpu_silhouette_fallback"),
        "selected_orientation": best["name"],
        "euler_deg": list(best["euler_deg"]),
        "calibrated_fov_deg": best.get("fov_deg"),
        "rotation_matrix": R_best.tolist(),
        "shift_xyz": best_shift.tolist(),
        "normalization": norm_info,
        "clamp_scale": float(clamp_scale),
        "calibrated_mesh_scale": calibrated_camera["mesh_scale"],
        "silhouette_iou": round(float(best["iou"]), 4),
        "depth_correlation": best.get("depth_correlation"),
        "geometry_inside_image": round(float(best["geo_in"]), 4),
        "image_covered_by_geometry": round(float(best["img_cov"]), 4),
        "aligned_bbox_min": aligned_verts.min(axis=0).tolist(),
        "aligned_bbox_max": aligned_verts.max(axis=0).tolist(),
    }
    report_path = out_dir / "alignment_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
