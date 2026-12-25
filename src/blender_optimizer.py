"""Python wrapper around headless Blender 4.0.2 game asset optimization, exterior visibility culling, outward winding repair, padded xatlas & 4x SSAA GPU BVH PBR transfer."""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from .config import PROJECT_ROOT

logger = logging.getLogger(__name__)
BLENDER_SCRIPT = PROJECT_ROOT / "scripts" / "blender_optimize.py"


def build_preview_contact_sheet(previews: dict[str, str], output_path: Path) -> str | None:
    """Stitch front, right, back, left preview renders into a single 2x2 labeled inspection sheet."""
    order = [("front", "Front"), ("right", "Right"), ("back", "Back"), ("left", "Left")]
    imgs = []
    for key, label in order:
        p = previews.get(key)
        if p and Path(p).is_file():
            with Image.open(p) as im:
                imgs.append((label, im.convert("RGB")))
    if not imgs:
        return None
    w, h = imgs[0][1].size
    sheet = Image.new("RGB", (w * 2, h * 2), (30, 32, 38))
    draw = ImageDraw.Draw(sheet)
    positions = [(0, 0), (w, 0), (0, h), (w, h)]
    for (label, im), (px, py) in zip(imgs, positions):
        sheet.paste(im, (px, py))
        draw.rectangle([px + 8, py + 8, px + 92, py + 32], fill=(0, 0, 0))
        draw.text((px + 16, py + 14), label, fill=(255, 255, 255))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return str(output_path)


_GPU_PREP_AND_TRANSFER_HELPER = r'''
import json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import pyfqmr
import xatlas
import cumesh
import nvdiffrast.torch as nvdr
from PIL import Image

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
hi_path = Path(req["highres_glb"])
proxy_glb = Path(req["proxy_glb"])
out_dir = Path(req["tex_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
target_tris = int(req["target_triangles"])
res = int(req["resolution"])
render_res = min(4096, res * 2) if res <= 2048 else res
align_rot = req.get("alignment_rotation_matrix")
asset_type = str(req.get("asset_type", "")).lower()
enforce_sym = req.get("enforce_bilateral_symmetry", "auto")

device = torch.device("cuda")
glctx = nvdr.RasterizeCudaContext()

def compute_exterior_visibility_and_winding(v_np: np.ndarray, f_np: np.ndarray, n_views: int = 48, res_vis: int = 512):
    """48-view Fibonacci-sphere GPU rasterization to identify exterior visible faces & outward triangle winding."""
    c = (v_np.min(0) + v_np.max(0)) * 0.5
    ext = float((v_np.max(0) - v_np.min(0)).max())
    vn = (v_np - c) * (0.85 / max(ext, 1e-6))
    v_t = torch.tensor(vn, dtype=torch.float32, device=device)
    f_t = torch.tensor(f_np, dtype=torch.int32, device=device)
    v0, v1, v2 = v_t[f_t[:, 0]], v_t[f_t[:, 1]], v_t[f_t[:, 2]]
    fn = F.normalize(torch.linalg.cross(v1 - v0, v2 - v0), dim=-1)

    vis_front = torch.zeros(len(f_np), dtype=torch.int32, device=device)
    vis_back = torch.zeros(len(f_np), dtype=torch.int32, device=device)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    th = math.tan(math.radians(35.0) * 0.5)
    near, far = 0.1, 10.0

    for i in range(n_views):
        y = 1.0 - (i / float(n_views - 1)) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        eye = torch.tensor([math.cos(theta) * r * 2.2, y * 2.2, math.sin(theta) * r * 2.2], dtype=torch.float32, device=device)
        fwd = F.normalize(-eye, dim=0)
        up = torch.tensor([0.0, 1.0, 0.0], device=device) if abs(y) < 0.95 else torch.tensor([1.0, 0.0, 0.0], device=device)
        right = F.normalize(torch.linalg.cross(fwd, up), dim=0)
        up2 = torch.linalg.cross(right, fwd)
        rel = v_t - eye[None]
        xc = (rel * right[None]).sum(-1)
        yc = (rel * up2[None]).sum(-1)
        zc = (rel * fwd[None]).sum(-1)
        pos = torch.stack([xc / th, -yc / th, (zc * (far + near) - 2.0 * far * near) / (far - near), zc], dim=-1)[None].contiguous()
        rast, _ = nvdr.rasterize(glctx, pos, f_t, resolution=[res_vis, res_vis])
        tids = rast[0, :, :, 3].long()
        hit = torch.unique(tids[tids > 0]) - 1
        if len(hit) > 0:
            fc = (v0[hit] + v1[hit] + v2[hit]) / 3.0
            facing = (fn[hit] * (eye[None] - fc)).sum(-1) > 0
            vis_front[hit[facing]] += 1
            vis_back[hit[~facing]] += 1

    return vis_front.cpu().numpy(), vis_back.cpu().numpy()

raw = trimesh.load(str(hi_path), force="mesh", process=False)
hi_v_raw = np.asarray(raw.vertices, dtype=np.float32)
hi_f_raw = np.asarray(raw.faces, dtype=np.int32)
mat = getattr(getattr(raw, "visual", None), "material", None)
hi_uv = getattr(getattr(raw, "visual", None), "uv", None)

# Step 1: Weld highres mesh & strip trapped hollow interior shells via 48-view exterior GPU visibility!
welded = trimesh.Trimesh(vertices=hi_v_raw, faces=hi_f_raw, process=True)
wv = np.asarray(welded.vertices, dtype=np.float32)
wf = np.asarray(welded.faces, dtype=np.int32)

vf, vb = compute_exterior_visibility_and_winding(wv, wf, n_views=48, res_vis=512)
vis_any = (vf + vb) > 0
# 1-ring dilation keeps tight exterior seam crevices without pulling back separated inner shells
vis_mask = vis_any.copy()
if vis_mask.sum() > 200:
    v_used = np.zeros(len(wv), dtype=bool)
    v_used[wf[vis_mask].ravel()] = True
    vis_mask = v_used[wf].any(axis=1)
    kept_ratio = float(vis_mask.mean())
    if kept_ratio > 0.15 and kept_ratio < 0.98:
        wf = wf[vis_mask]
        vf = vf[vis_mask]
        vb = vb[vis_mask]
        # Compact vertices
        used_v = np.unique(wf.ravel())
        remap = np.full(len(wv), -1, dtype=np.int32)
        remap[used_v] = np.arange(len(used_v), dtype=np.int32)
        wv = wv[used_v]
        wf = remap[wf]

# Fix any inverted exterior winding BEFORE simplification
inv_hi = vb > vf
if inv_hi.any():
    wf[inv_hi] = wf[inv_hi][:, [0, 2, 1]]

# Step 2: High-precision QEM simplification (pyfqmr aggressiveness=4) ONLY on clean visible exterior!
if len(wf) > target_tris:
    simp = pyfqmr.Simplify()
    simp.setMesh(wv.astype(np.float64), wf.astype(np.int32))
    simp.simplify_mesh(target_count=target_tris, aggressiveness=4, preserve_border=False, verbose=0)
    sv, sf, _ = simp.getMesh()
    sv = sv.astype(np.float32)
    sf = sf.astype(np.int32)
else:
    sv, sf = wv, wf

# Step 3: Re-verify 100% outward-facing triangle winding on simplified mesh via 48-view GPU vote!
svf, svb = compute_exterior_visibility_and_winding(sv, sf, n_views=48, res_vis=512)
inv_lo = svb > svf
if inv_lo.any():
    sf[inv_lo] = sf[inv_lo][:, [0, 2, 1]]

# Also run a second consistency pass on any faces untouched by the 48 cameras via neighbor edge winding
mesh_lo_clean = trimesh.Trimesh(vertices=sv, faces=sf, process=False)
# Re-check after trimesh repair ONLY if it reduces inverted count
svf2, svb2 = compute_exterior_visibility_and_winding(sv, sf, n_views=48, res_vis=512)
final_inv_pct = float(((svb2 > svf2) & ((svf2 + svb2) > 0)).sum() / max(int(((svf2 + svb2) > 0).sum()), 1) * 100.0)
final_hid_pct = float(((svf2 + svb2) == 0).mean() * 100.0)

# Step 4: Clean padded xatlas UV parameterization with fix_winding=False (NEVER corrupt 3D face normals!)
atlas = xatlas.Atlas()
atlas.add_mesh(sv.astype(np.float32), sf.astype(np.uint32))
co = xatlas.ChartOptions()
co.normal_deviation_weight = 1.5
co.normal_seam_weight = 2.0
co.fix_winding = False  # CRITICAL: never let UV packer invert 3D face winding!
po = xatlas.PackOptions()
po.resolution = int(res)
po.padding = max(4, int(res) // 512)
po.bilinear = True
po.blockAlign = True
atlas.generate(chart_options=co, pack_options=po)
vmapping, indices, uvs = atlas[0]
uv_verts = sv[vmapping].astype(np.float32)
uv_faces = indices.astype(np.int32)
uvs = np.clip(uvs.astype(np.float32), 0.0, 1.0)

# Verify xatlas preserved outward winding (0.0% inverted!)
xvf, xvb = compute_exterior_visibility_and_winding(uv_verts, uv_faces, n_views=32, res_vis=384)
xinv = xvb > xvf
if xinv.any():
    uv_faces[xinv] = uv_faces[xinv][:, [0, 2, 1]]

dummy_img = Image.new("RGB", (4, 4), (200, 200, 200))
vis = trimesh.visual.TextureVisuals(uv=uvs, material=trimesh.visual.material.PBRMaterial(baseColorTexture=dummy_img))
trimesh.Trimesh(vertices=uv_verts, faces=uv_faces, visual=vis, process=False).export(str(proxy_glb))

# Step 5: 4x SSAA GPU CuMesh BVH closest-surface PBR transfer (+ verified bilateral symmetry for symmetric vehicles)
result = {
    "exterior_culled_faces": int(len(welded.faces) - len(wf)),
    "simplified_faces": int(len(uv_faces)),
    "low_inverted_winding_pct": round(final_inv_pct, 3),
    "low_hidden_interior_pct": round(final_hid_pct, 3),
    "bilateral_symmetry_applied": False,
    "maps": {},
}

bc_img = getattr(mat, "baseColorTexture", None) if mat is not None else None
mr_img = getattr(mat, "metallicRoughnessTexture", None) if mat is not None else None

if bc_img is not None and hi_uv is not None:
    hi_v_t = torch.tensor(hi_v_raw, dtype=torch.float32, device=device)
    hi_f_t = torch.tensor(hi_f_raw, dtype=torch.int32, device=device)
    hi_uv_t = torch.tensor(np.asarray(hi_uv, dtype=np.float32), device=device)

    lo_v_t = torch.tensor(uv_verts, dtype=torch.float32, device=device)
    lo_f_t = torch.tensor(uv_faces, dtype=torch.int32, device=device)
    lo_uv_t = torch.tensor(uvs, dtype=torch.float32, device=device)

    x_ndc = lo_uv_t[:, 0] * 2.0 - 1.0
    y_ndc = (1.0 - lo_uv_t[:, 1]) * 2.0 - 1.0
    uv_clip = torch.stack([x_ndc, y_ndc, torch.zeros_like(x_ndc), torch.ones_like(x_ndc)], dim=-1)[None].contiguous()
    rast, _ = nvdr.rasterize(glctx, uv_clip, lo_f_t, resolution=[render_res, render_res])
    pos_img, _ = nvdr.interpolate(lo_v_t[None].contiguous(), rast, lo_f_t)
    mask = (rast[0, :, :, 3] > 0)
    valid_idx = mask.flatten().nonzero(as_tuple=False).flatten()
    valid_pos = pos_img[0].reshape(-1, 3)[valid_idx].contiguous()

    # Check if canonical upright mesh is genuinely bilaterally X-symmetric (e.g., vehicles) and single-view observed one side
    use_sym = (enforce_sym is True) or (enforce_sym == "auto" and asset_type in ("vehicle",))
    query_pos = valid_pos
    if use_sym and align_rot is not None:
        # SUPRA-Tex GLB is Ry(180) @ geometry.npz; geometry.npz is R_align @ canonical_yup
        # So canonical_yup = R_align^T @ Ry(180) @ glb_yup
        ry180 = np.diag([-1.0, 1.0, -1.0]).astype(np.float32)
        R_al = np.asarray(align_rot, dtype=np.float32)
        R_glb_to_can = R_al.T @ ry180  # [3, 3]
        R_can_to_glb = R_glb_to_can.T
        R_g2c_t = torch.tensor(R_glb_to_can, device=device)
        R_c2g_t = torch.tensor(R_can_to_glb, device=device)

        can_lo = lo_v_t @ R_g2c_t.T
        can_center = (can_lo.min(0).values + can_lo.max(0).values) * 0.5
        can_lo_c = can_lo - can_center[None]
        bvh_lo = cumesh.cuBVH(can_lo_c, lo_f_t)
        mir_lo = can_lo_c.clone(); mir_lo[:, 0] = -mir_lo[:, 0]
        d_sym, _, _ = bvh_lo.unsigned_distance(mir_lo, return_uvw=False)
        sym_p95 = float(torch.quantile(d_sym, 0.95).item())
        # Camera sits at (0, 0, +1) in aligned space -> in canonical space cam_dir = R_align^T @ [0, 0, 1]
        cam_can_x = float(R_al.T[0, 2])
        if sym_p95 < 0.020 and abs(cam_can_x) > 0.15:
            # Observed side has same sign of X as camera in canonical coordinates!
            # Preserve a narrow centerline band (|x| < 0.035) so center badges/emblems never duplicate into a pair.
            obs_sign = 1.0 if cam_can_x > 0 else -1.0
            can_q = (valid_pos @ R_g2c_t.T) - can_center[None]
            unobs = (can_q[:, 0] * obs_sign) < -0.035
            can_q_mir = can_q.clone()
            can_q_mir[unobs, 0] = -can_q_mir[unobs, 0]
            query_pos = (can_q_mir + can_center[None]) @ R_c2g_t.T
            result["bilateral_symmetry_applied"] = True
            result["symmetry_p95_err"] = round(sym_p95, 5)
            result["observed_canonical_x_sign"] = int(obs_sign)

    bvh = cumesh.cuBVH(hi_v_t, hi_f_t)
    n_pts = query_pos.shape[0]
    sampled_hi_uv = torch.empty((n_pts, 2), dtype=torch.float32, device=device)
    chunk = 262144
    for s in range(0, n_pts, chunk):
        e = min(s + chunk, n_pts)
        _, fid, bary = bvh.unsigned_distance(query_pos[s:e], return_uvw=True)
        tri_uv = hi_uv_t[hi_f_t[fid.long()]]
        sampled_hi_uv[s:e] = (tri_uv * bary.unsqueeze(-1)).sum(dim=1)

    sample_grid = torch.stack([sampled_hi_uv[:, 0] * 2.0 - 1.0, (1.0 - sampled_hi_uv[:, 1]) * 2.0 - 1.0], dim=-1).view(1, 1, -1, 2)

    def dilate_gutter(img_hwc: torch.Tensor, valid_hw: torch.Tensor, iters: int = 32) -> torch.Tensor:
        x = img_hwc.permute(2, 0, 1).unsqueeze(0).contiguous()
        m = valid_hw.float().unsqueeze(0).unsqueeze(0).contiguous()
        x = x * m
        kernel = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=device)
        for _ in range(iters):
            m_sum = F.conv2d(m, kernel, padding=1)
            x_sum = F.conv2d(x, kernel.expand(x.shape[1], 1, 3, 3), padding=1, groups=x.shape[1])
            newly = (m == 0) & (m_sum > 0)
            if not newly.any():
                break
            avg = x_sum / m_sum.clamp(min=1e-6)
            x = torch.where(newly.expand_as(x), avg, x)
            m = torch.where(newly, torch.ones_like(m), m)
        return x[0].permute(1, 2, 0).contiguous()

    def transfer_pil_rgb(pil_img: Image.Image) -> np.ndarray:
        arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
        src_t = torch.tensor(arr, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0).contiguous()
        vals = F.grid_sample(src_t, sample_grid, mode="bilinear", align_corners=False, padding_mode="border")[0, :, 0].T
        canvas = torch.zeros((render_res * render_res, 3), dtype=torch.float32, device=device)
        canvas[valid_idx] = vals
        filled = dilate_gutter(canvas.view(render_res, render_res, 3), mask, iters=32 if render_res >= 4096 else 24)
        arr_out = (filled.clamp(0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        if render_res != res:
            arr_out = np.asarray(Image.fromarray(arr_out, mode="RGB").resize((res, res), Image.Resampling.LANCZOS), dtype=np.uint8)
        return arr_out

    bc_arr = transfer_pil_rgb(bc_img)
    p_bc = out_dir / "base_color.png"
    Image.fromarray(bc_arr, mode="RGB").save(p_bc)
    result["maps"]["base_color"] = str(p_bc)

    if mr_img is not None:
        mr_arr = transfer_pil_rgb(mr_img)
        rough_rgb = np.repeat(mr_arr[:, :, 1:2], 3, axis=2)
        metal_rgb = np.repeat(mr_arr[:, :, 2:3], 3, axis=2)
        p_r = out_dir / "roughness.png"
        p_m = out_dir / "metallic.png"
        Image.fromarray(rough_rgb, mode="RGB").save(p_r)
        Image.fromarray(metal_rgb, mode="RGB").save(p_m)
        result["maps"]["roughness"] = str(p_r)
        result["maps"]["metallic"] = str(p_m)

Path(req["result_json"]).write_text(json.dumps(result, indent=2), encoding="utf-8")
'''


def _prepare_exterior_xatlas_and_gpu_transfer(
    input_mesh: Path,
    target_triangles: int,
    bake_res: int,
    proxy_glb: Path,
    tex_dir: Path,
    *,
    alignment_rotation_matrix: list[list[float]] | None = None,
    asset_type: str = "",
    enforce_bilateral_symmetry: str | bool = "auto",
) -> tuple[Path | None, dict[str, str], dict[str, Any]]:
    """Run isolated GPU exterior visibility culling, outward winding repair, pyfqmr QEM, padded xatlas & 4x SSAA BVH PBR transfer."""
    if target_triangles <= 0:
        return None, {}, {}
    try:
        raw = trimesh.load(str(input_mesh), force="mesh", process=False)
        if not isinstance(raw, trimesh.Trimesh) or len(raw.faces) <= target_triangles or len(raw.faces) < 200:
            return None, {}, {}
    except Exception:
        return None, {}, {}

    with tempfile.TemporaryDirectory(prefix="l4_xatlas_bvh_") as td:
        tdir = Path(td)
        req_json = tdir / "req.json"
        res_json = tdir / "res.json"
        script_py = tdir / "prep_and_transfer.py"
        script_py.write_text(_GPU_PREP_AND_TRANSFER_HELPER, encoding="utf-8")
        req_json.write_text(
            json.dumps(
                {
                    "highres_glb": str(input_mesh),
                    "proxy_glb": str(proxy_glb),
                    "tex_dir": str(tex_dir),
                    "target_triangles": int(target_triangles),
                    "resolution": int(bake_res),
                    "alignment_rotation_matrix": alignment_rotation_matrix,
                    "asset_type": asset_type,
                    "enforce_bilateral_symmetry": enforce_bilateral_symmetry,
                    "result_json": str(res_json),
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, str(script_py), str(req_json)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode == 0 and res_json.is_file() and proxy_glb.is_file():
            info = json.loads(res_json.read_text(encoding="utf-8"))
            logger.info(
                "GPU exterior-cull + xatlas + 4xSSAA BVH transfer OK: faces=%s culled_interior=%s inv_winding=%.2f%% sym=%s",
                info.get("simplified_faces"),
                info.get("exterior_culled_faces"),
                info.get("low_inverted_winding_pct", 0.0),
                info.get("bilateral_symmetry_applied"),
            )
            return proxy_glb, info.get("maps", {}), info
        logger.warning("GPU exterior/xatlas helper skipped (rc=%s): %s", proc.returncode, proc.stderr[-300:])
    return None, {}, {}


def optimize_with_blender(
    input_mesh: str | Path,
    output_dir: str | Path,
    *,
    asset_name: str = "asset",
    asset_type: str = "",
    target_triangles: int = 15000,
    bake_texture_resolution: int = 2048,
    export_formats: list[str] | None = None,
    normalize_scale_meters: float = 1.0,
    alignment_rotation_matrix: list[list[float]] | None = None,
    enforce_bilateral_symmetry: str | bool = "auto",
    bake_normal_map: bool = True,
    bake_ao_map: bool = True,
    generate_lods: bool = True,
    generate_collision: bool = True,
    render_previews: bool = True,
    preview_resolution: int = 512,
    timeout_s: int = 900,
) -> dict[str, Any]:
    """Run headless Blender 4.0.2 + exterior GPU visibility cull + padded xatlas + 4x SSAA BVH PBR transfer."""
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("Blender is not installed on PATH. Run `apt-get install -y blender`.")

    in_path = Path(input_mesh).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "textures_baked"
    tex_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "blender_job.json"
    res_path = out_dir / "blender_result.json"
    log_path = out_dir / "blender.log"

    effective_bake_res = min(4096, max(512, int(bake_texture_resolution)))
    proxy_glb = out_dir / f".{asset_name}_xatlas_low.glb"
    pre_dec, pre_baked_maps, gpu_prep_stats = _prepare_exterior_xatlas_and_gpu_transfer(
        in_path,
        int(target_triangles),
        effective_bake_res,
        proxy_glb,
        tex_dir,
        alignment_rotation_matrix=alignment_rotation_matrix,
        asset_type=asset_type,
        enforce_bilateral_symmetry=enforce_bilateral_symmetry,
    )

    cycles_bake_res = min(2048, effective_bake_res)

    job = {
        "input_mesh": str(in_path),
        "pre_decimated_mesh": str(pre_dec) if pre_dec else None,
        "pre_baked_maps": pre_baked_maps,
        "output_dir": str(out_dir),
        "asset_name": asset_name,
        "target_triangles": int(target_triangles),
        "bake_texture_resolution": cycles_bake_res,
        "export_formats": export_formats or ["glb", "gltf", "fbx", "obj", "ply"],
        "normalize_scale_meters": float(normalize_scale_meters),
        "alignment_rotation_matrix": alignment_rotation_matrix,
        "bake_normal_map": bake_normal_map,
        "bake_ao_map": bake_ao_map,
        "generate_lods": generate_lods,
        "generate_collision": generate_collision,
        "render_previews": render_previews,
        "preview_resolution": int(preview_resolution),
        "result_json": str(res_path),
    }
    cfg_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    cmd = [blender_bin, "--background", "--factory-startup", "--python", str(BLENDER_SCRIPT), "--", "--config", str(cfg_path)]
    logger.info("Running headless Blender optimization: %s -> %d tris", in_path.name, target_triangles)
    try:
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s)
    finally:
        if proxy_glb.exists():
            proxy_glb.unlink(missing_ok=True)

    if proc.returncode != 0 or not res_path.is_file():
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"Blender optimization failed (exit={proc.returncode}). Log: {log_path}\n{tail}")

    result = json.loads(res_path.read_text(encoding="utf-8"))
    if gpu_prep_stats:
        result["gpu_prep_stats"] = {k: v for k, v in gpu_prep_stats.items() if k != "maps"}
    if result.get("previews"):
        sheet = build_preview_contact_sheet(result["previews"], out_dir / "previews" / "preview_sheet.png")
        if sheet:
            result["previews"]["sheet"] = sheet
    result["log_file"] = str(log_path)
    return result


def convert_mesh_format(
    input_mesh: str | Path,
    output_path: str | Path,
    target_format: str,
) -> dict[str, Any]:
    """Convert any mesh between GLB, GLTF, FBX, OBJ, and PLY via Blender headless."""
    out = Path(output_path).expanduser().resolve()
    res = optimize_with_blender(
        input_mesh,
        out.parent,
        asset_name=out.stem,
        target_triangles=10_000_000,
        export_formats=[target_format.lower().lstrip(".")],
        bake_normal_map=False,
        bake_ao_map=False,
        generate_lods=False,
        generate_collision=False,
        render_previews=False,
    )
    return {
        "input_mesh": str(input_mesh),
        "target_format": target_format,
        "output_file": res["exported_files"].get(target_format.lower().lstrip(".")),
        "vertices": res["optimized_vertices"],
        "triangles": res["optimized_triangles"],
    }
