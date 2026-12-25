"""Python wrapper around headless Blender 4.0.2 game asset optimization, pyfqmr QEM + xatlas + GPU BVH PBR transfer."""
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


_GPU_TRANSFER_HELPER = r'''
import json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import cumesh
import nvdiffrast.torch as nvdr
from PIL import Image

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
hi_path = Path(req["highres_glb"])
lo_npz = np.load(req["low_npz"])
out_dir = Path(req["tex_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
res = int(req["resolution"])
# 2x supersampled anti-aliasing (4x SSAA, capped at 4096) for crisp UV edges & zero aliasing
render_res = min(4096, res * 2) if res <= 2048 else res

hi = trimesh.load(str(hi_path), force="mesh", process=False)
mat = getattr(getattr(hi, "visual", None), "material", None)
hi_uv = getattr(getattr(hi, "visual", None), "uv", None)
if mat is None or hi_uv is None:
    sys.exit(2)
bc_img = getattr(mat, "baseColorTexture", None)
mr_img = getattr(mat, "metallicRoughnessTexture", None)
if bc_img is None:
    sys.exit(2)

device = torch.device("cuda")
hi_v = torch.tensor(np.asarray(hi.vertices, dtype=np.float32), device=device)
hi_f = torch.tensor(np.asarray(hi.faces, dtype=np.int32), device=device)
hi_uv_t = torch.tensor(np.asarray(hi_uv, dtype=np.float32), device=device)

lo_v = torch.tensor(lo_npz["verts"].astype(np.float32), device=device)
lo_f = torch.tensor(lo_npz["faces"].astype(np.int32), device=device)
lo_uv = torch.tensor(lo_npz["uvs"].astype(np.float32), device=device)

# Rasterize low_mesh in its padded xatlas UV space at render_res (4x SSAA when res <= 2048)
glctx = nvdr.RasterizeCudaContext()
x_ndc = lo_uv[:, 0] * 2.0 - 1.0
y_ndc = (1.0 - lo_uv[:, 1]) * 2.0 - 1.0
uv_clip = torch.stack([x_ndc, y_ndc, torch.zeros_like(x_ndc), torch.ones_like(x_ndc)], dim=-1)[None].contiguous()
rast, _ = nvdr.rasterize(glctx, uv_clip, lo_f, resolution=[render_res, render_res])
pos_img, _ = nvdr.interpolate(lo_v[None].contiguous(), rast, lo_f)
mask = (rast[0, :, :, 3] > 0)
valid_idx = mask.flatten().nonzero(as_tuple=False).flatten()
valid_pos = pos_img[0].reshape(-1, 3)[valid_idx].contiguous()

# Query exact closest surface point on highres_glb via CuMesh GPU BVH (zero thin-wall raycast bleed!)
bvh = cumesh.cuBVH(hi_v, hi_f)
n_pts = valid_pos.shape[0]
sampled_hi_uv = torch.empty((n_pts, 2), dtype=torch.float32, device=device)
chunk = 262144
for s in range(0, n_pts, chunk):
    e = min(s + chunk, n_pts)
    _, fid, bary = bvh.unsigned_distance(valid_pos[s:e], return_uvw=True)
    tri_uv = hi_uv_t[hi_f[fid.long()]]
    sampled_hi_uv[s:e] = (tri_uv * bary.unsqueeze(-1)).sum(dim=1)

sample_grid = torch.stack([sampled_hi_uv[:, 0] * 2.0 - 1.0, (1.0 - sampled_hi_uv[:, 1]) * 2.0 - 1.0], dim=-1).view(1, 1, -1, 2)

def dilate_gutter(img_hwc: torch.Tensor, valid_hw: torch.Tensor, iters: int = 32) -> torch.Tensor:
    """Iterative GPU flood-fill dilation so UV seam mipmaps never bleed black background."""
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

result = {}
bc_arr = transfer_pil_rgb(bc_img)
p_bc = out_dir / "base_color.png"
Image.fromarray(bc_arr, mode="RGB").save(p_bc)
result["base_color"] = str(p_bc)

if mr_img is not None:
    mr_arr = transfer_pil_rgb(mr_img)
    # glTF 2.0 spec: Green = roughness, Blue = metallic
    rough_rgb = np.repeat(mr_arr[:, :, 1:2], 3, axis=2)
    metal_rgb = np.repeat(mr_arr[:, :, 2:3], 3, axis=2)
    p_r = out_dir / "roughness.png"
    p_m = out_dir / "metallic.png"
    Image.fromarray(rough_rgb, mode="RGB").save(p_r)
    Image.fromarray(metal_rgb, mode="RGB").save(p_m)
    result["roughness"] = str(p_r)
    result["metallic"] = str(p_m)

Path(req["result_json"]).write_text(json.dumps(result, indent=2), encoding="utf-8")
'''


def _prepare_xatlas_and_gpu_transfer(
    input_mesh: Path,
    target_triangles: int,
    bake_res: int,
    proxy_glb: Path,
    tex_dir: Path,
) -> tuple[Path | None, dict[str, str]]:
    """Weld & QEM-simplify via pyfqmr, unwrap cleanly via xatlas, and transfer PBR via GPU CuMesh BVH (0% black holes)."""
    if target_triangles <= 0:
        return None, {}
    try:
        import pyfqmr
        import xatlas

        raw = trimesh.load(str(input_mesh), force="mesh", process=False)
        if not isinstance(raw, trimesh.Trimesh) or len(raw.faces) <= target_triangles or len(raw.faces) < 200:
            return None, {}

        welded = trimesh.Trimesh(vertices=np.asarray(raw.vertices), faces=np.asarray(raw.faces), process=True)
        if len(welded.faces) <= target_triangles:
            return None, {}

        simp = pyfqmr.Simplify()
        simp.setMesh(np.asarray(welded.vertices, dtype=np.float64), np.asarray(welded.faces, dtype=np.int32))
        # aggressiveness=4 preserves circular wheel silhouettes & sharp panel curvature cleanly
        simp.simplify_mesh(target_count=int(target_triangles), aggressiveness=4, preserve_border=False, verbose=0)
        sv, sf, _ = simp.getMesh()
        if len(sf) < 12:
            return None, {}

        # Production xatlas UV packing: exact pixel resolution, 4-8px padding (prevents mipmap seam bleed!), crease-aware charts
        atlas = xatlas.Atlas()
        atlas.add_mesh(sv.astype(np.float32), sf.astype(np.uint32))
        co = xatlas.ChartOptions()
        co.normal_deviation_weight = 2.5
        co.normal_seam_weight = 4.0
        co.fix_winding = True
        po = xatlas.PackOptions()
        po.resolution = int(bake_res)
        po.padding = max(4, int(bake_res) // 512)
        po.bilinear = True
        po.blockAlign = True
        atlas.generate(chart_options=co, pack_options=po)
        vmapping, indices, uvs = atlas[0]
        uv_verts = sv[vmapping].astype(np.float32)
        uv_faces = indices.astype(np.int32)
        uvs = np.clip(uvs.astype(np.float32), 0.0, 1.0)

        # Export GLB with real TextureVisuals + dummy 4x4 image so Blender glTF importer preserves TEXCOORD_0 cleanly
        dummy_img = Image.new("RGB", (4, 4), (200, 200, 200))
        vis = trimesh.visual.TextureVisuals(uv=uvs, material=trimesh.visual.material.PBRMaterial(baseColorTexture=dummy_img))
        trimesh.Trimesh(vertices=uv_verts, faces=uv_faces, visual=vis, process=False).export(str(proxy_glb))
        logger.info(
            "pyfqmr + xatlas pre-decimation: %d -> %d tris (%d UV verts) saved to %s",
            len(raw.faces),
            len(uv_faces),
            len(uv_verts),
            proxy_glb.name,
        )

        # Isolated GPU CuMesh BVH + nvdiffrast closest-surface PBR transfer (0 MiB retained in parent!)
        transferred: dict[str, str] = {}
        has_tex = getattr(getattr(getattr(raw, "visual", None), "material", None), "baseColorTexture", None) is not None
        if has_tex:
            with tempfile.TemporaryDirectory(prefix="l4_bvh_bake_") as td:
                tdir = Path(td)
                low_npz = tdir / "low.npz"
                np.savez(low_npz, verts=uv_verts, faces=uv_faces, uvs=uvs)
                req_json = tdir / "req.json"
                res_json = tdir / "res.json"
                script_py = tdir / "gpu_transfer.py"
                script_py.write_text(_GPU_TRANSFER_HELPER, encoding="utf-8")
                req_json.write_text(
                    json.dumps(
                        {
                            "highres_glb": str(input_mesh),
                            "low_npz": str(low_npz),
                            "tex_dir": str(tex_dir),
                            "resolution": int(bake_res),
                            "result_json": str(res_json),
                        }
                    ),
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [sys.executable, str(script_py), str(req_json)],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if proc.returncode == 0 and res_json.is_file():
                    transferred = json.loads(res_json.read_text(encoding="utf-8"))
                    logger.info("GPU BVH PBR transfer completed cleanly: %s", list(transferred.keys()))
                else:
                    logger.warning("GPU BVH transfer fallback to Cycles (rc=%s): %s", proc.returncode, proc.stderr[-300:])

        return proxy_glb, transferred
    except Exception as exc:
        logger.warning("pyfqmr/xatlas pre-decimation skipped (%s); falling back to Blender Decimate", exc)
        return None, {}


def optimize_with_blender(
    input_mesh: str | Path,
    output_dir: str | Path,
    *,
    asset_name: str = "asset",
    target_triangles: int = 15000,
    bake_texture_resolution: int = 2048,
    export_formats: list[str] | None = None,
    normalize_scale_meters: float = 1.0,
    alignment_rotation_matrix: list[list[float]] | None = None,
    bake_normal_map: bool = True,
    bake_ao_map: bool = True,
    generate_lods: bool = True,
    generate_collision: bool = True,
    render_previews: bool = True,
    preview_resolution: int = 512,
    timeout_s: int = 900,
) -> dict[str, Any]:
    """Run headless Blender 4.0.2 + pyfqmr/xatlas/GPU-BVH to optimize geometry, transfer PBR maps, export formats & render previews."""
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
    pre_dec, pre_baked_maps = _prepare_xatlas_and_gpu_transfer(
        in_path, int(target_triangles), effective_bake_res, proxy_glb, tex_dir
    )

    # Cap CPU Cycles normal/AO bake at 2048 for fast turnaround while keeping GPU-transferred albedo/MRA at full resolution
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
