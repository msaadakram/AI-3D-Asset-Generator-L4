"""Python wrapper around headless Blender 4.0.2 game asset optimization & contact-sheet generation."""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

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


def optimize_with_blender(
    input_mesh: str | Path,
    output_dir: str | Path,
    *,
    asset_name: str = "asset",
    target_triangles: int = 15000,
    bake_texture_resolution: int = 2048,
    export_formats: list[str] | None = None,
    normalize_scale_meters: float = 1.0,
    bake_normal_map: bool = True,
    bake_ao_map: bool = True,
    generate_lods: bool = True,
    generate_collision: bool = True,
    render_previews: bool = True,
    preview_resolution: int = 512,
    timeout_s: int = 900,
) -> dict[str, Any]:
    """Run headless Blender 4.0.2 to optimize geometry, rebake PBR maps, export formats, and render previews."""
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("Blender is not installed on PATH. Run `apt-get install -y blender`.")

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "blender_job.json"
    res_path = out_dir / "blender_result.json"
    log_path = out_dir / "blender.log"

    # Cap Cycles CPU bake at 2048 for fast Colab turnaround unless 1024 requested
    effective_bake_res = min(2048, max(512, int(bake_texture_resolution)))

    job = {
        "input_mesh": str(Path(input_mesh).expanduser().resolve()),
        "output_dir": str(out_dir),
        "asset_name": asset_name,
        "target_triangles": int(target_triangles),
        "bake_texture_resolution": effective_bake_res,
        "export_formats": export_formats or ["glb", "gltf", "fbx", "obj", "ply"],
        "normalize_scale_meters": float(normalize_scale_meters),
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
    logger.info("Running headless Blender optimization: %s -> %d tris", Path(input_mesh).name, target_triangles)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s)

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
        target_triangles=10_000_000,  # preserve topology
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
