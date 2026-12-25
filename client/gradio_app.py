"""Lightweight Gradio interactive web UI for NVIDIA L4 3D Asset Generator."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ASSET_POLYGON_BUDGETS, load_profile
from src.gpu_manager import query_nvidia_smi
from src.pipeline import AssetGenerationPipeline


def _gpu_status_md() -> str:
    smi = query_nvidia_smi()
    return (
        f"**GPU**: {smi['name']} | **VRAM**: {smi['memory_used_mib']:.0f} / {smi['memory_total_mib']:.0f} MiB "
        f"| **Util**: {smi['utilization_gpu_pct']:.0f}% | **Temp**: {smi['temperature_c']:.0f} C | **Power**: {smi['power_draw_w']:.1f} W"
    )


def build_gradio_app() -> gr.Blocks:
    with gr.Blocks(title="AI 3D Asset Generator L4 (Direct3D-V3 1.1 + SUPRA-Tex)") as demo:
        gr.Markdown("# AI 3D Asset Generator — NVIDIA L4 (24 GB)")
        gpu_bar = gr.Markdown(_gpu_status_md())

        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(label="Reference Image", type="filepath")
                mesh_in = gr.File(label="Optional Existing Mesh (for Retexturing)", file_types=[".glb", ".obj", ".ply", ".fbx"])
                name_in = gr.Textbox(label="Asset Name", value="game_asset")
                with gr.Row():
                    profile_in = gr.Dropdown(["fast", "balanced", "ultra"], value="balanced", label="Quality Profile")
                    asset_type_in = gr.Dropdown(list(ASSET_POLYGON_BUDGETS.keys()), value="character", label="Asset Type")
                with gr.Row():
                    mesh_res_in = gr.Dropdown([512, 1024, 1536], value=1024, label="Mesh Resolution")
                    tex_res_in = gr.Dropdown([1024, 2048, 4096], value=2048, label="Texture Resolution")
                with gr.Row():
                    tris_in = gr.Slider(100, 50000, value=15000, step=100, label="Target Triangles")
                    seed_in = gr.Number(value=42, precision=0, label="Seed")
                with gr.Row():
                    fmt_in = gr.Dropdown(["glb", "gltf", "fbx", "obj", "ply"], value="glb", label="Output Format")
                    lic_in = gr.Dropdown(["research", "commercial_safe"], value="research", label="License Mode")
                with gr.Row():
                    gen_btn = gr.Button("Generate 3D Asset", variant="primary")
                    refresh_gpu_btn = gr.Button("Refresh GPU Status")

            with gr.Column(scale=1):
                model_3d = gr.Model3D(label="Interactive 3D Preview")
                preview_sheet = gr.Image(label="Front / Right / Back / Left Studio Renders")
                dl_asset = gr.File(label="Download Primary Asset")
                dl_zip = gr.File(label="Download Full Asset Package (ZIP)")
                meta_out = gr.JSON(label="Metrics, Validation & License Summary")

        refresh_gpu_btn.click(fn=_gpu_status_md, outputs=[gpu_bar])

        def _run(image, existing_mesh, name, profile, asset_type, mesh_res, tex_res, tris, seed, fmt, lic_mode, progress=gr.Progress()):
            if not image:
                raise gr.Error("Please upload a reference image.")
            cfg = load_profile(
                profile,
                {
                    "mesh_resolution": int(mesh_res),
                    "texture_resolution": int(tex_res),
                    "target_triangles": int(tris),
                    "asset_type": asset_type,
                    "seed": int(seed),
                    "output_format": fmt,
                    "license_mode": lic_mode,
                },
            )
            pipe = AssetGenerationPipeline(cfg)

            def _cb(stage: str, pct: float, msg: str) -> None:
                progress(pct, desc=f"{stage}: {msg}")

            res = pipe.generate(
                reference_image=image,
                asset_name=name or "asset",
                asset_type=asset_type,
                existing_mesh=existing_mesh,
                progress_cb=_cb,
            )
            summary = res["summary"]
            sheet = summary.get("previews", {}).get("sheet")
            glb_for_view = summary["primary_asset"] if str(summary["primary_asset"]).endswith(".glb") else summary["highres_textured_glb"]
            return _gpu_status_md(), glb_for_view, sheet, summary["primary_asset"], summary["package_zip"], summary

        gen_btn.click(
            fn=_run,
            inputs=[img_in, mesh_in, name_in, profile_in, asset_type_in, mesh_res_in, tex_res_in, tris_in, seed_in, fmt_in, lic_in],
            outputs=[gpu_bar, model_3d, preview_sheet, dl_asset, dl_zip, meta_out],
        )

    return demo


if __name__ == "__main__":
    app = build_gradio_app()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)
