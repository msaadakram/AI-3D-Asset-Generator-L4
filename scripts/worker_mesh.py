#!/usr/bin/env python3
"""Isolated GPU worker process for VecShape + Direct3D-V3 1.1 mesh generation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import apply_overrides, load_profile
from src.mesh_engine import generate_direct3d_v3_mesh, generate_vecshape_coarse_mesh


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--response", required=True)
    args = parser.parse_args()

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    cfg = load_profile(req.get("profile", "balanced"), req.get("overrides"))
    stage = req.get("stage", "direct3d")

    if stage == "vecshape":
        out = generate_vecshape_coarse_mesh(
            image_path=req["image_path"],
            output_obj_path=req["output_path"],
            model_id=cfg.geometry.vecshape_model_id,
            cache_dir=cfg.cache_dir,
            seed=cfg.inference.seed,
            num_latents=cfg.geometry.vecshape_num_latents,
            steps=cfg.geometry.vecshape_steps,
            guidance_scale=cfg.geometry.vecshape_guidance_scale,
            attention_backend=cfg.inference.attention_backend,
        )
    elif stage == "direct3d":
        out = generate_direct3d_v3_mesh(
            reference_image_path=req["image_path"],
            coarse_mesh_path=req["coarse_mesh_path"],
            output_mesh_path=req["output_path"],
            cfg=cfg,
            background_removed=req.get("background_removed", True),
        )
    else:
        raise ValueError(f"Unknown mesh worker stage: {stage!r}")

    Path(args.response).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
