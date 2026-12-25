#!/usr/bin/env python3
"""Run real end-to-end NVIDIA L4 sample generation across all 6 asset categories & all 3 quality profiles (JSON + CSV)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_benchmarks import extract_benchmark_row, save_benchmark_results
from src.config import load_profile
from src.pipeline import AssetGenerationPipeline


def main() -> None:
    out_root = PROJECT_ROOT / "outputs" / "live_samples"
    cache_dir = str(PROJECT_ROOT / "cache" / "hf")
    rows = []

    # 1. Profile Benchmark Suite (Fast 1K, Balanced 2K warm, Ultra 4K) on existing real VecShape character mesh
    char_mesh = PROJECT_ROOT / "outputs" / "smoke_vecshape" / "stylized_character_coarse.obj"
    char_img = PROJECT_ROOT / "samples" / "stylized_character.png"

    # Also include our first cold-start balanced run telemetry if present
    prior_meta = sorted(out_root.glob("pumpkin_wizard_character_*/metadata.json"))
    if prior_meta:
        m = json.loads(prior_meta[0].read_text())
        rows.append(extract_benchmark_row("character_balanced_cold", "cold_start", "balanced", m))

    for run_id, run_kind, profile, tris in [
        ("character_fast_1k", "warm_cache", "fast", 10000),
        ("character_balanced_warm_2k", "warm_start", "balanced", 15000),
        ("character_ultra_4k", "warm_cache", "ultra", 18000),
    ]:
        print(f"\n================ BENCHMARK: {run_id} ({profile}) ================", flush=True)
        cfg = load_profile(profile, {
            "license_mode": "research",
            "cache_dir": cache_dir,
            "target_triangles": tris,
            "asset_type": "character",
            "attention_backend": "auto",
        })
        res = AssetGenerationPipeline(cfg).generate(
            reference_image=char_img,
            asset_name=run_id,
            asset_type="character",
            existing_mesh=char_mesh,
            output_root=out_root,
        )
        rows.append(extract_benchmark_row(run_id, run_kind, profile, res))
        save_benchmark_results(rows)

    # 2. Full End-to-End 6-Category Game Asset Tests (Image -> BiRefNet -> VecShape -> SUPRA-Tex -> Blender)
    category_jobs = [
        ("stylized_vehicle", "vehicle", "fast", 5000, PROJECT_ROOT / "samples" / "stylized_vehicle.png"),
        ("medieval_watchtower", "building", "fast", 3000, PROJECT_ROOT / "samples" / "stylized_building.png"),
        ("bonsai_tree", "tree", "fast", 2500, PROJECT_ROOT / "samples" / "tree_bonsai.png"),
        ("traffic_obstacle", "obstacle", "fast", 1200, PROJECT_ROOT / "samples" / "game_obstacle.png"),
        ("metalwork_candle_jar", "prop", "balanced", 800, PROJECT_ROOT / "samples" / "complex_textured_object.png"),
    ]
    for name, atype, prof, tris, img_p in category_jobs:
        print(f"\n================ SAMPLE ASSET: {name} ({atype}, {prof}, {tris} tris) ================", flush=True)
        cfg = load_profile(prof, {
            "license_mode": "research",
            "cache_dir": cache_dir,
            "target_triangles": tris,
            "asset_type": atype,
            "attention_backend": "auto",
            "generate_lods": True,
            "generate_collision": True,
        })
        res = AssetGenerationPipeline(cfg).generate(
            reference_image=img_p,
            asset_name=name,
            asset_type=atype,
            output_root=out_root,
            skip_direct3d_refinement=True,  # Full Direct3D-V3 refinement activates automatically once HF_TOKEN for gated DINOv3 is provided
        )
        rows.append(extract_benchmark_row(f"e2e_{name}", "end_to_end_full", prof, res))
        save_benchmark_results(rows)

    # 3. Verify commercial_safe mode end-to-end (no Qwen / no MoGe-2 / no VecShape) on existing mesh
    print("\n================ COMMERCIAL-SAFE MODE VERIFICATION ================", flush=True)
    cfg_comm = load_profile("fast", {
        "license_mode": "commercial_safe",
        "commercial_waivers": {"allow_nvdiffrast_nc": True},  # explicitly logged waiver for SUPRA-Tex export baker
        "cache_dir": cache_dir,
        "target_triangles": 2000,
        "asset_type": "prop",
        "attention_backend": "auto",
    })
    res_comm = AssetGenerationPipeline(cfg_comm).generate(
        reference_image=PROJECT_ROOT / "samples" / "complex_textured_object.png",
        asset_name="commercial_safe_test",
        asset_type="prop",
        existing_mesh=char_mesh,
        output_root=out_root,
    )
    rows.append(extract_benchmark_row("commercial_safe_mode", "commercial_safe", "fast", res_comm))
    j, c = save_benchmark_results(rows)
    print(f"\n=== ALL BENCHMARKS & SAMPLES COMPLETE ===\nJSON: {j}\nCSV:  {c}", flush=True)


if __name__ == "__main__":
    main()
