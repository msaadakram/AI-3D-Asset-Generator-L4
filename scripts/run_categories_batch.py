#!/usr/bin/env python3
"""Run remaining 5 game asset categories + commercial_safe mode and append to L4 benchmarks (JSON + CSV)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_benchmarks import extract_benchmark_row, save_benchmark_results
from src.config import DEFAULT_BENCHMARKS_DIR, load_profile
from src.pipeline import AssetGenerationPipeline


def main() -> None:
    out_root = PROJECT_ROOT / "outputs" / "live_samples"
    cache_dir = str(PROJECT_ROOT / "cache" / "hf")

    existing_json = DEFAULT_BENCHMARKS_DIR / "l4_benchmarks.json"
    rows = json.loads(existing_json.read_text()).get("runs", []) if existing_json.is_file() else []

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
            skip_direct3d_refinement=True,
        )
        rows.append(extract_benchmark_row(f"e2e_{name}", "end_to_end_full", prof, res))
        save_benchmark_results(rows)
        print(f"COMPLETED {name}: {json.dumps(res['summary'], indent=2)}", flush=True)

    # Commercial-safe mode end-to-end test (no Qwen, no MoGe-2, no VecShape)
    print("\n================ COMMERCIAL-SAFE MODE VERIFICATION ================", flush=True)
    char_mesh = PROJECT_ROOT / "outputs" / "smoke_vecshape" / "stylized_character_coarse.obj"
    cfg_comm = load_profile("fast", {
        "license_mode": "commercial_safe",
        "commercial_waivers": {"allow_nvdiffrast_nc": True},
        "cache_dir": cache_dir,
        "target_triangles": 2000,
        "asset_type": "prop",
        "attention_backend": "auto",
    })
    res_comm = AssetGenerationPipeline(cfg_comm).generate(
        reference_image=PROJECT_ROOT / "samples" / "stylized_character.png",
        asset_name="commercial_safe_test",
        asset_type="prop",
        existing_mesh=char_mesh,
        output_root=out_root,
    )
    rows.append(extract_benchmark_row("commercial_safe_mode", "commercial_safe", "fast", res_comm))
    j, c = save_benchmark_results(rows)
    print(f"\n=== ALL 6 CATEGORIES & COMMERCIAL-SAFE COMPLETE ===\nJSON: {j}\nCSV:  {c}", flush=True)


if __name__ == "__main__":
    main()
