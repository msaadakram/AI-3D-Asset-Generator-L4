#!/usr/bin/env python3
"""Real NVIDIA L4 performance benchmark suite (cold-start vs warm-start, Fast/Balanced/Ultra, JSON & CSV)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_BENCHMARKS_DIR, load_profile
from src.gpu_manager import hardware_report_dict
from src.pipeline import AssetGenerationPipeline


def extract_benchmark_row(run_id: str, run_kind: str, profile: str, metrics: dict[str, Any]) -> dict[str, Any]:
    stages = metrics.get("stages", {})
    summary = metrics.get("summary", {})
    val = metrics.get("validation", {})

    vec = stages.get("vecshape", {})
    d3d = stages.get("direct3d_v3", {})
    mat = stages.get("material_frontend", {})
    tex = stages.get("supratex_completion", {})
    bld = stages.get("blender_optimization", {})

    telemetries = [
        st.get("telemetry", {})
        for st in stages.values()
        if isinstance(st, dict) and isinstance(st.get("telemetry"), dict) and st["telemetry"]
    ]

    def _max_t(k: str) -> float:
        vals = [float(t.get(k, 0.0)) for t in telemetries]
        return round(max(vals), 2) if vals else 0.0

    def _avg_t(k: str) -> float:
        vals = [float(t.get(k, 0.0)) for t in telemetries if t.get(k) is not None]
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    mesh_time = round(float(vec.get("elapsed_s", 0.0)) + float(d3d.get("elapsed_s", 0.0)), 3)
    load_time = round(
        float(vec.get("load_time_s", 0.0))
        + float(d3d.get("load_time_s", 0.0))
        + float(tex.get("checkpoint_resolve_s", 0.0)),
        3,
    )
    return {
        "run_id": run_id,
        "run_kind": run_kind,
        "profile": profile,
        "asset_name": metrics.get("asset_name"),
        "mesh_gen_time_s": mesh_time,
        "material_gen_time_s": round(float(mat.get("elapsed_s", 0.0)), 3),
        "completion_and_bake_time_s": round(float(tex.get("completion_and_bake_s", tex.get("elapsed_s", 0.0))), 3),
        "blender_bake_time_s": round(float(bld.get("bake_time_s", 0.0)), 3),
        "blender_opt_time_s": round(float(bld.get("total_blender_time_s", 0.0)), 3),
        "model_load_time_s": load_time,
        "total_time_s": round(float(summary.get("total_time_s", 0.0)), 3),
        "peak_vram_mib": _max_t("peak_vram_mib"),
        "avg_gpu_util_pct": _avg_t("avg_gpu_util_pct"),
        "max_gpu_temp_c": _max_t("max_temp_c"),
        "avg_gpu_power_w": _avg_t("avg_power_w"),
        "peak_ram_gib": _max_t("peak_ram_gib"),
        "output_file_mb": round(float(val.get("file_size_mb", 0.0)), 3),
        "vertex_count": int(val.get("vertex_count", 0)),
        "triangle_count": int(val.get("triangle_count", 0)),
        "native_texture_resolution": int(summary.get("native_texture_resolution", 0)),
        "valid": bool(summary.get("valid", False)),
    }


def save_benchmark_results(rows: list[dict[str, Any]], out_dir: Path = DEFAULT_BENCHMARKS_DIR, prefix: str = "l4_benchmarks") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{prefix}.json"
    csv_path = out_dir / f"{prefix}.csv"

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hardware_report_dict(),
        "runs": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real NVIDIA L4 benchmarks across quality profiles.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--existing-mesh", default=None)
    parser.add_argument("--profiles", nargs="+", default=["fast", "balanced", "ultra"])
    parser.add_argument("--license-mode", default="research")
    parser.add_argument("--skip-direct3d", action="store_true")
    parser.add_argument("--warm-repeat", action="store_true", help="Run a warm-start repeat of balanced profile")
    args = parser.parse_args()

    rows = []
    for idx, prof in enumerate(args.profiles):
        cfg = load_profile(prof, {"license_mode": args.license_mode})
        pipe = AssetGenerationPipeline(cfg)
        res = pipe.generate(
            reference_image=args.image,
            asset_name=f"bench_{prof}",
            existing_mesh=args.existing_mesh,
            skip_direct3d_refinement=args.skip_direct3d,
        )
        rows.append(extract_benchmark_row(f"run_{idx+1}", "cold_start" if idx == 0 else "warm_cache", prof, res))

    if args.warm_repeat:
        cfg = load_profile("balanced", {"license_mode": args.license_mode})
        res = AssetGenerationPipeline(cfg).generate(
            reference_image=args.image,
            asset_name="bench_balanced_warm",
            existing_mesh=args.existing_mesh,
            skip_direct3d_refinement=args.skip_direct3d,
        )
        rows.append(extract_benchmark_row(f"run_{len(rows)+1}", "warm_start", "balanced", res))

    j, c = save_benchmark_results(rows)
    print(f"Benchmarks saved:\n  JSON: {j}\n  CSV:  {c}")


if __name__ == "__main__":
    main()
