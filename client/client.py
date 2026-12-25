#!/usr/bin/env python3
"""CLI client for AI 3D Asset Generator L4 (supports both remote FastAPI server and --local execution)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from client.sdk import AssetGeneratorClient


def main() -> None:
    parser = argparse.ArgumentParser(description="AI 3D Asset Generator L4 CLI")
    parser.add_argument("--api-url", default=None, help="FastAPI server URL (default: $ASSET_API_URL or http://127.0.0.1:8000)")
    parser.add_argument("--api-key", default=None, help="API key (default: $ASSET_API_KEY)")
    parser.add_argument("--local", action="store_true", help="Run directly on local GPU instead of calling FastAPI server")

    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate complete textured & optimized 3D asset from reference image")
    p_gen.add_argument("--image", required=True, help="Reference image path")
    p_gen.add_argument("--name", default="asset", help="Asset name")
    p_gen.add_argument("--asset-type", default="character", help="character|enemy|vehicle|building|obstacle|tree|prop")
    p_gen.add_argument("--profile", default="balanced", choices=("fast", "balanced", "ultra"))
    p_gen.add_argument("--triangles", type=int, default=None, help="Target triangle budget")
    p_gen.add_argument("--mesh-resolution", type=int, default=None, choices=(512, 1024, 1536))
    p_gen.add_argument("--texture-resolution", type=int, default=None, choices=(1024, 2048, 4096))
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--format", dest="fmt", default="glb", choices=("glb", "gltf", "fbx", "obj", "ply"))
    p_gen.add_argument("--existing-mesh", default=None, help="Optional existing mesh to retexture")
    p_gen.add_argument("--license-mode", default="research", choices=("research", "commercial_safe"))
    p_gen.add_argument("--output", default=None, help="Optional destination path for downloaded asset")

    p_opt = sub.add_parser("optimize", help="Optimize an existing mesh with headless Blender")
    p_opt.add_argument("--mesh", required=True)
    p_opt.add_argument("--name", default="optimized")
    p_opt.add_argument("--triangles", type=int, default=15000)
    p_opt.add_argument("--format", dest="fmt", default="glb")

    p_conv = sub.add_parser("convert", help="Convert an existing mesh to GLB/GLTF/FBX/OBJ/PLY")
    p_conv.add_argument("--mesh", required=True)
    p_conv.add_argument("--name", default="converted")
    p_conv.add_argument("--format", dest="fmt", required=True)

    sub.add_parser("gpu-status", help="Inspect NVIDIA L4 GPU status")

    p_job = sub.add_parser("job-status", help="Check job progress")
    p_job.add_argument("--job-id", required=True)

    p_dl = sub.add_parser("download", help="Download finished job asset or full ZIP package")
    p_dl.add_argument("--job-id", required=True)
    p_dl.add_argument("--output", required=True)
    p_dl.add_argument("--package", action="store_true")

    args = parser.parse_args()

    if args.local and args.command == "generate":
        from src.config import load_profile
        from src.pipeline import AssetGenerationPipeline

        cfg = load_profile(
            args.profile,
            {
                "mesh_resolution": args.mesh_resolution,
                "texture_resolution": args.texture_resolution,
                "target_triangles": args.triangles,
                "asset_type": args.asset_type,
                "seed": args.seed,
                "output_format": args.fmt,
                "license_mode": args.license_mode,
            },
        )
        res = AssetGenerationPipeline(cfg).generate(
            reference_image=args.image,
            asset_name=args.name,
            asset_type=args.asset_type,
            existing_mesh=args.existing_mesh,
        )
        print(json.dumps(res["summary"], indent=2))
        return

    cli = AssetGeneratorClient(base_url=args.api_url, api_key=args.api_key)
    if args.command == "generate":
        res = cli.generate(
            args.image,
            name=args.name,
            asset_type=args.asset_type,
            profile=args.profile,
            triangles=args.triangles,
            mesh_resolution=args.mesh_resolution,
            texture_resolution=args.texture_resolution,
            seed=args.seed,
            fmt=args.fmt,
            existing_mesh=args.existing_mesh,
            license_mode=args.license_mode,
            download_to=args.output,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "optimize":
        print(json.dumps(cli.optimize_mesh(args.mesh, name=args.name, triangles=args.triangles, fmt=args.fmt), indent=2))
    elif args.command == "convert":
        print(json.dumps(cli.convert_asset(args.mesh, name=args.name, target_format=args.fmt), indent=2))
    elif args.command == "gpu-status":
        print(json.dumps(cli.gpu_status(), indent=2))
    elif args.command == "job-status":
        print(json.dumps(cli.get_job(args.job_id), indent=2))
    elif args.command == "download":
        p = cli.download_asset(args.job_id, args.output, package=args.package)
        print(json.dumps({"downloaded": str(p)}, indent=2))


if __name__ == "__main__":
    main()
