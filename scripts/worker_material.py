#!/usr/bin/env python3
"""Isolated GPU worker process for SUPRA-Tex material frontend (MoGe-2 + Qwen-Image-2.1 adapter)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_profile
from src.material_frontend import run_material_frontend


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--response", required=True)
    args = parser.parse_args()

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    cfg = load_profile(req.get("profile", "balanced"), req.get("overrides"))

    out = run_material_frontend(
        condition_rgba_path=req["condition_rgba"],
        condition_rgb_path=req["condition_rgb"],
        output_dir=req["output_dir"],
        cfg=cfg,
        user_albedo_path=req.get("user_albedo_path"),
        user_mra_path=req.get("user_mra_path"),
    )
    Path(args.response).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
