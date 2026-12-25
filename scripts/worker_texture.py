#!/usr/bin/env python3
"""Isolated GPU worker process for SUPRA-Tex 3D PBR completion and chunked baking."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_profile
from src.texture_engine import run_supratex_completion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--response", required=True)
    args = parser.parse_args()

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    cfg = load_profile(req.get("profile", "balanced"), req.get("overrides"))

    out = run_supratex_completion(
        input_dir=req["input_dir"],
        output_glb_path=req["output_glb"],
        cfg=cfg,
        material_source=req.get("material_source", "supratex_completion"),
    )
    Path(args.response).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
