#!/usr/bin/env python3
"""Repackage compiled CUDA extensions from site-packages into valid PEP-427 wheels for fast Colab installs."""
from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata as metadata
import io
import json
import sys
import zipfile
from pathlib import Path

import torch

PACKAGES = [
    "flash-attn",
    "o-voxel",
    "nvdiffrast",
    "cumesh",
    "flex-gemm",
    "fillhole-cpp",
    "cudavoxelize",
    "direct3d-texture-voxelization",
]


def _sha256_b64(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def pack_installed_wheel(pkg_name: str, out_dir: Path) -> dict:
    dist = metadata.distribution(pkg_name)
    dist_info = Path(dist._path)
    site_root = dist_info.parent
    norm_name = dist.metadata["Name"].replace("-", "_")
    version = dist.version
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl_name = f"{norm_name}-{version}-{py_tag}-{py_tag}-linux_x86_64.whl"
    whl_path = out_dir / whl_name

    # Collect every file from RECORD except direct_url.json / INSTALLER / RECORD itself
    record_rows = []
    files = list(dist.files or [])
    if not files:
        raise RuntimeError(f"No RECORD files found for {pkg_name}")

    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        seen = set()
        for rel in files:
            rel_str = rel.as_posix()
            if rel_str.endswith("/RECORD") or rel_str.endswith("/direct_url.json") or "__pycache__" in rel_str:
                continue
            if rel_str in seen:
                continue
            abs_path = site_root / rel_str
            if not abs_path.is_file():
                continue
            seen.add(rel_str)
            data = abs_path.read_bytes()
            # Ensure WHEEL tag matches our exact platform/python ABI
            if rel_str.endswith("/WHEEL"):
                wheel_meta = (
                    "Wheel-Version: 1.0\n"
                    "Generator: ai-3d-asset-generator-l4-repacker\n"
                    "Root-Is-Purelib: false\n"
                    f"Tag: {py_tag}-{py_tag}-linux_x86_64\n"
                ).encode("utf-8")
                data = wheel_meta
            zf.writestr(rel_str, data)
            record_rows.append((rel_str, _sha256_b64(data), str(len(data))))

        # Write clean RECORD
        record_rel = f"{dist_info.name}/RECORD"
        record_rows.append((record_rel, "", ""))
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerows(record_rows)
        zf.writestr(record_rel, buf.getvalue().encode("utf-8"))

    file_sha = hashlib.sha256(whl_path.read_bytes()).hexdigest()
    return {
        "package": pkg_name,
        "version": version,
        "filename": whl_name,
        "size_mb": round(whl_path.stat().st_size / (1024**2), 2),
        "sha256": file_sha,
    }


def main() -> None:
    out_dir = Path("/content/AI-3D-Asset-Generator-L4/wheels")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "py_tag": f"cp{sys.version_info.major}{sys.version_info.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "arch": "sm_89 (NVIDIA L4 Ada Lovelace; FA2 sm_80 compatible)",
        "wheels": [],
    }
    for pkg in PACKAGES:
        info = pack_installed_wheel(pkg, out_dir)
        manifest["wheels"].append(info)
        print(f"Packed {info['filename']} ({info['size_mb']} MB)", flush=True)
    (out_dir / "wheels_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Manifest written:", out_dir / "wheels_manifest.json")


if __name__ == "__main__":
    main()
