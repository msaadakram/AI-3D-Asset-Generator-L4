# AGENTS.md — Coding Agent Guide for AI-3D-Asset-Generator-L4

## Purpose
This repository implements an NVIDIA L4 (24 GB, Ada Lovelace SM 8.9) optimized AI 3D asset generation system combining **Direct3D-V3 1.1** (`wushuang98/Direct3D-V3-1.1` + `wushuang98/VecShape`) for high-detail geometry and **SUPRA-Tex** (`supra3d/supra-tex`) for image-aligned PBR materials and 3D texture completion, followed by **headless Blender 4.0.2** game-ready optimization.

## Quick Commands for Coding Agents

### 1. CLI Client (Remote FastAPI or `--local`)
```bash
python client/client.py generate \
  --image sheru_bhai.png \
  --name sheru_bhai \
  --asset-type character \
  --profile balanced \
  --triangles 15000 \
  --format glb
```

### 2. Python SDK
```python
from client.sdk import AssetGeneratorClient
cli = AssetGeneratorClient(base_url="http://127.0.0.1:8000", api_key=os.environ.get("ASSET_API_KEY"))
res = cli.generate("sheru_bhai.png", name="sheru_bhai", asset_type="character", profile="balanced", triangles=15000, fmt="glb", download_to="./sheru_bhai.glb")
```

### 3. MCP Server (`mcp/server.py`)
Run `python mcp/server.py` (stdio transport) with `ASSET_API_URL` and optional `ASSET_API_KEY`.
Available tools:
- `generate_3d_asset`
- `generate_mesh`
- `generate_texture`
- `optimize_mesh`
- `convert_asset`
- `get_gpu_status`
- `get_job_status`
- `download_asset`

## Critical Engineering Rules
1. **24 GB L4 VRAM Management**: Never load geometry and texture pipelines simultaneously. Keep `subprocess_isolation: true` and `low_vram: true` so every stage exits with 0 MiB retained VRAM.
2. **Attention Backend**: NVIDIA L4 is Ada Lovelace (SM 8.9). Use FlashAttention-2 or PyTorch SDPA. **Never enable FlashAttention-3** (Hopper-only).
3. **Commercial Licensing**: Read `LICENSE_REPORT.md` before shipping mobile game assets. Use `license_mode="commercial_safe"` to block non-commercial components (`Qwen-Image-2.1`, `supra-tex/material`, `MoGe-2`, `Qwen-Image-2.1-Turbo`, `nvdiffrast`) unless explicit legal waivers exist.
4. **Secrets**: Read `HF_TOKEN`, `ASSET_API_KEY`, and `NGROK_AUTHTOKEN` exclusively from Google Colab Secrets or environment variables. Never hardcode or print secret values.
5. **Quality Preservation**: OOM recovery never silently degrades output quality unless `allow_quality_reduction_on_oom=True` is explicitly authorized.
