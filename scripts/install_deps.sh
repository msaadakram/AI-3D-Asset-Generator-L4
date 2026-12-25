#!/usr/bin/env bash
# Idempotent NVIDIA L4 (Ada Lovelace SM 8.9) fast installer for Google Colab.
# Uses prebuilt wheels from GitHub Releases on matching Colab ABI (Python 3.13 + PyTorch 2.14 + CUDA 13.0)
# so setup finishes in ~20 seconds instead of 90+ minutes, with automatic source-build fallback.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WHEEL_RELEASE_BASE="${WHEEL_RELEASE_BASE:-https://github.com/msaadakram/AI-3D-Asset-Generator-L4/releases/download/v1.0.0-colab-l4-cp313-torch214-cu130}"
export TORCH_CUDA_ARCH_LIST="8.9"
# FlashAttention-2 uses sm_80 kernels which run natively on Ada Lovelace SM 8.9
export FLASH_ATTN_CUDA_ARCHS="80"
export MAX_JOBS="${MAX_JOBS:-8}"
export CXXFLAGS="-std=c++20"
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="${PROJECT_ROOT}/cache/flex_gemm_autotune.json"

mkdir -p "${PROJECT_ROOT}/third_party/ext_src" "${PROJECT_ROOT}/cache/hf" "${PROJECT_ROOT}/logs"

echo "[1/6] System packages & Blender 4.0.2..."
if ! command -v blender >/dev/null 2>&1 || ! python3.12 -c "import numpy" >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq blender python3-numpy ninja-build libgl1 libegl1 libgles2 xvfb libeigen3-dev
fi
blender --version | head -n 1

echo "[2/6] Python dependencies (preserving Colab PyTorch + CUDA)..."
pip install -q --no-input \
  trimesh pyfqmr kornia xatlas ninja plyfile ftfy easydict modelscope av \
  diffusers transformers accelerate safetensors timm einops peft \
  fastapi uvicorn pyngrok python-multipart httpx gradio \
  pytest pytest-asyncio mcp imageio imageio-ffmpeg

echo "[3/6] Clone official repositories (idempotent)..."
clone_repo() {
  local dir="$1" url="$2"
  if [ ! -d "$dir/.git" ]; then
    git clone --depth 1 "$url" "$dir"
  fi
}
clone_repo "${PROJECT_ROOT}/third_party/Direct3D-V3" "https://github.com/DreamTechAI/Direct3D-V3.git"
clone_repo "${PROJECT_ROOT}/third_party/VecShape" "https://github.com/DreamTechAI/VecShape.git"
clone_repo "${PROJECT_ROOT}/third_party/SUPRA-Tex" "https://github.com/Supra-3D/SUPRA-Tex.git"

echo "[4/6] Install VecShape & SUPRA-Tex Python packages..."
python3 -c "import vecshape" 2>/dev/null || \
  pip install -q --no-build-isolation --no-deps -e "${PROJECT_ROOT}/third_party/VecShape"

python3 -c "import supratex, moge, utils3d" 2>/dev/null || (
  pip install -q --no-build-isolation --no-deps \
    "${PROJECT_ROOT}/third_party/SUPRA-Tex/deployment/runtime/moge" \
    "${PROJECT_ROOT}/third_party/SUPRA-Tex/deployment/runtime/utils3d"
  pip install -q --no-build-isolation --no-deps -e "${PROJECT_ROOT}/third_party/SUPRA-Tex"
)

echo "[5/6] Install CUDA extensions (fast prebuilt Colab L4 wheels -> source fallback)..."
PY_TAG="$(python3 -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
TORCH_VER="$(python3 -c 'import torch; print(torch.__version__)')"
CUDA_VER="$(python3 -c 'import torch; print(torch.version.cuda or "")')"

install_prebuilt_if_matching() {
  if [ "${FORCE_SOURCE_BUILD:-0}" = "1" ]; then
    return 1
  fi
  if [ "$PY_TAG" != "cp313" ] || [[ "$CUDA_VER" != 13.* ]]; then
    echo "Runtime ABI ($PY_TAG / torch $TORCH_VER / cuda $CUDA_VER) differs from prebuilt cp313+cu130 wheels; using source build."
    return 1
  fi
  echo "Detected matching Colab L4 ABI ($PY_TAG / torch $TORCH_VER / cuda $CUDA_VER) — downloading prebuilt wheels!"
  local wheels=(
    "cudavoxelize:cudavoxelize-0.0.0-cp313-cp313-linux_x86_64.whl"
    "fillhole_cpp:fillhole_cpp-0.0.0-cp313-cp313-linux_x86_64.whl"
    "direct3d_texture_voxelization:direct3d_texture_voxelization-0.0.0-cp313-cp313-linux_x86_64.whl"
    "nvdiffrast.torch:nvdiffrast-0.4.0-cp313-cp313-linux_x86_64.whl"
    "cumesh:cumesh-0.0.1-cp313-cp313-linux_x86_64.whl"
    "flex_gemm:flex_gemm-1.0.0-cp313-cp313-linux_x86_64.whl"
    "o_voxel:o_voxel-0.0.1-cp313-cp313-linux_x86_64.whl"
    "flash_attn:flash_attn-2.8.4-cp313-cp313-linux_x86_64.whl"
  )
  local to_install=()
  for entry in "${wheels[@]}"; do
    local mod="${entry%%:*}"
    local whl="${entry#*:}"
    if ! python3 -c "import torch, ${mod}" >/dev/null 2>&1; then
      to_install+=("${WHEEL_RELEASE_BASE}/${whl}")
    fi
  done
  if [ "${#to_install[@]}" -eq 0 ]; then
    echo "All 8 CUDA extensions already installed!"
    return 0
  fi
  pip install --no-deps --force-reinstall "${to_install[@]}" || return 1
  if ! python3 -c "import torch, flash_attn, cudavoxelize, fillhole_cpp, direct3d_texture_voxelization, nvdiffrast.torch, cumesh, flex_gemm, o_voxel" >/dev/null 2>&1; then
    echo "Prebuilt wheel ABI did not match installed PyTorch ($TORCH_VER); falling back to source build."
    return 1
  fi
  return 0
}

if ! install_prebuilt_if_matching; then
  echo "Falling back to C++20 source compilation for SM 8.9..."
  python3 -c "import torch, cudavoxelize, direct3d_texture_voxelization" 2>/dev/null || \
    pip install --no-build-isolation --no-deps \
      "${PROJECT_ROOT}/third_party/Direct3D-V3/third_party/voxelization" \
      "${PROJECT_ROOT}/third_party/Direct3D-V3/third_party/fill_holes" \
      "${PROJECT_ROOT}/third_party/Direct3D-V3/third_party/texture_voxelization"

  EXT="${PROJECT_ROOT}/third_party/ext_src"
  clone_pin() {
    local name="$1" url="$2" rev="$3"
    if [ ! -d "$EXT/$name" ]; then
      git clone --no-checkout "$url" "$EXT/$name"
      git -C "$EXT/$name" checkout --detach "$rev"
      git -C "$EXT/$name" submodule update --init --recursive
    fi
  }
  clone_pin nvdiffrast https://github.com/NVlabs/nvdiffrast.git 253ac4fcea7de5f396371124af597e6cc957bfae
  clone_pin CuMesh https://github.com/JeffreyXiang/CuMesh.git ef40f3ae4612ea3ec934b4151e019dc95c5d276b
  clone_pin FlexGEMM https://github.com/JeffreyXiang/FlexGEMM.git b1965ad0ae4bc8488d13b5280afb54439ce27359
  clone_pin TRELLIS.2 https://github.com/microsoft/TRELLIS.2.git 5565d240c4a494caaf9ece7a554542b76ffa36d3

  for sp in "$EXT/CuMesh/setup.py" "$EXT/FlexGEMM/setup.py" "$EXT/TRELLIS.2/o-voxel/setup.py"; do
    [ -f "$sp" ] && sed -i 's/-std=c++17/-std=c++20/g' "$sp"
  done

  python3 -c "import torch, nvdiffrast.torch" 2>/dev/null || pip install --no-build-isolation --no-deps "$EXT/nvdiffrast"
  python3 -c "import torch, cumesh" 2>/dev/null || NVCC_APPEND_FLAGS="--extended-lambda" pip install --no-build-isolation --no-deps "$EXT/CuMesh"
  python3 -c "import torch, flex_gemm" 2>/dev/null || pip install --no-build-isolation --no-deps "$EXT/FlexGEMM"
  python3 -c "import torch, o_voxel" 2>/dev/null || \
    NVCC_APPEND_FLAGS="--extended-lambda -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__" \
    pip install --no-build-isolation --no-deps "$EXT/TRELLIS.2/o-voxel"

  if [ "${BUILD_FLASH_ATTN:-1}" = "1" ]; then
    python3 -c "import torch, flash_attn" 2>/dev/null || \
      FLASH_ATTN_CUDA_ARCHS="80" CXXFLAGS="-std=c++20" pip install --no-build-isolation --no-deps \
        git+https://github.com/Dao-AILab/flash-attention.git@edb5c76ee329b18ed95d1f7ea9aa522a1331ab7d
  fi
fi

echo "[6/6] Verifying all 12 CUDA extensions & packages..."
python3 -c "
import torch
import flash_attn, cudavoxelize, fillhole_cpp, direct3d_texture_voxelization, nvdiffrast.torch, cumesh, flex_gemm, o_voxel, vecshape, supratex, moge, utils3d
print('ALL 12 EXTENSIONS & PACKAGES READY! flash_attn:', flash_attn.__version__, '| GPU:', torch.cuda.get_device_name(0))
"
