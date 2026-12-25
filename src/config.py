"""Configuration loader, quality profiles, and game asset polygon budgets."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = PROJECT_ROOT / "configs"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"
DIRECT3D_REPO_DIR = THIRD_PARTY_DIR / "Direct3D-V3"
VECSHAPE_REPO_DIR = THIRD_PARTY_DIR / "VecShape"
SUPRATEX_REPO_DIR = THIRD_PARTY_DIR / "SUPRA-Tex"
DEFAULT_CACHE_DIR = Path(os.environ.get("ASSET_GEN_CACHE_DIR", str(PROJECT_ROOT / "cache" / "hf")))
DEFAULT_OUTPUT_DIR = Path(os.environ.get("ASSET_GEN_OUTPUT_DIR", str(PROJECT_ROOT / "outputs")))
DEFAULT_LOGS_DIR = Path(os.environ.get("ASSET_GEN_LOGS_DIR", str(PROJECT_ROOT / "logs")))
DEFAULT_BENCHMARKS_DIR = Path(os.environ.get("ASSET_GEN_BENCHMARKS_DIR", str(PROJECT_ROOT / "benchmarks")))

# Game asset polygon budgets (min, default, max triangles)
ASSET_POLYGON_BUDGETS: dict[str, dict[str, int]] = {
    "character": {"min": 8000, "default": 15000, "max": 20000},
    "main_character": {"min": 8000, "default": 15000, "max": 20000},
    "enemy": {"min": 5000, "default": 8500, "max": 12000},
    "enemy_character": {"min": 5000, "default": 8500, "max": 12000},
    "vehicle": {"min": 2000, "default": 5000, "max": 8000},
    "building": {"min": 1000, "default": 3000, "max": 5000},
    "obstacle": {"min": 500, "default": 1200, "max": 2000},
    "tree": {"min": 1000, "default": 2500, "max": 5000},
    "prop": {"min": 100, "default": 600, "max": 1000},
    "small_prop": {"min": 100, "default": 600, "max": 1000},
}

SUPPORTED_OUTPUT_FORMATS = ("glb", "gltf", "fbx", "obj", "ply")
SUPPORTED_PROFILES = ("fast", "balanced", "ultra")
SUPPORTED_MESH_RESOLUTIONS = (512, 1024, 1536)
SUPPORTED_TEXTURE_RESOLUTIONS = (1024, 2048, 4096)


@dataclass
class GeometryConfig:
    mesh_resolution: int = 1024
    vecshape_steps: int = 50
    vecshape_guidance_scale: float = 5.0
    vecshape_num_latents: int = 4096
    direct3d_steps: dict[int, int] = field(default_factory=lambda: {512: 25, 1024: 25})
    direct3d_guidance_scale: dict[int, float] = field(default_factory=lambda: {512: 5.0, 1024: 5.0})
    time_shift: float = 1.0
    max_tokens: int = 180_000
    target_highres_faces: int = 500_000
    use_qwen_normal_enhance: bool = False
    stage_wise_offload: bool = True
    vecshape_model_id: str = "wushuang98/VecShape"
    direct3d_model_id: str = "wushuang98/Direct3D-V3-1.1"
    image_encoder_override: str | None = None


@dataclass
class TextureConfig:
    native_voxel_resolution: int = 1024
    target_texture_resolution: int = 2048
    native_atlas_resolution: int = 2048
    texture_format: str = "png"
    completion_steps: int = 25
    decimation_target: int = 300_000
    use_depth_prefilter: bool = True
    remove_floaters: bool = True
    refine_visible_texture: bool = False
    gutter_padding: bool = True
    bake_chunk_size: int = 196_608
    upscale_texture: bool = False
    upscale_factor: int = 1
    supratex_repo_id: str = "supra3d/supra-tex"
    qwen_base_repo_id: str = "Qwen/Qwen-Image-2.1"
    trellis_vae_repo_id: str = "microsoft/TRELLIS.2-4B"
    moge_repo_id: str = "Ruicheng/moge-2-vitl-normal"
    birefnet_repo_id: str = "ZhengPeng7/BiRefNet"


@dataclass
class MemoryConfig:
    optimization_level: str = "enabled"
    cpu_offload: str = "auto"  # auto | on | off
    low_vram: bool = True
    subprocess_isolation: bool = True
    min_vram_headroom_gb: float = 2.5
    max_oom_retries: int = 3
    allow_quality_reduction_on_oom: bool = False
    max_vram_gb: float | None = None


@dataclass
class InferenceConfig:
    precision: str = "bf16"  # bf16 | fp16
    enable_tf32: bool = True
    attention_backend: str = "auto"  # auto | flash_attn | sdpa
    torch_compile: bool = False
    cuda_graphs: bool = False
    seed: int = 42


@dataclass
class OptimizationConfig:
    enable_blender: bool = True
    default_asset_type: str = "character"
    target_triangles: int | None = None
    generate_lods: bool = True
    generate_collision: bool = True
    unity_compatible: bool = True
    output_format: str = "glb"
    bake_normal_map: bool = True
    bake_ao_map: bool = True
    normalize_scale_meters: float = 1.0


@dataclass
class PipelineConfig:
    profile: str = "balanced"
    description: str = ""
    license_mode: str = "research"  # research | commercial_safe
    commercial_waivers: dict[str, bool] = field(default_factory=dict)
    cache_dir: str = str(DEFAULT_CACHE_DIR)
    drive_cache_dir: str | None = None
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    texture: TextureConfig = field(default_factory=TextureConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)

    def resolve_target_triangles(self, asset_type: str | None = None) -> int:
        if self.optimization.target_triangles is not None:
            return int(self.optimization.target_triangles)
        key = (asset_type or self.optimization.default_asset_type or "prop").lower().strip()
        budget = ASSET_POLYGON_BUDGETS.get(key, ASSET_POLYGON_BUDGETS["prop"])
        return budget["default"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_profile(profile_name: str = "balanced", overrides: dict[str, Any] | None = None) -> PipelineConfig:
    """Load a YAML profile (`fast`, `balanced`, `ultra`) and apply optional overrides."""
    name = profile_name.lower().strip()
    if name not in SUPPORTED_PROFILES:
        raise ValueError(f"Unsupported profile {profile_name!r}; choose from {SUPPORTED_PROFILES}")
    yaml_path = CONFIGS_DIR / f"{name}.yaml"
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}

    def _build_section(cls, data: dict[str, Any]):
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    geo_data = dict(raw.get("geometry", {}))
    for map_key in ("direct3d_steps", "direct3d_guidance_scale"):
        if map_key in geo_data and isinstance(geo_data[map_key], dict):
            geo_data[map_key] = {int(k): v for k, v in geo_data[map_key].items()}

    cfg = PipelineConfig(
        profile=raw.get("profile", name),
        description=raw.get("description", ""),
        geometry=_build_section(GeometryConfig, geo_data),
        texture=_build_section(TextureConfig, raw.get("texture", {})),
        memory=_build_section(MemoryConfig, raw.get("memory", {})),
        inference=_build_section(InferenceConfig, raw.get("inference", {})),
        optimization=_build_section(OptimizationConfig, raw.get("optimization", {})),
    )

    if overrides:
        apply_overrides(cfg, overrides)
    return cfg


def apply_overrides(cfg: PipelineConfig, overrides: dict[str, Any]) -> PipelineConfig:
    """Apply flat or nested overrides to a PipelineConfig."""
    flat_map = {
        "mesh_resolution": ("geometry", "mesh_resolution"),
        "max_tokens": ("geometry", "max_tokens"),
        "use_qwen_normal_enhance": ("geometry", "use_qwen_normal_enhance"),
        "texture_resolution": ("texture", "target_texture_resolution"),
        "native_atlas_resolution": ("texture", "native_atlas_resolution"),
        "upscale_texture": ("texture", "upscale_texture"),
        "upscale_factor": ("texture", "upscale_factor"),
        "refine_visible_texture": ("texture", "refine_visible_texture"),
        "bake_chunk_size": ("texture", "bake_chunk_size"),
        "completion_steps": ("texture", "completion_steps"),
        "seed": ("inference", "seed"),
        "attention_backend": ("inference", "attention_backend"),
        "precision": ("inference", "precision"),
        "torch_compile": ("inference", "torch_compile"),
        "cpu_offload": ("memory", "cpu_offload"),
        "low_vram": ("memory", "low_vram"),
        "max_vram_gb": ("memory", "max_vram_gb"),
        "optimization_level": ("memory", "optimization_level"),
        "allow_quality_reduction_on_oom": ("memory", "allow_quality_reduction_on_oom"),
        "target_triangles": ("optimization", "target_triangles"),
        "asset_type": ("optimization", "default_asset_type"),
        "output_format": ("optimization", "output_format"),
        "enable_blender": ("optimization", "enable_blender"),
        "generate_lods": ("optimization", "generate_lods"),
        "generate_collision": ("optimization", "generate_collision"),
        "unity_compatible": ("optimization", "unity_compatible"),
    }
    for key, val in overrides.items():
        if val is None:
            continue
        if key in ("license_mode", "cache_dir", "drive_cache_dir", "output_dir", "commercial_waivers"):
            setattr(cfg, key, val)
        elif key == "inference_steps":
            step_int = int(val)
            cfg.geometry.direct3d_steps = {r: step_int for r in SUPPORTED_MESH_RESOLUTIONS}
            cfg.texture.completion_steps = step_int
        elif key == "guidance_scale":
            g = float(val)
            cfg.geometry.vecshape_guidance_scale = g
            cfg.geometry.direct3d_guidance_scale = {r: g for r in SUPPORTED_MESH_RESOLUTIONS}
        elif key in flat_map:
            sec, attr = flat_map[key]
            setattr(getattr(cfg, sec), attr, val)
            if key == "texture_resolution":
                # Keep native atlas capped at 4096; upscale if user asked > 4096
                req = int(val)
                if req <= 4096:
                    cfg.texture.native_atlas_resolution = req
                else:
                    cfg.texture.native_atlas_resolution = 4096
                    cfg.texture.upscale_texture = True
                    cfg.texture.upscale_factor = max(2, req // 4096)
        elif hasattr(cfg, key) and isinstance(val, dict):
            sub = getattr(cfg, key)
            for sk, sv in val.items():
                if hasattr(sub, sk) and sv is not None:
                    setattr(sub, sk, sv)
    return cfg


def list_profiles() -> dict[str, dict[str, Any]]:
    return {name: load_profile(name).to_dict() for name in SUPPORTED_PROFILES}
