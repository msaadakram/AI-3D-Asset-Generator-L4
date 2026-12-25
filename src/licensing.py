"""Commercial licensing enforcement and provenance manifest generation."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


class CommercialLicenseViolationError(RuntimeError):
    """Raised when commercial_safe mode blocks a non-commercial or unwaived component."""

    def __init__(self, blocked: list[dict[str, Any]]):
        self.blocked = blocked
        lines = ["Commercial-safe mode blocked restricted components:"]
        for item in blocked:
            lines.append(
                f"  - {item['component']} ({item['license']}): {item['reason']} "
                f"[waiver={item.get('waiver_key')}, alternative={item.get('alternative')}]"
            )
        super().__init__("\n".join(lines))


@dataclass(frozen=True)
class ComponentLicense:
    component: str
    source: str
    license_name: str
    commercial_studio_assets: str  # yes | conditional | no
    hosted_commercial_api: str     # yes | conditional | no
    waiver_key: str | None
    alternative: str
    notice: str


COMPONENT_LICENSES: dict[str, ComponentLicense] = {
    "direct3d_v3_code": ComponentLicense(
        component="direct3d_v3_code",
        source="https://github.com/DreamTechAI/Direct3D-V3",
        license_name="MIT",
        commercial_studio_assets="yes",
        hosted_commercial_api="yes",
        waiver_key=None,
        alternative="N/A",
        notice="Direct3D-V3: Copyright (c) 2026 Direct3D-V3 contributors, MIT License.",
    ),
    "direct3d_v3_weights": ComponentLicense(
        component="direct3d_v3_weights",
        source="https://huggingface.co/wushuang98/Direct3D-V3-1.1",
        license_name="MIT",
        commercial_studio_assets="yes",
        hosted_commercial_api="yes",
        waiver_key=None,
        alternative="N/A",
        notice="Direct3D-V3 1.1 weights: MIT License.",
    ),
    "dinov3_vith16plus": ComponentLicense(
        component="dinov3_vith16plus",
        source="https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m",
        license_name="Meta DINOv3 License Agreement (gated)",
        commercial_studio_assets="conditional",
        hosted_commercial_api="conditional",
        waiver_key="allow_dinov3",
        alternative="Obtain Meta DINOv3 access approval and verify DINOv3 License compliance.",
        notice="Meta DINOv3: Licensed under the DINOv3 License Agreement (Meta Platforms, Inc.).",
    ),
    "vecshape": ComponentLicense(
        component="vecshape",
        source="https://github.com/DreamTechAI/VecShape & https://huggingface.co/wushuang98/VecShape",
        license_name="MIT AND Tencent Hunyuan FlashVDM Community License (EU/UK/KR excluded, <=1M MAU)",
        commercial_studio_assets="conditional",
        hosted_commercial_api="conditional",
        waiver_key="allow_flashvdm_terms",
        alternative="Supply your own coarse mesh via --coarse-mesh to bypass VecShape.",
        notice="VecShape includes FlashVDM code: Tencent Hunyuan FlashVDM Community License (Copyright 2025 Tencent; excludes EU/UK/South Korea; >1M MAU requires separate license).",
    ),
    "dinov2_large": ComponentLicense(
        component="dinov2_large",
        source="https://huggingface.co/facebook/dinov2-large",
        license_name="Apache-2.0",
        commercial_studio_assets="yes",
        hosted_commercial_api="yes",
        waiver_key=None,
        alternative="N/A",
        notice="DINOv2-Large: Apache License 2.0.",
    ),
    "qwen_image_21_turbo": ComponentLicense(
        component="qwen_image_21_turbo",
        source="https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo",
        license_name="Qwen Research License Agreement (Non-Commercial Only)",
        commercial_studio_assets="no",
        hosted_commercial_api="no",
        waiver_key="qwen_commercial_license",
        alternative="Disable normal-map enhancement (--no-enhance) or obtain commercial Qwen license.",
        notice="Qwen-Image-2.1-Turbo: Qwen RESEARCH LICENSE AGREEMENT (Non-Commercial Only, Copyright 2026 Hangzhou Tongyi Laboratory).",
    ),
    "supratex_code": ComponentLicense(
        component="supratex_code",
        source="https://github.com/Supra-3D/SUPRA-Tex",
        license_name="MIT (+ third-party MIT/Apache-2.0 notices)",
        commercial_studio_assets="yes",
        hosted_commercial_api="yes",
        waiver_key=None,
        alternative="N/A",
        notice="SUPRA-Tex source: Copyright (c) 2026 SUPRA-Tex Authors, MIT License (see THIRD_PARTY_NOTICES.md).",
    ),
    "supratex_completion": ComponentLicense(
        component="supratex_completion",
        source="https://huggingface.co/supra3d/supra-tex/tree/main/completion",
        license_name="MIT (HF completion/LICENSE) / SUPRA-Tex Model License v1.0 (internal studio assets OK; paid hosted API prohibited)",
        commercial_studio_assets="yes",
        hosted_commercial_api="no",
        waiver_key="supratex_hosted_api_license",
        alternative="Use internally for studio game asset production; do not expose as a commercial paid inference API.",
        notice="SUPRA-Tex completion weights: MIT (HF bundle) / SUPRA-Tex Model License v1.0 (internal business asset generation permitted under Section 4(a)).",
    ),
    "supratex_material_adapter": ComponentLicense(
        component="supratex_material_adapter",
        source="https://huggingface.co/supra3d/supra-tex/tree/main/material",
        license_name="Qwen Research License Agreement (Non-Commercial Only)",
        commercial_studio_assets="no",
        hosted_commercial_api="no",
        waiver_key="qwen_commercial_license",
        alternative="Supply commercial albedo.png/mra.png maps or use Direct3D-V3 1.1 MIT albedo + studio PBR authoring.",
        notice="SUPRA-Tex Material Adapter: Qwen RESEARCH LICENSE AGREEMENT (Non-Commercial Only, Copyright 2026 Hangzhou Tongyi Laboratory).",
    ),
    "qwen_image_21_base": ComponentLicense(
        component="qwen_image_21_base",
        source="https://huggingface.co/Qwen/Qwen-Image-2.1",
        license_name="Qwen Research License Agreement (Non-Commercial Only)",
        commercial_studio_assets="no",
        hosted_commercial_api="no",
        waiver_key="qwen_commercial_license",
        alternative="Supply commercial albedo.png/mra.png maps or obtain commercial Qwen license.",
        notice="Qwen-Image-2.1: Qwen RESEARCH LICENSE AGREEMENT (Non-Commercial Only).",
    ),
    "trellis2_vaes": ComponentLicense(
        component="trellis2_vaes",
        source="https://huggingface.co/microsoft/TRELLIS.2-4B",
        license_name="MIT",
        commercial_studio_assets="yes",
        hosted_commercial_api="yes",
        waiver_key=None,
        alternative="N/A",
        notice="Microsoft TRELLIS.2-4B VAEs: Copyright (c) Microsoft Corporation, MIT License.",
    ),
    "moge2": ComponentLicense(
        component="moge2",
        source="https://huggingface.co/Ruicheng/moge-2-vitl-normal",
        license_name="CC-BY-NC-SA-4.0 (Non-Commercial Only)",
        commercial_studio_assets="no",
        hosted_commercial_api="no",
        waiver_key="moge2_commercial_license",
        alternative="Use analytical silhouette-calibrated pinhole camera estimation (built into mesh_alignment.py).",
        notice="MoGe-2 checkpoint: CC-BY-NC-SA-4.0 (Non-Commercial ShareAlike).",
    ),
    "birefnet": ComponentLicense(
        component="birefnet",
        source="https://huggingface.co/ZhengPeng7/BiRefNet",
        license_name="MIT",
        commercial_studio_assets="yes",
        hosted_commercial_api="yes",
        waiver_key=None,
        alternative="N/A",
        notice="BiRefNet: MIT License.",
    ),
    "nvdiffrast": ComponentLicense(
        component="nvdiffrast",
        source="https://github.com/NVlabs/nvdiffrast",
        license_name="NVIDIA Source Code License-NC (Non-Commercial Only)",
        commercial_studio_assets="no",
        hosted_commercial_api="no",
        waiver_key="allow_nvdiffrast_nc",
        alternative="Use Blender 4.0.2 headless baker (GPL CLI, user owns outputs) or obtain NVIDIA commercial license.",
        notice="NVlabs nvdiffrast: NVIDIA Source Code License (Non-Commercial Research/Evaluation).",
    ),
    "flash_attn_2": ComponentLicense(
        component="flash_attn_2",
        source="https://github.com/Dao-AILab/flash-attention",
        license_name="BSD-3-Clause",
        commercial_studio_assets="yes",
        hosted_commercial_api="yes",
        waiver_key=None,
        alternative="PyTorch SDPA (BSD-3-Clause)",
        notice="FlashAttention-2: BSD-3-Clause License.",
    ),
    "blender_cli": ComponentLicense(
        component="blender_cli",
        source="https://www.blender.org/",
        license_name="GPL-3.0 (external CLI tool; exported 3D assets are unencumbered)",
        commercial_studio_assets="yes",
        hosted_commercial_api="yes",
        waiver_key=None,
        alternative="N/A",
        notice="Blender 4.0.2 invoked as external headless CLI; generated assets remain user property.",
    ),
}


class LicenseGuard:
    """Enforces research vs commercial_safe policies before executing any pipeline stage."""

    def __init__(self, mode: str = "research", waivers: dict[str, bool] | None = None):
        mode = mode.lower().strip()
        if mode not in ("research", "commercial_safe"):
            raise ValueError(f"Unsupported license_mode {mode!r}; expected 'research' or 'commercial_safe'")
        self.mode = mode
        self.waivers = dict(waivers or {})

    def validate_components(
        self,
        components: list[str],
        *,
        hosted_commercial_api: bool = False,
    ) -> dict[str, Any]:
        blocked: list[dict[str, Any]] = []
        warnings: list[dict[str, Any]] = []
        used_records: list[dict[str, Any]] = []

        for cid in components:
            info = COMPONENT_LICENSES.get(cid)
            if info is None:
                warnings.append({"component": cid, "message": "Unregistered component; verify license manually."})
                continue
            used_records.append(asdict(info))
            perm = info.hosted_commercial_api if hosted_commercial_api else info.commercial_studio_assets
            if perm == "yes":
                continue
            waived = bool(info.waiver_key and self.waivers.get(info.waiver_key, False))
            if self.mode == "commercial_safe" and not waived:
                blocked.append(
                    {
                        "component": info.component,
                        "license": info.license_name,
                        "reason": (
                            "Non-commercial license blocks commercial use without explicit waiver."
                            if perm == "no"
                            else "Conditional license requires explicit user compliance acknowledgment."
                        ),
                        "waiver_key": info.waiver_key,
                        "alternative": info.alternative,
                    }
                )
            elif not waived:
                warnings.append(
                    {
                        "component": info.component,
                        "license": info.license_name,
                        "note": f"Allowed in research mode only (commercial_studio_assets={perm}).",
                    }
                )

        if blocked:
            raise CommercialLicenseViolationError(blocked)

        commercial_ok = all(
            (COMPONENT_LICENSES[c].commercial_studio_assets == "yes")
            or bool(COMPONENT_LICENSES[c].waiver_key and self.waivers.get(COMPONENT_LICENSES[c].waiver_key, False))
            for c in components
            if c in COMPONENT_LICENSES
        )
        return {
            "license_mode": self.mode,
            "commercial_use_permitted": commercial_ok,
            "waivers_applied": {k: v for k, v in self.waivers.items() if v},
            "components": used_records,
            "warnings": warnings,
        }

    def write_asset_license_package(self, output_dir: Path, audit: dict[str, Any]) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "LICENSE_INFO.json"
        txt_path = output_dir / "THIRD_PARTY_NOTICES.txt"
        json_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

        notices = [
            "AI 3D Asset Generation System - Asset License & Attribution Notice",
            f"License Mode: {audit['license_mode']}",
            f"Commercial Studio Use Permitted: {audit['commercial_use_permitted']}",
            "",
            "Components Used:",
        ]
        for rec in audit.get("components", []):
            notices.append(f"- {rec['component']}: {rec['license_name']} ({rec['source']})")
            notices.append(f"  Notice: {rec['notice']}")
        if audit.get("warnings"):
            notices.append("\nRestrictions / Warnings:")
            for w in audit["warnings"]:
                notices.append(f"- {w.get('component')}: {w.get('note') or w.get('message')}")
        txt_path.write_text("\n".join(notices) + "\n", encoding="utf-8")
        return json_path, txt_path
