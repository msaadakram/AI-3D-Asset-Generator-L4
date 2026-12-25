"""Image preprocessing and MIT-licensed BiRefNet foreground segmentation for Direct3D-V3 and SUPRA-Tex."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .memory_manager import release_gpu_memory

logger = logging.getLogger(__name__)


def has_meaningful_alpha(image: Image.Image) -> bool:
    """Return True if an RGBA image already has a non-trivial transparent background."""
    if image.mode != "RGBA":
        return False
    alpha = np.asarray(image.getchannel("A"), dtype=np.uint8)
    transparent_ratio = float((alpha < 20).mean())
    opaque_ratio = float((alpha > 200).mean())
    return transparent_ratio >= 0.02 and opaque_ratio >= 0.02


def crop_canonical_square(rgba: Image.Image, pad_ratio: float = 1.1, max_side: int = 1024) -> Image.Image:
    """Crop RGBA foreground to a centered square matching SUPRA-Tex's canonical framing."""
    rgba = rgba.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    alpha = arr[..., 3]
    fg = np.argwhere(alpha > int(0.8 * 255))
    if not fg.size:
        fg = np.argwhere(alpha > 16)
    if not fg.size:
        raise ValueError("Foreground alpha mask is empty; cannot crop object.")

    y0, x0 = int(fg[:, 0].min()), int(fg[:, 1].min())
    y1, x1 = int(fg[:, 0].max()), int(fg[:, 1].max())
    side = max(1, int(max(x1 - x0, y1 - y0) * pad_ratio))
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0

    # Pad onto transparent canvas so cropping outside original image edges stays transparent
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(rgba, (-left, -top))

    if max_side and side != max_side:
        canvas = canvas.resize((max_side, max_side), Image.Resampling.LANCZOS)
    return canvas


def premultiply_black(rgba: Image.Image) -> Image.Image:
    """Composite straight RGBA over black background (expected by MoGe-2 / condition_rgb)."""
    arr = np.asarray(rgba.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = np.clip(arr[..., :3] * arr[..., 3:4], 0.0, 1.0)
    return Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")


class BiRefNetSegmenter:
    """MIT-licensed ZhengPeng7/BiRefNet foreground segmenter with immediate GPU cleanup."""

    def __init__(self, repo_id: str = "ZhengPeng7/BiRefNet", cache_dir: str | Path | None = None):
        self.repo_id = repo_id
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.transform = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    @torch.inference_mode()
    def segment(self, image: Image.Image, device: str = "cuda") -> Image.Image:
        from transformers import AutoModelForImageSegmentation

        rgb = image.convert("RGB")
        dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        model = AutoModelForImageSegmentation.from_pretrained(
            self.repo_id,
            trust_remote_code=True,
            cache_dir=self.cache_dir,
        ).eval()
        try:
            model.to(dev)
            batch = self.transform(rgb).unsqueeze(0).to(dev)
            if dev.startswith("cuda"):
                with torch.autocast("cuda", dtype=torch.float16):
                    pred = model(batch)[-1]
            else:
                pred = model(batch)[-1]
            alpha = pred.sigmoid()[0, 0].float().cpu().numpy()
        finally:
            model.to("cpu")
            del model
            release_gpu_memory()

        mask = Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8), mode="L")
        mask = mask.resize(rgb.size, Image.Resampling.LANCZOS)
        out = rgb.copy()
        out.putalpha(mask)
        return out


def preprocess_reference_image(
    image_path: str | Path,
    output_dir: str | Path,
    *,
    birefnet_repo_id: str = "ZhengPeng7/BiRefNet",
    cache_dir: str | Path | None = None,
    device: str = "cuda",
    force_remove_bg: bool = False,
) -> dict[str, Any]:
    """Prepare clean RGBA cutouts and canonical 1024x1024 frames for both Direct3D-V3 and SUPRA-Tex."""
    src = Path(image_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Reference image not found: {src}")

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as raw:
        raw.load()
        orig_size = raw.size
        if not force_remove_bg and has_meaningful_alpha(raw):
            rgba_full = raw.convert("RGBA")
            bg_source = "input_alpha"
        else:
            logger.info("Removing background with BiRefNet (%s)...", birefnet_repo_id)
            segmenter = BiRefNetSegmenter(repo_id=birefnet_repo_id, cache_dir=cache_dir)
            rgba_full = segmenter.segment(raw, device=device)
            bg_source = "birefnet"

    # Downscale oversized inputs gracefully before cropping (keeps crisp 1024px foreground)
    if max(rgba_full.size) > 2048:
        scale = 2048.0 / max(rgba_full.size)
        rgba_full = rgba_full.resize(
            (int(rgba_full.width * scale), int(rgba_full.height * scale)),
            Image.Resampling.LANCZOS,
        )

    direct3d_rgba_path = out_dir / "direct3d_rgba.png"
    rgba_full.save(direct3d_rgba_path)

    condition_rgba = crop_canonical_square(rgba_full, pad_ratio=1.1, max_side=1024)
    condition_rgb = premultiply_black(condition_rgba)

    condition_rgba_path = out_dir / "condition_rgba.png"
    condition_rgb_path = out_dir / "condition_rgb.png"
    condition_rgba.save(condition_rgba_path)
    condition_rgb.save(condition_rgb_path)

    alpha_arr = np.asarray(condition_rgba.getchannel("A"), dtype=np.uint8)
    trusted_fraction = float((alpha_arr >= 254).mean())

    return {
        "source_image": str(src),
        "original_size": list(orig_size),
        "foreground_source": bg_source,
        "direct3d_rgba": str(direct3d_rgba_path),
        "condition_rgba": str(condition_rgba_path),
        "condition_rgb": str(condition_rgb_path),
        "trusted_alpha_fraction": round(trusted_fraction, 4),
    }
