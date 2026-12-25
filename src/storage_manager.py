"""Checkpoint storage, SSD caching, optional Google Drive persistence, and integrity verification."""
from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open

from .config import DEFAULT_CACHE_DIR

logger = logging.getLogger(__name__)


def resolve_hf_token() -> str | None:
    """Resolve HF_TOKEN from environment or Colab Secrets without printing or storing it."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    try:
        from google.colab import userdata  # type: ignore
        val = userdata.get("HF_TOKEN")
        if val and val.strip():
            os.environ["HF_TOKEN"] = val.strip()
            return val.strip()
    except Exception:
        pass
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.is_file():
        val = token_path.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def verify_safetensors_file(path: Path) -> dict[str, Any]:
    """Verify safetensors header readability and tensor count without loading weights into RAM."""
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty safetensors file: {path}")
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        keys = list(reader.keys())
        if not keys:
            raise ValueError(f"Safetensors file has zero tensors: {path}")
        first = reader.get_slice(keys[0])
        return {
            "path": str(path),
            "size_mb": round(path.stat().st_size / (1024**2), 2),
            "tensor_count": len(keys),
            "sample_dtype": str(first.get_dtype()),
        }


class StorageManager:
    """Manages local SSD checkpoint cache, disk checks, resumable downloads, and optional Drive sync."""

    def __init__(
        self,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        drive_cache_dir: str | Path | None = None,
    ):
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.hub_cache_dir = self.cache_dir / "hub"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hub_cache_dir.mkdir(parents=True, exist_ok=True)
        self.drive_cache_dir = Path(drive_cache_dir).expanduser() if drive_cache_dir else None

        # Configure HF env AND update huggingface_hub.constants in case it was already imported
        os.environ["HF_HOME"] = str(self.cache_dir)
        os.environ["HF_HUB_CACHE"] = str(self.hub_cache_dir)
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
        try:
            import huggingface_hub.constants as _hf_const
            _hf_const.HF_HOME = str(self.cache_dir)
            _hf_const.HF_HUB_CACHE = str(self.hub_cache_dir)
        except Exception:
            pass

    def check_disk_space(self, required_gb: float) -> dict[str, float]:
        usage = shutil.disk_usage(self.cache_dir)
        free_gb = usage.free / (1024**3)
        total_gb = usage.total / (1024**3)
        if free_gb < required_gb:
            raise OSError(
                f"Insufficient local SSD space in {self.cache_dir}: "
                f"{free_gb:.1f} GB free, need at least {required_gb:.1f} GB."
            )
        return {"total_gb": round(total_gb, 2), "free_gb": round(free_gb, 2)}

    def sync_from_drive(self, repo_folder_name: str) -> bool:
        """If Google Drive persistent cache exists and has the repo snapshot, copy to local SSD."""
        if not self.drive_cache_dir or not self.drive_cache_dir.is_dir():
            return False
        src = self.drive_cache_dir / "hub" / repo_folder_name
        dst = self.hub_cache_dir / repo_folder_name
        if src.is_dir() and not dst.exists():
            logger.info("Restoring cached checkpoint from Google Drive to local SSD: %s", repo_folder_name)
            shutil.copytree(src, dst, dirs_exist_ok=True)
            return True
        return False

    def sync_to_drive(self, repo_folder_name: str) -> bool:
        """Persist local SSD checkpoint cache to Google Drive when configured."""
        if not self.drive_cache_dir:
            return False
        src = self.hub_cache_dir / repo_folder_name
        if not src.is_dir():
            return False
        dst = self.drive_cache_dir / "hub" / repo_folder_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            logger.info("Persisting checkpoint cache to Google Drive: %s", repo_folder_name)
            shutil.copytree(src, dst, dirs_exist_ok=True)
            return True
        return False

    def ensure_snapshot(
        self,
        repo_id: str,
        *,
        allow_patterns: list[str] | None = None,
        revision: str | None = None,
        required_disk_gb: float = 2.0,
        verify_safetensors: bool = True,
    ) -> Path:
        """Download or reuse a Hugging Face repository snapshot with integrity verification."""
        self.check_disk_space(required_disk_gb)
        folder_key = f"models--{repo_id.replace('/', '--')}"
        self.sync_from_drive(folder_key)

        token = resolve_hf_token()
        path = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=allow_patterns,
                cache_dir=str(self.hub_cache_dir),
                token=token,
            )
        )
        if verify_safetensors:
            st_files = list(path.rglob("*.safetensors"))
            for st in st_files:
                verify_safetensors_file(st)
        self.sync_to_drive(folder_key)
        return path

    def ensure_file(
        self,
        repo_id: str,
        filename: str,
        *,
        revision: str | None = None,
        required_disk_gb: float = 1.0,
    ) -> Path:
        self.check_disk_space(required_disk_gb)
        token = resolve_hf_token()
        path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                cache_dir=str(self.hub_cache_dir),
                token=token,
            )
        )
        if path.suffix == ".safetensors":
            verify_safetensors_file(path)
        return path

    def cache_inventory(self) -> dict[str, Any]:
        repos = []
        total_bytes = 0
        if self.hub_cache_dir.is_dir():
            for d in sorted(self.hub_cache_dir.glob("models--*")):
                blobs_dir = d / "blobs"
                if blobs_dir.is_dir():
                    sz = sum(f.stat().st_size for f in blobs_dir.iterdir() if f.is_file())
                else:
                    sz = sum(f.stat().st_size for f in d.rglob("*") if f.is_file() and not f.is_symlink())
                total_bytes += sz
                repos.append({"repo": d.name.replace("models--", "").replace("--", "/"), "size_gb": round(sz / (1024**3), 2)})
        disk = shutil.disk_usage(self.cache_dir)
        return {
            "cache_dir": str(self.cache_dir),
            "drive_cache_dir": str(self.drive_cache_dir) if self.drive_cache_dir else None,
            "total_cached_gb": round(total_bytes / (1024**3), 2),
            "disk_free_gb": round(disk.free / (1024**3), 2),
            "cached_repos": repos,
        }
