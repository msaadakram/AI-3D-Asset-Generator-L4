"""Python SDK for remote FastAPI server or local direct L4 pipeline execution."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx


class AssetGeneratorClient:
    """Client SDK for AI 3D Asset Generator L4 FastAPI server."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 120.0,
    ):
        self.base_url = (base_url or os.environ.get("ASSET_API_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("ASSET_API_KEY")
        self.timeout_s = timeout_s

    def _headers(self) -> dict[str, str]:
        return {"X-API-Key": self.api_key} if self.api_key else {}

    def health(self) -> dict[str, Any]:
        with httpx.Client(timeout=30.0) as c:
            r = c.get(f"{self.base_url}/health")
            r.raise_for_status()
            return r.json()

    def gpu_status(self) -> dict[str, Any]:
        with httpx.Client(timeout=30.0) as c:
            r = c.get(f"{self.base_url}/gpu/status", headers=self._headers())
            r.raise_for_status()
            return r.json()

    def profiles(self) -> dict[str, Any]:
        with httpx.Client(timeout=30.0) as c:
            r = c.get(f"{self.base_url}/profiles", headers=self._headers())
            r.raise_for_status()
            return r.json()

    def get_job(self, job_id: str) -> dict[str, Any]:
        with httpx.Client(timeout=30.0) as c:
            r = c.get(f"{self.base_url}/jobs/{job_id}", headers=self._headers())
            r.raise_for_status()
            return r.json()

    def get_job_logs(self, job_id: str) -> dict[str, Any]:
        with httpx.Client(timeout=30.0) as c:
            r = c.get(f"{self.base_url}/jobs/{job_id}/logs", headers=self._headers())
            r.raise_for_status()
            return r.json()

    def wait_for_job(self, job_id: str, poll_interval_s: float = 2.0, max_wait_s: float = 3600.0) -> dict[str, Any]:
        t0 = time.time()
        while True:
            status = self.get_job(job_id)
            if status["status"] in ("completed", "failed", "cancelled"):
                return status
            if time.time() - t0 > max_wait_s:
                raise TimeoutError(f"Timed out waiting for job {job_id} after {max_wait_s}s")
            time.sleep(poll_interval_s)

    def download_asset(self, job_id: str, output_path: str | Path, *, package: bool = False) -> Path:
        dst = Path(output_path).expanduser().resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(timeout=300.0) as c:
            with c.stream("GET", f"{self.base_url}/jobs/{job_id}/download", params={"package": str(package).lower()}, headers=self._headers()) as r:
                r.raise_for_status()
                with dst.open("wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
        return dst

    def generate(
        self,
        image: str | Path,
        *,
        name: str = "asset",
        asset_type: str = "character",
        profile: str = "balanced",
        triangles: int | None = None,
        mesh_resolution: int | None = None,
        texture_resolution: int | None = None,
        seed: int = 42,
        fmt: str = "glb",
        existing_mesh: str | Path | None = None,
        license_mode: str = "research",
        wait: bool = True,
        download_to: str | Path | None = None,
    ) -> dict[str, Any]:
        img_p = Path(image).expanduser().resolve()
        data: dict[str, Any] = {
            "asset_name": name,
            "asset_type": asset_type,
            "profile": profile,
            "seed": str(seed),
            "output_format": fmt,
            "license_mode": license_mode,
        }
        if triangles is not None:
            data["target_triangles"] = str(triangles)
        if mesh_resolution is not None:
            data["mesh_resolution"] = str(mesh_resolution)
        if texture_resolution is not None:
            data["texture_resolution"] = str(texture_resolution)

        files: dict[str, Any] = {"image": (img_p.name, img_p.read_bytes(), "application/octet-stream")}
        if existing_mesh:
            mp = Path(existing_mesh).expanduser().resolve()
            files["existing_mesh"] = (mp.name, mp.read_bytes(), "application/octet-stream")

        with httpx.Client(timeout=self.timeout_s) as c:
            r = c.post(f"{self.base_url}/generate", data=data, files=files, headers=self._headers())
            r.raise_for_status()
            submitted = r.json()

        if not wait:
            return submitted
        final = self.wait_for_job(submitted["job_id"])
        if download_to and final["status"] == "completed":
            saved = self.download_asset(submitted["job_id"], download_to)
            final["downloaded_to"] = str(saved)
        return final

    def generate_mesh(self, image: str | Path, *, name: str = "mesh", profile: str = "balanced", mesh_resolution: int | None = None, seed: int = 42, wait: bool = True) -> dict[str, Any]:
        img_p = Path(image).expanduser().resolve()
        data = {"asset_name": name, "profile": profile, "seed": str(seed)}
        if mesh_resolution is not None:
            data["mesh_resolution"] = str(mesh_resolution)
        with httpx.Client(timeout=self.timeout_s) as c:
            r = c.post(f"{self.base_url}/generate/mesh", data=data, files={"image": (img_p.name, img_p.read_bytes())}, headers=self._headers())
            r.raise_for_status()
            sub = r.json()
        return self.wait_for_job(sub["job_id"]) if wait else sub

    def generate_texture(self, image: str | Path, mesh: str | Path, *, name: str = "textured", profile: str = "balanced", texture_resolution: int | None = None, triangles: int | None = None, fmt: str = "glb", wait: bool = True) -> dict[str, Any]:
        img_p, mesh_p = Path(image).expanduser().resolve(), Path(mesh).expanduser().resolve()
        data = {"asset_name": name, "profile": profile, "output_format": fmt}
        if texture_resolution is not None:
            data["texture_resolution"] = str(texture_resolution)
        if triangles is not None:
            data["target_triangles"] = str(triangles)
        with httpx.Client(timeout=self.timeout_s) as c:
            r = c.post(
                f"{self.base_url}/generate/texture",
                data=data,
                files={"image": (img_p.name, img_p.read_bytes()), "mesh": (mesh_p.name, mesh_p.read_bytes())},
                headers=self._headers(),
            )
            r.raise_for_status()
            sub = r.json()
        return self.wait_for_job(sub["job_id"]) if wait else sub

    def optimize_mesh(self, mesh: str | Path, *, name: str = "optimized", triangles: int = 15000, fmt: str = "glb", wait: bool = True) -> dict[str, Any]:
        mp = Path(mesh).expanduser().resolve()
        with httpx.Client(timeout=self.timeout_s) as c:
            r = c.post(
                f"{self.base_url}/optimize",
                data={"asset_name": name, "target_triangles": str(triangles), "output_format": fmt},
                files={"mesh": (mp.name, mp.read_bytes())},
                headers=self._headers(),
            )
            r.raise_for_status()
            sub = r.json()
        return self.wait_for_job(sub["job_id"]) if wait else sub

    def convert_asset(self, mesh: str | Path, *, name: str = "converted", target_format: str = "fbx", wait: bool = True) -> dict[str, Any]:
        mp = Path(mesh).expanduser().resolve()
        with httpx.Client(timeout=self.timeout_s) as c:
            r = c.post(
                f"{self.base_url}/convert",
                data={"asset_name": name, "target_format": target_format},
                files={"mesh": (mp.name, mp.read_bytes())},
                headers=self._headers(),
            )
            r.raise_for_status()
            sub = r.json()
        return self.wait_for_job(sub["job_id"]) if wait else sub
