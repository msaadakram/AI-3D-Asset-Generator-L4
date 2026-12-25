"""Intelligent 24 GB L4 VRAM manager with process isolation and non-destructive OOM recovery."""
from __future__ import annotations

import gc
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

from .gpu_manager import GPUTelemetrySampler, get_system_ram_gib, query_nvidia_smi

logger = logging.getLogger(__name__)


class OOMRecoveryExhaustedError(RuntimeError):
    """Raised when all non-destructive OOM recovery strategies fail without quality-reduction authorization."""


@dataclass
class StageExecutionResult:
    stage_name: str
    success: bool
    elapsed_s: float
    attempts: int
    recovery_actions: list[str] = field(default_factory=list)
    telemetry: dict[str, float] = field(default_factory=dict)
    payload: dict[str, Any] = field(default_factory=dict)
    vram_after_mib: float = 0.0


def release_gpu_memory(sync: bool = True) -> dict[str, float]:
    """Aggressively reclaim Python and PyTorch CUDA allocations and return post-cleanup memory stats."""
    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        if sync:
            torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
        free_b, total_b = torch.cuda.mem_get_info(0)
        return {
            "vram_free_mib": round(free_b / (1024**2), 1),
            "vram_total_mib": round(total_b / (1024**2), 1),
            "vram_allocated_mib": round(torch.cuda.memory_allocated(0) / (1024**2), 1),
            "vram_reserved_mib": round(torch.cuda.memory_reserved(0) / (1024**2), 1),
        }
    return {"vram_free_mib": 0.0, "vram_total_mib": 0.0, "vram_allocated_mib": 0.0, "vram_reserved_mib": 0.0}


def is_oom_error(exc: BaseException | str) -> bool:
    text = str(exc).lower()
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    markers = (
        "out of memory",
        "cuda error: out of memory",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
        "hip out of memory",
        "oom",
    )
    return any(m in text for m in markers)


class L4MemoryManager:
    """Coordinates sequential model residency, VRAM headroom checks, subprocess isolation, and OOM recovery."""

    def __init__(
        self,
        *,
        min_headroom_gb: float = 2.5,
        max_oom_retries: int = 3,
        allow_quality_reduction: bool = False,
        subprocess_isolation: bool = True,
    ):
        self.min_headroom_gb = min_headroom_gb
        self.max_oom_retries = max_oom_retries
        self.allow_quality_reduction = allow_quality_reduction
        self.subprocess_isolation = subprocess_isolation
        self.stage_history: list[dict[str, Any]] = []

    def check_resources(self, stage_name: str, required_vram_gb: float = 4.0, required_ram_gb: float = 4.0) -> dict[str, Any]:
        """Verify sufficient VRAM and system RAM before starting a stage."""
        release_gpu_memory()
        smi = query_nvidia_smi()
        ram_total, ram_avail, ram_used = get_system_ram_gib()
        vram_free_gb = smi["memory_free_mib"] / 1024.0
        vram_total_gb = smi["memory_total_mib"] / 1024.0
        status = {
            "stage": stage_name,
            "vram_free_gb": round(vram_free_gb, 2),
            "vram_total_gb": round(vram_total_gb, 2),
            "ram_available_gb": round(ram_avail, 2),
            "ram_total_gb": round(ram_total, 2),
            "ram_used_gb": round(ram_used, 2),
            "low_vram_recommended": vram_total_gb <= 24.5,
        }
        if torch.cuda.is_available() and vram_free_gb < required_vram_gb:
            logger.warning(
                "[%s] Low free VRAM: %.2f GiB available (< %.2f GiB target). Releasing caches.",
                stage_name, vram_free_gb, required_vram_gb,
            )
            release_gpu_memory()
        if ram_avail < required_ram_gb:
            logger.warning(
                "[%s] Low available system RAM: %.2f GiB available (< %.2f GiB target).",
                stage_name, ram_avail, required_ram_gb,
            )
        return status

    def _recovery_plan(self, attempt: int, stage_kwargs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Generate escalating recovery parameters without silently degrading output quality."""
        updated = dict(stage_kwargs)
        if attempt == 1:
            updated["low_vram"] = True
            updated["cpu_offload"] = "on"
            if "bake_chunk_size" in updated:
                updated["bake_chunk_size"] = max(32768, int(updated["bake_chunk_size"]) // 2)
            return "enable_low_vram_cpu_offload_and_halve_chunks", updated
        if attempt == 2:
            updated["low_vram"] = True
            updated["cpu_offload"] = "on"
            updated["attention_backend"] = "sdpa"
            updated["stage_wise_offload"] = True
            if "bake_chunk_size" in updated:
                updated["bake_chunk_size"] = 32768
            return "switch_attention_to_sdpa_and_min_chunks", updated
        if attempt >= 3:
            if not self.allow_quality_reduction:
                raise OOMRecoveryExhaustedError(
                    "GPU out of memory even after CPU offload, chunk reduction, and SDPA fallback. "
                    "Automatic quality reduction is disabled to prevent silent degradation. "
                    "Set allow_quality_reduction_on_oom=True (or select the 'fast' profile / lower resolution) to retry."
                )
            if "max_tokens" in updated:
                updated["max_tokens"] = max(60_000, int(updated["max_tokens"]) * 2 // 3)
            if "mesh_resolution" in updated and int(updated["mesh_resolution"]) > 512:
                updated["mesh_resolution"] = 1024 if int(updated["mesh_resolution"]) == 1536 else 512
            return "authorized_quality_reduction_retry", updated
        return "retry", updated

    def run_callable_with_oom_recovery(
        self,
        stage_name: str,
        fn: Callable[..., dict[str, Any]],
        stage_kwargs: dict[str, Any],
    ) -> StageExecutionResult:
        """Execute an in-process callable with VRAM telemetry, cleanup, and OOM recovery."""
        current_kwargs = dict(stage_kwargs)
        actions: list[str] = []
        t0 = time.perf_counter()
        sampler = GPUTelemetrySampler(interval_s=0.5).start()
        try:
            for attempt in range(1, self.max_oom_retries + 2):
                try:
                    payload = fn(**current_kwargs)
                    telemetry = sampler.stop()
                    post = release_gpu_memory()
                    res = StageExecutionResult(
                        stage_name=stage_name,
                        success=True,
                        elapsed_s=round(time.perf_counter() - t0, 3),
                        attempts=attempt,
                        recovery_actions=actions,
                        telemetry=telemetry,
                        payload=payload,
                        vram_after_mib=post["vram_allocated_mib"],
                    )
                    self.stage_history.append(
                        {
                            "stage": stage_name,
                            "elapsed_s": res.elapsed_s,
                            "attempts": attempt,
                            "recovery_actions": actions,
                            "telemetry": telemetry,
                        }
                    )
                    return res
                except Exception as exc:
                    release_gpu_memory()
                    if not is_oom_error(exc) or attempt > self.max_oom_retries:
                        raise
                    action, current_kwargs = self._recovery_plan(attempt, current_kwargs)
                    actions.append(action)
                    logger.warning("[%s] OOM on attempt %d; applying recovery: %s", stage_name, attempt, action)
                    time.sleep(1.0)
        finally:
            if sampler._thread and sampler._thread.is_alive():
                sampler.stop()
            release_gpu_memory()
        raise RuntimeError(f"Stage {stage_name} failed unexpectedly.")

    def run_isolated_worker(
        self,
        stage_name: str,
        worker_script: Path,
        request_payload: dict[str, Any],
        work_dir: Path,
        *,
        env_overrides: dict[str, str] | None = None,
        timeout_s: int = 3600,
    ) -> StageExecutionResult:
        """Execute a heavy GPU stage in a dedicated subprocess to guarantee 100% CUDA memory release."""
        work_dir.mkdir(parents=True, exist_ok=True)
        current_payload = dict(request_payload)
        actions: list[str] = []
        t0 = time.perf_counter()
        sampler = GPUTelemetrySampler(interval_s=0.5).start()

        try:
            for attempt in range(1, self.max_oom_retries + 2):
                req_file = work_dir / f"{stage_name}_req_attempt{attempt}.json"
                resp_file = work_dir / f"{stage_name}_resp_attempt{attempt}.json"
                log_file = work_dir / f"{stage_name}_attempt{attempt}.log"
                req_file.write_text(json.dumps(current_payload, indent=2), encoding="utf-8")

                env = os.environ.copy()
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:256")
                env.setdefault("PYTHONUNBUFFERED", "1")
                cache_root = current_payload.get("overrides", {}).get("cache_dir") or env.get("HF_HOME")
                if cache_root:
                    env["HF_HOME"] = str(cache_root)
                    env["HF_HUB_CACHE"] = str(Path(cache_root) / "hub")
                if current_payload.get("low_vram"):
                    env["SUPRATEX_LOW_VRAM"] = "1"
                if current_payload.get("attention_backend") and current_payload["attention_backend"] != "auto":
                    env["ATTN_BACKEND"] = str(current_payload["attention_backend"])
                    env["SPARSE_ATTN_BACKEND"] = str(current_payload["attention_backend"])
                if env_overrides:
                    env.update(env_overrides)

                cmd = [sys.executable, str(worker_script), "--request", str(req_file), "--response", str(resp_file)]
                logger.info("[%s] Launching isolated worker (attempt %d): %s", stage_name, attempt, worker_script.name)
                with log_file.open("w", encoding="utf-8") as lf:
                    proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s)

                log_tail = log_file.read_text(encoding="utf-8", errors="replace")[-4000:]
                if proc.returncode == 0 and resp_file.is_file():
                    payload = json.loads(resp_file.read_text(encoding="utf-8"))
                    telemetry = sampler.stop()
                    smi_after = query_nvidia_smi()
                    res = StageExecutionResult(
                        stage_name=stage_name,
                        success=True,
                        elapsed_s=round(time.perf_counter() - t0, 3),
                        attempts=attempt,
                        recovery_actions=actions,
                        telemetry=telemetry,
                        payload=payload,
                        vram_after_mib=smi_after["memory_used_mib"],
                    )
                    self.stage_history.append(
                        {
                            "stage": stage_name,
                            "elapsed_s": res.elapsed_s,
                            "attempts": attempt,
                            "recovery_actions": actions,
                            "telemetry": telemetry,
                            "log_file": str(log_file),
                        }
                    )
                    return res

                if is_oom_error(log_tail) and attempt <= self.max_oom_retries:
                    action, current_payload = self._recovery_plan(attempt, current_payload)
                    actions.append(action)
                    logger.warning("[%s] Subprocess OOM on attempt %d; recovery: %s", stage_name, attempt, action)
                    time.sleep(2.0)
                    continue

                raise RuntimeError(
                    f"Isolated stage '{stage_name}' failed (exit={proc.returncode}). Log: {log_file}\n--- Tail ---\n{log_tail}"
                )
        finally:
            if sampler._thread and sampler._thread.is_alive():
                sampler.stop()
            release_gpu_memory()

        raise RuntimeError(f"Isolated stage '{stage_name}' exhausted retries.")
