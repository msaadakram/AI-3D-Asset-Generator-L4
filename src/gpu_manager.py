"""NVIDIA L4 (Ada Lovelace SM 8.9) hardware inspection, CUDA optimization, and live telemetry."""
from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, asdict
from typing import Any

import torch


@dataclass
class HardwareReport:
    os_platform: str
    python_version: str
    python_executable: str
    torch_version: str
    cuda_runtime: str | None
    cuda_available: bool
    gpu_name: str
    compute_capability: str
    is_ada_l4: bool
    sm_count: int
    vram_total_mib: float
    vram_free_mib: float
    bf16_supported: bool
    tf32_enabled: bool
    driver_version: str
    cpu_cores: int
    ram_total_gib: float
    ram_available_gib: float
    disk_total_gb: float
    disk_free_gb: float
    attention_backends: dict[str, bool]
    selected_attention: str


def query_nvidia_smi() -> dict[str, Any]:
    """Read live GPU metrics via nvidia-smi without extra binary dependencies."""
    fields = [
        "name",
        "driver_version",
        "memory.total",
        "memory.used",
        "memory.free",
        "utilization.gpu",
        "utilization.memory",
        "temperature.gpu",
        "power.draw",
        "power.limit",
    ]
    cmd = [
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        def _f(idx: int) -> float:
            try:
                return float(parts[idx])
            except (IndexError, ValueError):
                return 0.0
        return {
            "name": parts[0] if parts else "unknown",
            "driver_version": parts[1] if len(parts) > 1 else "unknown",
            "memory_total_mib": _f(2),
            "memory_used_mib": _f(3),
            "memory_free_mib": _f(4),
            "utilization_gpu_pct": _f(5),
            "utilization_mem_pct": _f(6),
            "temperature_c": _f(7),
            "power_draw_w": _f(8),
            "power_limit_w": _f(9),
        }
    except Exception:
        return {
            "name": "unavailable",
            "driver_version": "unknown",
            "memory_total_mib": 0.0,
            "memory_used_mib": 0.0,
            "memory_free_mib": 0.0,
            "utilization_gpu_pct": 0.0,
            "utilization_mem_pct": 0.0,
            "temperature_c": 0.0,
            "power_draw_w": 0.0,
            "power_limit_w": 0.0,
        }


def get_system_ram_gib() -> tuple[float, float, float]:
    """Return (total_gib, available_gib, used_gib) from /proc/meminfo."""
    mem: dict[str, float] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k] = int(v.strip().split()[0]) / (1024.0 * 1024.0)
    except OSError:
        return 0.0, 0.0, 0.0
    total = mem.get("MemTotal", 0.0)
    avail = mem.get("MemAvailable", mem.get("MemFree", 0.0))
    return round(total, 2), round(avail, 2), round(max(0.0, total - avail), 2)


def probe_attention_backends() -> dict[str, bool]:
    """Check which attention kernels are actually importable and safe on this GPU."""
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    def _can_import(mod: str) -> bool:
        try:
            importlib.import_module(mod)
            return True
        except Exception:
            return False

    fa2 = _can_import("flash_attn") and cap[0] >= 8
    # Strictly forbid FlashAttention-3 on non-Hopper GPUs (L4 is Ada 8.9, not Hopper 9.0)
    fa3 = _can_import("flash_attn_interface") and cap[0] == 9
    sdpa = hasattr(torch.nn.functional, "scaled_dot_product_attention")
    xformers = _can_import("xformers.ops")
    return {
        "flash_attn_2": fa2,
        "flash_attn_3": fa3,
        "pytorch_sdpa": sdpa,
        "xformers": xformers,
    }


def resolve_attention_backend(requested: str = "auto") -> str:
    """Resolve optimal L4 attention backend; explicitly blocks FlashAttention-3 on Ada L4."""
    backends = probe_attention_backends()
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    req = requested.lower().strip()
    if req in ("flash_attn_3", "fa3"):
        if cap[0] != 9:
            raise ValueError(
                f"FlashAttention-3 is strictly disabled on compute capability {cap[0]}.{cap[1]} "
                "(NVIDIA L4 is Ada Lovelace 8.9, not Hopper 9.0). Use 'flash_attn' (FA2) or 'sdpa'."
            )
    if req == "auto":
        if backends["flash_attn_2"]:
            return "flash_attn"
        return "sdpa"
    if req in ("flash_attn", "flash_attn_2", "fa2"):
        if not backends["flash_attn_2"]:
            raise RuntimeError("FlashAttention-2 requested but not installed. Use 'sdpa' or build FA2.")
        return "flash_attn"
    if req == "sdpa":
        return "sdpa"
    raise ValueError(f"Unsupported attention backend: {requested!r}")


def configure_l4_cuda(
    *,
    enable_tf32: bool = True,
    attention_backend: str = "auto",
    precision: str = "bf16",
) -> dict[str, Any]:
    """Apply NVIDIA L4 Ada Lovelace CUDA optimizations."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:256")
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    selected_attn = resolve_attention_backend(attention_backend)
    os.environ["ATTN_BACKEND"] = selected_attn
    os.environ["SPARSE_ATTN_BACKEND"] = selected_attn

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = enable_tf32
        torch.backends.cudnn.allow_tf32 = enable_tf32
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high" if enable_tf32 else "highest")
        # Enable Flash/MemEfficient SDPA kernels in PyTorch
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)

    dtype = torch.bfloat16 if (precision == "bf16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    return {
        "attention_backend": selected_attn,
        "dtype": str(dtype),
        "tf32": enable_tf32,
        "cuda_alloc_conf": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
    }


def warmup_gpu() -> float:
    """Run a lightweight BF16 matmul + SDPA warmup on L4 to initialize cuBLAS/cuDNN contexts."""
    if not torch.cuda.is_available():
        return 0.0
    t0 = time.perf_counter()
    with torch.inference_mode():
        a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
        b = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
        _ = a @ b
        q = torch.randn((1, 8, 256, 64), device="cuda", dtype=torch.bfloat16)
        _ = torch.nn.functional.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize()
        del a, b, q
    torch.cuda.empty_cache()
    return round(time.perf_counter() - t0, 4)


def inspect_hardware(path_for_disk: str = "/content") -> HardwareReport:
    smi = query_nvidia_smi()
    ram_total, ram_avail, _ = get_system_ram_gib()
    disk = shutil.disk_usage(path_for_disk if os.path.exists(path_for_disk) else "/")
    backends = probe_attention_backends()
    selected = "flash_attn" if backends["flash_attn_2"] else "sdpa"

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        cap_str = f"{props.major}.{props.minor}"
        is_l4 = "L4" in props.name.upper() and (props.major, props.minor) == (8, 9)
        gpu_name = props.name
        sm_count = props.multi_processor_count
        vram_total = round(total_b / (1024**2), 1)
        vram_free = round(free_b / (1024**2), 1)
        bf16_ok = torch.cuda.is_bf16_supported()
        tf32_on = bool(torch.backends.cuda.matmul.allow_tf32)
    else:
        cap_str, is_l4, gpu_name, sm_count = "none", False, "CPU", 0
        vram_total, vram_free, bf16_ok, tf32_on = 0.0, 0.0, False, False

    return HardwareReport(
        os_platform=platform.platform(),
        python_version=sys.version.split()[0],
        python_executable=sys.executable,
        torch_version=torch.__version__,
        cuda_runtime=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        gpu_name=gpu_name,
        compute_capability=cap_str,
        is_ada_l4=is_l4,
        sm_count=sm_count,
        vram_total_mib=vram_total,
        vram_free_mib=vram_free,
        bf16_supported=bf16_ok,
        tf32_enabled=tf32_on,
        driver_version=smi["driver_version"],
        cpu_cores=os.cpu_count() or 1,
        ram_total_gib=ram_total,
        ram_available_gib=ram_avail,
        disk_total_gb=round(disk.total / (1024**3), 2),
        disk_free_gb=round(disk.free / (1024**3), 2),
        attention_backends=backends,
        selected_attention=selected,
    )


class GPUTelemetrySampler:
    """Background nvidia-smi + RAM sampler to record real peak VRAM, utilization, temp, and power."""

    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, float]] = []

    def start(self) -> "GPUTelemetrySampler":
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            smi = query_nvidia_smi()
            _, _, ram_used = get_system_ram_gib()
            self.samples.append(
                {
                    "ts": time.time(),
                    "vram_used_mib": smi["memory_used_mib"],
                    "gpu_util_pct": smi["utilization_gpu_pct"],
                    "temp_c": smi["temperature_c"],
                    "power_w": smi["power_draw_w"],
                    "ram_used_gib": ram_used,
                }
            )
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if not self.samples:
            smi = query_nvidia_smi()
            _, _, ram_used = get_system_ram_gib()
            self.samples.append(
                {
                    "vram_used_mib": smi["memory_used_mib"],
                    "gpu_util_pct": smi["utilization_gpu_pct"],
                    "temp_c": smi["temperature_c"],
                    "power_w": smi["power_draw_w"],
                    "ram_used_gib": ram_used,
                }
            )
        n = len(self.samples)
        return {
            "samples": n,
            "peak_vram_mib": round(max(s["vram_used_mib"] for s in self.samples), 1),
            "avg_gpu_util_pct": round(sum(s["gpu_util_pct"] for s in self.samples) / n, 1),
            "max_gpu_util_pct": round(max(s["gpu_util_pct"] for s in self.samples), 1),
            "avg_temp_c": round(sum(s["temp_c"] for s in self.samples) / n, 1),
            "max_temp_c": round(max(s["temp_c"] for s in self.samples), 1),
            "avg_power_w": round(sum(s["power_w"] for s in self.samples) / n, 2),
            "peak_power_w": round(max(s["power_w"] for s in self.samples), 2),
            "peak_ram_gib": round(max(s["ram_used_gib"] for s in self.samples), 2),
        }

    def __enter__(self) -> "GPUTelemetrySampler":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def hardware_report_dict() -> dict[str, Any]:
    return asdict(inspect_hardware())
