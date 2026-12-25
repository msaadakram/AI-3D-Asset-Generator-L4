"""Single-GPU serialized async job queue preventing concurrent VRAM exhaustion on NVIDIA L4."""
from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.memory_manager import release_gpu_memory

logger = logging.getLogger(__name__)


@dataclass
class JobRecord:
    job_id: str
    job_type: str
    asset_name: str
    status: str = "queued"
    progress: float = 0.0
    current_stage: str = "queued"
    message: str = "Waiting in single-GPU queue"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    logs: list[str] = field(default_factory=list)
    cancelled: bool = False
    _fn: Callable[[Callable[[str, float, str], None]], dict[str, Any]] | None = field(default=None, repr=False)

    def append_log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.logs.append(f"[{ts}] {line}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "asset_name": self.asset_name,
            "status": self.status,
            "progress": round(self.progress, 4),
            "current_stage": self.current_stage,
            "message": self.message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
        }


class SingleGPUJobQueue:
    """Strictly serializes all GPU-intensive generation jobs on a single NVIDIA L4."""

    def __init__(self):
        self._jobs: dict[str, JobRecord] = {}
        self._queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._run_loop, name="L4-GPU-JobWorker", daemon=True)
        self._worker.start()

    def submit(
        self,
        job_type: str,
        asset_name: str,
        fn: Callable[[Callable[[str, float, str], None]], dict[str, Any]],
    ) -> tuple[JobRecord, int]:
        job_id = uuid.uuid4().hex[:12]
        rec = JobRecord(job_id=job_id, job_type=job_type, asset_name=asset_name, _fn=fn)
        rec.append_log(f"Submitted job {job_id} ({job_type}) for asset '{asset_name}'")
        with self._lock:
            self._jobs[job_id] = rec
            qpos = self._queue.qsize()
            self._queue.put(job_id)
        return rec, qpos

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in self._jobs.values()]

    def counts(self) -> tuple[int, int]:
        with self._lock:
            active = sum(1 for j in self._jobs.values() if j.status == "running")
            queued = sum(1 for j in self._jobs.values() if j.status == "queued")
            return active, queued

    def cancel(self, job_id: str) -> JobRecord | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            rec.cancelled = True
            if rec.status == "queued":
                rec.status = "cancelled"
                rec.current_stage = "cancelled"
                rec.message = "Cancelled before execution"
                rec.finished_at = time.time()
                rec.append_log("Job cancelled while queued")
            elif rec.status == "running":
                rec.append_log("Cancellation requested for running job (will halt at next stage boundary)")
            return rec

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            rec = self.get(job_id)
            if rec is None or rec.cancelled:
                self._queue.task_done()
                continue

            rec.status = "running"
            rec.started_at = time.time()
            rec.current_stage = "starting"
            rec.message = "Acquired exclusive L4 GPU lock"
            rec.append_log("Started execution on single-GPU worker")

            def _progress(stage: str, pct: float, msg: str) -> None:
                if rec.cancelled:
                    raise InterruptedError("Job cancelled by user request.")
                rec.current_stage = stage
                rec.progress = max(0.0, min(1.0, float(pct)))
                rec.message = msg
                rec.append_log(f"[{stage}] {msg} ({pct * 100:.0f}%)")

            try:
                assert rec._fn is not None
                result = rec._fn(_progress)
                rec.result = result
                rec.status = "completed"
                rec.progress = 1.0
                rec.current_stage = "completed"
                rec.message = "Asset generation completed successfully"
                rec.append_log("Completed successfully")
            except InterruptedError:
                rec.status = "cancelled"
                rec.current_stage = "cancelled"
                rec.message = "Job cancelled during execution"
                rec.append_log("Cancelled during execution")
            except Exception as exc:
                rec.status = "failed"
                rec.current_stage = "failed"
                rec.error = f"{type(exc).__name__}: {exc}"
                rec.message = rec.error
                rec.append_log(f"FAILED: {rec.error}")
                rec.append_log(traceback.format_exc()[-2000:])
            finally:
                rec.finished_at = time.time()
                release_gpu_memory()
                self._queue.task_done()
