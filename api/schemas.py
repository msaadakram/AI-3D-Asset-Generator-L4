"""Pydantic request and response schemas for the FastAPI 3D Asset Generation Server."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    cuda_available: bool
    gpu_name: str
    active_jobs: int
    queued_jobs: int


class JobSubmittedResponse(BaseModel):
    job_id: str
    job_type: str
    status: str
    queue_position: int
    status_url: str
    logs_url: str
    download_url: str


class JobStatusResponse(BaseModel):
    job_id: str
    job_type: str
    asset_name: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    progress: float = Field(ge=0.0, le=1.0)
    current_stage: str
    message: str
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
