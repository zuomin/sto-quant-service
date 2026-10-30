from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


FINISHED = {JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled}


class JobCreate(BaseModel):
    type: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    calibration_id: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class Job(BaseModel):
    id: str
    type: str
    model_id: str
    calibration_id: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    status: JobStatus
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    error_reason: str | None = None  # timeout / server_restarted / backend_error / ...
