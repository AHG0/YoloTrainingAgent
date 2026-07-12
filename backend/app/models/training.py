"""Training job domain models."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrainingHyperParams(BaseModel):
    """Minimal Ultralytics hyper-parameter set for reproducible training."""

    model_config = ConfigDict(validate_assignment=True)

    base_weights: str = Field(default="yolov8n.pt", min_length=1, max_length=260)
    epochs: int = Field(default=50, ge=1, le=500)
    imgsz: int = Field(default=640, ge=32, le=4096)
    batch: int = Field(default=16, ge=1, le=256)
    lr0: float = Field(default=0.01, gt=0, le=1)
    patience: int = Field(default=30, ge=0, le=500)
    device: str = Field(default="auto", min_length=1, max_length=64)
    seed: int = Field(default=0, ge=0, le=2_147_483_647)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("extra")
    @classmethod
    def reject_reserved_train_arguments(cls, value: dict[str, Any]) -> dict[str, Any]:
        reserved = {
            "data", "epochs", "imgsz", "batch", "lr0", "patience", "device", "seed",
            "project", "name", "exist_ok", "verbose",
        }
        conflicts = sorted(reserved.intersection(value))
        if conflicts:
            raise ValueError(f"extra contains reserved YOLO train arguments: {conflicts}")
        return value


class TrainingJob(BaseModel):
    job_id: str
    dataset_id: str
    task: str = "person_detect"
    model_name: str = "yolov8n_custom"
    hyper_params: TrainingHyperParams = Field(default_factory=TrainingHyperParams)
    status: Literal["pending", "running", "succeeded", "failed", "cancelled"] = "pending"
    dry_run: bool = False
    celery_task_id: str | None = None
    execution_backend: Literal["celery", "local_thread"] | None = None
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_ms: int = 0
    log_path: str | None = None
    weights_path: str | None = None
    artifact_uri: str | None = None
    metrics_path: str | None = None
    progress: dict[str, Any] = Field(default_factory=dict)
    result_metrics: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
    error_message: str | None = None
    promoted_version_id: str | None = None
    notes: str = ""
    created_at: str = Field(default_factory=_now_iso)
    model_config = ConfigDict(validate_assignment=True)
