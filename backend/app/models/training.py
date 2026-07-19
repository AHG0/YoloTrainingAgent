"""Training job domain models."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.app.core.time import now_iso


def _now_iso() -> str:
    return now_iso()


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
            "project", "name", "exist_ok", "verbose", "resume", "save", "save_dir",
            "task", "mode",
        }
        conflicts = sorted(reserved.intersection(value))
        if conflicts:
            raise ValueError(f"extra contains reserved YOLO train arguments: {conflicts}")
        allowed = {
            "workers", "optimizer", "weight_decay", "warmup_epochs", "mosaic",
            "mixup", "close_mosaic", "scale", "freeze",
        }
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"extra contains unsupported YOLO train arguments: {unknown}")
        workers = value.get("workers")
        if workers is not None and (
            not isinstance(workers, int)
            or isinstance(workers, bool)
            or not 0 <= workers <= 32
        ):
            raise ValueError("extra.workers must be an integer between 0 and 32")
        optimizer = value.get("optimizer")
        if optimizer is not None and optimizer not in {"SGD", "AdamW"}:
            raise ValueError("extra.optimizer must be SGD or AdamW")
        numeric_ranges = {
            "weight_decay": (0.0, 0.01),
            "warmup_epochs": (0.0, 5.0),
            "mosaic": (0.0, 1.0),
            "mixup": (0.0, 1.0),
            "scale": (0.0, 0.9),
        }
        for name, (minimum, maximum) in numeric_ranges.items():
            candidate = value.get(name)
            if candidate is not None and (
                not isinstance(candidate, (int, float))
                or isinstance(candidate, bool)
                or not minimum <= float(candidate) <= maximum
            ):
                raise ValueError(f"extra.{name} must be between {minimum} and {maximum}")
        for name, maximum in (("close_mosaic", 50), ("freeze", 20)):
            candidate = value.get(name)
            if candidate is not None and (
                not isinstance(candidate, int)
                or isinstance(candidate, bool)
                or not 0 <= candidate <= maximum
            ):
                raise ValueError(f"extra.{name} must be an integer between 0 and {maximum}")
        return value


class TrainingJob(BaseModel):
    job_id: str
    dataset_id: str
    task: str = "person_detect"
    model_name: str = "yolov8n_custom"
    hyper_params: TrainingHyperParams = Field(default_factory=TrainingHyperParams)
    initial_weights_path: str | None = None
    parent_experiment_id: str | None = None
    status: Literal["pending", "running", "succeeded", "failed", "cancelled"] = "pending"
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
    effective_train_args: dict[str, Any] = Field(default_factory=dict)
    result_metrics: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
    error_message: str | None = None
    promoted_version_id: str | None = None
    notes: str = ""
    created_at: str = Field(default_factory=_now_iso)
    model_config = ConfigDict(validate_assignment=True)
