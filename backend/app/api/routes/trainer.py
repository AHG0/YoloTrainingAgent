"""Trainer Agent routes."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from starlette.responses import FileResponse

from backend.app.core.config import PROJECT_ROOT
from backend.app.models.model_eval import ModelVersion
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.services.trainer import (
    SubmitTrainingRequest,
    cancel_job,
    promote_job,
    resume_job,
    submit_job,
    trainer_service,
)
from backend.app.services.trainer.trainer_runner import runtime_snapshot
from backend.app.services.trainer.trainer_service import tail_log

router = APIRouter(prefix="/trainer", tags=["trainer"])


class SubmitJobPayload(BaseModel):
    dataset_id: str
    base_model: str | None = Field(default=None, description="Ultralytics base weights, e.g. yolov8n.pt")
    epochs: int | None = Field(default=None, ge=1, le=500)
    imgsz: int | None = Field(default=None, ge=32, le=4096)
    batch: int | None = Field(default=None, ge=1, le=256)
    device: str | None = None
    task: str | None = None
    model_name: str | None = None
    hyper_params: TrainingHyperParams | None = None
    notes: str = ""

    def to_hyper_params(self) -> TrainingHyperParams:
        values = (self.hyper_params or TrainingHyperParams()).model_dump()
        if self.base_model is not None:
            values["base_weights"] = self.base_model
        if self.epochs is not None:
            values["epochs"] = self.epochs
        if self.imgsz is not None:
            values["imgsz"] = self.imgsz
        if self.batch is not None:
            values["batch"] = self.batch
        if self.device is not None:
            values["device"] = self.device
        return TrainingHyperParams.model_validate(values)


class TrainerJobResponse(BaseModel):
    job_id: str
    dataset_id: str
    task: str
    model_name: str
    hyper_params: TrainingHyperParams
    status: str
    progress: dict[str, Any] = Field(default_factory=dict)
    effective_train_args: dict[str, Any] = Field(default_factory=dict)
    log_tail: list[str] = Field(default_factory=list)
    log_path: str | None = None
    artifact_uri: str | None = None
    error_message: str | None = None
    celery_task_id: str | None = None
    execution_backend: str | None = None
    weights_path: str | None = None
    metrics_path: str | None = None
    result_metrics: dict[str, float] = Field(default_factory=dict)
    promoted_version_id: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_ms: int = 0
    notes: str = ""

    @classmethod
    def from_job(cls, job: TrainingJob, log_lines: int = 40) -> TrainerJobResponse:
        return cls(
            job_id=job.job_id,
            dataset_id=job.dataset_id,
            task=job.task,
            model_name=job.model_name,
            hyper_params=job.hyper_params,
            status=job.status,
            progress=job.progress,
            effective_train_args=job.effective_train_args,
            log_tail=tail_log(job.job_id, max_lines=log_lines),
            log_path=job.log_path,
            artifact_uri=job.artifact_uri,
            error_message=job.error_message or job.error,
            celery_task_id=job.celery_task_id,
            execution_backend=job.execution_backend,
            weights_path=job.weights_path,
            metrics_path=job.metrics_path,
            result_metrics=job.result_metrics,
            promoted_version_id=job.promoted_version_id,
            created_at=job.created_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
            elapsed_ms=job.elapsed_ms,
            notes=job.notes,
        )


class PromotePayload(BaseModel):
    stage: Literal["dev", "staging", "production", "archived"] = Field(
        default="staging", description="dev / staging / production / archived"
    )
    base_version_id: str | None = Field(
        default=None,
        description="When provided, trigger Model Eval Agent against this base version.",
    )


@router.get("/runtime")
def runtime_info() -> dict[str, Any]:
    return runtime_snapshot()


@router.post("/jobs", response_model=TrainerJobResponse)
def create_job(payload: SubmitJobPayload) -> TrainerJobResponse:
    try:
        job = submit_job(
            SubmitTrainingRequest(
                dataset_id=payload.dataset_id,
                task=payload.task,
                model_name=payload.model_name,
                hyper_params=payload.to_hyper_params(),
                notes=payload.notes,
            )
        )
        return TrainerJobResponse.from_job(job)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/jobs", response_model=list[TrainingJob])
def list_jobs(limit: int = Query(20, ge=1, le=200)) -> list[TrainingJob]:
    trainer_service.reconcile_running_jobs()
    return trainer_service.training_job_store.latest(limit=limit)


@router.get("/jobs/{job_id}", response_model=TrainerJobResponse)
def get_job(job_id: str) -> TrainerJobResponse:
    job = trainer_service.training_job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"training_job not found: {job_id}")
    return TrainerJobResponse.from_job(trainer_service.reconcile_job(job))


@router.get("/jobs/{job_id}/logs")
def get_logs(job_id: str, max_lines: int = Query(200, ge=1, le=2000)) -> dict[str, Any]:
    job = trainer_service.training_job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"training_job not found: {job_id}")
    return {"job_id": job_id, "lines": tail_log(job_id, max_lines=max_lines)}


def _safe_job_artifact(job: TrainingJob, kind: str) -> Path:
    raw = {
        "weights": job.weights_path,
        "metrics": job.metrics_path,
        "log": job.log_path,
    }[kind]
    if not raw:
        raise HTTPException(status_code=404, detail=f"{kind} artifact is not available for {job.job_id}")
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    allowed_root = (PROJECT_ROOT / "data" / "agent_shared" / "training_jobs").resolve()
    try:
        path.relative_to(allowed_root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="artifact path is outside the managed training root") from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"artifact file not found: {kind}")
    return path


@router.get("/jobs/{job_id}/artifacts/{kind}")
def download_job_artifact(
    job_id: str,
    kind: Literal["weights", "metrics", "log"],
) -> FileResponse:
    job = trainer_service.training_job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"training_job not found: {job_id}")
    path = _safe_job_artifact(job, kind)
    return FileResponse(path, filename=path.name)


@router.get("/jobs/{job_id}/artifacts")
def list_job_artifacts(job_id: str) -> dict[str, Any]:
    job = trainer_service.training_job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"training_job not found: {job_id}")
    files: list[dict[str, Any]] = []
    if job.artifact_uri:
        root: Path | None = Path(job.artifact_uri)
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        root = root.resolve()
        allowed_root = (PROJECT_ROOT / "data" / "agent_shared" / "training_jobs" / "artifacts").resolve()
        try:
            root.relative_to(allowed_root)
        except ValueError:
            root = None
        if root is not None and root.is_dir():
            files = [
                {
                    "name": path.relative_to(root).as_posix(),
                    "size_bytes": path.stat().st_size,
                }
                for path in sorted(root.rglob("*"))
                if path.is_file()
            ][:1000]
    return {"job_id": job_id, "files": files}


@router.post("/jobs/{job_id}/resume", response_model=TrainerJobResponse)
def resume(job_id: str) -> TrainerJobResponse:
    try:
        return TrainerJobResponse.from_job(resume_job(job_id))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/cancel", response_model=TrainerJobResponse)
def cancel(job_id: str) -> TrainerJobResponse:
    try:
        return TrainerJobResponse.from_job(cancel_job(job_id))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/log")
def get_log_compat(job_id: str, max_lines: int = Query(200, ge=1, le=2000)) -> dict[str, Any]:
    return get_logs(job_id, max_lines=max_lines)


@router.post("/jobs/{job_id}/promote", response_model=ModelVersion)
def promote(job_id: str, payload: PromotePayload | None = None) -> ModelVersion:
    try:
        return promote_job(
            job_id,
            stage=(payload.stage if payload else "staging"),
            base_version_id=(payload.base_version_id if payload else None),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
