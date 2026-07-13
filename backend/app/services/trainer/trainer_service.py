"""Trainer service layer.

FastAPI owns job creation and querying. Celery workers own actual YOLO
training. The persistence calls are kept behind store functions so the current
JSON store can be replaced by SQLAlchemy/PostgreSQL without changing API code.
"""
from __future__ import annotations

import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from backend.app.models.model_eval import ModelVersion, TrainingConfig
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.stores import (
    dataset_version_store,
    model_version_store,
    training_job_store,
)
from backend.app.services.trainer import trainer_runner
from backend.app.core.config import settings


def _now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


@dataclass
class SubmitTrainingRequest:
    dataset_id: str
    task: str = "person_detect"
    model_name: str = "yolov8n_custom"
    hyper_params: TrainingHyperParams | None = None
    dry_run: bool = False
    notes: str = ""


def _persist(job: TrainingJob) -> None:
    training_job_store.upsert(job)


def _parse_started_at(job: TrainingJob) -> datetime | None:
    if not job.started_at:
        return None
    try:
        return datetime.fromisoformat(job.started_at)
    except ValueError:
        return None


def _job_run_dir(job: TrainingJob) -> Path:
    return Path("data/agent_shared/training_jobs/runs") / job.job_id


def _job_weights_path(job: TrainingJob) -> Path:
    return Path("data/agent_shared/training_jobs/weights") / f"{job.job_id}.pt"


def _append_reconcile_log(job: TrainingJob, message: str) -> None:
    if not job.log_path:
        return
    try:
        log_path = Path(job.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{datetime.now(timezone.utc).isoformat()}] {message}\n")
    except Exception:
        pass


def dispatch_training_task(job_id: str) -> Any:
    """Submit a YOLO training task to Celery.

    Imported lazily to keep unit tests and local tooling from requiring Celery
    worker bootstrapping at module import time.
    """
    from backend.app.tasks.training_tasks import train_yolo_task

    return train_yolo_task.delay(job_id)


def training_queue_available() -> bool:
    """Require both Redis and a worker consuming the trainer queue."""
    try:
        from redis import Redis
        from backend.app.tasks.celery_app import celery_app

        client = Redis.from_url(
            settings.celery_broker_url,
            socket_connect_timeout=settings.trainer_queue_probe_timeout_seconds,
            socket_timeout=settings.trainer_queue_probe_timeout_seconds,
        )
        if not client.ping():
            return False
        inspector = celery_app.control.inspect(timeout=max(1.0, settings.trainer_queue_probe_timeout_seconds))
        queues_by_worker = inspector.active_queues() or {}
        return any(
            queue.get("name") == settings.trainer_task_queue
            for queues in queues_by_worker.values()
            for queue in queues
        )
    except Exception:
        return False


def _start_local_fallback(job: TrainingJob, reason: str) -> TrainingJob:
    job.execution_backend = "local_thread"
    job.notes = f"{job.notes}\nexecution_backend=local_thread; fallback_reason={reason}".strip()
    job.progress = {**job.progress, "stage": "queued_local", "execution_backend": "local_thread"}
    _persist(job)
    trainer_runner.run_in_background(job, _persist)
    return job


def reconcile_job(job: TrainingJob) -> TrainingJob:
    """Repair stale legacy thread jobs.

    Celery jobs are reconciled by the worker updating the shared store. This
    function deliberately avoids marking Celery-owned running jobs as failed
    just because the API process has no local thread.
    """
    if job.status != "running":
        return job
    if job.execution_backend == "celery" or job.celery_task_id:
        return job
    if trainer_runner.is_job_active(job.job_id):
        return job

    started = _parse_started_at(job)
    elapsed_ms = 0 if started is None else int((datetime.now(timezone.utc) - started).total_seconds() * 1000)

    run_dir = _job_run_dir(job)
    metrics, last_epoch = trainer_runner._extract_metrics_from_results_csv(run_dir / "results.csv")  # noqa: SLF001
    best_pt = run_dir / "weights" / "best.pt"
    expected_epochs = int(job.hyper_params.epochs)

    job.elapsed_ms = max(job.elapsed_ms, elapsed_ms)
    job.finished_at = datetime.now(timezone.utc).isoformat()

    if best_pt.exists() and last_epoch is not None and last_epoch >= expected_epochs:
        weights_path = _job_weights_path(job)
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best_pt, weights_path)
        job.weights_path = str(weights_path)
        job.result_metrics = metrics
        job.status = "succeeded"
        job.progress = {"stage": "finished", "epoch": last_epoch, "epochs": expected_epochs}
        _append_reconcile_log(
            job,
            f"reconciled stale running job as succeeded from last_epoch={last_epoch}/{expected_epochs}",
        )
    else:
        job.status = "failed"
        progress = f"last_epoch={last_epoch}/{expected_epochs}" if last_epoch is not None else "no results.csv progress"
        job.error = (
            "Training job was interrupted before completion. "
            "The FastAPI process no longer owns a live trainer thread; "
            f"{progress}. Submit a new job to resume training."
        )
        job.error_message = job.error
        job.progress = {"stage": "failed", "epoch": last_epoch or 0, "epochs": expected_epochs}
        if metrics:
            job.result_metrics = metrics
        _append_reconcile_log(job, f"reconciled stale running job as failed: {job.error}")

    training_job_store.upsert(job)
    return job


def reconcile_running_jobs() -> list[TrainingJob]:
    jobs = training_job_store.list(lambda item: item.status == "running")
    return [reconcile_job(job) for job in jobs]


def submit_job(
    req: SubmitTrainingRequest,
    runner: Callable[[TrainingJob, Callable[[TrainingJob], None]], Any] | None = None,
) -> TrainingJob:
    dv = dataset_version_store.get(req.dataset_id)
    if dv is None:
        raise ValueError(f"dataset_version not found: {req.dataset_id}")
    if dv.sample_count == 0:
        raise ValueError(f"dataset has 0 samples: {req.dataset_id}")
    if dv.purpose == "holdout":
        raise ValueError(
            f"locked holdout dataset cannot be used for training: {req.dataset_id}; "
            "select a separate training DatasetVersion"
        )

    job_id = f"job_{req.task}_{_now_compact()}_{uuid.uuid4().hex[:8]}"
    job = TrainingJob(
        job_id=job_id,
        dataset_id=req.dataset_id,
        task=req.task,
        model_name=req.model_name,
        hyper_params=req.hyper_params or TrainingHyperParams(),
        dry_run=req.dry_run,
        notes=req.notes,
        progress={"stage": "pending", "epoch": 0, "epochs": (req.hyper_params or TrainingHyperParams()).epochs},
    )
    _persist(job)

    if runner is not None:
        runner(job, _persist)
        return job

    if not training_queue_available():
        if settings.trainer_local_fallback and req.dry_run:
            return _start_local_fallback(job, "celery broker unavailable")
        job.status = "failed"
        job.error = (
            "Persistent trainer queue is unavailable. Real YOLO training is not started in a "
            "FastAPI background thread because it would be interrupted by an API restart. "
            "Start Redis and a Celery worker consuming the trainer queue, then submit a new job."
        )
        job.error_message = job.error
        job.finished_at = datetime.now(timezone.utc).isoformat()
        job.progress = {"stage": "failed", "epoch": 0, "epochs": job.hyper_params.epochs}
        _persist(job)
        raise RuntimeError(job.error)

    # Persist queue ownership before dispatch so API polling cannot reconcile a
    # worker-owned job as a lost local thread during the enqueue/startup race.
    job.execution_backend = "celery"
    job.progress = {**job.progress, "stage": "queued", "execution_backend": "celery"}
    _persist(job)
    try:
        async_result = dispatch_training_task(job.job_id)
    except Exception as exc:
        if settings.trainer_local_fallback and req.dry_run:
            return _start_local_fallback(job, f"celery enqueue failed: {exc.__class__.__name__}: {exc}")
        job.status = "failed"
        job.error = f"{exc.__class__.__name__}: {exc}"
        job.error_message = job.error
        job.finished_at = datetime.now(timezone.utc).isoformat()
        job.progress = {"stage": "failed", "epoch": 0, "epochs": job.hyper_params.epochs}
        _persist(job)
        raise RuntimeError(f"failed to enqueue training task: {exc}") from exc

    job.celery_task_id = getattr(async_result, "id", None)
    _persist(job)
    return job


def resume_job(job_id: str) -> TrainingJob:
    job = training_job_store.get(job_id)
    if job is None:
        raise ValueError(f"training_job not found: {job_id}")
    if job.status != "failed":
        raise ValueError(f"only failed jobs can be resumed; got status={job.status}")
    checkpoint = _job_run_dir(job) / "weights" / "last.pt"
    if not checkpoint.exists():
        raise ValueError(f"resume checkpoint not found: {checkpoint}")
    if not training_queue_available():
        raise RuntimeError("Persistent trainer queue is unavailable; start the Celery trainer worker before resuming")

    job.status = "pending"
    job.error = None
    job.error_message = None
    job.finished_at = None
    job.execution_backend = "celery"
    job.progress = {
        **job.progress,
        "stage": "queued_resume",
        "resume_from": str(checkpoint.resolve()),
        "execution_backend": "celery",
    }
    _append_reconcile_log(job, f"queued resume from {checkpoint.resolve()}")
    _persist(job)
    try:
        async_result = dispatch_training_task(job.job_id)
    except Exception as exc:
        job.status = "failed"
        job.error = f"failed to enqueue resume: {exc.__class__.__name__}: {exc}"
        job.error_message = job.error
        job.finished_at = datetime.now(timezone.utc).isoformat()
        _persist(job)
        raise RuntimeError(job.error) from exc
    job.celery_task_id = getattr(async_result, "id", None)
    _persist(job)
    return job


def _trigger_model_eval_if_requested(base_version_id: str | None, candidate_version_id: str, job: TrainingJob) -> None:
    if not base_version_id:
        return
    try:
        from backend.app.services.agents.model_eval_agent import run_model_eval_agent

        report = run_model_eval_agent(base_version_id, candidate_version_id)
        job.notes = f"{job.notes}\nmodel_eval_report_id={report.report_id}".strip()
    except Exception as exc:
        job.notes = f"{job.notes}\nmodel_eval_trigger_failed={exc.__class__.__name__}: {exc}".strip()
    finally:
        training_job_store.upsert(job)


def promote_job(
    job_id: str,
    stage: str = "staging",
    *,
    base_version_id: str | None = None,
) -> ModelVersion:
    job = training_job_store.get(job_id)
    if job is None:
        raise ValueError(f"training_job not found: {job_id}")
    job = reconcile_job(job)
    if job.status != "succeeded":
        raise ValueError(f"only succeeded jobs can be promoted; got status={job.status}")
    if job.dry_run:
        raise ValueError("dry-run weights are synthetic test artifacts and cannot be registered as a model version")
    if job.promoted_version_id:
        existing = model_version_store.get(job.promoted_version_id)
        if existing is not None:
            _trigger_model_eval_if_requested(base_version_id, existing.version_id, job)
            return existing

    dv = dataset_version_store.get(job.dataset_id)
    dataset_size = dv.sample_count if dv else 0

    version_id = f"v_{job.task}_{_now_compact()}"
    version = ModelVersion(
        version_id=version_id,
        model_name=job.model_name,
        task=job.task,  # type: ignore[arg-type]
        stage=stage,  # type: ignore[arg-type]
        training_config=TrainingConfig(
            dataset_version=job.dataset_id,
            dataset_size=dataset_size,
            augmentation=[],
            lr=job.hyper_params.lr0,
            epoch=job.hyper_params.epochs,
            notes=(
                f"weights_path={job.weights_path} "
                f"artifact_uri={job.artifact_uri} "
                f"metrics_path={job.metrics_path} "
                f"job_id={job.job_id} dry_run={job.dry_run}"
            ),
        ),
        description=job.notes or f"trained on {job.dataset_id} via job {job.job_id}",
    )
    model_version_store.upsert(version)

    job.promoted_version_id = version_id
    training_job_store.upsert(job)
    _trigger_model_eval_if_requested(base_version_id, version_id, job)
    return version


def tail_log(job_id: str, max_lines: int = 200) -> list[str]:
    job = training_job_store.get(job_id)
    if job is None or not job.log_path:
        return []
    job = reconcile_job(job)
    p = Path(job.log_path)
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-max_lines:]
