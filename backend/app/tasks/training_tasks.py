from __future__ import annotations

from typing import Any

from backend.app.services.trainer import trainer_runner, trainer_service
from backend.app.tasks.celery_app import celery_app


def execute_train_yolo_task(job_id: str, celery_task_id: str | None = None) -> dict[str, Any]:
    """Run one training job inside a worker process.

    This helper keeps the worker path testable without requiring Redis.
    """
    job = trainer_service.training_job_store.get(job_id)
    if job is None:
        raise ValueError(f"training_job not found: {job_id}")

    if celery_task_id:
        job.celery_task_id = celery_task_id
        trainer_service.training_job_store.upsert(job)

    result = trainer_runner.run_training_job(
        job,
        trainer_service.training_job_store.upsert,
    )
    if result.status == "failed":
        raise RuntimeError(result.error_message or result.error or f"training job failed: {job_id}")
    return {
        "job_id": result.job_id,
        "status": result.status,
        "artifact_uri": result.artifact_uri,
        "weights_path": result.weights_path,
        "metrics_path": result.metrics_path,
        "error_message": result.error_message or result.error,
        "dry_run": result.dry_run,
    }


@celery_app.task(bind=True, name="gdsagent.train_yolo_task", queue="trainer")
def train_yolo_task(self, job_id: str) -> dict[str, Any]:
    return execute_train_yolo_task(job_id, celery_task_id=self.request.id)
