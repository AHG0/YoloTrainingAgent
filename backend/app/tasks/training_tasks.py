from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.app.core.config import settings
from backend.app.services.trainer import trainer_runner, trainer_service
from backend.app.tasks.celery_app import celery_app


@celery_app.task(name="gdsagent.dispatch_outbox_task", queue=settings.agent_control_task_queue)
def dispatch_outbox_task() -> dict[str, int]:
    from backend.app.services.distributed import dispatch_outbox_once

    return dispatch_outbox_once(limit=100)


@celery_app.task(
    name="gdsagent.recover_orphaned_executions_task",
    queue=settings.agent_control_task_queue,
)
def recover_orphaned_executions_task() -> dict[str, int]:
    from backend.app.services.distributed import recover_orphaned_executions_once

    return recover_orphaned_executions_once(limit=100)


@celery_app.task(
    bind=True,
    name="gdsagent.advance_benchmark_task",
    queue=settings.agent_control_task_queue,
)
def advance_benchmark_task(
    self,
    benchmark_id: str,
    execution_claim_id: str | None = None,
    execution_owner_id: str | None = None,
    execution_fencing_token: int | None = None,
) -> dict[str, Any]:
    from backend.app.services.agents.training_agent import run_training_agent
    from backend.app.services.benchmarks import advance_benchmark
    from backend.app.services.distributed import fenced_execution

    def launch_from_worker(request):
        return run_training_agent(
            request,
            submitter=lambda submit_request: trainer_service.submit_job(
                submit_request, queue_prevalidated=True
            ),
        )

    with fenced_execution(execution_claim_id, execution_owner_id, execution_fencing_token):
        benchmark = advance_benchmark(benchmark_id, launcher=launch_from_worker)
        return benchmark.model_dump(mode="json")


def execute_training_agent_task(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Plan and submit one Agent run in the persistent worker process."""
    from backend.app.models.training_agent import TrainingAgentRequest
    from backend.app.services.agents.event_stream import AgentEventBroker
    from backend.app.services.agents.training_agent import run_training_agent
    from backend.app.stores import training_agent_run_store

    request = TrainingAgentRequest.model_validate(payload)
    broker = AgentEventBroker()

    def publish(event: str, data: dict[str, Any]) -> None:
        try:
            broker.publish(run_id, event, data)
        except Exception:
            # The canonical run remains in MySQL. Losing the optional live
            # stream must not turn a valid planning/submission into a failure.
            return

    try:
        run = run_training_agent(
            request,
            run_id=run_id,
            on_event=publish,
            submitter=lambda submit_request: trainer_service.submit_job(
                submit_request,
                queue_prevalidated=True,
            ),
        )
        publish("result", run.model_dump(mode="json"))
        return run.model_dump(mode="json")
    except Exception as exc:
        message = f"{exc.__class__.__name__}: {exc}"
        run = training_agent_run_store.get(run_id)
        if run is not None and run.status == "planning":
            run.status = "failed"
            run.error = message
            training_agent_run_store.upsert(run)
        publish("error", {"detail": message})
        raise
    finally:
        publish("end", {"run_id": run_id})


@celery_app.task(
    bind=True,
    name="gdsagent.run_training_agent_task",
    queue=settings.agent_control_task_queue,
)
def run_training_agent_task(
    self,
    run_id: str,
    payload: dict[str, Any],
    execution_claim_id: str | None = None,
    execution_owner_id: str | None = None,
    execution_fencing_token: int | None = None,
) -> dict[str, Any]:
    from backend.app.services.distributed import fenced_execution

    with fenced_execution(execution_claim_id, execution_owner_id, execution_fencing_token):
        return execute_training_agent_task(run_id, payload)


def execute_train_yolo_task(job_id: str, celery_task_id: str | None = None) -> dict[str, Any]:
    """Run one training job inside a worker process.

    This helper keeps the worker path testable without requiring Redis.
    """
    job = trainer_service.training_job_store.get(job_id)
    if job is None:
        raise ValueError(f"training_job not found: {job_id}")

    # ``acks_late`` intentionally allows redelivery after worker loss.  A
    # completed task must therefore be idempotent, while an interrupted task
    # should continue from Ultralytics' last checkpoint instead of restarting
    # the campaign and spending the budget twice.
    if (
        job.status == "succeeded"
        and job.weights_path
        and Path(job.weights_path).is_file()
        and job.result_metrics
    ):
        return {
            "job_id": job.job_id,
            "status": job.status,
            "log_path": job.log_path,
            "artifact_uri": job.artifact_uri,
            "weights_path": job.weights_path,
            "metrics_path": job.metrics_path,
            "progress": job.progress,
            "result_metrics": job.result_metrics,
            "elapsed_ms": job.elapsed_ms,
            "error_message": None,
        }

    if job.status not in {"pending", "running"}:
        raise RuntimeError(
            f"training job {job_id} is {job.status}; an explicit resume must create a new task"
        )
    if (
        celery_task_id
        and job.celery_task_id
        and celery_task_id != job.celery_task_id
    ):
        raise RuntimeError(
            "stale Celery delivery rejected: "
            f"job={job_id}, expected_task_id={job.celery_task_id}, "
            f"received_task_id={celery_task_id}"
        )

    if job.status == "running" and not job.progress.get("resume_from"):
        checkpoint = trainer_service._job_run_dir(job) / "weights" / "last.pt"
        if checkpoint.is_file():
            job.progress = {
                **job.progress,
                "stage": "resuming_after_worker_loss",
                "resume_from": str(checkpoint.resolve()),
            }
            trainer_service.training_job_store.upsert(job)

    if celery_task_id:
        job.celery_task_id = celery_task_id
        trainer_service.training_job_store.upsert(job)

    def persist_with_terminal_fence(updated_job: Any) -> None:
        persisted = trainer_service.training_job_store.get(job_id)
        if persisted is not None and persisted.status == "cancelled":
            # The API/control plane owns cancellation. A late batch callback or
            # final worker result must never resurrect the job as running or
            # succeeded. Raising also asks Ultralytics to stop at the next
            # callback instead of continuing to consume GPU budget.
            updated_job.status = "cancelled"
            updated_job.error = persisted.error
            updated_job.error_message = persisted.error_message
            updated_job.finished_at = persisted.finished_at
            updated_job.progress = {**updated_job.progress, "stage": "cancelled"}
            raise trainer_runner.TrainingCancelled(
                persisted.error_message or persisted.error or "training job cancelled"
            )
        trainer_service.training_job_store.upsert(updated_job)

    result = trainer_runner.run_training_job(job, persist_with_terminal_fence)
    if result.status == "failed":
        raise RuntimeError(result.error_message or result.error or f"training job failed: {job_id}")
    return {
        "job_id": result.job_id,
        "status": result.status,
        "log_path": result.log_path,
        "artifact_uri": result.artifact_uri,
        "weights_path": result.weights_path,
        "metrics_path": result.metrics_path,
        "progress": result.progress,
        "result_metrics": result.result_metrics,
        "elapsed_ms": result.elapsed_ms,
        "error_message": result.error_message or result.error,
    }


@celery_app.task(bind=True, name="gdsagent.train_yolo_task", queue=settings.trainer_task_queue)
def train_yolo_task(
    self,
    job_id: str,
    execution_claim_id: str | None = None,
    execution_owner_id: str | None = None,
    execution_fencing_token: int | None = None,
) -> dict[str, Any]:
    from backend.app.services.distributed import (
        distributed_execution_enabled,
        enqueue_distributed_task,
        fenced_execution,
    )

    with fenced_execution(execution_claim_id, execution_owner_id, execution_fencing_token):
        result = execute_train_yolo_task(job_id, celery_task_id=self.request.id)
        try:
            if distributed_execution_enabled():
                enqueue_distributed_task(
                    aggregate_type="training_job",
                    aggregate_id=job_id,
                    operation="advance_campaign",
                    task_name="gdsagent.advance_training_campaign_task",
                    queue=settings.agent_control_task_queue,
                    args=[job_id],
                )
            else:
                advance_training_campaign_task.delay(job_id)
        except Exception as exc:
            job = trainer_service.training_job_store.get(job_id)
            if job is not None:
                job.notes = (
                    f"{job.notes}\ncampaign_advance_enqueue_failed={exc.__class__.__name__}: {exc}"
                ).strip()
                trainer_service.training_job_store.upsert(job)
        return result


def _execute_advance_training_campaign_task(self, job_id: str) -> dict[str, Any]:
    from backend.app.services.agents.training_agent import (
        advance_training_campaign,
        run_training_agent,
    )
    from backend.app.stores import training_agent_run_store

    run = next(
        (item for item in training_agent_run_store.list(lambda candidate: candidate.job_id == job_id)),
        None,
    )
    if run is None:
        raise self.retry(exc=RuntimeError(f"training agent run not yet visible for job {job_id}"), countdown=2, max_retries=5)
    # The current task proves that a worker consuming the trainer queue is
    # alive. A solo worker cannot answer Celery inspect while it is planning
    # the next round, so probing it here causes a false queue-unavailable
    # failure. Redis dispatch below remains the definitive availability check.
    def launch_from_worker(request):
        return run_training_agent(
            request,
            submitter=lambda submit_request: trainer_service.submit_job(
                submit_request,
                queue_prevalidated=True,
            ),
        )

    advanced = advance_training_campaign(run.run_id, launcher=launch_from_worker)
    if advanced.request.benchmark_id:
        from backend.app.services.benchmarks import advance_benchmark_for_run

        advance_benchmark_for_run(advanced, launcher=launch_from_worker)
    return {
        "run_id": advanced.run_id,
        "status": advanced.status,
        "experiment_id": advanced.experiment_id,
        "error": advanced.error,
    }


@celery_app.task(
    bind=True,
    name="gdsagent.advance_training_campaign_task",
    queue=settings.agent_control_task_queue,
)
def advance_training_campaign_task(
    self,
    job_id: str,
    execution_claim_id: str | None = None,
    execution_owner_id: str | None = None,
    execution_fencing_token: int | None = None,
) -> dict[str, Any]:
    from backend.app.services.distributed import fenced_execution

    with fenced_execution(execution_claim_id, execution_owner_id, execution_fencing_token):
        return _execute_advance_training_campaign_task(self, job_id)


@celery_app.task(
    bind=True,
    name="gdsagent.evaluate_benchmark_release_task",
    queue=settings.evaluation_task_queue,
)
def evaluate_benchmark_release_task(self, benchmark_id: str) -> dict[str, Any]:
    """Run the post-selection blind holdout exactly outside the API process."""
    from backend.app.services.benchmarks.benchmark_service import (
        evaluate_benchmark_release,
        fail_release_evaluation,
    )

    try:
        benchmark = evaluate_benchmark_release(
            benchmark_id,
            task_id=str(getattr(self.request, "id", "") or "") or None,
        )
    except Exception as exc:
        message = f"{exc.__class__.__name__}: {exc}"
        fail_release_evaluation(
            benchmark_id,
            message,
            task_id=str(getattr(self.request, "id", "") or "") or None,
        )
        raise
    return {
        "benchmark_id": benchmark.benchmark_id,
        "status": benchmark.status,
        "release_evaluation_status": benchmark.summary.get("release_evaluation_status"),
        "release_evaluation": benchmark.summary.get("release_evaluation"),
    }
