from __future__ import annotations

from typing import Any

from celery import Celery, bootsteps

from backend.app.core.config import settings

celery_app = Celery(
    "gdsagent",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["backend.app.tasks.training_tasks"],
)

celery_app.conf.update(
    task_default_queue=settings.agent_control_task_queue,
    task_routes={
        "gdsagent.train_yolo_task": {"queue": settings.trainer_task_queue},
        "gdsagent.run_training_agent_task": {"queue": settings.agent_control_task_queue},
        "gdsagent.advance_training_campaign_task": {"queue": settings.agent_control_task_queue},
        "gdsagent.evaluate_benchmark_release_task": {"queue": settings.evaluation_task_queue},
        "gdsagent.dispatch_outbox_task": {"queue": settings.agent_control_task_queue},
        "gdsagent.recover_orphaned_executions_task": {"queue": settings.agent_control_task_queue},
        "gdsagent.advance_benchmark_task": {"queue": settings.agent_control_task_queue},
    },
    task_track_started=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    # Redis re-delivers an unacknowledged message after visibility_timeout.
    # YOLO jobs can legitimately run for hours, so the one-hour default can
    # launch a duplicate GPU training while the original worker is still alive.
    broker_transport_options={
        "visibility_timeout": settings.trainer_task_visibility_timeout_seconds,
    },
    result_backend_transport_options={
        "visibility_timeout": settings.trainer_task_visibility_timeout_seconds,
        "retry_policy": {"timeout": 5.0},
    },
    broker_connection_retry_on_startup=True,
    result_backend_always_retry=True,
    result_backend_max_retries=20,
    result_backend_base_sleep_between_retries_ms=100,
    result_backend_max_sleep_between_retries_ms=5000,
    result_expires=7 * 24 * 60 * 60,
    timezone="UTC",
    beat_schedule={
        "dispatch-persistent-outbox": {
            "task": "gdsagent.dispatch_outbox_task",
            "schedule": 2.0,
        },
        "recover-orphaned-executions": {
            "task": "gdsagent.recover_orphaned_executions_task",
            "schedule": 30.0,
        },
    },
)


def validate_trainer_worker_runtime(snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fail worker startup when it cannot satisfy the trainer queue contract."""
    if snapshot is None:
        from backend.app.services.trainer.trainer_runner import runtime_snapshot

        snapshot = runtime_snapshot()
    if not snapshot.get("ultralytics_installed"):
        raise RuntimeError("trainer worker requires Ultralytics in its Python environment")
    if settings.trainer_require_gpu and not snapshot.get("cuda_available"):
        raise RuntimeError("trainer worker requires a CUDA-capable PyTorch runtime")
    if settings.trainer_require_gpu and int(snapshot.get("cuda_device_count") or 0) < 1:
        raise RuntimeError("trainer worker did not discover a CUDA device")
    return snapshot


class TrainerRuntimeGuard(bootsteps.StartStopStep):
    """Celery bootstep that prevents an incapable worker consuming GPU jobs."""

    requires = ()

    def start(self, worker: Any) -> None:
        # ``setup_queues`` narrows app.amqp.queues to the queues selected by
        # this worker before bootsteps start. CPU-only control workers should
        # therefore start without importing/probing CUDA, while any worker
        # capable of receiving GPU work retains the strict runtime contract.
        selected_queues = set(worker.app.amqp.queues.keys())
        gpu_queues = {settings.trainer_task_queue, settings.evaluation_task_queue}
        if selected_queues & gpu_queues:
            validate_trainer_worker_runtime()


celery_app.steps["worker"].add(TrainerRuntimeGuard)
