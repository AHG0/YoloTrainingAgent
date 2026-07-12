from __future__ import annotations

from celery import Celery

from backend.app.core.config import settings


celery_app = Celery(
    "gdsagent",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["backend.app.tasks.training_tasks"],
)

celery_app.conf.update(
    task_track_started=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    result_expires=7 * 24 * 60 * 60,
    timezone="UTC",
)
