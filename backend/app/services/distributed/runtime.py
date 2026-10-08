"""Production bridge from durable SQL execution facts to Celery."""
from __future__ import annotations

import hashlib
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from backend.app.core.config import settings
from backend.app.db.distributed_repositories import (
    DistributedRepositories,
    create_distributed_repositories,
    stable_idempotency_key,
    utc_now_ms,
)
from backend.app.models.distributed_execution import ExecutionClaim, OutboxEvent
from backend.app.services.distributed.reliability import OrphanRecoveryService, OutboxDispatcher

LEASE_TTL_MS = 180_000


def distributed_execution_enabled() -> bool:
    return settings.storage_backend.strip().lower() in {"mysql", "sqlalchemy", "database"}


@lru_cache(maxsize=1)
def distributed_repositories() -> DistributedRepositories:
    if not distributed_execution_enabled():
        raise RuntimeError("distributed execution requires SQLAlchemy/MySQL storage")
    return create_distributed_repositories(
        settings.database_url,
        initialize_schema=settings.database_auto_create_schema,
    )


def stable_task_id(operation: str, aggregate_id: str, *, attempt: int = 1) -> str:
    digest = hashlib.sha256(f"{operation}:{aggregate_id}".encode()).hexdigest()[:24]
    return f"gds-{operation}-{digest}-{attempt}"


def _publish(event: OutboxEvent) -> None:
    from backend.app.tasks.celery_app import celery_app

    payload = event.payload
    result = celery_app.send_task(
        event.topic,
        args=payload.get("args") or [],
        kwargs=payload.get("kwargs") or {},
        task_id=str(payload["task_id"]),
        queue=str(payload["queue"]),
    )
    if str(getattr(result, "id", payload["task_id"])) != str(payload["task_id"]):
        raise RuntimeError("message transport changed the stable task id")


def dispatch_outbox_once(*, limit: int = 50) -> dict[str, int]:
    owner = f"outbox-{os.getpid()}-{threading.get_ident()}"
    return OutboxDispatcher(
        distributed_repositories(), publisher=_publish, owner_id=owner
    ).dispatch_once(limit=limit)


def recover_orphaned_executions_once(*, limit: int = 100) -> dict[str, int]:
    """Fence expired workers and durably requeue their logical operation."""
    repositories = distributed_repositories()
    owner_id = f"recovery-{os.getpid()}-{threading.get_ident()}"

    def enqueue_recovery(claim: ExecutionClaim, task_id: str) -> str:
        request = claim.request_payload
        repositories.outbox.enqueue(
            event_id=f"celery:{task_id}",
            topic=str(request["task_name"]),
            partition_key=claim.aggregate_id,
            payload={
                "task_id": task_id,
                "queue": str(request["queue"]),
                "args": request.get("args") or [],
                "kwargs": {
                    "execution_claim_id": claim.claim_id,
                    "execution_owner_id": owner_id,
                    "execution_fencing_token": claim.fencing_token,
                },
            },
        )
        return task_id

    result = OrphanRecoveryService(
        repositories,
        owner_id=owner_id,
        enqueue_recovery=enqueue_recovery,
        lease_ttl_ms=LEASE_TTL_MS,
    ).recover_once(
        heartbeat_before_ms=utc_now_ms() - LEASE_TTL_MS,
        limit=limit,
    )
    dispatch_outbox_once(limit=limit)
    return {
        "scanned": result.scanned,
        "still_owned": result.still_owned,
        "recovered": result.recovered,
        "failed": result.failed,
    }


def cancel_distributed_execution(
    *, aggregate_type: str, aggregate_id: str, operation: str, reason: str
) -> ExecutionClaim | None:
    if not distributed_execution_enabled():
        return None
    return distributed_repositories().execution_claims.cancel_logical_operation(
        aggregate_type=aggregate_type,
        aggregate_id=aggregate_id,
        operation=operation,
        reason=reason,
    )


def enqueue_distributed_task(
    *,
    aggregate_type: str,
    aggregate_id: str,
    operation: str,
    task_name: str,
    queue: str,
    args: list[Any],
    task_id: str | None = None,
) -> tuple[str, ExecutionClaim]:
    """Persist a claim and Outbox message before best-effort publication."""
    repositories = distributed_repositories()
    stable_id = task_id or stable_task_id(operation, aggregate_id)
    idempotency_key = stable_idempotency_key(
        "task", aggregate_type, aggregate_id, operation, version="v1"
    )
    claim, created = repositories.execution_claims.create_or_get(
        aggregate_type=aggregate_type,
        aggregate_id=aggregate_id,
        operation=operation,
        request_payload={"task_name": task_name, "queue": queue, "args": args},
        idempotency_key=idempotency_key,
    )
    if claim.state in {"succeeded", "running", "enqueued", "recovering"}:
        return claim.queue_task_id or stable_id, claim
    owner_id = stable_id
    lease_key = f"execution:{aggregate_type}:{aggregate_id}:{operation}"
    grant = repositories.leases.acquire(
        lease_key,
        owner_id=owner_id,
        ttl_ms=LEASE_TTL_MS,
        metadata={"claim_id": claim.claim_id, "task_id": stable_id},
    )
    if grant is None:
        latest = repositories.execution_claims.get(claim.claim_id)
        return (latest.queue_task_id if latest and latest.queue_task_id else stable_id), latest or claim
    bound = repositories.execution_claims.bind_attempt(
        claim.claim_id,
        owner_id=owner_id,
        lease_key=lease_key,
        fencing_token=grant.fencing_token,
        queue_task_id=stable_id,
        recovery=(not created and claim.state in {"orphaned", "failed"}),
    )
    repositories.outbox.enqueue(
        event_id=f"celery:{stable_id}",
        topic=task_name,
        partition_key=aggregate_id,
        payload={
            "task_id": stable_id,
            "queue": queue,
            "args": args,
            "kwargs": {
                "execution_claim_id": bound.claim_id,
                "execution_owner_id": owner_id,
                "execution_fencing_token": grant.fencing_token,
            },
        },
    )
    # Broker outages leave a durable pending event. Beat retries it later.
    dispatch_outbox_once(limit=20)
    return stable_id, bound


@contextmanager
def fenced_execution(
    claim_id: str | None,
    owner_id: str | None,
    fencing_token: int | None,
) -> Iterator[None]:
    """Reject duplicate/stale deliveries and heartbeat long GPU work."""
    if not claim_id or not owner_id or fencing_token is None or not distributed_execution_enabled():
        yield
        return
    repositories = distributed_repositories()
    started = repositories.execution_claims.transition(
        claim_id,
        owner_id=owner_id,
        fencing_token=fencing_token,
        target_state="running",
    )
    if started is None:
        raise RuntimeError("duplicate or stale distributed delivery rejected by fencing token")
    stopped = threading.Event()

    def renew() -> None:
        while not stopped.wait(30):
            if repositories.execution_claims.heartbeat(
                claim_id,
                owner_id=owner_id,
                fencing_token=fencing_token,
                lease_ttl_ms=LEASE_TTL_MS,
            ) is None:
                stopped.set()
                return

    thread = threading.Thread(target=renew, daemon=True, name=f"lease-{claim_id[:8]}")
    thread.start()
    try:
        yield
    except Exception as exc:
        repositories.execution_claims.transition(
            claim_id,
            owner_id=owner_id,
            fencing_token=fencing_token,
            target_state="failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    else:
        repositories.execution_claims.transition(
            claim_id,
            owner_id=owner_id,
            fencing_token=fencing_token,
            target_state="succeeded",
        )
    finally:
        stopped.set()
        thread.join(timeout=1)
        if started.lease_key:
            repositories.leases.release(
                started.lease_key,
                owner_id=owner_id,
                fencing_token=fencing_token,
            )
