from __future__ import annotations

import pytest
from sqlalchemy import func, select

from backend.app.db.distributed_repositories import (
    OutboxEventRow,
    create_distributed_repositories,
)
from backend.app.services.distributed import runtime
from backend.app.services.distributed.reliability import OrphanRecoveryService


def test_distributed_enqueue_is_idempotent_and_uses_one_outbox_message(monkeypatch) -> None:
    repositories = create_distributed_repositories("sqlite:///:memory:")
    monkeypatch.setattr(runtime, "distributed_repositories", lambda: repositories)
    monkeypatch.setattr(runtime, "dispatch_outbox_once", lambda **_kwargs: {"published": 0})

    first_task_id, first = runtime.enqueue_distributed_task(
        aggregate_type="training_job",
        aggregate_id="job-1",
        operation="train_yolo",
        task_name="gdsagent.train_yolo_task",
        queue="trainer.gpu",
        args=["job-1"],
    )
    second_task_id, second = runtime.enqueue_distributed_task(
        aggregate_type="training_job",
        aggregate_id="job-1",
        operation="train_yolo",
        task_name="gdsagent.train_yolo_task",
        queue="trainer.gpu",
        args=["job-1"],
    )

    assert first_task_id == second_task_id
    assert first.claim_id == second.claim_id
    with repositories.session_factory() as session:
        assert session.scalar(select(func.count()).select_from(OutboxEventRow)) == 1


def test_fencing_rejects_duplicate_delivery_after_success(monkeypatch) -> None:
    repositories = create_distributed_repositories("sqlite:///:memory:")
    monkeypatch.setattr(runtime, "distributed_repositories", lambda: repositories)
    monkeypatch.setattr(runtime, "distributed_execution_enabled", lambda: True)
    monkeypatch.setattr(runtime, "dispatch_outbox_once", lambda **_kwargs: {"published": 0})
    task_id, claim = runtime.enqueue_distributed_task(
        aggregate_type="training_agent_run",
        aggregate_id="run-1",
        operation="plan",
        task_name="gdsagent.run_training_agent_task",
        queue="agent.control",
        args=["run-1", {}],
    )
    current = repositories.execution_claims.get(claim.claim_id)
    assert current is not None and current.fencing_token is not None

    with runtime.fenced_execution(
        current.claim_id,
        task_id,
        current.fencing_token,
    ):
        pass

    assert repositories.execution_claims.get(current.claim_id).state == "succeeded"
    with pytest.raises(RuntimeError, match="duplicate or stale"):
        with runtime.fenced_execution(current.claim_id, task_id, current.fencing_token):
            pass


def test_expired_owner_gets_higher_fencing_token() -> None:
    repositories = create_distributed_repositories("sqlite:///:memory:")
    first = repositories.leases.acquire("campaign:c1", owner_id="worker-a", ttl_ms=10, now_ms=100)
    second = repositories.leases.acquire("campaign:c1", owner_id="worker-b", ttl_ms=10, now_ms=111)

    assert first is not None and second is not None
    assert second.fencing_token > first.fencing_token
    assert repositories.leases.is_current(
        "campaign:c1", owner_id="worker-a", fencing_token=first.fencing_token, now_ms=112
    ) is False


def test_orphan_recovery_creates_one_fenced_replacement_attempt() -> None:
    repositories = create_distributed_repositories("sqlite:///:memory:")
    claim, _ = repositories.execution_claims.create_or_get(
        aggregate_type="training_job",
        aggregate_id="job-orphan",
        operation="train_yolo",
        request_payload={"task_name": "gdsagent.train_yolo_task", "queue": "trainer.gpu", "args": ["job-orphan"]},
        now_ms=100,
    )
    grant = repositories.leases.acquire(
        "execution:job-orphan", owner_id="dead-worker", ttl_ms=10, now_ms=100
    )
    assert grant is not None
    repositories.execution_claims.bind_attempt(
        claim.claim_id,
        owner_id="dead-worker",
        lease_key=grant.lease_key,
        fencing_token=grant.fencing_token,
        queue_task_id="old-task",
        now_ms=100,
    )
    published: list[tuple[str, int | None]] = []
    recovery = OrphanRecoveryService(
        repositories,
        owner_id="recovery-worker",
        enqueue_recovery=lambda rebound, task_id: (
            published.append((task_id, rebound.fencing_token)) or task_id
        ),
        lease_ttl_ms=100,
    )

    result = recovery.recover_once(heartbeat_before_ms=150, now_ms=200)
    latest = repositories.execution_claims.get(claim.claim_id)

    assert result.recovered == 1 and result.failed == 0
    assert latest is not None and latest.state == "recovering" and latest.attempt == 2
    assert latest.fencing_token is not None and latest.fencing_token > grant.fencing_token
    assert published == [(latest.queue_task_id, latest.fencing_token)]
