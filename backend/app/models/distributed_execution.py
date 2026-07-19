"""Persistent contracts for reliable distributed execution.

These models deliberately contain no Celery or FastAPI types.  They are the
durable facts shared by an API process, dispatchers and workers.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

OutboxStatus = Literal["pending", "publishing", "published", "dead"]
ExecutionState = Literal[
    "claimed",
    "enqueued",
    "running",
    "succeeded",
    "failed",
    "orphaned",
    "recovering",
]


class OutboxEvent(BaseModel):
    """One domain event waiting to be published to a message transport."""

    outbox_id: str
    event_id: str
    topic: str
    partition_key: str
    payload: dict[str, Any] = Field(default_factory=dict)
    status: OutboxStatus = "pending"
    attempts: int = 0
    available_at_ms: int
    published_at_ms: int | None = None
    last_error: str | None = None
    locked_by: str | None = None
    locked_until_ms: int | None = None
    fencing_token: int = 0
    created_at_ms: int
    updated_at_ms: int


class LeaseGrant(BaseModel):
    """A time-bounded ownership grant protected by a monotonic token."""

    lease_key: str
    owner_id: str
    fencing_token: int
    acquired_at_ms: int
    expires_at_ms: int
    heartbeat_at_ms: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExecutionClaim(BaseModel):
    """Durable identity and recovery state of one logical side effect."""

    claim_id: str
    aggregate_type: str
    aggregate_id: str
    operation: str
    idempotency_key: str
    state: ExecutionState = "claimed"
    attempt: int = 0
    queue_task_id: str | None = None
    owner_id: str | None = None
    lease_key: str | None = None
    fencing_token: int | None = None
    heartbeat_at_ms: int | None = None
    started_at_ms: int | None = None
    finished_at_ms: int | None = None
    request_payload: dict[str, Any] = Field(default_factory=dict)
    result_payload: dict[str, Any] = Field(default_factory=dict)
    last_error: str | None = None
    created_at_ms: int
    updated_at_ms: int

