"""Transport-neutral dispatch and orphan recovery orchestration."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from backend.app.db.distributed_repositories import DistributedRepositories, utc_now_ms
from backend.app.models.distributed_execution import ExecutionClaim, OutboxEvent


class OutboxDispatcher:
    """Publish claimed messages and persist every delivery outcome."""

    def __init__(
        self,
        repositories: DistributedRepositories,
        *,
        publisher: Callable[[OutboxEvent], None],
        owner_id: str,
        max_attempts: int = 10,
        lease_ms: int = 30_000,
        retry_delay_ms: int = 5_000,
    ) -> None:
        self._repositories = repositories
        self._publisher = publisher
        self._owner_id = owner_id
        self._max_attempts = max_attempts
        self._lease_ms = lease_ms
        self._retry_delay_ms = retry_delay_ms

    def dispatch_once(self, *, limit: int = 50, now_ms: int | None = None) -> dict[str, int]:
        now = now_ms or utc_now_ms()
        claimed = self._repositories.outbox.claim_batch(
            owner_id=self._owner_id,
            limit=limit,
            lease_ms=self._lease_ms,
            now_ms=now,
        )
        published = failed = stale = 0
        for event in claimed:
            try:
                self._publisher(event)
            except Exception as exc:  # the durable state is the boundary here
                if self._repositories.outbox.mark_failed(
                    event.outbox_id,
                    owner_id=self._owner_id,
                    fencing_token=event.fencing_token,
                    error=f"{type(exc).__name__}: {exc}",
                    retry_at_ms=now + self._retry_delay_ms,
                    max_attempts=self._max_attempts,
                    now_ms=now,
                ):
                    failed += 1
                else:
                    stale += 1
            else:
                if self._repositories.outbox.mark_published(
                    event.outbox_id,
                    owner_id=self._owner_id,
                    fencing_token=event.fencing_token,
                    now_ms=now,
                ):
                    published += 1
                else:
                    stale += 1
        return {"claimed": len(claimed), "published": published, "failed": failed, "stale": stale}


@dataclass(frozen=True)
class OrphanRecoveryResult:
    scanned: int = 0
    still_owned: int = 0
    recovered: int = 0
    failed: int = 0


class OrphanRecoveryService:
    """Fence stale owners before scheduling a replacement execution attempt."""

    def __init__(
        self,
        repositories: DistributedRepositories,
        *,
        owner_id: str,
        enqueue_recovery: Callable[[ExecutionClaim, str], str],
        lease_ttl_ms: int = 60_000,
    ) -> None:
        self._repositories = repositories
        self._owner_id = owner_id
        self._enqueue_recovery = enqueue_recovery
        self._lease_ttl_ms = lease_ttl_ms

    def recover_once(
        self,
        *,
        heartbeat_before_ms: int,
        limit: int = 100,
        now_ms: int | None = None,
    ) -> OrphanRecoveryResult:
        now = now_ms or utc_now_ms()
        stale_claims = self._repositories.execution_claims.stale_active(
            heartbeat_before_ms=heartbeat_before_ms,
            limit=limit,
        )
        still_owned = recovered = failed = 0
        for claim in stale_claims:
            if (
                claim.lease_key
                and claim.owner_id
                and claim.fencing_token is not None
                and self._repositories.leases.is_current(
                    claim.lease_key,
                    owner_id=claim.owner_id,
                    fencing_token=claim.fencing_token,
                    now_ms=now,
                )
            ):
                still_owned += 1
                continue
            orphaned = self._repositories.execution_claims.mark_orphaned(
                claim.claim_id,
                expected_owner_id=claim.owner_id,
                expected_fencing_token=claim.fencing_token,
                reason="execution heartbeat expired and its lease is no longer current",
                now_ms=now,
            )
            if orphaned is None:
                still_owned += 1
                continue
            lease_key = claim.lease_key or f"execution:{claim.idempotency_key}"
            grant = self._repositories.leases.acquire(
                lease_key,
                owner_id=self._owner_id,
                ttl_ms=self._lease_ttl_ms,
                now_ms=now,
                metadata={"claim_id": claim.claim_id, "recovery": True},
            )
            if grant is None:
                still_owned += 1
                continue
            # Queue IDs are deterministic per logical attempt. The queue can
            # therefore deduplicate a retry after a crash between send/commit.
            next_attempt = claim.attempt + 1
            deterministic_task_id = f"exec-{claim.idempotency_key.rsplit(':', 1)[-1][:24]}-{next_attempt}"
            try:
                rebound = self._repositories.execution_claims.bind_attempt(
                    claim.claim_id,
                    owner_id=self._owner_id,
                    lease_key=lease_key,
                    fencing_token=grant.fencing_token,
                    queue_task_id=deterministic_task_id,
                    recovery=True,
                    now_ms=now,
                )
                queue_task_id = self._enqueue_recovery(rebound, deterministic_task_id)
                if queue_task_id != deterministic_task_id:
                    raise RuntimeError("recovery publisher changed the deterministic task id")
            except Exception as exc:
                failed += 1
                self._repositories.leases.release(
                    lease_key,
                    owner_id=self._owner_id,
                    fencing_token=grant.fencing_token,
                )
                # The claim stays orphaned and can be retried by a later scan.
                orphaned.last_error = f"recovery enqueue failed: {type(exc).__name__}: {exc}"
            else:
                recovered += 1
        return OrphanRecoveryResult(
            scanned=len(stale_claims),
            still_owned=still_owned,
            recovered=recovered,
            failed=failed,
        )
