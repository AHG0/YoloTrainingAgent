"""SQL repositories for transactional outbox, leases and execution claims."""

# ─────────────────────────────────────────────────────────────────────────────
# 【模块定位】分布式可靠性的三块基石：事务性发件箱、租约、执行声明。
#
# 【1. 事务性发件箱（Transactional Outbox）—— 解决"双写不一致"】
#   经典难题：改数据库 + 发消息到队列，两步不是原子的。
#   先写库后发消息 → 发消息时崩了，事件丢失；
#   先发消息后写库 → 写库失败，消费者已经动起来了。
#   解法：把事件和业务数据写在**同一个数据库事务**里（outbox 表），
#         再由独立的 dispatcher 读 outbox 投递到 Celery。
#   关键实现细节：enqueue 支持传入 session ——
#   传了就加入调用方事务（真正原子），不传就自己开一个。
#   幂等靠 event_id 唯一约束：重复 enqueue 同一 event_id 直接返回已有记录。
#
# 【2. 租约（Lease）—— 解决"任务被两个 worker 同时认领"】
#   带过期时间的排他持有。持有者需续租，崩溃后租约自然过期，
#   任务可被他人接管，不会永久卡死。
#
# 【3. 执行声明（ExecutionClaim）—— 解决"同一操作被执行两次"】
#   (aggregate_type, aggregate_id, operation) 上做幂等键。
#   Celery 的 acks_late + 重试意味着同一个任务可能投递多次，
#   没有这层保护就会重复烧 GPU。
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    and_,
    create_engine,
    or_,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.models.distributed_execution import ExecutionClaim, LeaseGrant, OutboxEvent


def utc_now_ms() -> int:
    return time.time_ns() // 1_000_000


# 【中文】生成确定性幂等键。三个细节都是踩过坑才有：
#   1) sort_keys=True —— 字典键顺序不同会产生不同键，必须规范化
#   2) ensure_ascii=False + separators —— 保证同一份数据在任何机器上
#      序列化结果完全一致（否则中文字段会让键"漂移"）
#   3) 带 version 前缀 —— 将来改了键的构造规则可以并存过渡，
#      不会让历史键突然失效导致重复执行
# 返回值对 MySQL 安全（namespace 清洗为字母数字 + ._-，截断到 64 字符），
# 避免特殊字符引发索引长度或排序规则问题。
def stable_idempotency_key(
    namespace: str,
    *identity: object,
    payload: object | None = None,
    version: str = "v1",
) -> str:
    """Return a deterministic, MySQL-safe key from canonical business input."""
    normalized_namespace = "".join(
        character if character.isalnum() or character in "._-" else "-"
        for character in namespace.strip().lower()
    )[:64]
    if not normalized_namespace:
        raise ValueError("idempotency namespace must not be empty")
    document = {
        "identity": [str(item) for item in identity],
        "payload": payload,
        "version": version,
    }
    canonical = json.dumps(
        document,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return f"{normalized_namespace}:{version}:{hashlib.sha256(canonical).hexdigest()}"


class DistributedBase(DeclarativeBase):
    pass


class OutboxEventRow(DistributedBase):
    __tablename__ = "outbox_events"

    outbox_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    event_id: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    topic: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    partition_key: Mapped[str] = mapped_column(String(128), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    available_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    published_at_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    locked_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    locked_until_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    fencing_token: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    created_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    updated_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    __table_args__ = (
        Index("ix_outbox_dispatch", "status", "available_at_ms", "outbox_id"),
        Index("ix_outbox_expired_claim", "status", "locked_until_ms"),
    )


class DistributedLeaseRow(DistributedBase):
    __tablename__ = "distributed_leases"

    lease_key: Mapped[str] = mapped_column(String(191), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    fencing_token: Mapped[int] = mapped_column(BigInteger, nullable=False)
    acquired_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    expires_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False, index=True)
    heartbeat_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)


class ExecutionClaimRow(DistributedBase):
    __tablename__ = "execution_claims"

    claim_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    aggregate_type: Mapped[str] = mapped_column(String(64), nullable=False)
    aggregate_id: Mapped[str] = mapped_column(String(128), nullable=False)
    operation: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(191), nullable=False, unique=True)
    state: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    queue_task_id: Mapped[str | None] = mapped_column(String(191), nullable=True, unique=True)
    owner_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_key: Mapped[str | None] = mapped_column(String(191), nullable=True)
    fencing_token: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    heartbeat_at_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    started_at_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    finished_at_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    request_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    result_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    updated_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    __table_args__ = (
        UniqueConstraint(
            "aggregate_type",
            "aggregate_id",
            "operation",
            name="uq_execution_claim_logical_operation",
        ),
        Index("ix_execution_claim_recovery", "state", "heartbeat_at_ms"),
    )


def _outbox_domain(row: OutboxEventRow) -> OutboxEvent:
    return OutboxEvent.model_validate({column.name: getattr(row, column.name) for column in row.__table__.columns})


def _lease_domain(row: DistributedLeaseRow) -> LeaseGrant:
    return LeaseGrant(
        lease_key=row.lease_key,
        owner_id=row.owner_id,
        fencing_token=row.fencing_token,
        acquired_at_ms=row.acquired_at_ms,
        expires_at_ms=row.expires_at_ms,
        heartbeat_at_ms=row.heartbeat_at_ms,
        metadata=row.metadata_json or {},
    )


def _claim_domain(row: ExecutionClaimRow) -> ExecutionClaim:
    return ExecutionClaim.model_validate({column.name: getattr(row, column.name) for column in row.__table__.columns})


# 【中文】发件箱入队。两个关键设计：
#   1) **可加入调用方事务**：session 参数非空时复用该 session，
#      事件与业务数据在同一事务里提交，这才是"事务性"发件箱的本意；
#      若总是自己开事务，就无法保证原子性，退化成普通消息队列。
#   2) **幂等**：先按 event_id 查重，已存在直接返回，
#      依赖唯一约束兜底（捕获 IntegrityError）。
#      这样上层重试（Celery retry）不会产生重复事件。
class TransactionalOutboxRepository:
    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self._session_factory = session_factory

    def enqueue(
        self,
        *,
        event_id: str,
        topic: str,
        partition_key: str,
        payload: dict[str, Any],
        available_at_ms: int | None = None,
        session: Session | None = None,
    ) -> OutboxEvent:
        """Persist once; a supplied session makes this part of caller's transaction."""
        owns_session = session is None
        active_session = session or self._session_factory()
        try:
            existing = active_session.scalar(
                select(OutboxEventRow).where(OutboxEventRow.event_id == event_id)
            )
            if existing is not None:
                return _outbox_domain(existing)
            now = utc_now_ms()
            row = OutboxEventRow(
                outbox_id=str(uuid4()),
                event_id=event_id,
                topic=topic,
                partition_key=partition_key,
                payload=payload,
                status="pending",
                attempts=0,
                available_at_ms=available_at_ms or now,
                fencing_token=0,
                created_at_ms=now,
                updated_at_ms=now,
            )
            active_session.add(row)
            active_session.flush()
            if owns_session:
                active_session.commit()
            return _outbox_domain(row)
        except IntegrityError:
            if not owns_session:
                raise
            active_session.rollback()
            existing = active_session.scalar(
                select(OutboxEventRow).where(OutboxEventRow.event_id == event_id)
            )
            if existing is None:
                raise
            return _outbox_domain(existing)
        finally:
            if owns_session:
                active_session.close()

    def claim_batch(
        self,
        *,
        owner_id: str,
        limit: int = 50,
        lease_ms: int = 30_000,
        now_ms: int | None = None,
    ) -> list[OutboxEvent]:
        if limit < 1 or lease_ms < 1:
            raise ValueError("limit and lease_ms must be positive")
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            candidates = session.scalars(
                select(OutboxEventRow)
                .where(
                    OutboxEventRow.available_at_ms <= now,
                    or_(
                        OutboxEventRow.status == "pending",
                        and_(
                            OutboxEventRow.status == "publishing",
                            OutboxEventRow.locked_until_ms <= now,
                        ),
                    ),
                )
                .order_by(OutboxEventRow.available_at_ms, OutboxEventRow.outbox_id)
                .limit(limit)
                .with_for_update(skip_locked=True)
            ).all()
            for row in candidates:
                row.status = "publishing"
                row.attempts += 1
                row.locked_by = owner_id
                row.locked_until_ms = now + lease_ms
                row.fencing_token += 1
                row.updated_at_ms = now
            session.commit()
            return [_outbox_domain(row) for row in candidates]

    def mark_published(
        self,
        outbox_id: str,
        *,
        owner_id: str,
        fencing_token: int,
        now_ms: int | None = None,
    ) -> bool:
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            row = session.get(OutboxEventRow, outbox_id, with_for_update=True)
            if not self._owns(row, owner_id, fencing_token):
                return False
            row.status = "published"
            row.published_at_ms = now
            row.locked_by = None
            row.locked_until_ms = None
            row.last_error = None
            row.updated_at_ms = now
            session.commit()
            return True

    def mark_failed(
        self,
        outbox_id: str,
        *,
        owner_id: str,
        fencing_token: int,
        error: str,
        retry_at_ms: int,
        max_attempts: int = 10,
        now_ms: int | None = None,
    ) -> bool:
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            row = session.get(OutboxEventRow, outbox_id, with_for_update=True)
            if not self._owns(row, owner_id, fencing_token):
                return False
            row.status = "dead" if row.attempts >= max_attempts else "pending"
            row.available_at_ms = retry_at_ms
            row.locked_by = None
            row.locked_until_ms = None
            row.last_error = error[:4000]
            row.updated_at_ms = now
            session.commit()
            return True

    def get(self, outbox_id: str) -> OutboxEvent | None:
        with self._session_factory() as session:
            row = session.get(OutboxEventRow, outbox_id)
            return _outbox_domain(row) if row else None

    @staticmethod
    def _owns(row: OutboxEventRow | None, owner_id: str, fencing_token: int) -> bool:
        return bool(
            row is not None
            and row.status == "publishing"
            and row.locked_by == owner_id
            and row.fencing_token == fencing_token
        )


# 【中文】租约（分布式锁）。比普通锁多两样东西：
#   1) **fencing_token（栅栏令牌）**：每次获取递增。
#      用途是防御"假死持有者"——某个 worker GC 停顿后以为自己还持有锁，
#      带着旧令牌去写，下游比对令牌就能拒绝这个迟到的写入。
#      没有它，锁过期后旧持有者的迟到操作会污染数据。
#   2) **TTL + 心跳**：持有者需续租；崩溃后租约自然过期，
#      任务可被接管，不会像普通互斥锁那样永久卡死。
# 实现上用 SELECT ... FOR UPDATE 行锁保证获取动作的原子性。
class LeaseRepository:
    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self._session_factory = session_factory

    def acquire(
        self,
        lease_key: str,
        *,
        owner_id: str,
        ttl_ms: int,
        now_ms: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LeaseGrant | None:
        if ttl_ms < 1:
            raise ValueError("ttl_ms must be positive")
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            row = session.get(DistributedLeaseRow, lease_key, with_for_update=True)
            if row is None:
                row = DistributedLeaseRow(
                    lease_key=lease_key,
                    owner_id=owner_id,
                    fencing_token=1,
                    acquired_at_ms=now,
                    expires_at_ms=now + ttl_ms,
                    heartbeat_at_ms=now,
                    metadata_json=metadata or {},
                )
                session.add(row)
            elif row.owner_id == owner_id and row.expires_at_ms > now:
                row.expires_at_ms = now + ttl_ms
                row.heartbeat_at_ms = now
                if metadata is not None:
                    row.metadata_json = metadata
            elif row.expires_at_ms <= now:
                row.owner_id = owner_id
                row.fencing_token += 1
                row.acquired_at_ms = now
                row.expires_at_ms = now + ttl_ms
                row.heartbeat_at_ms = now
                row.metadata_json = metadata or {}
            else:
                return None
            session.commit()
            return _lease_domain(row)

    def heartbeat(
        self,
        lease_key: str,
        *,
        owner_id: str,
        fencing_token: int,
        ttl_ms: int,
        now_ms: int | None = None,
    ) -> LeaseGrant | None:
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            row = session.get(DistributedLeaseRow, lease_key, with_for_update=True)
            if not self._owns(row, owner_id, fencing_token) or row.expires_at_ms <= now:
                return None
            row.heartbeat_at_ms = now
            row.expires_at_ms = now + ttl_ms
            session.commit()
            return _lease_domain(row)

    def release(self, lease_key: str, *, owner_id: str, fencing_token: int) -> bool:
        with self._session_factory() as session:
            row = session.get(DistributedLeaseRow, lease_key, with_for_update=True)
            if not self._owns(row, owner_id, fencing_token):
                return False
            # Keep the row so a future owner always receives a strictly larger
            # fencing token. Deleting it would reset the token to one.
            row.expires_at_ms = 0
            session.commit()
            return True

    def is_current(
        self,
        lease_key: str,
        *,
        owner_id: str,
        fencing_token: int,
        now_ms: int | None = None,
    ) -> bool:
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            row = session.get(DistributedLeaseRow, lease_key)
            return bool(
                self._owns(row, owner_id, fencing_token)
                and row.expires_at_ms > now
            )

    @staticmethod
    def _owns(row: DistributedLeaseRow | None, owner_id: str, fencing_token: int) -> bool:
        return bool(
            row is not None
            and row.owner_id == owner_id
            and row.fencing_token == fencing_token
        )


# 【中文】执行声明：同一个"操作"只允许真正执行一次。
# 幂等键 = (aggregate_type, aggregate_id, operation) + 请求负载的哈希。
# 场景：Celery 开了 acks_late，worker 崩溃后任务会被重新投递；
# 再加 retry 机制，同一个训练任务可能被提交多次。
# 没有这层，一次崩溃 = 多烧几小时 GPU。
# ACTIVE_STATES 含 "recovering"：正在恢复中的声明也算活跃，
# 防止恢复期间另一个请求插进来重复执行。
class ExecutionClaimRepository:
    ACTIVE_STATES = ("enqueued", "running", "recovering")

    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self._session_factory = session_factory

    def create_or_get(
        self,
        *,
        aggregate_type: str,
        aggregate_id: str,
        operation: str,
        request_payload: dict[str, Any],
        idempotency_key: str | None = None,
        now_ms: int | None = None,
    ) -> tuple[ExecutionClaim, bool]:
        key = idempotency_key or stable_idempotency_key(
            "execution", aggregate_type, aggregate_id, operation, payload=request_payload
        )
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            existing = session.scalar(
                select(ExecutionClaimRow).where(ExecutionClaimRow.idempotency_key == key)
            )
            if existing is not None:
                return _claim_domain(existing), False
            row = ExecutionClaimRow(
                claim_id=str(uuid4()),
                aggregate_type=aggregate_type,
                aggregate_id=aggregate_id,
                operation=operation,
                idempotency_key=key,
                state="claimed",
                attempt=0,
                request_payload=request_payload,
                result_payload={},
                created_at_ms=now,
                updated_at_ms=now,
            )
            session.add(row)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                existing = session.scalar(
                    select(ExecutionClaimRow).where(
                        or_(
                            ExecutionClaimRow.idempotency_key == key,
                            and_(
                                ExecutionClaimRow.aggregate_type == aggregate_type,
                                ExecutionClaimRow.aggregate_id == aggregate_id,
                                ExecutionClaimRow.operation == operation,
                            ),
                        )
                    )
                )
                if existing is None:
                    raise
                return _claim_domain(existing), False
            return _claim_domain(row), True

    def bind_attempt(
        self,
        claim_id: str,
        *,
        owner_id: str,
        lease_key: str,
        fencing_token: int,
        queue_task_id: str,
        recovery: bool = False,
        now_ms: int | None = None,
    ) -> ExecutionClaim:
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            row = session.get(ExecutionClaimRow, claim_id, with_for_update=True)
            if row is None:
                raise ValueError(f"execution claim not found: {claim_id}")
            lease = session.get(DistributedLeaseRow, lease_key, with_for_update=True)
            if (
                lease is None
                or lease.owner_id != owner_id
                or lease.fencing_token != fencing_token
                or lease.expires_at_ms <= now
            ):
                raise ValueError("cannot bind attempt with a stale or foreign lease")
            allowed = {"orphaned", "failed"} if recovery else {"claimed"}
            if row.state not in allowed:
                raise ValueError(f"cannot bind attempt from state={row.state}")
            row.attempt += 1
            row.state = "recovering" if recovery else "enqueued"
            row.owner_id = owner_id
            row.lease_key = lease_key
            row.fencing_token = fencing_token
            row.queue_task_id = queue_task_id
            row.heartbeat_at_ms = now
            row.started_at_ms = row.started_at_ms or now
            row.finished_at_ms = None
            row.last_error = None
            row.updated_at_ms = now
            session.commit()
            return _claim_domain(row)

    def transition(
        self,
        claim_id: str,
        *,
        owner_id: str,
        fencing_token: int,
        target_state: str,
        result_payload: dict[str, Any] | None = None,
        error: str | None = None,
        now_ms: int | None = None,
    ) -> ExecutionClaim | None:
        allowed = {
            "enqueued": {"running", "failed"},
            "recovering": {"enqueued", "running", "failed"},
            "running": {"succeeded", "failed"},
        }
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            row = session.get(ExecutionClaimRow, claim_id, with_for_update=True)
            lease = (
                session.get(DistributedLeaseRow, row.lease_key, with_for_update=True)
                if row is not None and row.lease_key
                else None
            )
            if (
                row is None
                or row.owner_id != owner_id
                or row.fencing_token != fencing_token
                or lease is None
                or lease.owner_id != owner_id
                or lease.fencing_token != fencing_token
                or lease.expires_at_ms <= now
                or target_state not in allowed.get(row.state, set())
            ):
                return None
            row.state = target_state
            row.heartbeat_at_ms = now
            row.updated_at_ms = now
            if result_payload is not None:
                row.result_payload = result_payload
            if error is not None:
                row.last_error = error[:4000]
            if target_state in {"succeeded", "failed"}:
                row.finished_at_ms = now
            session.commit()
            return _claim_domain(row)

    def heartbeat(
        self,
        claim_id: str,
        *,
        owner_id: str,
        fencing_token: int,
        lease_ttl_ms: int,
        now_ms: int | None = None,
    ) -> ExecutionClaim | None:
        """Renew an active execution only while its fenced lease is current."""
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            row = session.get(ExecutionClaimRow, claim_id, with_for_update=True)
            lease = (
                session.get(DistributedLeaseRow, row.lease_key, with_for_update=True)
                if row is not None and row.lease_key else None
            )
            if (
                row is None
                or row.state not in self.ACTIVE_STATES
                or row.owner_id != owner_id
                or row.fencing_token != fencing_token
                or lease is None
                or lease.owner_id != owner_id
                or lease.fencing_token != fencing_token
                or lease.expires_at_ms <= now
            ):
                return None
            lease.heartbeat_at_ms = now
            lease.expires_at_ms = now + lease_ttl_ms
            row.heartbeat_at_ms = now
            row.updated_at_ms = now
            session.commit()
            return _claim_domain(row)

    def stale_active(self, *, heartbeat_before_ms: int, limit: int = 100) -> list[ExecutionClaim]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(ExecutionClaimRow)
                .where(
                    ExecutionClaimRow.state.in_(self.ACTIVE_STATES),
                    or_(
                        ExecutionClaimRow.heartbeat_at_ms.is_(None),
                        ExecutionClaimRow.heartbeat_at_ms <= heartbeat_before_ms,
                    ),
                )
                .order_by(ExecutionClaimRow.updated_at_ms)
                .limit(limit)
            ).all()
            return [_claim_domain(row) for row in rows]

    def mark_orphaned(
        self,
        claim_id: str,
        *,
        expected_owner_id: str | None,
        expected_fencing_token: int | None,
        reason: str,
        now_ms: int | None = None,
    ) -> ExecutionClaim | None:
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            row = session.get(ExecutionClaimRow, claim_id, with_for_update=True)
            if (
                row is None
                or row.state not in self.ACTIVE_STATES
                or row.owner_id != expected_owner_id
                or row.fencing_token != expected_fencing_token
            ):
                return None
            row.state = "orphaned"
            row.last_error = reason[:4000]
            row.updated_at_ms = now
            session.commit()
            return _claim_domain(row)

    def get(self, claim_id: str) -> ExecutionClaim | None:
        with self._session_factory() as session:
            row = session.get(ExecutionClaimRow, claim_id)
            return _claim_domain(row) if row else None

    def get_by_idempotency_key(self, key: str) -> ExecutionClaim | None:
        with self._session_factory() as session:
            row = session.scalar(
                select(ExecutionClaimRow).where(ExecutionClaimRow.idempotency_key == key)
            )
            return _claim_domain(row) if row else None

    def cancel_logical_operation(
        self,
        *,
        aggregate_type: str,
        aggregate_id: str,
        operation: str,
        reason: str,
        now_ms: int | None = None,
    ) -> ExecutionClaim | None:
        """Administratively terminate an operation and invalidate its lease."""
        now = now_ms or utc_now_ms()
        with self._session_factory() as session:
            row = session.scalar(
                select(ExecutionClaimRow).where(
                    ExecutionClaimRow.aggregate_type == aggregate_type,
                    ExecutionClaimRow.aggregate_id == aggregate_id,
                    ExecutionClaimRow.operation == operation,
                ).with_for_update()
            )
            if row is None:
                return None
            if row.state == "succeeded":
                raise ValueError("a succeeded distributed execution cannot be cancelled")
            row.state = "failed"
            row.last_error = reason[:4000]
            row.finished_at_ms = now
            row.updated_at_ms = now
            if row.lease_key:
                lease = session.get(DistributedLeaseRow, row.lease_key, with_for_update=True)
                if lease is not None:
                    lease.expires_at_ms = 0
            session.commit()
            return _claim_domain(row)


class DistributedRepositories:
    def __init__(self, engine: Engine, *, initialize_schema: bool = True) -> None:
        if initialize_schema:
            DistributedBase.metadata.create_all(engine)
        self.engine = engine
        self.session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        self.outbox = TransactionalOutboxRepository(self.session_factory)
        self.leases = LeaseRepository(self.session_factory)
        self.execution_claims = ExecutionClaimRepository(self.session_factory)

    @contextmanager
    def transaction(self) -> Iterator[Session]:
        """Expose one transaction so aggregate/event/outbox writes commit atomically."""
        with self.session_factory() as session:
            with session.begin():
                yield session


def create_distributed_repositories(
    url: str,
    *,
    initialize_schema: bool = True,
    **engine_kwargs: Any,
) -> DistributedRepositories:
    if url == "sqlite:///:memory:":
        engine_kwargs.setdefault("connect_args", {"check_same_thread": False})
        engine_kwargs.setdefault("poolclass", StaticPool)
    engine = create_engine(url, pool_pre_ping=True, **engine_kwargs)
    return DistributedRepositories(engine, initialize_schema=initialize_schema)
