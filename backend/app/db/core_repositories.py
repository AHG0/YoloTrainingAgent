"""SQLAlchemy persistence adapters for the autonomous-training core.

These repositories are selected by ``backend.app.stores`` when the configured
backend is SQLAlchemy/MySQL. They keep queryable columns beside a lossless JSON
payload and implement the same service-facing contract as the JSON stores.
"""

# ─────────────────────────────────────────────────────────────────────────────
# 【模块定位】核心事实库（MySQL 8.4）的 SQLAlchemy 适配层。
#
# 【为什么要做 JSON → MySQL 迁移】
#   单机 JSON 文件便于开发期审计（人可以直接翻文件），但撑不住生产：
#   多副本部署下文件各自为政、并发写会互相覆盖、也没有事务保证。
#   迁移到事务型事实库后，"实验记录""训练任务""审计事件"才真正可靠。
#
# 【表结构设计：可查询列 + 无损 JSON 负载】
#   每张表都留若干 indexed_payload 列（状态、任务名、时间戳等常用查询维度），
#   同时把完整领域对象以 JSON 存进 payload 列。
#   好处：常用查询走索引，不必解析 JSON；
#        领域模型演进（加字段）不需要改写表结构，JSON 天然向后兼容。
#
# 【为什么不运行时自动建表】
#   schema 由 Alembic 统一管理，DATABASE_AUTO_CREATE_SCHEMA 默认关闭。
#   若允许运行时建表，迁移版本会和实际 schema 悄悄漂移，
#   等到加索引/改列时才发现对不上就晚了。CI 里有 alembic check 专门拦这个。
#
# 【审计是内建的】
#   upsert 时自动写一条 _mutation_audit_row —— 创建/更新都被记录，
#   不依赖调用方自觉。谁在什么时候改了什么，永远可查。
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Generic, TypeVar
from uuid import uuid4

from pydantic import BaseModel, Field
from sqlalchemy import (
    JSON,
    BigInteger,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    case,
    create_engine,
    delete,
    func,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.core.config import PROJECT_ROOT
from backend.app.core.time import now_iso
from backend.app.models.agent_harness import HarnessCase, HarnessExecution
from backend.app.models.benchmark import BenchmarkRun
from backend.app.models.dataset import DatasetLeakageReport, DatasetVersion
from backend.app.models.experiment import CampaignState, ExperimentRecord
from backend.app.models.training import TrainingJob
from backend.app.models.training_agent import TrainingAgentRun


class CoreBase(DeclarativeBase):
    pass


class TrainingAgentRunRow(CoreBase):
    __tablename__ = "training_agent_runs"
    run_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    campaign_id: Mapped[str] = mapped_column(String(128), index=True)
    task: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    job_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    experiment_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    created_at: Mapped[str] = mapped_column(String(64), index=True)
    updated_at: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    __table_args__ = (Index("ix_training_run_status_updated", "status", "updated_at"),)


class ExperimentRow(CoreBase):
    __tablename__ = "experiments"
    experiment_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(128), index=True)
    campaign_id: Mapped[str] = mapped_column(String(128), index=True)
    job_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    task: Mapped[str] = mapped_column(String(64), index=True)
    dataset_id: Mapped[str] = mapped_column(String(128), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    decision: Mapped[str] = mapped_column(String(32), index=True)
    round_index: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[str] = mapped_column(String(64), index=True)
    updated_at: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    __table_args__ = (
        UniqueConstraint("campaign_id", "round_index", name="uq_experiment_campaign_round"),
        Index("ix_experiment_task_status", "task", "status"),
    )


class TrainingJobCoreRow(CoreBase):
    __tablename__ = "training_jobs"
    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(128), index=True)
    task: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    celery_task_id: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True)
    execution_backend: Mapped[str | None] = mapped_column(String(32), nullable=True)
    elapsed_ms: Mapped[int] = mapped_column(BigInteger, default=0)
    created_at: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    __table_args__ = (Index("ix_training_job_task_status", "task", "status"),)


class DatasetVersionRow(CoreBase):
    __tablename__ = "dataset_versions"
    dataset_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    task: Mapped[str] = mapped_column(String(64), index=True)
    source_type: Mapped[str] = mapped_column(String(32))
    purpose: Mapped[str] = mapped_column(String(32), index=True)
    parent_dataset_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    is_holdout_locked: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    __table_args__ = (Index("ix_dataset_task_purpose", "task", "purpose"),)


class ToolCallRow(CoreBase):
    __tablename__ = "tool_calls"
    tool_call_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(128), index=True)
    sequence_no: Mapped[int] = mapped_column(Integer)
    tool_name: Mapped[str] = mapped_column(String(128), index=True)
    outcome: Mapped[str] = mapped_column(String(32), index=True)
    arguments_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    result_json: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    summary: Mapped[str] = mapped_column(Text, default="")
    origin: Mapped[str] = mapped_column(String(48), default="legacy", index=True)
    execution_source: Mapped[str] = mapped_column(String(48), default="legacy", index=True)
    decision_turn: Mapped[int | None] = mapped_column(Integer, nullable=True)
    call_id: Mapped[str | None] = mapped_column(String(160), nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[str] = mapped_column(String(64), index=True)
    __table_args__ = (
        UniqueConstraint("run_id", "sequence_no", name="uq_tool_call_run_sequence"),
        Index("ix_tool_name_outcome", "tool_name", "outcome"),
    )


class AuditEventRow(CoreBase):
    __tablename__ = "audit_events"
    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    aggregate_type: Mapped[str] = mapped_column(String(64), index=True)
    aggregate_id: Mapped[str] = mapped_column(String(128), index=True)
    event_type: Mapped[str] = mapped_column(String(128), index=True)
    actor_type: Mapped[str] = mapped_column(String(32), default="system")
    actor_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    correlation_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    idempotency_key: Mapped[str] = mapped_column(String(191), unique=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    occurred_at: Mapped[str] = mapped_column(String(64), index=True)
    __table_args__ = (Index("ix_audit_aggregate_time", "aggregate_type", "aggregate_id", "occurred_at"),)


class BenchmarkRunRow(CoreBase):
    __tablename__ = "benchmark_runs"
    benchmark_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    task: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    created_at: Mapped[str] = mapped_column(String(64), index=True)
    updated_at: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)


class CampaignStateRow(CoreBase):
    __tablename__ = "campaign_states"
    campaign_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    task: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    updated_at: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)


class DatasetLeakageReportRow(CoreBase):
    __tablename__ = "dataset_leakage_reports"
    report_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    training_dataset_id: Mapped[str] = mapped_column(String(128), index=True)
    evaluation_dataset_id: Mapped[str] = mapped_column(String(128), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    created_at: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)


class HarnessCaseRow(CoreBase):
    __tablename__ = "agent_harness_cases"
    case_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    task: Mapped[str] = mapped_column(String(64), index=True)
    case_type: Mapped[str] = mapped_column(String(32), index=True)
    source_run_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    revision: Mapped[int] = mapped_column(default=1)
    content_hash: Mapped[str] = mapped_column(String(64), default="")
    active: Mapped[bool] = mapped_column(default=True, index=True)
    created_at: Mapped[str] = mapped_column(String(64), index=True)
    updated_at: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    __table_args__ = (
        Index("ix_harness_case_task_active", "task", "active"),
        UniqueConstraint("source_run_id", "revision", name="uq_harness_case_source_revision"),
    )


class HarnessExecutionRow(CoreBase):
    __tablename__ = "agent_harness_executions"
    execution_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    case_id: Mapped[str] = mapped_column(String(128), index=True)
    mode: Mapped[str] = mapped_column(String(32), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    candidate_run_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    hard_gate_passed: Mapped[bool] = mapped_column(default=False, index=True)
    started_at: Mapped[str] = mapped_column(String(64), index=True)
    finished_at: Mapped[str | None] = mapped_column(String(64), nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    __table_args__ = (Index("ix_harness_execution_case_started", "case_id", "started_at"),)


class AuditEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    aggregate_type: str
    aggregate_id: str
    event_type: str
    actor_type: str = "system"
    actor_id: str | None = None
    correlation_id: str | None = None
    idempotency_key: str = Field(default_factory=lambda: str(uuid4()))
    payload: dict[str, Any] = Field(default_factory=dict)
    occurred_at: str = Field(default_factory=now_iso)


T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")


# 【中文】泛型 JSON 仓储：所有核心表的共同基类。
# 设计要点是"一份数据两种用法"：
#   - indexed_payload(item) 抽出常用查询维度 → 独立列，建索引，供 SQL 查询
#   - 完整 payload → JSON 列，保证领域对象无损往返（model_dump / model_validate）
# 这样既能写 SQL 做聚合筛选，又不必为每个新字段改表结构。
# upsert 语义：存在即更新、不存在即插入，并**自动写审计行**——
# 审计不由调用方触发，而是仓储内建，避免有人忘记记录。
class SqlAlchemyJsonRepository(Generic[T, R]):
    """Compatibility repository backed by a lossless JSON domain snapshot."""

    def __init__(
        self,
        session_factory: Callable[[], Session],
        row_cls: type[R],
        model_cls: type[T],
        id_attr: str,
        indexed_payload: Callable[[T], dict[str, Any]],
    ) -> None:
        self._session_factory = session_factory
        self.row_cls = row_cls
        self.model_cls = model_cls
        self.id_attr = id_attr
        self._indexed_payload = indexed_payload

    def root(self) -> Path:
        """Filesystem-compatible lock/evidence root used by existing services."""
        return PROJECT_ROOT / "data" / "agent_shared" / ".sqlalchemy_locks" / self.row_cls.__tablename__  # type: ignore[attr-defined]

    def upsert(self, item: T) -> T:
        item_id = getattr(item, self.id_attr)
        values = {**self._indexed_payload(item), "payload": item.model_dump(mode="json")}
        with self._session_factory() as session:
            row = session.get(self.row_cls, item_id)
            event_type = "created" if row is None else "updated"
            if row is None:
                row = self.row_cls(**values)
                session.add(row)
            else:
                for key, value in values.items():
                    setattr(row, key, value)
            session.add(_mutation_audit_row(self.row_cls.__tablename__, item_id, event_type, item.model_dump(mode="json")))
            session.commit()
        return item

    def get(self, item_id: str) -> T | None:
        with self._session_factory() as session:
            row = session.get(self.row_cls, item_id)
            return self.model_cls.model_validate(row.payload) if row is not None else None

    def list(self, predicate: Callable[[T], bool] | None = None) -> list[T]:
        with self._session_factory() as session:
            rows = session.scalars(select(self.row_cls)).all()
            items = [self.model_cls.model_validate(row.payload) for row in rows]
        return items if predicate is None else [item for item in items if predicate(item)]

    def latest(self, limit: int = 20) -> list[T]:
        created_at = getattr(self.row_cls, "created_at", None)
        if created_at is None:
            created_at = getattr(self.row_cls, "started_at", None)
        if created_at is None:
            created_at = self.row_cls.updated_at
        with self._session_factory() as session:
            rows = session.scalars(select(self.row_cls).order_by(created_at.desc()).limit(limit)).all()
            return [self.model_cls.model_validate(row.payload) for row in rows]

    def count(self, predicate: Callable[[T], bool] | None = None) -> int:
        return len(self.list(predicate))

    def status_counts(self) -> dict[str, int]:
        """Aggregate status in SQL without loading every JSON payload."""
        status_column = getattr(self.row_cls, "status", None)
        if status_column is None:
            return {}
        with self._session_factory() as session:
            rows = session.execute(
                select(status_column, func.count()).group_by(status_column)
            ).all()
        return {str(status): int(count) for status, count in rows}

    def find_first(self, predicate: Callable[[T], bool]) -> T | None:
        return next((item for item in self.list() if predicate(item)), None)

    def upsert_many(self, items: list[T]) -> list[T]:
        return [self.upsert(item) for item in items]

    def delete(self, item_id: str) -> bool:
        """Compatibility delete with an audit fact in the same transaction."""
        with self._session_factory() as session:
            row = session.get(self.row_cls, item_id)
            if row is None:
                return False
            payload = dict(row.payload)
            session.delete(row)
            session.add(_mutation_audit_row(self.row_cls.__tablename__, item_id, "deleted", payload))
            session.commit()
            return True


class SqlAlchemyDatasetVersionRepository(SqlAlchemyJsonRepository[DatasetVersion, DatasetVersionRow]):
    def by_task(self, task: str) -> list[DatasetVersion]:
        return self.list(lambda item: item.task == task)

    def latest_for_task(self, task: str) -> DatasetVersion | None:
        return max(self.by_task(task), key=lambda item: item.created_at, default=None)


class SqlAlchemyExperimentRepository(SqlAlchemyJsonRepository[ExperimentRecord, ExperimentRow]):
    def by_task_and_lineage(self, task: str, lineage_root: str) -> list[ExperimentRecord]:
        return sorted(
            self.list(lambda item: item.task == task and item.dataset_lineage_root == lineage_root),
            key=lambda item: item.created_at,
        )


class SqlAlchemyTrainingJobCoreRepository(SqlAlchemyJsonRepository[TrainingJob, TrainingJobCoreRow]):
    @staticmethod
    def _same_attempt(left: TrainingJob, right: TrainingJob) -> bool:
        return left.celery_task_id == right.celery_task_id

    @classmethod
    def _is_stale_state_regression(cls, current: TrainingJob, incoming: TrainingJob) -> bool:
        if current.status == "succeeded" and incoming.status in {"pending", "running"}:
            return True
        if current.status in {"failed", "cancelled"} and incoming.status in {"pending", "running"}:
            return cls._same_attempt(current, incoming)
        return current.status == "running" and incoming.status == "pending"

    @staticmethod
    def _audit_worthy(previous: dict[str, Any], current: dict[str, Any]) -> bool:
        """Audit state/epoch/config changes without writing one row per batch."""
        previous_progress = previous.get("progress") or {}
        current_progress = current.get("progress") or {}
        if previous.get("status") != current.get("status"):
            return True
        if previous_progress.get("stage") != current_progress.get("stage"):
            return True
        if previous_progress.get("epoch") != current_progress.get("epoch"):
            return True
        # Batch counters, live metrics and elapsed time are high-frequency
        # telemetry. They remain current in the canonical payload but do not
        # need a full immutable snapshot on every callback.
        ignored = {"progress", "result_metrics", "elapsed_ms"}
        return any(
            previous.get(key) != current.get(key)
            for key in set(previous).union(current).difference(ignored)
        )

    def upsert(self, item: TrainingJob) -> TrainingJob:
        item_id = item.job_id
        payload = item.model_dump(mode="json")
        values = {**self._indexed_payload(item), "payload": payload}
        with self._session_factory() as session:
            # Serialize competing API/worker updates on MySQL. Combined with
            # the same-attempt state guard, a late API write cannot regress a
            # worker-completed job from succeeded/running back to pending.
            row = session.get(self.row_cls, item_id, with_for_update=True)
            if row is None:
                session.add(self.row_cls(**values))
                session.add(_mutation_audit_row("training_jobs", item_id, "created", payload))
            else:
                previous_payload = dict(row.payload)
                current = TrainingJob.model_validate(previous_payload)
                if self._is_stale_state_regression(current, item):
                    return current
                for key, value in values.items():
                    setattr(row, key, value)
                if self._audit_worthy(previous_payload, payload):
                    session.add(_mutation_audit_row("training_jobs", item_id, "updated", payload))
            session.commit()
        return item

    def by_dataset(self, dataset_id: str) -> list[TrainingJob]:
        return self.list(lambda item: item.dataset_id == dataset_id)


class SqlAlchemyTrainingAgentRunRepository(SqlAlchemyJsonRepository[TrainingAgentRun, TrainingAgentRunRow]):
    def upsert(self, item: TrainingAgentRun) -> TrainingAgentRun:
        with self._session_factory() as session:
            values = {**self._indexed_payload(item), "payload": item.model_dump(mode="json")}
            row = session.get(TrainingAgentRunRow, item.run_id)
            event_type = "created" if row is None else "updated"
            if row is None:
                session.add(TrainingAgentRunRow(**values))
            else:
                for key, value in values.items():
                    setattr(row, key, value)
            for sequence_no, call in enumerate(item.tool_calls):
                call_row = session.scalar(select(ToolCallRow).where(
                    ToolCallRow.run_id == item.run_id,
                    ToolCallRow.sequence_no == sequence_no,
                ))
                call_values = {
                    "run_id": item.run_id, "sequence_no": sequence_no, "tool_name": call.tool,
                    "outcome": call.outcome, "arguments_json": call.arguments,
                    "result_json": call.result, "summary": call.summary,
                    "origin": call.origin, "execution_source": call.execution_source,
                    "decision_turn": call.decision_turn, "call_id": call.call_id,
                    "latency_ms": call.latency_ms, "created_at": item.updated_at,
                }
                if call_row is None:
                    session.add(ToolCallRow(**call_values))
                else:
                    for key, value in call_values.items():
                        setattr(call_row, key, value)
            # Keep the normalized child table an exact projection of the
            # canonical run payload. Repairs or migrations may legitimately
            # shorten a tool-call list; stale tail rows must not survive.
            session.execute(
                delete(ToolCallRow).where(
                    ToolCallRow.run_id == item.run_id,
                    ToolCallRow.sequence_no >= len(item.tool_calls),
                )
            )
            session.add(_mutation_audit_row("training_agent_runs", item.run_id, event_type, item.model_dump(mode="json")))
            session.commit()
        return item

    def delete(self, item_id: str) -> bool:
        with self._session_factory() as session:
            row = session.get(TrainingAgentRunRow, item_id)
            if row is None:
                return False
            payload = dict(row.payload)
            session.execute(delete(ToolCallRow).where(ToolCallRow.run_id == item_id))
            session.delete(row)
            session.add(_mutation_audit_row("training_agent_runs", item_id, "deleted", payload))
            session.commit()
            return True


class SqlAlchemyAuditEventRepository:
    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self._session_factory = session_factory

    def root(self) -> Path:
        return PROJECT_ROOT / "data" / "agent_shared" / ".sqlalchemy_locks" / "audit_events"

    def append(self, event: AuditEvent) -> AuditEvent:
        with self._session_factory() as session:
            session.add(AuditEventRow(**event.model_dump(mode="json")))
            session.commit()
        return event

    upsert = append

    def get(self, event_id: str) -> AuditEvent | None:
        with self._session_factory() as session:
            row = session.get(AuditEventRow, event_id)
            return AuditEvent.model_validate(_audit_payload(row)) if row else None

    def list(self, predicate: Callable[[AuditEvent], bool] | None = None) -> list[AuditEvent]:
        with self._session_factory() as session:
            rows = session.scalars(select(AuditEventRow).order_by(AuditEventRow.occurred_at)).all()
            events = [AuditEvent.model_validate(_audit_payload(row)) for row in rows]
        return events if predicate is None else [event for event in events if predicate(event)]

    def latest(self, limit: int = 20) -> list[AuditEvent]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(AuditEventRow).order_by(AuditEventRow.occurred_at.desc()).limit(limit)
            ).all()
            return [AuditEvent.model_validate(_audit_payload(row)) for row in rows]


def _audit_payload(row: AuditEventRow) -> dict[str, Any]:
    return {column.name: getattr(row, column.name) for column in AuditEventRow.__table__.columns}


def _mutation_audit_row(aggregate_type: str, aggregate_id: str, action: str, payload: dict[str, Any]) -> AuditEventRow:
    event = AuditEvent(
        aggregate_type=aggregate_type,
        aggregate_id=aggregate_id,
        event_type=f"{aggregate_type}.{action}",
        idempotency_key=f"{aggregate_type}:{aggregate_id}:{action}:{uuid4()}",
        payload=payload,
    )
    return AuditEventRow(**event.model_dump(mode="json"))


class CoreRepositories:
    def __init__(self, engine: Engine, *, initialize_schema: bool = True) -> None:
        if initialize_schema:
            CoreBase.metadata.create_all(engine)
        factory = sessionmaker(bind=engine, expire_on_commit=False)
        self.training_agent_runs = SqlAlchemyTrainingAgentRunRepository(
            factory, TrainingAgentRunRow, TrainingAgentRun, "run_id",
            lambda item: {
                "run_id": item.run_id, "campaign_id": item.request.campaign_id,
                "task": item.request.task, "status": item.status, "job_id": item.job_id,
                "experiment_id": item.experiment_id, "created_at": item.created_at,
                "updated_at": item.updated_at,
            },
        )
        self.experiments = SqlAlchemyExperimentRepository(
            factory, ExperimentRow, ExperimentRecord, "experiment_id",
            lambda item: {
                "experiment_id": item.experiment_id, "run_id": item.run_id,
                "campaign_id": item.campaign_id, "job_id": item.job_id, "task": item.task,
                "dataset_id": item.dataset_id, "status": item.status, "decision": item.decision,
                "round_index": item.round_index, "created_at": item.created_at,
                "updated_at": item.updated_at,
            },
        )
        self.training_jobs = SqlAlchemyTrainingJobCoreRepository(
            factory, TrainingJobCoreRow, TrainingJob, "job_id",
            lambda item: {
                "job_id": item.job_id, "dataset_id": item.dataset_id, "task": item.task,
                "status": item.status, "celery_task_id": item.celery_task_id,
                "execution_backend": item.execution_backend, "elapsed_ms": item.elapsed_ms,
                "created_at": item.created_at,
            },
        )
        self.dataset_versions = SqlAlchemyDatasetVersionRepository(
            factory, DatasetVersionRow, DatasetVersion, "dataset_id",
            lambda item: {
                "dataset_id": item.dataset_id, "task": item.task, "source_type": item.source_type,
                "purpose": item.purpose, "parent_dataset_id": item.parent_dataset_id,
                "sample_count": item.sample_count, "is_holdout_locked": item.is_holdout_locked,
                "created_at": item.created_at,
            },
        )
        self.audit_events = SqlAlchemyAuditEventRepository(factory)
        self.benchmarks = SqlAlchemyJsonRepository(
            factory, BenchmarkRunRow, BenchmarkRun, "benchmark_id",
            lambda item: {
                "benchmark_id": item.benchmark_id, "task": item.request.task,
                "status": item.status, "created_at": item.created_at, "updated_at": item.updated_at,
            },
        )
        self.campaign_states = SqlAlchemyJsonRepository(
            factory, CampaignStateRow, CampaignState, "campaign_id",
            lambda item: {
                "campaign_id": item.campaign_id, "task": item.task, "status": item.status,
                "created_at": item.created_at, "updated_at": item.updated_at,
            },
        )
        self.leakage_reports = SqlAlchemyJsonRepository(
            factory, DatasetLeakageReportRow, DatasetLeakageReport, "report_id",
            lambda item: {
                "report_id": item.report_id, "training_dataset_id": item.training_dataset_id,
                "evaluation_dataset_id": item.evaluation_dataset_id, "status": item.status,
                "created_at": item.created_at,
            },
        )
        self.harness_cases = SqlAlchemyJsonRepository(
            factory, HarnessCaseRow, HarnessCase, "case_id",
            lambda item: {
                "case_id": item.case_id, "task": item.task, "case_type": item.case_type,
                "source_run_id": item.source_run_id, "revision": item.revision,
                "content_hash": item.content_hash, "active": item.active,
                "created_at": item.created_at, "updated_at": item.updated_at,
            },
        )
        self.harness_executions = SqlAlchemyJsonRepository(
            factory, HarnessExecutionRow, HarnessExecution, "execution_id",
            lambda item: {
                "execution_id": item.execution_id, "case_id": item.case_id, "mode": item.mode,
                "status": item.status, "candidate_run_id": item.candidate_run_id,
                "hard_gate_passed": bool(item.score_summary.get("hard_gate_passed")),
                "started_at": item.started_at, "finished_at": item.finished_at,
            },
        )

    def dashboard_facts(self) -> dict[str, Any]:
        """Compute high-volume dashboard counters from indexed SQL columns."""
        with self.training_agent_runs._session_factory() as session:  # noqa: SLF001
            run_status = dict(session.execute(
                select(TrainingAgentRunRow.status, func.count()).group_by(TrainingAgentRunRow.status)
            ).all())
            job_status = dict(session.execute(
                select(TrainingJobCoreRow.status, func.count()).group_by(TrainingJobCoreRow.status)
            ).all())
            experiment_status = dict(session.execute(
                select(ExperimentRow.status, func.count()).group_by(ExperimentRow.status)
            ).all())
            experiment_decisions = dict(session.execute(
                select(ExperimentRow.decision, func.count()).group_by(ExperimentRow.decision)
            ).all())
            tool_rows = session.execute(
                select(ToolCallRow.tool_name, ToolCallRow.outcome, func.count()).group_by(
                    ToolCallRow.tool_name, ToolCallRow.outcome
                )
            ).all()
            job_task_rows = session.execute(
                select(TrainingJobCoreRow.task, TrainingJobCoreRow.status, func.count()).group_by(
                    TrainingJobCoreRow.task, TrainingJobCoreRow.status
                )
            ).all()
            dataset_rows = session.execute(
                select(
                    DatasetVersionRow.task,
                    DatasetVersionRow.purpose,
                    DatasetVersionRow.is_holdout_locked,
                    func.count(),
                    func.coalesce(func.sum(case((DatasetVersionRow.sample_count > 0, 1), else_=0)), 0),
                    func.coalesce(
                        func.sum(case((DatasetVersionRow.sample_count > 0, DatasetVersionRow.sample_count), else_=0)),
                        0,
                    ),
                ).group_by(
                    DatasetVersionRow.task,
                    DatasetVersionRow.purpose,
                    DatasetVersionRow.is_holdout_locked,
                )
            ).all()
            average_duration = session.scalar(
                select(func.avg(TrainingJobCoreRow.elapsed_ms)).where(
                    TrainingJobCoreRow.status == "succeeded"
                )
            )

        by_tool: dict[str, dict[str, Any]] = {}
        tool_outcomes: dict[str, int] = {}
        for tool_name, outcome, count in tool_rows:
            value = int(count)
            tool_outcomes[str(outcome)] = tool_outcomes.get(str(outcome), 0) + value
            if outcome == "skipped":
                continue
            bucket = by_tool.setdefault(
                str(tool_name),
                {"total": 0, "succeeded": 0, "failed": 0, "skipped": 0},
            )
            bucket["total"] += value
            bucket[str(outcome)] = bucket.get(str(outcome), 0) + value
        for bucket in by_tool.values():
            executed = bucket["succeeded"] + bucket["failed"]
            bucket["reliability_rate"] = round(bucket["succeeded"] / executed, 4) if executed else 0

        jobs_by_task: dict[str, dict[str, Any]] = {}
        for task, status, count in job_task_rows:
            bucket = jobs_by_task.setdefault(str(task), {"total": 0, "by_status": {}})
            value = int(count)
            bucket["total"] += value
            bucket["by_status"][str(status)] = value

        datasets_by_task: dict[str, dict[str, int]] = {}
        total_versions = training_ready_versions = training_ready_samples = 0
        holdout_versions = locked_holdouts = 0
        for task, purpose, locked, count, ready_count, samples in dataset_rows:
            value = int(count)
            sample_total = int(samples)
            total_versions += value
            bucket = datasets_by_task.setdefault(
                str(task),
                {"versions": 0, "training_ready_versions": 0, "training_ready_samples": 0},
            )
            bucket["versions"] += value
            if purpose == "holdout":
                holdout_versions += value
                if locked:
                    locked_holdouts += value
            elif int(ready_count) > 0:
                training_ready_versions += int(ready_count)
                training_ready_samples += sample_total
                bucket["training_ready_versions"] += int(ready_count)
                bucket["training_ready_samples"] += sample_total

        return {
            "agent_runs": {"total": sum(map(int, run_status.values())), "by_status": run_status},
            "tool_calls": {
                "total": sum(tool_outcomes.values()),
                "succeeded": tool_outcomes.get("succeeded", 0),
                "failed": tool_outcomes.get("failed", 0),
                "skipped": tool_outcomes.get("skipped", 0),
                "by_tool": by_tool,
            },
            "jobs": {
                "total": sum(map(int, job_status.values())),
                "by_status": job_status,
                "active": int(job_status.get("pending", 0)) + int(job_status.get("running", 0)),
                "by_task": jobs_by_task,
                "average_success_duration_ms": round(float(average_duration or 0)),
            },
            "experiments": {
                "total": sum(map(int, experiment_status.values())),
                "by_status": experiment_status,
                "retained": int(experiment_decisions.get("keep", 0)),
            },
            "datasets": {
                "total_versions": total_versions,
                "training_ready_versions": training_ready_versions,
                "training_ready_samples": training_ready_samples,
                "holdout_versions": holdout_versions,
                "locked_holdouts": locked_holdouts,
                "by_task": datasets_by_task,
            },
        }


def create_core_repositories(
    url: str,
    *,
    initialize_schema: bool = True,
    **engine_kwargs: Any,
) -> CoreRepositories:
    """Create repositories for MySQL (``mysql+pymysql://``) or test SQLite."""
    if url == "sqlite:///:memory:":
        engine_kwargs.setdefault("connect_args", {"check_same_thread": False})
        engine_kwargs.setdefault("poolclass", StaticPool)
    return CoreRepositories(
        create_engine(url, pool_pre_ping=True, **engine_kwargs),
        initialize_schema=initialize_schema,
    )
