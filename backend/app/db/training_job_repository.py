from __future__ import annotations

from collections.abc import Callable

from sqlalchemy import Integer, String, Text, create_engine, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.types import JSON

from backend.app.models.training import TrainingHyperParams, TrainingJob


class Base(DeclarativeBase):
    pass


def _json_type():
    return JSON().with_variant(JSONB, "postgresql")


class TrainingJobRow(Base):
    __tablename__ = "training_jobs"

    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(128), index=True)
    task: Mapped[str] = mapped_column(String(64), default="person_detect")
    model_name: Mapped[str] = mapped_column(String(128), default="yolov8n_custom")
    hyper_params: Mapped[dict] = mapped_column(_json_type(), default=dict)
    status: Mapped[str] = mapped_column(String(32), index=True, default="pending")
    celery_task_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    execution_backend: Mapped[str | None] = mapped_column(String(32), nullable=True)
    started_at: Mapped[str | None] = mapped_column(String(64), nullable=True)
    finished_at: Mapped[str | None] = mapped_column(String(64), nullable=True)
    elapsed_ms: Mapped[int] = mapped_column(Integer, default=0)
    log_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    weights_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    metrics_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    progress: Mapped[dict] = mapped_column(_json_type(), default=dict)
    effective_train_args: Mapped[dict] = mapped_column(_json_type(), default=dict)
    result_metrics: Mapped[dict] = mapped_column(_json_type(), default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    promoted_version_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[str] = mapped_column(String(64))

    @classmethod
    def from_domain(cls, job: TrainingJob) -> TrainingJobRow:
        return cls(**_row_payload(job))

    def to_domain(self) -> TrainingJob:
        return TrainingJob(
            job_id=self.job_id,
            dataset_id=self.dataset_id,
            task=self.task,
            model_name=self.model_name,
            hyper_params=TrainingHyperParams(**(self.hyper_params or {})),
            status=self.status,  # type: ignore[arg-type]
            celery_task_id=self.celery_task_id,
            execution_backend=self.execution_backend,  # type: ignore[arg-type]
            started_at=self.started_at,
            finished_at=self.finished_at,
            elapsed_ms=self.elapsed_ms,
            log_path=self.log_path,
            weights_path=self.weights_path,
            artifact_uri=self.artifact_uri,
            metrics_path=self.metrics_path,
            progress=self.progress or {},
            effective_train_args=self.effective_train_args or {},
            result_metrics=self.result_metrics or {},
            error=self.error,
            error_message=self.error_message,
            promoted_version_id=self.promoted_version_id,
            notes=self.notes,
            created_at=self.created_at,
        )


def _row_payload(job: TrainingJob) -> dict:
    return {
        "job_id": job.job_id,
        "dataset_id": job.dataset_id,
        "task": job.task,
        "model_name": job.model_name,
        "hyper_params": job.hyper_params.model_dump(),
        "status": job.status,
        "celery_task_id": job.celery_task_id,
        "execution_backend": job.execution_backend,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "elapsed_ms": job.elapsed_ms,
        "log_path": job.log_path,
        "weights_path": job.weights_path,
        "artifact_uri": job.artifact_uri,
        "metrics_path": job.metrics_path,
        "progress": job.progress,
        "effective_train_args": job.effective_train_args,
        "result_metrics": job.result_metrics,
        "error": job.error,
        "error_message": job.error_message,
        "promoted_version_id": job.promoted_version_id,
        "notes": job.notes,
        "created_at": job.created_at,
    }


class SqlAlchemyTrainingJobRepository:
    """SQLAlchemy repository matching the current TrainingJob store contract."""

    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self._session_factory = session_factory

    @classmethod
    def from_engine(cls, engine: Engine) -> SqlAlchemyTrainingJobRepository:
        Base.metadata.create_all(engine)
        return cls(sessionmaker(bind=engine, expire_on_commit=False))

    def upsert(self, job: TrainingJob) -> TrainingJob:
        with self._session_factory() as session:
            row = session.get(TrainingJobRow, job.job_id)
            if row is None:
                row = TrainingJobRow.from_domain(job)
                session.add(row)
            else:
                for key, value in _row_payload(job).items():
                    setattr(row, key, value)
            session.commit()
            session.refresh(row)
            return row.to_domain()

    def get(self, job_id: str) -> TrainingJob | None:
        with self._session_factory() as session:
            row = session.get(TrainingJobRow, job_id)
            return row.to_domain() if row is not None else None

    def latest(self, limit: int = 20) -> list[TrainingJob]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(TrainingJobRow).order_by(TrainingJobRow.created_at.desc()).limit(limit)
            ).all()
            return [row.to_domain() for row in rows]

    def update_status(
        self,
        job_id: str,
        *,
        status: str,
        progress: dict | None = None,
        error_message: str | None = None,
    ) -> TrainingJob:
        with self._session_factory() as session:
            row = session.get(TrainingJobRow, job_id)
            if row is None:
                raise ValueError(f"training_job not found: {job_id}")
            row.status = status
            if progress is not None:
                row.progress = progress
            if error_message is not None:
                row.error_message = error_message
                row.error = error_message
            session.commit()
            session.refresh(row)
            return row.to_domain()


def create_sqlite_training_repo(url: str = "sqlite:///:memory:") -> SqlAlchemyTrainingJobRepository:
    engine = create_engine(url)
    return SqlAlchemyTrainingJobRepository.from_engine(engine)
