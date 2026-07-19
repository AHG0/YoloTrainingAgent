from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, create_mock_engine, func, select, text
from sqlalchemy.pool import StaticPool

from backend.app.core.config import PROJECT_ROOT
from backend.app.db.core_repositories import (
    AuditEvent,
    AuditEventRow,
    CoreRepositories,
    HarnessCaseRow,
    HarnessExecutionRow,
    ToolCallRow,
    create_core_repositories,
)
from backend.app.models.agent_harness import HarnessCase, HarnessExecution, HarnessVersion
from backend.app.models.dataset import DatasetVersion
from backend.app.models.experiment import ExperimentRecord
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.models.training_agent import (
    ToolCallRecord,
    TrainingAgentRequest,
    TrainingAgentRun,
)


def _repositories() -> tuple[CoreRepositories, object]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    return CoreRepositories(engine), engine


def test_core_repositories_round_trip_all_training_entities() -> None:
    repos, engine = _repositories()
    dataset = DatasetVersion(
        dataset_id="ds_sql_001", task="water_leak", source_type="external_yolo",
        sample_count=42, data_yaml_path="dataset.yaml",
    )
    job = TrainingJob(
        job_id="job_sql_001", dataset_id=dataset.dataset_id, task="water_leak",
        hyper_params=TrainingHyperParams(epochs=2), status="succeeded",
        result_metrics={"map50": 0.7}, elapsed_ms=1200,
    )
    request = TrainingAgentRequest(
        task="water_leak", campaign_id="campaign_sql", mode="execute",
        holdout_dataset_id="holdout_sql",
    )
    run = TrainingAgentRun(
        run_id="run_sql_001", status="completed", request=request,
        job_id=job.job_id, experiment_id="exp_sql_001",
        tool_calls=[ToolCallRecord(
            tool="submit_yolo_training", arguments={"epochs": 2},
            outcome="succeeded", summary="submitted", result={"job_id": job.job_id},
        )],
    )
    experiment = ExperimentRecord(
        experiment_id="exp_sql_001", run_id=run.run_id, campaign_id="campaign_sql",
        job_id=job.job_id, task="water_leak", dataset_id=dataset.dataset_id,
        dataset_lineage_root=dataset.dataset_id, holdout_dataset_id="holdout_sql",
        holdout_locked=True, hypothesis="smoke", hyper_params=job.hyper_params,
        status="succeeded", decision="keep", improved=True,
    )

    repos.dataset_versions.upsert(dataset)
    repos.training_jobs.upsert(job)
    repos.training_agent_runs.upsert(run)
    repos.experiments.upsert(experiment)

    assert repos.dataset_versions.get(dataset.dataset_id) == dataset
    assert repos.training_jobs.latest(1)[0].result_metrics == {"map50": 0.7}
    assert repos.training_agent_runs.get(run.run_id).tool_calls[0].result == {"job_id": job.job_id}
    assert repos.experiments.list(lambda item: item.status == "succeeded") == [experiment]
    assert repos.training_jobs.status_counts() == {"succeeded": 1}
    assert repos.training_agent_runs.status_counts() == {"completed": 1}
    facts = repos.dashboard_facts()
    assert facts["agent_runs"] == {"total": 1, "by_status": {"completed": 1}}
    assert facts["tool_calls"]["succeeded"] == 1
    assert facts["tool_calls"]["by_tool"]["submit_yolo_training"]["reliability_rate"] == 1.0
    assert facts["jobs"]["by_task"]["water_leak"]["by_status"] == {"succeeded": 1}
    assert facts["datasets"]["training_ready_samples"] == 42
    assert isinstance(repos.training_jobs.root(), Path)
    assert repos.training_jobs.root().name == "training_jobs"
    with engine.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(ToolCallRow)) == 1

    run.tool_calls[0].summary = "updated without duplicate"
    repos.training_agent_runs.upsert(run)
    with engine.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(ToolCallRow)) == 1


def test_audit_events_are_append_only_and_queryable() -> None:
    repos, _engine = _repositories()
    event = AuditEvent(
        aggregate_type="training_agent_run", aggregate_id="run_sql_001",
        event_type="tool.completed", idempotency_key="run_sql_001:tool:0",
        payload={"tool": "submit_yolo_training"},
    )

    repos.audit_events.append(event)

    assert repos.audit_events.get(event.event_id) == event
    assert repos.audit_events.latest(1) == [event]
    assert repos.audit_events.list(lambda item: item.event_type == "tool.completed") == [event]


def test_compatibility_queries_delete_and_mutation_audit() -> None:
    repos, engine = _repositories()
    parent = DatasetVersion(dataset_id="lineage", task="water_leak")
    child = DatasetVersion(dataset_id="lineage_v2", task="water_leak", parent_dataset_id="lineage")
    repos.dataset_versions.upsert(parent)
    repos.dataset_versions.upsert(child)
    experiment = ExperimentRecord(
        experiment_id="exp_query", run_id="run_query", task="water_leak", dataset_id="lineage_v2",
        dataset_lineage_root="lineage", holdout_dataset_id="lineage", holdout_locked=True,
        hypothesis="query compatibility", hyper_params=TrainingHyperParams(),
    )
    repos.experiments.upsert(experiment)

    assert repos.dataset_versions.by_task("water_leak") == [parent, child]
    assert repos.dataset_versions.latest_for_task("water_leak") is not None
    assert repos.experiments.by_task_and_lineage("water_leak", "lineage") == [experiment]
    assert repos.experiments.delete("exp_query") is True
    assert repos.experiments.delete("exp_query") is False
    with engine.connect() as connection:
        event_types = set(connection.scalars(select(AuditEventRow.event_type)).all())
    assert "experiments.created" in event_types
    assert "experiments.deleted" in event_types


def test_schema_contains_mysql_migration_core_tables_and_indexes() -> None:
    repos, engine = _repositories()
    assert repos.training_agent_runs.root().name == "training_agent_runs"
    table_names = set(repos.training_agent_runs.row_cls.metadata.tables)
    assert {
        "training_agent_runs", "experiments", "training_jobs", "dataset_versions",
        "tool_calls", "audit_events", "agent_harness_cases", "agent_harness_executions",
    }.issubset(table_names)
    assert {index.name for index in ToolCallRow.__table__.indexes} >= {
        "ix_tool_name_outcome", "ix_tool_calls_run_id",
    }
    engine.dispose()


def test_schema_compiles_for_mysql_dialect() -> None:
    statements: list[str] = []
    engine = create_mock_engine(
        "mysql+pymysql://user:password@localhost/yolo_training_agent",
        lambda sql, *args, **kwargs: statements.append(str(sql.compile(dialect=engine.dialect))),
    )
    from backend.app.db.core_repositories import CoreBase

    CoreBase.metadata.create_all(engine)

    ddl = "\n".join(statements)
    assert "CREATE TABLE training_agent_runs" in ddl
    assert "CREATE TABLE tool_calls" in ddl
    assert "CREATE TABLE audit_events" in ddl
    assert "CREATE TABLE agent_harness_cases" in ddl
    assert "CREATE TABLE agent_harness_executions" in ddl


def test_harness_repositories_persist_versioned_evidence() -> None:
    repos, engine = _repositories()
    version = HarnessVersion(
        agent_version="agent-v1", prompt_version="prompt-v1",
        context_builder_version="context-v1", decision_space_version="1.2.0",
        tool_schema_version="tools-v1", evaluation_version="eval-v1",
        llm_provider="test", llm_model="test-model",
    )
    case = HarnessCase(
        case_id="hcase_sql", name="SQL case", task="water_leak",
        source_run_id="run_sql", context_hash="abc", captured_version=version,
    )
    execution = HarnessExecution(
        execution_id="hexec_sql", case_id=case.case_id, status="passed",
        source_run_id="run_sql", candidate_run_id="run_sql",
        candidate_version=version, baseline_version=version,
        score_summary={"hard_gate_passed": True},
    )

    repos.harness_cases.upsert(case)
    repos.harness_executions.upsert(execution)

    assert repos.harness_cases.get(case.case_id) == case
    assert repos.harness_executions.latest(1) == [execution]
    with engine.connect() as connection:
        assert connection.scalar(select(HarnessCaseRow.active)) is True
        assert connection.scalar(select(HarnessExecutionRow.hard_gate_passed)) is True


def test_harness_migration_accepts_verified_create_all_brownfield(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Reproduce the MySQL failure mode: tables exist while Alembic is at 0001."""
    database_path = tmp_path / "brownfield.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    repositories = create_core_repositories(database_url)
    assert repositories.harness_cases is not None
    monkeypatch.setenv("DATABASE_URL", database_url)
    config = Config(str(PROJECT_ROOT / "alembic.ini"))

    command.stamp(config, "20260715_0001")
    command.upgrade(config, "head")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == "20260719_0005"


def test_training_job_repository_rejects_same_attempt_state_regression() -> None:
    repos, _engine = _repositories()
    running = TrainingJob(
        job_id="race-job", dataset_id="ds", status="running",
        execution_backend="celery", celery_task_id="same-task",
        progress={"stage": "training", "epoch": 1, "epochs": 3},
    )
    repos.training_jobs.upsert(running)
    stale_api_copy = running.model_copy(deep=True)
    stale_api_copy.status = "pending"
    stale_api_copy.progress = {"stage": "queued", "epoch": 0, "epochs": 3}

    returned = repos.training_jobs.upsert(stale_api_copy)
    persisted = repos.training_jobs.get(running.job_id)

    assert returned.status == "running"
    assert persisted is not None
    assert persisted.status == "running"
    assert persisted.progress["epoch"] == 1

    failed = running.model_copy(update={
        "job_id": "resume-race",
        "status": "failed",
        "celery_task_id": "failed-attempt",
    }, deep=True)
    repos.training_jobs.upsert(failed)
    resumed = failed.model_copy(update={
        "status": "pending",
        "celery_task_id": "new-attempt",
    }, deep=True)
    repos.training_jobs.upsert(resumed)
    assert repos.training_jobs.get(resumed.job_id).status == "pending"


def test_training_job_repository_does_not_audit_every_batch_tick() -> None:
    repos, engine = _repositories()
    job = TrainingJob(
        job_id="telemetry-job", dataset_id="ds", status="running",
        execution_backend="celery", celery_task_id="task",
        progress={"stage": "training", "epoch": 0, "batch": 1, "epochs": 2},
    )
    repos.training_jobs.upsert(job)
    for batch in range(2, 6):
        job.progress = {**job.progress, "batch": batch, "percent": batch * 2.0}
        repos.training_jobs.upsert(job)

    with engine.connect() as connection:
        events = connection.scalar(
            select(func.count()).select_from(AuditEventRow).where(
                AuditEventRow.aggregate_type == "training_jobs"
            )
        )
    assert events == 1
    assert repos.training_jobs.get(job.job_id).progress["batch"] == 5
