from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from backend.app.api.routes import trainer as trainer_routes
from backend.app.db.core_repositories import CoreRepositories, ToolCallRow
from backend.app.main import app
from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.models.experiment import ExperimentBudget, ExperimentRecord
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.models.training_agent import (
    ToolCallRecord,
    TrainingAgentRequest,
    TrainingAgentRun,
)
from backend.app.services.agents import training_agent
from backend.app.services.experiments import experiment_service
from backend.app.services.trainer import trainer_runner, trainer_service
from backend.app.stores._base import shared_storage_root
from backend.app.stores.dataset_version_store import DatasetVersionStore
from backend.app.stores.experiment_store import ExperimentStore
from backend.app.stores.training_job_store import TrainingJobStore
from backend.app.tasks.training_tasks import execute_train_yolo_task


def test_shared_storage_root_is_independent_of_process_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    root = shared_storage_root()

    assert root.is_absolute()
    assert root.as_posix().endswith("/data/agent_shared")


def test_dataset_split_rejects_cross_split_leakage() -> None:
    with pytest.raises(ValidationError, match="disjoint"):
        DatasetSplit(train_sample_ids=["same"], holdout_sample_ids=["same"])


def test_explicit_dataset_is_the_only_llm_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    first = DatasetVersion(
        dataset_id="selected", task="water_leak", sample_count=2, classes=["leak"],
        split=DatasetSplit(train_sample_ids=["a"], val_sample_ids=["b"]),
    )
    second = first.model_copy(update={"dataset_id": "other"}, deep=True)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [first, second])

    candidate_ids = training_agent._decision_candidate_ids(
        TrainingAgentRequest(task="water_leak", dataset_id="selected")
    )

    assert candidate_ids == ["selected"]


def test_planned_experiment_reserves_campaign_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = DatasetVersionStore(directory=tmp_path / "datasets")
    experiments = ExperimentStore(directory=tmp_path / "experiments")
    train = datasets.upsert(DatasetVersion(
        dataset_id="train", task="water_leak", sample_count=2, classes=["leak"],
        split=DatasetSplit(train_sample_ids=["a"], val_sample_ids=["b"]),
    ))
    holdout = datasets.upsert(DatasetVersion(
        dataset_id="holdout", task="water_leak", purpose="holdout", sample_count=1,
        classes=["leak"], split=DatasetSplit(holdout_sample_ids=["h"]),
        is_holdout_locked=True,
    ))
    experiments.upsert(ExperimentRecord(
        experiment_id="reserved", run_id="run-1", campaign_id="same-campaign",
        task="water_leak", dataset_id=train.dataset_id, dataset_lineage_root=train.dataset_id,
        holdout_dataset_id=holdout.dataset_id, holdout_locked=True, hypothesis="reserved",
        hyper_params=TrainingHyperParams(epochs=2), status="planned",
        budget=ExperimentBudget(max_rounds=1, max_total_epochs=2),
    ))
    monkeypatch.setattr(experiment_service, "dataset_version_store", datasets)
    monkeypatch.setattr(experiment_service, "experiment_store", experiments)
    request = TrainingAgentRequest(
        task="water_leak", campaign_id="same-campaign", mode="execute",
        holdout_dataset_id=holdout.dataset_id,
        experiment_budget=ExperimentBudget(max_rounds=1, max_total_epochs=2),
    )

    with pytest.raises(ValueError, match="budget exhausted"):
        experiment_service.validate_experiment_policy(
            request, train, TrainingHyperParams(epochs=2)
        )


def test_stale_running_database_record_does_not_prove_worker_liveness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RedisClient:
        def ping(self):
            return True

    class Inspector:
        def active_queues(self):
            return {}

    class Control:
        def inspect(self, timeout):
            return Inspector()

    stale = TrainingJob(
        job_id="stale", dataset_id="ds", status="running",
        execution_backend="celery", celery_task_id="lost-task",
    )
    monkeypatch.setattr("redis.Redis.from_url", lambda *_args, **_kwargs: RedisClient())
    monkeypatch.setattr("backend.app.tasks.celery_app.celery_app.control", Control())
    monkeypatch.setattr(
        "backend.app.tasks.celery_app.celery_app.AsyncResult",
        lambda _task_id: type("Result", (), {"state": "FAILURE"})(),
    )
    monkeypatch.setattr(trainer_service.training_job_store, "list", lambda _predicate=None: [stale])

    assert trainer_service.training_queue_available() is False


def test_training_without_weights_is_terminal_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("train: images\nval: images\nnames: [leak]\n", encoding="utf-8")
    monkeypatch.setattr(trainer_runner, "_training_jobs_base_dir", lambda: tmp_path / "jobs")
    monkeypatch.setattr(trainer_runner, "_ultralytics_available", lambda: True)
    monkeypatch.setattr(trainer_runner, "_resolve_data_yaml", lambda _dataset_id: data_yaml)
    monkeypatch.setattr(
        trainer_runner,
        "_run_ultralytics",
        lambda *_args, **_kwargs: {"map50_95": 0.5},
    )
    job = TrainingJob(job_id="missing-weight", dataset_id="ds")

    result = trainer_runner.run_training_job(job, lambda _job: None)

    assert result.status == "failed"
    assert "weights artifact" in (result.error or "")
    assert result.weights_path is None


def test_celery_redelivery_does_not_repeat_completed_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = TrainingJobStore(directory=tmp_path / "jobs")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    store.upsert(TrainingJob(
        job_id="completed", dataset_id="ds", status="succeeded",
        weights_path=str(weights), result_metrics={"map50_95": 0.5},
    ))
    monkeypatch.setattr(trainer_service, "training_job_store", store)
    monkeypatch.setattr(
        trainer_runner,
        "run_training_job",
        lambda *_args, **_kwargs: pytest.fail("completed task must be idempotent"),
    )

    result = execute_train_yolo_task("completed", celery_task_id="redelivered")

    assert result["status"] == "succeeded"


def test_normalized_tool_rows_remove_stale_tail() -> None:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    repositories = CoreRepositories(engine)
    run = TrainingAgentRun(
        run_id="run", status="planned", request=TrainingAgentRequest(task="water_leak"),
        tool_calls=[ToolCallRecord(tool="one"), ToolCallRecord(tool="two")],
    )
    repositories.training_agent_runs.upsert(run)
    run.tool_calls = run.tool_calls[:1]
    repositories.training_agent_runs.upsert(run)

    with Session(engine) as session:
        count = session.scalar(
            select(func.count()).select_from(ToolCallRow).where(ToolCallRow.run_id == run.run_id)
        )
    assert count == 1


def test_training_artifacts_are_served_only_through_managed_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    managed = tmp_path / "data" / "agent_shared" / "training_jobs" / "weights"
    managed.mkdir(parents=True)
    weights = managed / "job.pt"
    weights.write_bytes(b"weights")
    job = TrainingJob(
        job_id="artifact-job", dataset_id="ds", status="succeeded", weights_path=str(weights)
    )
    monkeypatch.setattr(trainer_routes, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(trainer_routes.trainer_service.training_job_store, "get", lambda _job_id: job)
    response = TestClient(app).get("/api/trainer/jobs/artifact-job/artifacts/weights")

    assert response.status_code == 200
    assert response.content == b"weights"
    assert not any(
        getattr(route, "path", None) == "/data"
        for route in app.routes
    )


def test_artifact_manifest_rejects_directory_outside_managed_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    job = TrainingJob(
        job_id="outside-artifact", dataset_id="ds", artifact_uri=str(outside)
    )
    monkeypatch.setattr(trainer_routes, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(trainer_routes.trainer_service.training_job_store, "get", lambda _job_id: job)

    response = TestClient(app).get("/api/trainer/jobs/outside-artifact/artifacts")

    assert response.status_code == 200
    assert response.json() == {"job_id": "outside-artifact", "files": []}


def test_worker_handoff_does_not_probe_busy_solo_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = DatasetVersionStore(directory=tmp_path / "datasets")
    jobs = TrainingJobStore(directory=tmp_path / "jobs")
    datasets.upsert(DatasetVersion(
        dataset_id="worker-handoff-ds",
        task="water_leak",
        sample_count=1,
    ))
    monkeypatch.setattr(trainer_service, "dataset_version_store", datasets)
    monkeypatch.setattr(trainer_service, "training_job_store", jobs)
    monkeypatch.setattr(trainer_runner, "validate_training_device", lambda _device: "0")
    monkeypatch.setattr(
        trainer_service,
        "training_queue_available",
        lambda: pytest.fail("a running worker must not inspect itself during campaign handoff"),
    )
    monkeypatch.setattr(
        trainer_service,
        "dispatch_training_task",
        lambda _job_id, *, task_id: type("Task", (), {"id": task_id})(),
    )
    monkeypatch.setattr(trainer_service, "_new_training_task_id", lambda: "next-round-task")

    job = trainer_service.submit_job(
        trainer_service.SubmitTrainingRequest(dataset_id="worker-handoff-ds"),
        queue_prevalidated=True,
    )

    assert job.status == "pending"
    assert job.execution_backend == "celery"
    assert job.celery_task_id == "next-round-task"


def test_new_domain_timestamps_use_beijing_offset() -> None:
    job = TrainingJob(job_id="beijing-time", dataset_id="ds")

    assert job.created_at.endswith("+08:00")
