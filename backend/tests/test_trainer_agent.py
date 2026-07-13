"""Phase 1 测试：trainer_runner dry-run 路径 + submit_job + promote_job。"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timedelta, timezone

import pytest

from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.services.trainer import trainer_runner, trainer_service
from backend.app.services.trainer.trainer_service import (
    SubmitTrainingRequest,
    promote_job,
    resume_job,
    submit_job,
)
from backend.app.tasks.training_tasks import execute_train_yolo_task
from backend.app.stores.dataset_version_store import DatasetVersionStore
from backend.app.stores.model_version_store import ModelVersionStore
from backend.app.stores.training_job_store import TrainingJobStore


def _make_dataset(store: DatasetVersionStore, dataset_id: str = "ds_unit") -> DatasetVersion:
    dv = DatasetVersion(
        dataset_id=dataset_id,
        task="person_detect",
        sample_count=10,
        classes=["person"],
        split=DatasetSplit(
            train_sample_ids=[f"s{i}" for i in range(8)],
            val_sample_ids=["s8", "s9"],
        ),
    )
    return store.upsert(dv)


def test_trainer_dry_run_writes_log_and_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_dir = tmp_path / "logs"
    weights_dir = tmp_path / "weights"
    log_dir.mkdir()
    weights_dir.mkdir()

    monkeypatch.setattr(
        trainer_runner,
        "_ensure_dirs",
        lambda job: (log_dir / f"{job.job_id}.log", weights_dir / f"{job.job_id}.pt"),
    )
    job = TrainingJob(job_id="job_dry_001", dataset_id="ds_x", dry_run=True)

    captured: list[TrainingJob] = []
    trainer_runner.run_training_job(job, lambda j: captured.append(j.model_copy(deep=True)))

    assert job.status == "succeeded"
    assert Path(job.log_path or "").exists()
    assert Path(job.weights_path or "").exists()
    assert "map50" in job.result_metrics
    statuses = [j.status for j in captured]
    assert statuses[0] == "running"
    assert statuses[-1] == "succeeded"


def test_submit_job_uses_synchronous_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """submit_job 默认走异步线程；测试时换成同步 runner，便于断言 succeeded 状态。"""
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    model_store = ModelVersionStore(directory=tmp_path / "versions")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_service, "model_version_store", model_store)

    log_dir = tmp_path / "logs"
    weights_dir = tmp_path / "weights"
    log_dir.mkdir()
    weights_dir.mkdir()
    monkeypatch.setattr(
        trainer_runner,
        "_ensure_dirs",
        lambda job: (log_dir / f"{job.job_id}.log", weights_dir / f"{job.job_id}.pt"),
    )

    _make_dataset(dv_store)

    def sync_runner(job: TrainingJob, on_update):
        trainer_runner.run_training_job(job, on_update)

    job = submit_job(
        SubmitTrainingRequest(
            dataset_id="ds_unit",
            task="person_detect",
            dry_run=True,
            hyper_params=TrainingHyperParams(epochs=1),
        ),
        runner=sync_runner,
    )
    persisted = job_store.get(job.job_id)
    assert persisted is not None
    assert persisted.status == "succeeded"
    assert persisted.weights_path is not None


def test_submit_job_ids_are_unique_within_the_same_second(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_service, "_now_compact", lambda: "20260712_120000")
    _make_dataset(dv_store)

    first = submit_job(SubmitTrainingRequest(dataset_id="ds_unit", dry_run=True), runner=lambda *_: None)
    second = submit_job(SubmitTrainingRequest(dataset_id="ds_unit", dry_run=True), runner=lambda *_: None)

    assert first.job_id != second.job_id
    assert job_store.get(first.job_id) is not None
    assert job_store.get(second.job_id) is not None


def test_submit_job_dispatches_celery_without_running_in_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)

    _make_dataset(dv_store)
    dispatched: list[str] = []

    class FakeAsyncResult:
        id = "celery-task-001"

    def fake_dispatch(job_id: str) -> FakeAsyncResult:
        dispatched.append(job_id)
        return FakeAsyncResult()

    monkeypatch.setattr(trainer_service, "dispatch_training_task", fake_dispatch)
    monkeypatch.setattr(trainer_service, "training_queue_available", lambda: True)

    job = submit_job(
        SubmitTrainingRequest(
            dataset_id="ds_unit",
            dry_run=True,
            hyper_params=TrainingHyperParams(epochs=1),
        )
    )

    assert dispatched == [job.job_id]
    persisted = job_store.get(job.job_id)
    assert persisted is not None
    assert persisted.status == "pending"
    assert persisted.celery_task_id == "celery-task-001"
    assert persisted.started_at is None


def test_submit_job_falls_back_to_local_background_when_celery_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_service, "training_queue_available", lambda: False)
    started: list[str] = []

    def fake_background(job, on_update):
        started.append(job.job_id)
        return object()

    monkeypatch.setattr(trainer_runner, "run_in_background", fake_background)
    _make_dataset(dv_store)

    job = submit_job(SubmitTrainingRequest(dataset_id="ds_unit", dry_run=True))

    assert started == [job.job_id]
    assert job.status == "pending"
    assert job.progress["execution_backend"] == "local_thread"
    assert job.execution_backend == "local_thread"
    assert "celery broker unavailable" in job.notes


def test_real_job_rejects_local_thread_fallback_when_celery_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_service, "training_queue_available", lambda: False)
    _make_dataset(dv_store)

    with pytest.raises(RuntimeError, match="Persistent trainer queue is unavailable"):
        submit_job(SubmitTrainingRequest(dataset_id="ds_unit", dry_run=False))

    persisted = job_store.latest(limit=1)[0]
    assert persisted.status == "failed"
    assert persisted.execution_backend is None


def test_submit_rejects_locked_holdout_as_training_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    holdout = _make_dataset(dv_store, "holdout_only")
    holdout.is_holdout_locked = True
    holdout.purpose = "holdout"
    dv_store.upsert(holdout)

    with pytest.raises(ValueError, match="locked holdout dataset cannot be used for training"):
        submit_job(SubmitTrainingRequest(dataset_id=holdout.dataset_id, dry_run=True), runner=lambda *_: None)


def test_resume_failed_job_queues_existing_last_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    run_dir = tmp_path / "runs" / "failed_job"
    checkpoint = run_dir / "weights" / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    job_store.upsert(TrainingJob(
        job_id="failed_job",
        dataset_id="ds_unit",
        status="failed",
        progress={"stage": "failed", "epoch": 2, "epochs": 50},
        error="out of memory",
    ))
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_service, "_job_run_dir", lambda _job: run_dir)
    monkeypatch.setattr(trainer_service, "training_queue_available", lambda: True)
    monkeypatch.setattr(trainer_service, "dispatch_training_task", lambda _job_id: type("Result", (), {"id": "resume-task"})())

    resumed = resume_job("failed_job")

    assert resumed.status == "pending"
    assert resumed.error is None
    assert resumed.progress["stage"] == "queued_resume"
    assert resumed.progress["epoch"] == 2
    assert resumed.progress["resume_from"] == str(checkpoint.resolve())
    assert resumed.celery_task_id == "resume-task"


def test_submit_allows_mixed_dataset_with_locked_holdout_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    mixed = _make_dataset(dv_store, "mixed_dataset")
    mixed.is_holdout_locked = True
    mixed.purpose = "mixed"
    dv_store.upsert(mixed)

    job = submit_job(SubmitTrainingRequest(dataset_id=mixed.dataset_id, dry_run=True), runner=lambda *_: None)

    assert job.dataset_id == mixed.dataset_id


def test_queue_probe_rejects_redis_without_trainer_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    class RedisClient:
        def ping(self):
            return True

    class Inspector:
        def active_queues(self):
            return {"other@worker": [{"name": "other"}]}

    class Control:
        def inspect(self, timeout):
            return Inspector()

    monkeypatch.setattr("redis.Redis.from_url", lambda *_args, **_kwargs: RedisClient())
    monkeypatch.setattr("backend.app.tasks.celery_app.celery_app.control", Control())

    assert trainer_service.training_queue_available() is False


def test_celery_task_executes_dry_run_job_and_writes_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_runner, "_training_jobs_base_dir", lambda: tmp_path / "training_jobs")

    job = TrainingJob(
        job_id="job_celery_dry",
        dataset_id="ds_unit",
        dry_run=True,
        hyper_params=TrainingHyperParams(epochs=1),
    )
    job_store.upsert(job)

    result = execute_train_yolo_task("job_celery_dry", celery_task_id="celery-task-002")

    assert result["status"] == "succeeded"
    persisted = job_store.get("job_celery_dry")
    assert persisted is not None
    assert persisted.status == "succeeded"
    assert persisted.celery_task_id == "celery-task-002"
    assert persisted.artifact_uri is not None
    assert persisted.metrics_path is not None
    assert persisted.weights_path is not None
    assert Path(persisted.artifact_uri, "best.pt").exists()
    assert Path(persisted.artifact_uri, "last.pt").exists()
    assert Path(persisted.metrics_path).exists()
    assert persisted.progress["stage"] == "finished"


def test_promote_job_creates_model_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    model_store = ModelVersionStore(directory=tmp_path / "versions")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_service, "model_version_store", model_store)

    _make_dataset(dv_store)
    job = TrainingJob(
        job_id="job_done",
        dataset_id="ds_unit",
        task="person_detect",
        status="succeeded",
        weights_path=str(tmp_path / "weights" / "fake.pt"),
        result_metrics={"map50": 0.5},
    )
    job_store.upsert(job)

    version = promote_job("job_done", stage="staging")
    assert version.training_config.dataset_version == "ds_unit"
    assert version.stage == "staging"
    assert "weights_path=" in (version.training_config.notes or "")

    persisted_job = job_store.get("job_done")
    assert persisted_job is not None
    assert persisted_job.promoted_version_id == version.version_id

    second = promote_job("job_done")
    assert second.version_id == version.version_id


def test_promote_rejects_dry_run_artifacts_at_every_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    model_store = ModelVersionStore(directory=tmp_path / "versions")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_service, "model_version_store", model_store)

    _make_dataset(dv_store)
    job_store.upsert(
        TrainingJob(
            job_id="job_dry_done",
            dataset_id="ds_unit",
            status="succeeded",
            dry_run=True,
            weights_path=str(tmp_path / "fake.pt"),
        )
    )

    for stage in ("dev", "staging", "production"):
        with pytest.raises(ValueError, match="synthetic test artifacts"):
            promote_job("job_dry_done", stage=stage)


def test_promote_rejects_non_succeeded_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)

    job_store.upsert(
        TrainingJob(job_id="not_done", dataset_id="ds_x", status="running")
    )
    with pytest.raises(ValueError, match="only succeeded"):
        promote_job("not_done")


def test_reconcile_stale_running_job_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_runner, "is_job_active", lambda job_id: False)
    monkeypatch.setattr(trainer_service, "_job_run_dir", lambda job: tmp_path / "runs" / job.job_id)

    log_path = tmp_path / "logs" / "job_stale.log"
    job = TrainingJob(
        job_id="job_stale",
        dataset_id="ds_x",
        status="running",
        started_at=(datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat(),
        log_path=str(log_path),
        hyper_params=TrainingHyperParams(epochs=50),
    )
    job_store.upsert(job)

    reconciled = trainer_service.reconcile_job(job)

    assert reconciled.status == "failed"
    assert reconciled.finished_at is not None
    assert reconciled.elapsed_ms > 0
    assert reconciled.error is not None
    assert "interrupted before completion" in reconciled.error
    assert "reconciled stale running job as failed" in log_path.read_text(encoding="utf-8")


def test_reconcile_completed_running_job_from_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_runner, "is_job_active", lambda job_id: False)

    run_dir = tmp_path / "runs" / "job_complete"
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "best.pt").write_bytes(b"BEST")
    (run_dir / "results.csv").write_text(
        (
            "epoch,time,metrics/precision(B),metrics/recall(B),"
            "metrics/mAP50(B),metrics/mAP50-95(B)\n"
            "1,1.0,0.2,0.3,0.4,0.1\n"
            "2,2.0,0.5,0.6,0.7,0.2\n"
        ),
        encoding="utf-8",
    )
    output_weights = tmp_path / "weights" / "job_complete.pt"
    monkeypatch.setattr(trainer_service, "_job_run_dir", lambda job: run_dir)
    monkeypatch.setattr(trainer_service, "_job_weights_path", lambda job: output_weights)

    log_path = tmp_path / "logs" / "job_complete.log"
    job = TrainingJob(
        job_id="job_complete",
        dataset_id="ds_x",
        status="running",
        started_at=(datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat(),
        log_path=str(log_path),
        hyper_params=TrainingHyperParams(epochs=2),
    )
    job_store.upsert(job)

    reconciled = trainer_service.reconcile_job(job)

    assert reconciled.status == "succeeded"
    assert reconciled.weights_path == str(output_weights)
    assert output_weights.read_bytes() == b"BEST"
    assert reconciled.result_metrics["metrics/mAP50(B)"] == 0.7


def test_reconcile_does_not_fail_celery_owned_job_without_local_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_runner, "is_job_active", lambda job_id: False)
    job = TrainingJob(
        job_id="job_worker_owned",
        dataset_id="ds_x",
        status="running",
        execution_backend="celery",
        started_at=(datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat(),
    )

    reconciled = trainer_service.reconcile_job(job)

    assert reconciled.status == "running"
    assert reconciled.error is None


def test_submit_rejects_unknown_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)

    with pytest.raises(ValueError, match="dataset_version not found"):
        submit_job(
            SubmitTrainingRequest(dataset_id="ghost"),
            runner=lambda j, cb: None,
        )
