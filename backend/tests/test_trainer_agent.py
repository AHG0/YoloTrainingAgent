"""Trainer runner、持久化队列、断点恢复与模型注册测试。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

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
from backend.app.stores.dataset_version_store import DatasetVersionStore
from backend.app.stores.model_version_store import ModelVersionStore
from backend.app.stores.training_job_store import TrainingJobStore
from backend.app.tasks.training_tasks import execute_train_yolo_task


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


def test_trainer_runner_writes_real_executor_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_dir = tmp_path / "logs"
    weights_dir = tmp_path / "weights"
    log_dir.mkdir()
    weights_dir.mkdir()

    monkeypatch.setattr(
        trainer_runner,
        "_ensure_dirs",
        lambda job: (log_dir / f"{job.job_id}.log", weights_dir / f"{job.job_id}.pt"),
    )
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: [person]\n", encoding="utf-8")
    monkeypatch.setattr(trainer_runner, "_ultralytics_available", lambda: True)
    monkeypatch.setattr(trainer_runner, "_resolve_data_yaml", lambda _dataset_id: data_yaml)

    def fake_ultralytics(job, _data_yaml, log_path, artifact_dir, weights_path, _on_update):
        (artifact_dir / "best.pt").write_bytes(b"REAL_EXECUTOR_BEST")
        (artifact_dir / "last.pt").write_bytes(b"REAL_EXECUTOR_LAST")
        weights_path.write_bytes((artifact_dir / "best.pt").read_bytes())
        trainer_runner._append_log(log_path, "epoch 1/1 map50=0.42")
        return {"map50": 0.42, "precision": 0.55, "recall": 0.50}

    monkeypatch.setattr(trainer_runner, "_run_ultralytics", fake_ultralytics)
    job = TrainingJob(job_id="job_real_executor_001", dataset_id="ds_x")

    captured: list[TrainingJob] = []
    trainer_runner.run_training_job(job, lambda j: captured.append(j.model_copy(deep=True)))

    assert job.status == "succeeded"
    assert Path(job.log_path or "").exists()
    assert Path(job.weights_path or "").exists()
    assert "map50" in job.result_metrics
    statuses = [j.status for j in captured]
    assert statuses[0] == "running"
    assert statuses[-1] == "succeeded"


def test_submit_job_accepts_injected_executor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """单元测试注入执行器验证持久化，不把模拟产物暴露为产品训练模式。"""
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    model_store = ModelVersionStore(directory=tmp_path / "versions")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_service, "model_version_store", model_store)

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()

    _make_dataset(dv_store)

    def sync_runner(job: TrainingJob, on_update):
        job.status = "succeeded"
        job.weights_path = str(weights_dir / f"{job.job_id}.pt")
        Path(job.weights_path).write_bytes(b"EXECUTOR_CONTRACT")
        on_update(job)

    job = submit_job(
        SubmitTrainingRequest(
            dataset_id="ds_unit",
            task="person_detect",
            hyper_params=TrainingHyperParams(epochs=1),
        ),
        runner=sync_runner,
    )
    persisted = job_store.get(job.job_id)
    assert persisted is not None
    assert persisted.status == "succeeded"
    assert persisted.weights_path is not None


def test_submit_job_persists_champion_initialization_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_service, "_managed_training_path", lambda raw: Path(raw))
    _make_dataset(dv_store)
    champion = tmp_path / "champion.pt"
    champion.write_bytes(b"CHAMPION")

    job = submit_job(
        SubmitTrainingRequest(
            dataset_id="ds_unit",
            initial_weights_path=str(champion),
            parent_experiment_id="exp_champion",
        ),
        runner=lambda *_: None,
    )

    assert job.initial_weights_path == str(champion)
    assert job.parent_experiment_id == "exp_champion"
    persisted = job_store.get(job.job_id)
    assert persisted is not None
    assert persisted.initial_weights_path == str(champion)


def test_submit_job_ids_are_unique_within_the_same_second(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_service, "_now_compact", lambda: "20260712_120000")
    _make_dataset(dv_store)

    first = submit_job(SubmitTrainingRequest(dataset_id="ds_unit"), runner=lambda *_: None)
    second = submit_job(SubmitTrainingRequest(dataset_id="ds_unit"), runner=lambda *_: None)

    assert first.job_id != second.job_id
    assert job_store.get(first.job_id) is not None
    assert job_store.get(second.job_id) is not None


def test_submit_job_uses_dataset_task_as_source_of_truth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    dataset = _make_dataset(dv_store, "water_ds")
    dataset.task = "water_leak"
    dv_store.upsert(dataset)

    job = submit_job(SubmitTrainingRequest(dataset_id=dataset.dataset_id), runner=lambda *_: None)

    assert job.task == "water_leak"
    assert job.job_id.startswith("job_water_leak_")
    assert job.model_name == "yolov8n_water_leak"
    with pytest.raises(ValueError, match="training task must match dataset task"):
        submit_job(
            SubmitTrainingRequest(dataset_id=dataset.dataset_id, task="person_detect"),
            runner=lambda *_: None,
        )


def test_submit_job_rejects_unapproved_base_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    dataset = _make_dataset(dv_store)

    with pytest.raises(ValueError, match="approved YOLO allowlist"):
        submit_job(
            SubmitTrainingRequest(
                dataset_id=dataset.dataset_id,
                hyper_params=TrainingHyperParams(base_weights="unsafe.pt"),
            ),
            runner=lambda *_: None,
        )
    assert job_store.latest(limit=10) == []


def test_submit_job_dispatches_celery_without_running_in_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)

    _make_dataset(dv_store)
    dispatched: list[tuple[str, str]] = []

    class FakeAsyncResult:
        def __init__(self, task_id: str) -> None:
            self.id = task_id

    def fake_dispatch(job_id: str, *, task_id: str) -> FakeAsyncResult:
        persisted_before_publish = job_store.get(job_id)
        assert persisted_before_publish is not None
        assert persisted_before_publish.celery_task_id == task_id
        assert persisted_before_publish.progress["stage"] == "queued"
        assert persisted_before_publish.log_path is not None
        assert persisted_before_publish.log_path.endswith(f"{job_id}.log")
        dispatched.append((job_id, task_id))
        return FakeAsyncResult(task_id)

    monkeypatch.setattr(trainer_service, "dispatch_training_task", fake_dispatch)
    monkeypatch.setattr(trainer_service, "training_queue_available", lambda: True)
    monkeypatch.setattr(trainer_runner, "validate_training_device", lambda _device: "0")

    job = submit_job(
        SubmitTrainingRequest(
            dataset_id="ds_unit",
            hyper_params=TrainingHyperParams(epochs=1),
        )
    )

    assert dispatched == [(job.job_id, job.celery_task_id)]
    persisted = job_store.get(job.job_id)
    assert persisted is not None
    assert persisted.status == "pending"
    assert persisted.celery_task_id == job.celery_task_id
    assert persisted.started_at is None
    assert persisted.log_path is not None


def test_tail_log_repairs_legacy_job_with_missing_log_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    job = TrainingJob(job_id="legacy-log-job", dataset_id="ds", status="succeeded")
    job_store.upsert(job)
    log_path = (
        tmp_path / "data" / "agent_shared" / "training_jobs" / "logs" / "legacy-log-job.log"
    )
    log_path.parent.mkdir(parents=True)
    log_path.write_text("first\nlast\n", encoding="utf-8")
    monkeypatch.setattr(trainer_service, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)

    assert trainer_service.tail_log(job.job_id, max_lines=1) == ["last"]
    repaired = job_store.get(job.job_id)
    assert repaired is not None
    assert repaired.log_path == str(log_path)


def test_submit_job_fails_when_celery_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dv_store = DatasetVersionStore(directory=tmp_path / "datasets")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "dataset_version_store", dv_store)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_service, "training_queue_available", lambda: False)
    monkeypatch.setattr(trainer_runner, "validate_training_device", lambda _device: "0")
    _make_dataset(dv_store)

    with pytest.raises(RuntimeError, match="Persistent trainer queue is unavailable"):
        submit_job(SubmitTrainingRequest(dataset_id="ds_unit"))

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
        submit_job(SubmitTrainingRequest(dataset_id=holdout.dataset_id), runner=lambda *_: None)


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
    monkeypatch.setattr(
        trainer_service,
        "_new_training_task_id",
        lambda: "resume-task",
    )
    monkeypatch.setattr(
        trainer_service,
        "dispatch_training_task",
        lambda _job_id, *, task_id: type("Result", (), {"id": task_id})(),
    )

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

    job = submit_job(SubmitTrainingRequest(dataset_id=mixed.dataset_id), runner=lambda *_: None)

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
    monkeypatch.setattr(trainer_service.training_job_store, "list", lambda _predicate=None: [])

    assert trainer_service.training_queue_available() is False


def test_queue_probe_accepts_busy_solo_worker_with_running_celery_job(monkeypatch: pytest.MonkeyPatch) -> None:
    class RedisClient:
        def ping(self):
            return True

    class Inspector:
        def active_queues(self):
            return {}

    class Control:
        def inspect(self, timeout):
            return Inspector()

    running = TrainingJob(
        job_id="busy_worker_job", dataset_id="ds_unit", status="running",
        execution_backend="celery", celery_task_id="task-busy",
    )
    monkeypatch.setattr("redis.Redis.from_url", lambda *_args, **_kwargs: RedisClient())
    monkeypatch.setattr("backend.app.tasks.celery_app.celery_app.control", Control())
    monkeypatch.setattr(
        "backend.app.tasks.celery_app.celery_app.AsyncResult",
        lambda _task_id: type("Result", (), {"state": "STARTED"})(),
    )
    monkeypatch.setattr(trainer_service.training_job_store, "list", lambda _predicate=None: [running])

    assert trainer_service.training_queue_available() is True


def test_celery_task_executes_training_runner_and_writes_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(trainer_runner, "_training_jobs_base_dir", lambda: tmp_path / "training_jobs")

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: [person]\n", encoding="utf-8")
    monkeypatch.setattr(trainer_runner, "_ultralytics_available", lambda: True)
    monkeypatch.setattr(trainer_runner, "_resolve_data_yaml", lambda _dataset_id: data_yaml)

    def fake_ultralytics(job, _data_yaml, _log_path, artifact_dir, weights_path, _on_update):
        (artifact_dir / "best.pt").write_bytes(b"BEST")
        (artifact_dir / "last.pt").write_bytes(b"LAST")
        weights_path.write_bytes(b"BEST")
        return {"map50": 0.5}

    monkeypatch.setattr(trainer_runner, "_run_ultralytics", fake_ultralytics)
    job = TrainingJob(
        job_id="job_celery_real",
        dataset_id="ds_unit",
        hyper_params=TrainingHyperParams(epochs=1),
    )
    job_store.upsert(job)

    result = execute_train_yolo_task("job_celery_real", celery_task_id="celery-task-002")

    assert result["status"] == "succeeded"
    persisted = job_store.get("job_celery_real")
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


def test_cancelled_job_cannot_be_resurrected_by_late_worker_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    job_store.upsert(TrainingJob(
        job_id="cancel-race",
        dataset_id="ds_unit",
        status="running",
        celery_task_id="task-cancel-race",
    ))
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)

    def simulate_late_success(job, on_update):
        cancelled = job_store.get(job.job_id)
        assert cancelled is not None
        cancelled.status = "cancelled"
        cancelled.error = "cancelled by operator"
        cancelled.error_message = cancelled.error
        cancelled.progress = {"stage": "cancelled"}
        job_store.upsert(cancelled)
        job.status = "succeeded"
        on_update(job)
        return job

    monkeypatch.setattr(trainer_runner, "run_training_job", simulate_late_success)

    with pytest.raises(trainer_runner.TrainingCancelled, match="cancelled by operator"):
        execute_train_yolo_task("cancel-race", celery_task_id="task-cancel-race")

    persisted = job_store.get("cancel-race")
    assert persisted is not None
    assert persisted.status == "cancelled"
    assert persisted.progress["stage"] == "cancelled"


def test_stale_or_terminal_celery_delivery_cannot_restart_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    job_store.upsert(TrainingJob(
        job_id="resumed-job",
        dataset_id="ds_unit",
        status="pending",
        execution_backend="celery",
        celery_task_id="new-resume-task",
    ))
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(
        trainer_runner,
        "run_training_job",
        lambda *_args, **_kwargs: pytest.fail("stale task must never reach the GPU runner"),
    )

    with pytest.raises(RuntimeError, match="stale Celery delivery rejected"):
        execute_train_yolo_task("resumed-job", celery_task_id="old-task")

    failed = job_store.get("resumed-job")
    assert failed is not None
    failed.status = "failed"
    job_store.upsert(failed)
    with pytest.raises(RuntimeError, match="explicit resume"):
        execute_train_yolo_task("resumed-job", celery_task_id="new-resume-task")


def test_reconcile_celery_failure_repairs_stuck_running_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    managed = tmp_path / "data" / "agent_shared" / "training_jobs"
    checkpoint = managed / "runs" / "stuck-job" / "weights" / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    log_path = managed / "logs" / "stuck-job.log"
    job = TrainingJob(
        job_id="stuck-job",
        dataset_id="ds_unit",
        status="running",
        execution_backend="celery",
        celery_task_id="failed-task",
        started_at=(datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat(),
        log_path=str(log_path),
        progress={"stage": "training", "epoch": 1, "epochs": 5},
        hyper_params=TrainingHyperParams(epochs=5),
    )
    job_store.upsert(job)

    class FailedResult:
        state = "FAILURE"
        result = RuntimeError("CUDA out of memory")
        info = result

    monkeypatch.setattr(trainer_service, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(
        "backend.app.tasks.celery_app.celery_app.AsyncResult",
        lambda _task_id: FailedResult(),
    )

    reconciled = trainer_service.reconcile_job(job)

    assert reconciled.status == "failed"
    assert reconciled.progress["resume_available"] is True
    assert "CUDA out of memory" in (reconciled.error or "")
    assert reconciled.finished_at is not None
    assert reconciled.elapsed_ms > 0


def test_reconcile_celery_success_restores_missing_log_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    job = TrainingJob(
        job_id="completed-with-legacy-payload",
        dataset_id="ds_unit",
        status="running",
        execution_backend="celery",
        celery_task_id="successful-task",
        log_path=None,
        progress={"stage": "training", "epoch": 1, "epochs": 1},
        hyper_params=TrainingHyperParams(epochs=1),
    )
    job_store.upsert(job)

    class SuccessfulResult:
        state = "SUCCESS"
        result = {
            "status": "succeeded",
            # Legacy Celery results did not contain log_path.
            "progress": {"stage": "finished", "epoch": 1, "epochs": 1, "percent": 100.0},
            "result_metrics": {"map50": 0.5},
        }

    monkeypatch.setattr(trainer_service, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(trainer_service, "training_job_store", job_store)
    monkeypatch.setattr(
        "backend.app.tasks.celery_app.celery_app.AsyncResult",
        lambda _task_id: SuccessfulResult(),
    )

    reconciled = trainer_service.reconcile_job(job)

    assert reconciled.status == "succeeded"
    assert reconciled.log_path == str(
        tmp_path
        / "data"
        / "agent_shared"
        / "training_jobs"
        / "logs"
        / "completed-with-legacy-payload.log"
    )
    assert job_store.get(job.job_id).log_path == reconciled.log_path


def test_celery_configuration_prevents_hourly_duplicate_long_training() -> None:
    from backend.app.core.config import settings
    from backend.app.tasks.celery_app import celery_app, validate_trainer_worker_runtime

    assert celery_app.conf.task_default_queue == settings.agent_control_task_queue
    assert celery_app.conf.task_routes["gdsagent.train_yolo_task"]["queue"] == settings.trainer_task_queue
    assert (
        celery_app.conf.task_routes["gdsagent.run_training_agent_task"]["queue"]
        == settings.agent_control_task_queue
    )
    assert (
        celery_app.conf.task_routes["gdsagent.evaluate_benchmark_release_task"]["queue"]
        == settings.evaluation_task_queue
    )
    assert (
        celery_app.conf.broker_transport_options["visibility_timeout"]
        == settings.trainer_task_visibility_timeout_seconds
    )
    assert settings.trainer_task_visibility_timeout_seconds >= 24 * 60 * 60
    with pytest.raises(RuntimeError, match="Ultralytics"):
        validate_trainer_worker_runtime({
            "ultralytics_installed": False,
            "cuda_available": True,
            "cuda_device_count": 1,
        })
    with pytest.raises(RuntimeError, match="CUDA-capable"):
        validate_trainer_worker_runtime({
            "ultralytics_installed": True,
            "cuda_available": False,
            "cuda_device_count": 0,
        })
    assert validate_trainer_worker_runtime({
        "ultralytics_installed": True,
        "cuda_available": True,
        "cuda_device_count": 1,
    })["cuda_device_count"] == 1


def test_worker_runtime_guard_only_probes_gpu_queues(monkeypatch) -> None:
    from backend.app.core.config import settings
    from backend.app.tasks.celery_app import TrainerRuntimeGuard

    checked: list[bool] = []
    monkeypatch.setattr(
        "backend.app.tasks.celery_app.validate_trainer_worker_runtime",
        lambda: checked.append(True),
    )

    def worker_for(queue: str):
        queues = {queue: object()}
        return type("Worker", (), {"app": type("App", (), {"amqp": type("Amqp", (), {"queues": queues})()})()})()

    # The bootstep constructor is owned by Celery and requires a worker
    # blueprint.  This unit test exercises only our queue-dependent start
    # hook, so bypass Celery's constructor rather than fabricating a full
    # blueprint hierarchy.
    guard = object.__new__(TrainerRuntimeGuard)
    guard.start(worker_for(settings.agent_control_task_queue))
    assert checked == []
    guard.start(worker_for(settings.trainer_task_queue))
    assert checked == [True]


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
    with pytest.raises(ValueError, match="allowed model-eval report"):
        promote_job("job_done", stage="production")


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
    monkeypatch.setattr(trainer_service, "_job_run_dir", lambda job: tmp_path / "runs" / job.job_id)

    monkeypatch.setattr(trainer_service, "PROJECT_ROOT", tmp_path)
    log_path = tmp_path / "data" / "agent_shared" / "training_jobs" / "logs" / "job_stale.log"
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
