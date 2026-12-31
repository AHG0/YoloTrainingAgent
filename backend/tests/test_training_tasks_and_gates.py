"""第二轮补充测试：训练任务执行路径、上传边界、发布门禁。

覆盖基线中的剩余薄弱模块：
- backend/app/tasks/training_tasks.py (49%)：execute_train_yolo_task 的幂等/恢复/
  取消/陈旧投递保护，无需 Redis 即可测试
- backend/app/services/upload_service.py (80%)：有界流式上传与真实图像字节校验
- backend/app/services/model_eval/deployment_gate.py (82%)：发布门禁三态决策
"""
from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import UploadFile
from PIL import Image

import backend.app.services.agents.training_agent as training_agent_mod
import backend.app.services.trainer.trainer_runner as trainer_runner
import backend.app.services.trainer.trainer_service as trainer_service
import backend.app.stores as stores_pkg
import backend.app.tasks.training_tasks as training_tasks
from backend.app.models.training import TrainingJob
from backend.app.services.model_eval.deployment_gate import decide_deployment
from backend.app.services.model_eval.eval_runner import YoloEvalResult
from backend.app.services.upload_service import save_upload_limited, validate_image_file


def _job(**overrides: Any) -> TrainingJob:
    payload: dict[str, Any] = {"job_id": "job_001", "dataset_id": "ds_001"}
    payload.update(overrides)
    return TrainingJob(**payload)


class _FakeJobStore:
    def __init__(self, jobs: dict[str, TrainingJob]) -> None:
        self._jobs = jobs
        self.upserted: list[TrainingJob] = []

    def get(self, job_id: str) -> TrainingJob | None:
        return self._jobs.get(job_id)

    def upsert(self, job: TrainingJob) -> None:
        self._jobs[job.job_id] = job
        self.upserted.append(job)


@pytest.fixture()
def fake_store(monkeypatch):
    store = _FakeJobStore({})

    def _install(*jobs: TrainingJob) -> _FakeJobStore:
        for job in jobs:
            store._jobs[job.job_id] = job
        monkeypatch.setattr(trainer_service, "training_job_store", store)
        return store

    return _install


# ---------------------------------------------------------------------------
# execute_train_yolo_task
# ---------------------------------------------------------------------------

def test_train_yolo_rejects_unknown_job(fake_store) -> None:
    fake_store()
    with pytest.raises(ValueError, match="training_job not found: job_missing"):
        training_tasks.execute_train_yolo_task("job_missing")


def test_train_yolo_completed_job_is_idempotent(fake_store, monkeypatch, tmp_path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    job = _job(
        status="succeeded",
        weights_path=str(weights),
        result_metrics={"map50_95": 0.61},
        log_path="l/train.log",
        artifact_uri="a/run",
        metrics_path="m/results.csv",
        progress={"epoch": 10},
        elapsed_ms=1234,
    )
    fake_store(job)

    def _explode(*_args, **_kwargs):  # 完成任务不得再次启动训练
        raise AssertionError("run_training_job must not be called for completed job")

    monkeypatch.setattr(trainer_runner, "run_training_job", _explode)

    result = training_tasks.execute_train_yolo_task("job_001", celery_task_id="task_x")

    assert result["status"] == "succeeded"
    assert result["result_metrics"] == {"map50_95": 0.61}
    assert result["error_message"] is None


def test_train_yolo_rejects_terminal_status_without_resume(fake_store) -> None:
    fake_store(_job(status="failed", error="cuda oom"))
    with pytest.raises(RuntimeError, match="explicit resume"):
        training_tasks.execute_train_yolo_task("job_001")


def test_train_yolo_rejects_stale_celery_delivery(fake_store) -> None:
    fake_store(_job(status="pending", celery_task_id="task_old"))
    with pytest.raises(RuntimeError, match="stale Celery delivery rejected"):
        training_tasks.execute_train_yolo_task("job_001", celery_task_id="task_new")


def test_train_yolo_resumes_running_job_from_checkpoint(fake_store, monkeypatch, tmp_path) -> None:
    checkpoint = tmp_path / "weights" / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")

    fake_store(_job(status="running", progress={"epoch": 5}))

    monkeypatch.setattr(
        trainer_service, "_job_run_dir", lambda job: tmp_path, raising=False
    )
    captured: dict[str, Any] = {}

    def _fake_run(job, persist):
        captured["resume_from"] = job.progress.get("resume_from")
        captured["celery_task_id"] = job.celery_task_id
        return SimpleNamespace(
            job_id=job.job_id,
            status="succeeded",
            log_path="l",
            artifact_uri="a",
            weights_path="w",
            metrics_path="m",
            progress={"epoch": 10},
            result_metrics={"map50_95": 0.7},
            elapsed_ms=99,
            error=None,
            error_message=None,
        )

    monkeypatch.setattr(trainer_runner, "run_training_job", _fake_run)

    result = training_tasks.execute_train_yolo_task("job_001", celery_task_id="task_1")

    assert captured["resume_from"] == str(checkpoint.resolve())
    assert captured["celery_task_id"] == "task_1"
    assert result["status"] == "succeeded"
    assert result["result_metrics"] == {"map50_95": 0.7}


def test_train_yolo_cancelled_job_cannot_be_resurrected(fake_store, monkeypatch, tmp_path) -> None:
    """取消判定来自持久层而非 worker 内存态：迟到回调必须让位给控制面。"""
    running = _job(status="running", progress={"epoch": 3})
    store = fake_store(running)
    monkeypatch.setattr(
        trainer_service, "_job_run_dir", lambda job: tmp_path, raising=False
    )

    def _fake_run(job, persist):
        store._jobs[job.job_id] = _job(
            status="cancelled", error="user cancelled", error_message="user cancelled",
        )
        updated = job.model_copy(update={"progress": {"epoch": 4}})
        persist(updated)  # 应触发 TrainingCancelled 而不是继续训练
        return SimpleNamespace(
            job_id=job.job_id, status="succeeded", log_path="", artifact_uri="",
            weights_path="", metrics_path="", progress={}, result_metrics={},
            elapsed_ms=0, error=None, error_message=None,
        )

    monkeypatch.setattr(trainer_runner, "run_training_job", _fake_run)

    with pytest.raises(trainer_runner.TrainingCancelled, match="user cancelled"):
        training_tasks.execute_train_yolo_task("job_001")


def test_train_yolo_failed_result_raises_runtime_error(fake_store, monkeypatch, tmp_path) -> None:
    fake_store(_job(status="pending"))
    monkeypatch.setattr(
        trainer_service, "_job_run_dir", lambda job: tmp_path, raising=False
    )

    def _fake_run(job, persist):
        return SimpleNamespace(
            job_id=job.job_id, status="failed", log_path="", artifact_uri="",
            weights_path="", metrics_path="", progress={}, result_metrics={},
            elapsed_ms=0, error="cuda error", error_message=None,
        )

    monkeypatch.setattr(trainer_runner, "run_training_job", _fake_run)

    with pytest.raises(RuntimeError, match="cuda error"):
        training_tasks.execute_train_yolo_task("job_001")


# ---------------------------------------------------------------------------
# upload_service
# ---------------------------------------------------------------------------

def _upload(data: bytes, filename: str = "a.png") -> UploadFile:
    return UploadFile(file=io.BytesIO(data), filename=filename)


def test_save_upload_rejects_empty_file(tmp_path) -> None:
    target = tmp_path / "empty.png"
    with pytest.raises(ValueError, match="Image file is empty"):
        asyncio.run(save_upload_limited(_upload(b""), target, max_bytes=100))
    assert not target.exists()


def test_save_upload_removes_partial_file_on_size_exceed(tmp_path) -> None:
    target = tmp_path / "big.png"
    with pytest.raises(ValueError, match="exceeds 10 bytes"):
        asyncio.run(save_upload_limited(_upload(b"x" * 11), target, max_bytes=10))
    assert not target.exists()  # 半成品文件必须被清理


def test_save_upload_success_returns_bytes(tmp_path) -> None:
    target = tmp_path / "ok.png"
    payload = b"png-bytes"
    total = asyncio.run(save_upload_limited(_upload(payload), target, max_bytes=100))
    assert total == len(payload)
    assert target.read_bytes() == payload


def test_validate_image_rejects_non_image_bytes(tmp_path) -> None:
    path = tmp_path / "disguised.png"
    path.write_bytes(b"<script>alert(1)</script>")
    with pytest.raises(ValueError, match="not a valid image"):
        validate_image_file(path)


def test_validate_image_rejects_disallowed_real_image(tmp_path) -> None:
    path = tmp_path / "real.tiff"
    Image.new("RGB", (4, 4)).save(path, format="TIFF")
    with pytest.raises(ValueError, match="unsupported image format"):
        validate_image_file(path)


def test_validate_image_accepts_real_png(tmp_path) -> None:
    path = tmp_path / "real.png"
    Image.new("RGB", (4, 4)).save(path, format="PNG")
    validate_image_file(path)  # 不抛异常即通过


# ---------------------------------------------------------------------------
# deployment_gate
# ---------------------------------------------------------------------------

def _eval(map50_95: float | None, per_class: dict | None = None) -> YoloEvalResult:
    return YoloEvalResult(map50_95=map50_95, per_class=per_class or {})


def test_gate_allows_improved_candidate() -> None:
    result = decide_deployment(
        base=_eval(0.50),
        candidate=_eval(0.55),
        base_false_negative_count=10,
        candidate_false_negative_count=10,
        critical_classes=[],
    )
    assert result.decision == "allow"
    assert result.reasons == []


def test_gate_rejects_severe_map_regression_and_fn_explosion() -> None:
    result = decide_deployment(
        base=_eval(0.50),
        candidate=_eval(0.46),  # -0.04 < -0.03 → severe
        base_false_negative_count=10,
        candidate_false_negative_count=20,  # +10 > 10*0.5 → severe
        critical_classes=[],
    )
    assert result.decision == "reject"
    assert len(result.reasons) == 2


def test_gate_needs_review_for_mild_regression() -> None:
    result = decide_deployment(
        base=_eval(0.50),
        candidate=_eval(0.485),  # -0.015：超门槛但不严重
        base_false_negative_count=10,
        candidate_false_negative_count=12,  # +2：未超明显异常阈值 3
        critical_classes=[],
    )
    assert result.decision == "needs_review"


def test_gate_checks_critical_class_recall() -> None:
    per_class_base = {"water_leak": {"recall": 0.90}}
    per_class_cand = {"water_leak": {"recall": 0.83}}  # -0.07 → severe
    result = decide_deployment(
        base=_eval(0.50, per_class_base),
        candidate=_eval(0.50, per_class_cand),
        base_false_negative_count=10,
        candidate_false_negative_count=10,
        critical_classes=["water_leak"],
    )
    assert result.decision == "reject"
    assert any("water_leak" in reason for reason in result.reasons)


def test_gate_skips_missing_critical_class_metrics() -> None:
    result = decide_deployment(
        base=_eval(0.50, {"water_leak": {"recall": 0.90}}),
        candidate=_eval(0.55, {}),  # 候选缺失类别指标 → 跳过而不是误拒
        base_false_negative_count=10,
        candidate_false_negative_count=10,
        critical_classes=["water_leak"],
    )
    assert result.decision == "allow"


def test_gate_handles_missing_map_scores() -> None:
    result = decide_deployment(
        base=_eval(None),
        candidate=_eval(0.50),
        base_false_negative_count=0,
        candidate_false_negative_count=0,
        critical_classes=[],
    )
    assert result.decision == "allow"


def test_gate_rejects_near_zero_metrics() -> None:
    result = decide_deployment(
        base=_eval(0.0),
        candidate=_eval(0.000335),
        base_false_negative_count=120,
        candidate_false_negative_count=120,
        critical_classes=["water_leak"],
    )
    assert result.decision == "reject"
    assert any("minimum release threshold" in reason for reason in result.reasons)


def test_gate_requires_positive_improvement() -> None:
    result = decide_deployment(
        base=_eval(0.50),
        candidate=_eval(0.50),
        base_false_negative_count=10,
        candidate_false_negative_count=10,
        critical_classes=[],
    )
    assert result.decision == "needs_review"
    assert any("did not improve" in reason for reason in result.reasons)


def test_gate_rejects_large_relative_drop_below_absolute_threshold() -> None:
    result = decide_deployment(
        base=_eval(0.0002828),
        candidate=_eval(0.0000262),
        base_false_negative_count=103,
        candidate_false_negative_count=103,
        critical_classes=["water_leak"],
    )
    assert result.decision == "reject"
    assert any("relative" in reason for reason in result.reasons)


# ---------------------------------------------------------------------------
# Agent 控制面（execute_training_agent_task / campaign 推进）
# ---------------------------------------------------------------------------

from backend.app.tasks.training_tasks import (  # noqa: E402
    _execute_advance_training_campaign_task,
    execute_training_agent_task,
)

_MIN_PAYLOAD = {"task": "water_leak", "dataset_id": "ds_001"}


class _RunStore:
    def __init__(self, runs: list) -> None:
        self._runs = runs
        self.upserted: list = []

    def list(self, predicate):
        return [run for run in self._runs if predicate(run)]

    def get(self, run_id: str):
        return next((r for r in self._runs if getattr(r, "run_id", None) == run_id), None)

    def upsert(self, run) -> None:
        self.upserted.append(run)


class _RetrySignal(Exception):
    pass


class _FakeCelerySelf:
    def __init__(self) -> None:
        self.retry_calls: list[dict] = []

    def retry(self, **kwargs):
        self.retry_calls.append(kwargs)
        raise _RetrySignal()


def test_execute_training_agent_task_success(monkeypatch) -> None:
    store = _RunStore([])
    monkeypatch.setattr(stores_pkg, "training_agent_run_store", store)

    def _fake_run(request, *, run_id=None, on_event=None, submitter=None):
        assert run_id == "run_001"
        assert request.dataset_id == "ds_001"
        return SimpleNamespace(
            model_dump=lambda mode="json": {"run_id": run_id, "status": "planned"}
        )

    monkeypatch.setattr(training_agent_mod, "run_training_agent", _fake_run)

    result = execute_training_agent_task("run_001", _MIN_PAYLOAD)

    assert result == {"run_id": "run_001", "status": "planned"}


def test_execute_training_agent_task_marks_planning_run_failed(monkeypatch) -> None:
    run = SimpleNamespace(run_id="run_001", status="planning", error=None)
    store = _RunStore([run])
    monkeypatch.setattr(stores_pkg, "training_agent_run_store", store)
    monkeypatch.setattr(
        training_agent_mod,
        "run_training_agent",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("llm exploded")),
    )

    with pytest.raises(RuntimeError, match="llm exploded"):
        execute_training_agent_task("run_001", _MIN_PAYLOAD)

    assert run.status == "failed"
    assert "RuntimeError: llm exploded" in run.error
    assert len(store.upserted) == 1


def test_advance_campaign_retries_when_run_not_visible(monkeypatch) -> None:
    monkeypatch.setattr(stores_pkg, "training_agent_run_store", _RunStore([]))
    fake_self = _FakeCelerySelf()

    with pytest.raises(_RetrySignal):
        _execute_advance_training_campaign_task(fake_self, "job_001")

    assert fake_self.retry_calls[0]["max_retries"] == 5
    assert fake_self.retry_calls[0]["countdown"] == 2


def test_advance_campaign_runs_next_round_and_reports(monkeypatch) -> None:
    run = SimpleNamespace(run_id="run_001", job_id="job_001", status="running")
    monkeypatch.setattr(stores_pkg, "training_agent_run_store", _RunStore([run]))

    launchers: list = []

    def _fake_advance(run_id, *, launcher):
        launchers.append(launcher)
        return SimpleNamespace(
            run_id=run_id,
            status="submitted",
            experiment_id="exp_001",
            error=None,
            request=SimpleNamespace(benchmark_id=None),
        )

    monkeypatch.setattr(training_agent_mod, "advance_training_campaign", _fake_advance)

    result = _execute_advance_training_campaign_task(_FakeCelerySelf(), "job_001")

    assert result == {
        "run_id": "run_001",
        "status": "submitted",
        "experiment_id": "exp_001",
        "error": None,
    }
    assert len(launchers) == 1 and callable(launchers[0])


def test_failed_training_still_enqueues_campaign_advance(monkeypatch, fake_store) -> None:
    fake_store(_job(job_id="job_agent", notes="training_agent_run=run_001; objective=x"))
    queued: list[str] = []
    monkeypatch.setattr(
        training_tasks,
        "execute_train_yolo_task",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("training exploded")),
    )
    monkeypatch.setattr(
        training_tasks.advance_training_campaign_task,
        "delay",
        lambda job_id: queued.append(job_id),
    )

    with pytest.raises(RuntimeError, match="training exploded"):
        training_tasks._run_train_yolo_task("job_agent", "task_1")

    assert queued == ["job_agent"]


def test_manual_training_job_does_not_enqueue_campaign_advance(monkeypatch, fake_store) -> None:
    fake_store(_job(job_id="job_manual", notes="manual training"))
    queued: list[str] = []
    monkeypatch.setattr(
        training_tasks,
        "execute_train_yolo_task",
        lambda *args, **kwargs: {"job_id": "job_manual", "status": "succeeded"},
    )
    monkeypatch.setattr(
        training_tasks.advance_training_campaign_task,
        "delay",
        lambda job_id: queued.append(job_id),
    )

    result = training_tasks._run_train_yolo_task("job_manual", "task_2")

    assert result["status"] == "succeeded"
    assert queued == []


def test_advance_campaign_skips_manual_job_without_run(monkeypatch, fake_store) -> None:
    fake_store(_job(job_id="job_manual", notes="manual training"))
    monkeypatch.setattr(stores_pkg, "training_agent_run_store", _RunStore([]))

    result = _execute_advance_training_campaign_task(_FakeCelerySelf(), "job_manual")

    assert result["run_id"] is None
    assert result["status"] == "pending"
    assert "not owned" in result["skipped"]


class _ExperimentStore:
    def __init__(self, experiment: Any) -> None:
        self.experiment = experiment
        self.upserted: list[Any] = []

    def get(self, experiment_id: str) -> Any:
        return self.experiment if self.experiment.experiment_id == experiment_id else None

    def upsert(self, item: Any) -> Any:
        self.experiment = item
        self.upserted.append(item)
        return item


def test_advance_campaign_records_deterministic_failure_on_run(monkeypatch) -> None:
    from backend.app.services.agents import conversation_memory

    run = SimpleNamespace(
        run_id="run_001",
        job_id="job_001",
        experiment_id="exp_001",
        status="submitted",
        error=None,
        updated_at=None,
        tool_calls=[],
    )
    experiment = SimpleNamespace(
        experiment_id="exp_001",
        status="evaluating",
        decision="pending",
        stop_reason=None,
        evidence={"holdout_evaluation_status": "queued"},
        updated_at=None,
    )
    experiment_store = _ExperimentStore(experiment)
    monkeypatch.setattr(stores_pkg, "training_agent_run_store", _RunStore([run]))
    monkeypatch.setattr(stores_pkg, "experiment_store", experiment_store)
    monkeypatch.setattr(conversation_memory, "record_run_memory", lambda _run: None)
    monkeypatch.setattr(
        training_agent_mod,
        "advance_training_campaign",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("development evaluation dataset is unavailable: holdout")
        ),
    )

    with pytest.raises(ValueError, match="dataset is unavailable"):
        _execute_advance_training_campaign_task(_FakeCelerySelf(), "job_001")

    assert run.status == "failed"
    assert "campaign advance failed: ValueError" in run.error
    assert experiment.status == "failed" and experiment.decision == "stop"
    assert experiment.evidence["holdout_evaluation_status"] == "failed"
    assert experiment.evidence["holdout_evaluation_error"] == run.error
    assert any(
        call.tool == "evaluate_locked_holdout" and call.outcome == "failed"
        for call in run.tool_calls
    )
