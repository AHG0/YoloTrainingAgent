"""Trainer service layer.

FastAPI owns job creation and querying. Celery workers own actual YOLO
training. The persistence calls are kept behind store functions so the current
JSON store can be replaced by SQLAlchemy/PostgreSQL without changing API code.
"""

# ─────────────────────────────────────────────────────────────────────────────
# 【模块定位】训练任务的"控制面"：负责提交、取消、断点恢复、状态对账。
#
# 【职责边界（面试高频）】
#   FastAPI 只负责"建任务、查任务"，**绝不直接在请求进程里跑训练**；
#   Celery worker 独占训练执行。原因是"任务持久化所有权"问题：
#   API 进程重启（发版、崩溃）时后台线程会随之消失，
#   而一次 YOLO 训练要跑数小时并逐 Epoch 更新进度，
#   交给 Celery 才能保证所有权独立于 API 生命周期。
#
# 【四条硬边界】
#   1) 锁定 Holdout（purpose='holdout'）永远不允许被提交训练
#   2) base_weights 必须在决策空间白名单内（防加载任意本地权重文件）
#   3) initial_weights_path 必须是受管产物（防路径穿越读系统文件）
#   4) 训练设备必须真实可用；开启 TRAINER_REQUIRE_GPU 时不允许悄悄回退 CPU
#
# 【对账机制】reconcile_job / reconcile_running_jobs：
#   Celery 结果可能丢失（Redis 重启、worker 被强杀），Job 会永远卡在 running。
#   对账用 Celery 的实际状态修正数据库状态，避免留下"幽灵 running 任务"；
#   超时的 running 会被转成 error，而不是无限期挂着。
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import logging
import shutil
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.core.time import now_beijing, now_compact, now_iso
from backend.app.models.model_eval import ModelVersion, TrainingConfig
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.services.agents.training_decision_space import load_training_decision_space
from backend.app.services.trainer import trainer_runner
from backend.app.stores import (
    dataset_version_store,
    model_version_store,
    training_job_store,
)

_LOGGER = logging.getLogger("gdsagent.trainer")


@dataclass
class SubmitTrainingRequest:
    dataset_id: str
    task: str | None = None
    model_name: str | None = None
    hyper_params: TrainingHyperParams | None = None
    initial_weights_path: str | None = None
    parent_experiment_id: str | None = None
    notes: str = ""


def _persist(job: TrainingJob) -> None:
    training_job_store.upsert(job)


def _parse_started_at(job: TrainingJob) -> datetime | None:
    if not job.started_at:
        return None
    try:
        return datetime.fromisoformat(job.started_at)
    except ValueError:
        return None


def _job_run_dir(job: TrainingJob) -> Path:
    return PROJECT_ROOT / "data" / "agent_shared" / "training_jobs" / "runs" / job.job_id


def _job_id(job: TrainingJob | str) -> str:
    return job.job_id if isinstance(job, TrainingJob) else job


def _job_log_path(job: TrainingJob | str) -> Path:
    return PROJECT_ROOT / "data" / "agent_shared" / "training_jobs" / "logs" / f"{_job_id(job)}.log"


def _job_weights_path(job: TrainingJob) -> Path:
    return PROJECT_ROOT / "data" / "agent_shared" / "training_jobs" / "weights" / f"{job.job_id}.pt"


def _managed_training_path(raw: str | Path) -> Path | None:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    resolved = path.resolve()
    root = (PROJECT_ROOT / "data" / "agent_shared" / "training_jobs").resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        return None
    return resolved


def _append_reconcile_log(job: TrainingJob, message: str) -> None:
    try:
        log_path = _managed_training_path(job.log_path or _job_log_path(job))
        if log_path is None:
            return
        if not job.log_path:
            job.log_path = str(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{now_iso()}] {message}\n")
    except Exception:  # noqa: BLE001
        _LOGGER.warning("failed to append reconcile log for job %s", job.job_id, exc_info=True)


def _new_training_task_id() -> str:
    return f"train-{uuid.uuid4().hex}"


def dispatch_training_task(job_id: str, *, task_id: str) -> Any:
    """Submit a YOLO training task to Celery.

    Imported lazily to keep unit tests and local tooling from requiring Celery
    worker bootstrapping at module import time.
    """
    from types import SimpleNamespace

    from backend.app.services.distributed import (
        distributed_execution_enabled,
        enqueue_distributed_task,
    )

    if distributed_execution_enabled():
        durable_task_id, _ = enqueue_distributed_task(
            aggregate_type="training_job",
            aggregate_id=job_id,
            operation="train_yolo",
            task_name="gdsagent.train_yolo_task",
            queue=settings.trainer_task_queue,
            args=[job_id],
            task_id=task_id,
        )
        return SimpleNamespace(id=durable_task_id)

    from backend.app.tasks.training_tasks import train_yolo_task

    return train_yolo_task.apply_async(
        args=[job_id],
        task_id=task_id,
        queue=settings.trainer_task_queue,
    )


def celery_queue_availability() -> dict[str, bool]:
    """Return readiness for every durable execution lane.

    A Windows solo GPU worker cannot answer inspection while it is training.
    A Celery-owned active training job is therefore valid liveness evidence for
    both queues consumed by that GPU worker. The CPU control queue must remain
    independently visible so planning is never hidden behind a long YOLO job.
    """
    required = {
        settings.agent_control_task_queue,
        settings.trainer_task_queue,
        settings.evaluation_task_queue,
    }
    availability = dict.fromkeys(required, False)
    try:
        from redis import Redis

        from backend.app.tasks.celery_app import celery_app

        client = Redis.from_url(
            settings.celery_broker_url,
            socket_connect_timeout=settings.trainer_queue_probe_timeout_seconds,
            socket_timeout=settings.trainer_queue_probe_timeout_seconds,
        )
        try:
            if not client.ping():
                return availability
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        inspector = celery_app.control.inspect(timeout=max(1.0, settings.trainer_queue_probe_timeout_seconds))
        queues_by_worker = inspector.active_queues() or {}
        visible = {
            str(queue.get("name"))
            for queues in queues_by_worker.values()
            for queue in queues
            if queue.get("name")
        }
        for queue in availability:
            availability[queue] = queue in visible
        if active_celery_jobs():
            availability[settings.trainer_task_queue] = True
            availability[settings.evaluation_task_queue] = True
        return availability
    except Exception:
        return availability


def training_queue_available() -> bool:
    return celery_queue_availability()[settings.trainer_task_queue]



def active_celery_jobs() -> list[tuple[TrainingJob, str]]:
    """Return jobs whose Celery state proves a live worker owns them.

    A persisted ``running`` flag survives process crashes. Treating that flag as
    worker liveness caused stale jobs to hide an unavailable queue. Celery's
    STARTED/RETRY state is stored in the result backend and remains observable
    while a Windows solo worker is too busy to answer control inspection.
    """
    try:
        from backend.app.tasks.celery_app import celery_app

        active: list[tuple[TrainingJob, str]] = []
        jobs = training_job_store.list(
            lambda item: item.status == "running"
            and item.execution_backend == "celery"
            and bool(item.celery_task_id)
        )
        for job in jobs:
            try:
                state = str(celery_app.AsyncResult(job.celery_task_id).state).upper()
            except Exception:
                continue
            if state in {"STARTED", "RETRY"}:
                active.append((job, state))
        return active
    except Exception:
        return []


def _elapsed_ms(job: TrainingJob) -> int:
    started = _parse_started_at(job)
    if started is None:
        return job.elapsed_ms
    try:
        current_attempt = max(0, int((now_beijing() - started).total_seconds() * 1000))
    except (TypeError, ValueError):
        return job.elapsed_ms
    return max(job.elapsed_ms, current_attempt)


def _celery_failure_message(async_result: Any, state: str) -> str:
    try:
        detail = str(async_result.result or async_result.info or state)
    except Exception:
        detail = state
    # Result backends may contain a full traceback. Keep the canonical job row
    # bounded; the complete worker traceback belongs in the Celery backend/log.
    detail = detail.strip().replace("\x00", "")[:2000]
    return f"Celery training task ended in {state}: {detail or state}"


def _reconcile_terminal_celery_state(job: TrainingJob) -> TrainingJob:
    """Converge a non-terminal database row with Celery's terminal result.

    A worker normally persists the domain result before Celery stores SUCCESS
    or FAILURE. This is a recovery path for database outages or a worker loss
    during the final write, so API polling cannot leave a job permanently
    ``running`` after the actual task has stopped.
    """
    if job.status not in {"pending", "running"} or not job.celery_task_id:
        return job
    try:
        from backend.app.tasks.celery_app import celery_app

        async_result = celery_app.AsyncResult(job.celery_task_id)
        state = str(async_result.state).upper()
    except Exception:
        # A result-backend outage is not evidence that the training task died.
        return job

    if state not in {"SUCCESS", "FAILURE", "REVOKED"}:
        return job

    # The worker may have completed its write between this API read and the
    # result-backend lookup. Prefer that newer terminal snapshot.
    current = training_job_store.get(job.job_id)
    if current is not None and current.status in {"succeeded", "failed", "cancelled"}:
        return current
    if current is not None:
        job = current

    run_dir = _job_run_dir(job)
    csv_metrics, completed_epochs = trainer_runner._extract_metrics_from_results_csv(  # noqa: SLF001
        run_dir / "results.csv"
    )
    checkpoint = run_dir / "weights" / "last.pt"

    if state == "SUCCESS":
        try:
            payload = async_result.result
        except Exception:
            payload = None
        if isinstance(payload, dict) and payload.get("status") == "succeeded":
            job.status = "succeeded"
            job.log_path = payload.get("log_path") or job.log_path or str(_job_log_path(job))
            job.artifact_uri = payload.get("artifact_uri") or job.artifact_uri
            job.weights_path = payload.get("weights_path") or job.weights_path
            job.metrics_path = payload.get("metrics_path") or job.metrics_path
            returned_metrics = payload.get("result_metrics")
            if isinstance(returned_metrics, dict):
                job.result_metrics = returned_metrics
            elif csv_metrics:
                job.result_metrics = csv_metrics
            returned_progress = payload.get("progress")
            job.progress = (
                dict(returned_progress)
                if isinstance(returned_progress, dict)
                else {
                    "stage": "finished",
                    "epoch": completed_epochs or job.hyper_params.epochs,
                    "epochs": job.hyper_params.epochs,
                    "percent": 100.0,
                }
            )
            job.error = None
            job.error_message = None
        else:
            # SUCCESS without the executor contract is inconsistent and must
            # not be presented as a successful model artifact.
            job.status = "failed"
            job.error = "Celery task reported SUCCESS without a succeeded training result"
            job.error_message = job.error
            job.progress = {
                **job.progress,
                "stage": "failed",
                "epoch": completed_epochs or int(job.progress.get("epoch", 0) or 0),
                "current_epoch": completed_epochs or int(job.progress.get("current_epoch", 0) or 0),
                "epochs": job.hyper_params.epochs,
                "resume_available": checkpoint.is_file(),
            }
    else:
        job.status = "cancelled" if state == "REVOKED" else "failed"
        job.error = _celery_failure_message(async_result, state)
        job.error_message = job.error
        if csv_metrics:
            job.result_metrics = csv_metrics
        job.progress = {
            **job.progress,
            "stage": "cancelled" if state == "REVOKED" else "failed",
            "epoch": completed_epochs or int(job.progress.get("epoch", 0) or 0),
            "current_epoch": completed_epochs or int(job.progress.get("current_epoch", 0) or 0),
            "epochs": job.hyper_params.epochs,
            "resume_available": checkpoint.is_file(),
        }

    job.elapsed_ms = _elapsed_ms(job)
    job.finished_at = now_iso()
    _append_reconcile_log(job, f"reconciled Celery task state={state} as job status={job.status}")
    training_job_store.upsert(job)
    return job


# 【中文】状态对账。这里有一个容易踩坑的设计取舍，写在 docstring 里也强调一次：
#   **绝不能因为"API 进程看不到本地线程"就把 Celery 持有的 running 任务判死。**
#   API 与 worker 是两个进程，API 侧没有线程是完全正常的；
#   若按"本地没线程 => 失败"来判，每次 API 重启都会把正在跑的训练误杀。
#   因此 Celery 任务交给 worker 自己更新共享存储；
#   只有确认 Celery 侧已终态（结果可查/任务丢失）才在此修正状态。
# 对 failed 任务的顺带处理：同步 resume_available 标记，
# 让前端知道"这个失败还能不能断点恢复"。
def reconcile_job(job: TrainingJob) -> TrainingJob:
    """Repair stale jobs created before Celery became mandatory.

    Celery jobs are reconciled by the worker updating the shared store. This
    function deliberately avoids marking Celery-owned running jobs as failed
    just because the API process has no local thread.
    """
    if job.status == "failed":
        checkpoint_available = (_job_run_dir(job) / "weights" / "last.pt").is_file()
        if job.progress.get("resume_available") is not checkpoint_available:
            job.progress = {**job.progress, "resume_available": checkpoint_available}
            training_job_store.upsert(job)
        return job
    if job.status in {"pending", "running"} and (job.execution_backend == "celery" or job.celery_task_id):
        return _reconcile_terminal_celery_state(job)
    if job.status != "running":
        return job
    started = _parse_started_at(job)
    elapsed_ms = 0 if started is None else int((now_beijing() - started).total_seconds() * 1000)

    run_dir = _job_run_dir(job)
    metrics, last_epoch = trainer_runner._extract_metrics_from_results_csv(run_dir / "results.csv")  # noqa: SLF001
    best_pt = run_dir / "weights" / "best.pt"
    expected_epochs = int(job.hyper_params.epochs)

    job.elapsed_ms = max(job.elapsed_ms, elapsed_ms)
    job.finished_at = now_iso()

    if best_pt.exists() and last_epoch is not None and last_epoch >= expected_epochs:
        weights_path = _job_weights_path(job)
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best_pt, weights_path)
        job.weights_path = str(weights_path)
        job.result_metrics = metrics
        job.status = "succeeded"
        job.progress = {"stage": "finished", "epoch": last_epoch, "epochs": expected_epochs}
        _append_reconcile_log(
            job,
            f"reconciled stale running job as succeeded from last_epoch={last_epoch}/{expected_epochs}",
        )
    else:
        job.status = "failed"
        progress = f"last_epoch={last_epoch}/{expected_epochs}" if last_epoch is not None else "no results.csv progress"
        job.error = (
            "Training job was interrupted before completion. "
            "The FastAPI process no longer owns a live trainer thread; "
            f"{progress}. Submit a new job to resume training."
        )
        job.error_message = job.error
        checkpoint = run_dir / "weights" / "last.pt"
        job.progress = {
            "stage": "failed",
            "epoch": last_epoch or 0,
            "current_epoch": last_epoch or 0,
            "epochs": expected_epochs,
            "resume_available": checkpoint.is_file(),
        }
        if metrics:
            job.result_metrics = metrics
        _append_reconcile_log(job, f"reconciled stale running job as failed: {job.error}")

    training_job_store.upsert(job)
    return job


def reconcile_running_jobs() -> list[TrainingJob]:
    # Queued tasks can also become terminal before the worker's initial
    # ``running`` write (for example, import/configuration errors).
    jobs = training_job_store.list(lambda item: item.status in {"pending", "running"})
    return [reconcile_job(job) for job in jobs]


# 【中文】提交训练任务 —— 训练入口的最后一道防线。
# 注意三道校验都放在**这里**而不是 API 层：
# 因为 Celery worker、Harness、Benchmark 都可能调用本函数，
# 校验放在唯一入口才能保证"不管谁调都拦得住"。
# 若只放在 API 层，绕过 HTTP 直接调用就能把盲测集送进训练。
def submit_job(
    req: SubmitTrainingRequest,
    runner: Callable[[TrainingJob, Callable[[TrainingJob], None]], Any] | None = None,
    *,
    queue_prevalidated: bool = False,
) -> TrainingJob:
    dv = dataset_version_store.get(req.dataset_id)
    if dv is None:
        raise ValueError(f"dataset_version not found: {req.dataset_id}")
    if dv.sample_count == 0:
        raise ValueError(f"dataset has 0 samples: {req.dataset_id}")
    if dv.purpose == "holdout":
        raise ValueError(
            f"locked holdout dataset cannot be used for training: {req.dataset_id}; "
            "select a separate training DatasetVersion"
        )

    hyper_params = req.hyper_params or TrainingHyperParams()
    allowed_weights = set(
        load_training_decision_space().parameters["base_weights"].values
    )
    if hyper_params.base_weights not in allowed_weights:
        raise ValueError(
            "base_weights is not in the approved YOLO allowlist: "
            f"{hyper_params.base_weights}"
        )
    initial_weights_path: str | None = None
    if req.initial_weights_path:
        managed_initial = _managed_training_path(req.initial_weights_path)
        if managed_initial is None:
            raise ValueError("initial_weights_path must be a managed training artifact")
        if not managed_initial.is_file() or managed_initial.suffix.lower() != ".pt":
            raise ValueError(f"initial weights artifact is unavailable: {managed_initial}")
        initial_weights_path = str(managed_initial)
    if req.task is not None and req.task != dv.task:
        raise ValueError(
            f"training task must match dataset task: request={req.task}, dataset={dv.task}"
        )
    task = dv.task
    model_name = req.model_name or f"{Path(hyper_params.base_weights).stem}_{task}"
    if runner is None:
        trainer_runner.validate_training_device(hyper_params.device)

    job_id = f"job_{task}_{now_compact()}_{uuid.uuid4().hex[:8]}"
    job = TrainingJob(
        job_id=job_id,
        dataset_id=req.dataset_id,
        task=task,
        model_name=model_name,
        hyper_params=hyper_params,
        initial_weights_path=initial_weights_path,
        parent_experiment_id=req.parent_experiment_id,
        notes=req.notes,
        # The log location is a deterministic property of the job, not a
        # training result. Persist it before publishing to Celery so API
        # snapshots and recovery paths never lose the log identity.
        log_path=str(_job_log_path(job_id)),
        progress={"stage": "pending", "epoch": 0, "epochs": hyper_params.epochs},
    )
    _persist(job)

    if runner is not None:
        runner(job, _persist)
        return job

    if not queue_prevalidated and not training_queue_available():
        job.status = "failed"
        job.error = (
            "Persistent trainer queue is unavailable. Real YOLO training is not started in a "
            "FastAPI background thread because it would be interrupted by an API restart. "
            "Start Redis and a Celery worker consuming the trainer queue, then submit a new job."
        )
        job.error_message = job.error
        job.finished_at = now_iso()
        job.progress = {"stage": "failed", "epoch": 0, "epochs": job.hyper_params.epochs}
        _persist(job)
        raise RuntimeError(job.error)

    # Persist queue ownership before dispatch so API polling cannot reconcile a
    # worker-owned job as a lost local thread during the enqueue/startup race.
    # The task id must also be persisted *before* publish: a fast worker can
    # otherwise finish and write ``succeeded`` before this process performs its
    # post-dispatch write, which used to regress the row back to ``pending``.
    task_id = _new_training_task_id()
    job.execution_backend = "celery"
    job.celery_task_id = task_id
    job.progress = {**job.progress, "stage": "queued", "execution_backend": "celery"}
    _persist(job)
    try:
        async_result = dispatch_training_task(job.job_id, task_id=task_id)
        returned_task_id = getattr(async_result, "id", task_id)
        if returned_task_id != task_id:
            raise RuntimeError(
                f"Celery returned an unexpected task id: expected={task_id}, actual={returned_task_id}"
            )
    except Exception as exc:
        job.status = "failed"
        job.error = f"{exc.__class__.__name__}: {exc}"
        job.error_message = job.error
        job.finished_at = now_iso()
        job.progress = {"stage": "failed", "epoch": 0, "epochs": job.hyper_params.epochs}
        _persist(job)
        raise RuntimeError(f"failed to enqueue training task: {exc}") from exc

    return job


# 【中文】取消任务。两路并行的取消，因为执行可能落在任意一侧：
#   1) Celery 侧：revoke(task_id, terminate=True, SIGTERM) 直接终止进程
#   2) 分布式执行侧：cancel_distributed_execution 置取消标记
# 为什么需要第 2 条：Celery revoke 只能终止"已经在跑的 worker"，
# 若任务还在 outbox 排队、或已被 claim 但尚未拉起，revoke 打不到它。
# 取消标记由执行体主动检查（取消栅栏），保证任何阶段都能停下来。
# 另外 succeeded/failed 是终态，直接原样返回——终态不可回退。
def cancel_job(job_id: str, *, reason: str = "cancelled by operator") -> TrainingJob:
    job = training_job_store.get(job_id)
    if job is None:
        raise ValueError(f"training_job not found: {job_id}")
    if job.status in {"succeeded", "failed"}:
        return job
    if job.celery_task_id:
        try:
            from backend.app.tasks.celery_app import celery_app

            celery_app.control.revoke(job.celery_task_id, terminate=True, signal="SIGTERM")
        except Exception:  # noqa: BLE001
            _LOGGER.warning(
                "failed to revoke celery task %s for job %s", job.celery_task_id, job_id, exc_info=True
            )
    from backend.app.services.distributed import cancel_distributed_execution

    cancel_distributed_execution(
        aggregate_type="training_job",
        aggregate_id=job_id,
        operation="train_yolo",
        reason=reason,
    )
    job.status = "cancelled"
    job.error = reason
    job.error_message = reason
    job.finished_at = now_iso()
    job.progress = {**job.progress, "stage": "cancelled"}
    _persist(job)

    # Cancellation is terminal for the owning Agent round as well as the GPU
    # job. Persist that fact synchronously so a stopped worker is not required
    # to reconcile the Run/Campaign and benchmark reset/operations do not see
    # a permanently submitted ghost run.
    from backend.app.services.experiments.experiment_service import sync_campaign_state
    from backend.app.stores import experiment_store, training_agent_run_store

    run = next(
        iter(training_agent_run_store.list(lambda item: item.job_id == job_id)),
        None,
    )
    if run is not None and run.status not in {"completed", "failed"}:
        run.status = "failed"
        run.error = f"Training cancelled: {reason}"
        run.updated_at = now_iso()
        training_agent_run_store.upsert(run)
        experiment = experiment_store.get(run.experiment_id) if run.experiment_id else None
        if experiment is not None and experiment.status not in {"succeeded", "failed", "rejected"}:
            experiment.status = "failed"
            experiment.decision = "stop"
            experiment.stop_reason = reason
            experiment.evidence = {
                **experiment.evidence,
                "cancelled": True,
                "cancellation_reason": reason,
            }
            experiment.updated_at = now_iso()
            experiment_store.upsert(experiment)
            sync_campaign_state(experiment.campaign_id)
    return job


# 【中文】断点恢复：从 last.pt 续跑，而不是从头重训。
# 三道前置检查缺一不可：
#   1) 只有 failed / cancelled 的任务可恢复（succeeded 的没必要，running 的会冲突）
#   2) 必须存在 last.pt 检查点——没有就明确报错，
#      而不是"假装恢复"实际从零开始（那样会静默浪费几小时 GPU）
#   3) 训练队列必须可用，否则恢复后没人执行，任务又卡死
# 恢复轮数取 max(已记录 epoch, results.csv 实际完成轮数)，
# 用两个来源取大值，防止进度记录落后于实际训练进度导致重复训练。
def resume_job(job_id: str) -> TrainingJob:
    job = training_job_store.get(job_id)
    if job is None:
        raise ValueError(f"training_job not found: {job_id}")
    if job.status not in {"failed", "cancelled"}:
        raise ValueError(f"only failed or cancelled jobs can be resumed; got status={job.status}")
    checkpoint = _job_run_dir(job) / "weights" / "last.pt"
    if not checkpoint.exists():
        raise ValueError(f"resume checkpoint not found: {checkpoint}")
    if not training_queue_available():
        raise RuntimeError("Persistent trainer queue is unavailable; start the Celery trainer worker before resuming")

    checkpoint_metrics, completed_epochs = trainer_runner._extract_metrics_from_results_csv(  # noqa: SLF001
        _job_run_dir(job) / "results.csv"
    )
    if checkpoint_metrics:
        job.result_metrics = checkpoint_metrics
    resume_epoch = max(
        int(job.progress.get("epoch", 0) or 0),
        completed_epochs or 0,
    )
    task_id = _new_training_task_id()
    job.status = "pending"
    job.error = None
    job.error_message = None
    job.finished_at = None
    job.execution_backend = "celery"
    job.celery_task_id = task_id
    job.progress = {
        **job.progress,
        "stage": "queued_resume",
        "epoch": resume_epoch,
        "current_epoch": resume_epoch,
        "resume_from": str(checkpoint.resolve()),
        "execution_backend": "celery",
        "resume_available": True,
    }
    _append_reconcile_log(job, f"queued resume from {checkpoint.resolve()}")
    _persist(job)
    try:
        async_result = dispatch_training_task(job.job_id, task_id=task_id)
        returned_task_id = getattr(async_result, "id", task_id)
        if returned_task_id != task_id:
            raise RuntimeError(
                f"Celery returned an unexpected task id: expected={task_id}, actual={returned_task_id}"
            )
    except Exception as exc:
        job.status = "failed"
        job.error = f"failed to enqueue resume: {exc.__class__.__name__}: {exc}"
        job.error_message = job.error
        job.finished_at = now_iso()
        job.progress = {
            **job.progress,
            "stage": "failed",
            "resume_available": checkpoint.is_file(),
        }
        _persist(job)
        raise RuntimeError(job.error) from exc
    return job


def _trigger_model_eval_if_requested(base_version_id: str | None, candidate_version_id: str, job: TrainingJob) -> None:
    if not base_version_id:
        return
    try:
        from backend.app.services.agents.model_eval_agent import run_model_eval_agent

        report = run_model_eval_agent(base_version_id, candidate_version_id)
        job.notes = f"{job.notes}\nmodel_eval_report_id={report.report_id}".strip()
    except Exception as exc:
        job.notes = f"{job.notes}\nmodel_eval_trigger_failed={exc.__class__.__name__}: {exc}".strip()
    finally:
        training_job_store.upsert(job)


def promote_job(
    job_id: str,
    stage: str = "staging",
    *,
    base_version_id: str | None = None,
) -> ModelVersion:
    if stage == "production":
        raise ValueError(
            "production transition requires an allowed model-eval report; "
            "register the job in staging, run the release gate, then apply that report"
        )
    if stage not in {"dev", "staging"}:
        raise ValueError("a training artifact can only be registered as dev or staging")
    job = training_job_store.get(job_id)
    if job is None:
        raise ValueError(f"training_job not found: {job_id}")
    job = reconcile_job(job)
    if job.status != "succeeded":
        raise ValueError(f"only succeeded jobs can be promoted; got status={job.status}")
    if job.promoted_version_id:
        existing = model_version_store.get(job.promoted_version_id)
        if existing is not None:
            _trigger_model_eval_if_requested(base_version_id, existing.version_id, job)
            return existing

    dv = dataset_version_store.get(job.dataset_id)
    dataset_size = dv.sample_count if dv else 0

    version_id = f"v_{job.task}_{now_compact()}_{uuid.uuid4().hex[:8]}"
    version = ModelVersion(
        version_id=version_id,
        model_name=job.model_name,
        task=job.task,  # type: ignore[arg-type]
        stage=stage,  # type: ignore[arg-type]
        training_config=TrainingConfig(
            dataset_version=job.dataset_id,
            dataset_size=dataset_size,
            augmentation=[],
            lr=job.hyper_params.lr0,
            epoch=job.hyper_params.epochs,
            notes=(
                f"weights_path={job.weights_path} "
                f"artifact_uri={job.artifact_uri} "
                f"metrics_path={job.metrics_path} "
                f"job_id={job.job_id}"
            ),
        ),
        description=job.notes or f"trained on {job.dataset_id} via job {job.job_id}",
    )
    model_version_store.upsert(version)

    job.promoted_version_id = version_id
    training_job_store.upsert(job)
    _trigger_model_eval_if_requested(base_version_id, version_id, job)
    return version


def tail_log(job_id: str, max_lines: int = 200) -> list[str]:
    job = training_job_store.get(job_id)
    if job is None:
        return []
    job = reconcile_job(job)
    # Jobs created by older releases can have a null log_path even though the
    # worker wrote the deterministic log file. Repair that record on read.
    if not job.log_path:
        fallback = _job_log_path(job)
        if not fallback.is_file():
            return []
        job.log_path = str(fallback)
        training_job_store.upsert(job)
    p = _managed_training_path(job.log_path)
    if p is None or not p.exists():
        return []
    # Training logs can grow for days. Read only the requested tail instead of
    # materialising the entire file on every polling request.
    with p.open("r", encoding="utf-8", errors="replace") as stream:
        return list(deque((line.rstrip("\r\n") for line in stream), maxlen=max_lines))
