# ─────────────────────────────────────────────────────────────────────────────
# 【模块定位】Celery 任务定义层（异步链路的入口）。
#
# 【队列分工（面试常问）】
#   agent.control ：LLM 规划、工具调用、实验编排。**不碰 CUDA。**
#                   拆出来的原因：GPU 训练要跑几小时，
#                   若控制面与训练共用队列，新来的规划请求会排队几小时。
#   trainer.gpu / evaluation.gpu ：串行独占显卡（--pool=solo），
#                   防止同一张卡被并行塞进两个训练导致 OOM。
#
# 【本文件的可测试性设计】
#   Celery 装饰器只做注册，真正的逻辑放在普通函数里
#   （如 execute_train_yolo_task、_execute_advance_training_campaign_task）。
#   这些函数不依赖 Redis，测试里可以直接调用——
#   否则每个用例都要起一个 broker，测试会又慢又脆。
#
# 【acks_late 带来的必答问题：重复投递】
#   开了 acks_late 后，worker 崩溃时任务会被重新投递（保证不丢），
#   代价是**同一任务可能执行多次**。本文件用四道防线应对：
#     1) 已完成的任务直接返回结果（幂等）
#     2) 陈旧投递拒绝（比对 celery_task_id）
#     3) 中断的任务从 last.pt 续跑，而不是重头再来
#     4) 分布式执行声明（ExecutionClaim）兜底
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.app.core.config import settings
from backend.app.services.trainer import trainer_runner, trainer_service
from backend.app.tasks.celery_app import celery_app


@celery_app.task(name="gdsagent.dispatch_outbox_task", queue=settings.agent_control_task_queue)
def dispatch_outbox_task() -> dict[str, int]:
    from backend.app.services.distributed import dispatch_outbox_once

    return dispatch_outbox_once(limit=100)


@celery_app.task(
    name="gdsagent.recover_orphaned_executions_task",
    queue=settings.agent_control_task_queue,
)
def recover_orphaned_executions_task() -> dict[str, int]:
    from backend.app.services.distributed import recover_orphaned_executions_once

    return recover_orphaned_executions_once(limit=100)


@celery_app.task(
    bind=True,
    name="gdsagent.advance_benchmark_task",
    queue=settings.agent_control_task_queue,
)
# 【中文】fenced_execution（栅栏执行）：分布式下"重复投递"的最后一道防线。
# 三元组 (claim_id, owner_id, fencing_token) 来自执行声明与租约：
#   - claim 保证同一个操作只被真正执行一次
#   - fencing_token 让"迟到的旧持有者"的写入被下游拒绝
# 用法上它是一个上下文管理器，包住真正的业务逻辑；
# 栅栏校验失败会直接抛错，业务代码一行都不会执行。
# 这层放在任务层而不是服务层，是因为"重复投递"是 Celery 带来的问题，
# 应该在离 Celery 最近的地方解决。
def advance_benchmark_task(
    self,
    benchmark_id: str,
    execution_claim_id: str | None = None,
    execution_owner_id: str | None = None,
    execution_fencing_token: int | None = None,
) -> dict[str, Any]:
    from backend.app.services.agents.training_agent import run_training_agent
    from backend.app.services.benchmarks import advance_benchmark
    from backend.app.services.distributed import fenced_execution

    def launch_from_worker(request):
        return run_training_agent(
            request,
            submitter=lambda submit_request: trainer_service.submit_job(
                submit_request, queue_prevalidated=True
            ),
        )

    with fenced_execution(execution_claim_id, execution_owner_id, execution_fencing_token):
        benchmark = advance_benchmark(benchmark_id, launcher=launch_from_worker)
        return benchmark.model_dump(mode="json")


def execute_training_agent_task(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Plan and submit one Agent run in the persistent worker process."""
    from backend.app.models.training_agent import TrainingAgentRequest
    from backend.app.services.agents.event_stream import AgentEventBroker
    from backend.app.services.agents.training_agent import run_training_agent
    from backend.app.stores import training_agent_run_store

    request = TrainingAgentRequest.model_validate(payload)
    broker = AgentEventBroker()

    def publish(event: str, data: dict[str, Any]) -> None:
        try:
            broker.publish(run_id, event, data)
        except Exception:
            # The canonical run remains in MySQL. Losing the optional live
            # stream must not turn a valid planning/submission into a failure.
            return

    try:
        run = run_training_agent(
            request,
            run_id=run_id,
            on_event=publish,
            submitter=lambda submit_request: trainer_service.submit_job(
                submit_request,
                queue_prevalidated=True,
            ),
        )
        publish("result", run.model_dump(mode="json"))
        return run.model_dump(mode="json")
    except Exception as exc:
        message = f"{exc.__class__.__name__}: {exc}"
        run = training_agent_run_store.get(run_id)
        if run is not None and run.status == "planning":
            run.status = "failed"
            run.error = message
            training_agent_run_store.upsert(run)
        publish("error", {"detail": message})
        raise
    finally:
        publish("end", {"run_id": run_id})


@celery_app.task(
    bind=True,
    name="gdsagent.run_training_agent_task",
    queue=settings.agent_control_task_queue,
)
def run_training_agent_task(
    self,
    run_id: str,
    payload: dict[str, Any],
    execution_claim_id: str | None = None,
    execution_owner_id: str | None = None,
    execution_fencing_token: int | None = None,
) -> dict[str, Any]:
    from backend.app.services.distributed import fenced_execution

    with fenced_execution(execution_claim_id, execution_owner_id, execution_fencing_token):
        return execute_training_agent_task(run_id, payload)


def execute_resume_training_agent_task(run_id: str) -> dict[str, Any]:
    """Execute phase for a human-approved frozen plan in the control worker."""
    from backend.app.core.time import now_iso
    from backend.app.services.agents.event_stream import AgentEventBroker
    from backend.app.services.agents.training_agent import resume_training_agent_execution
    from backend.app.stores import training_agent_run_store

    broker = AgentEventBroker()

    def publish(event: str, data: dict[str, Any]) -> None:
        try:
            broker.publish(run_id, event, data)
        except Exception:
            return

    try:
        run = resume_training_agent_execution(
            run_id,
            on_event=publish,
            submitter=lambda submit_request: trainer_service.submit_job(
                submit_request,
                queue_prevalidated=True,
            ),
        )
        publish("result", run.model_dump(mode="json"))
        return run.model_dump(mode="json")
    except Exception as exc:
        message = f"{exc.__class__.__name__}: {exc}"
        run = training_agent_run_store.get(run_id)
        if run is not None and run.status == "executing":
            run.status = "failed"
            run.error = message
            run.updated_at = now_iso()
            training_agent_run_store.upsert(run)
        publish("error", {"detail": message})
        raise
    finally:
        publish("end", {"run_id": run_id})


@celery_app.task(
    bind=True,
    name="gdsagent.resume_training_agent_task",
    queue=settings.agent_control_task_queue,
)
def resume_training_agent_task(
    self,
    run_id: str,
    execution_claim_id: str | None = None,
    execution_owner_id: str | None = None,
    execution_fencing_token: int | None = None,
) -> dict[str, Any]:
    from backend.app.services.distributed import fenced_execution

    with fenced_execution(execution_claim_id, execution_owner_id, execution_fencing_token):
        return execute_resume_training_agent_task(run_id)


# 【中文】单个训练任务的执行体（worker 进程内）。
# 刻意写成不依赖 Redis 的普通函数，便于直接单测。
# 四道防线，全部针对"任务被重复投递"这一现实：
#   1) **已完成即幂等返回**：状态 succeeded 且权重文件真实存在、指标齐全时，
#      直接返回上次结果。判据里要求 is_file() 是真检查——
#      只看状态字不够，文件可能被清理过。
#      不这么做的话，一次重复投递 = 白烧几小时 GPU + 双倍预算。
#   2) **陈旧投递拒绝**：celery_task_id 与 job 记录的不一致就抛错。
#      场景：operator 重新派发了一个新任务，旧的那次迟到投递不能抢着跑。
#   3) **断点续跑**：worker 崩溃后任务重投，若 last.pt 存在则接着跑，
#      而不是从头开始（见下方 resuming_after_worker_loss）。
#   4) **非 pending/running 状态直接拒绝**：终态任务不许被"顺手"重跑，
#      必须走显式的 resume 流程（那会创建新任务，行为可追溯）。
def execute_train_yolo_task(job_id: str, celery_task_id: str | None = None) -> dict[str, Any]:
    """Run one training job inside a worker process.

    This helper keeps the worker path testable without requiring Redis.
    """
    job = trainer_service.training_job_store.get(job_id)
    if job is None:
        raise ValueError(f"training_job not found: {job_id}")

    # ``acks_late`` intentionally allows redelivery after worker loss.  A
    # completed task must therefore be idempotent, while an interrupted task
    # should continue from Ultralytics' last checkpoint instead of restarting
    # the campaign and spending the budget twice.
    if (
        job.status == "succeeded"
        and job.weights_path
        and Path(job.weights_path).is_file()
        and job.result_metrics
    ):
        return {
            "job_id": job.job_id,
            "status": job.status,
            "log_path": job.log_path,
            "artifact_uri": job.artifact_uri,
            "weights_path": job.weights_path,
            "metrics_path": job.metrics_path,
            "progress": job.progress,
            "result_metrics": job.result_metrics,
            "elapsed_ms": job.elapsed_ms,
            "error_message": None,
        }

    if job.status not in {"pending", "running"}:
        raise RuntimeError(
            f"training job {job_id} is {job.status}; an explicit resume must create a new task"
        )
    if (
        celery_task_id
        and job.celery_task_id
        and celery_task_id != job.celery_task_id
    ):
        raise RuntimeError(
            "stale Celery delivery rejected: "
            f"job={job_id}, expected_task_id={job.celery_task_id}, "
            f"received_task_id={celery_task_id}"
        )

    if job.status == "running" and not job.progress.get("resume_from"):
        checkpoint = trainer_service._job_run_dir(job) / "weights" / "last.pt"
        if checkpoint.is_file():
            job.progress = {
                **job.progress,
                "stage": "resuming_after_worker_loss",
                "resume_from": str(checkpoint.resolve()),
            }
            trainer_service.training_job_store.upsert(job)

    if celery_task_id:
        job.celery_task_id = celery_task_id
        trainer_service.training_job_store.upsert(job)

    def persist_with_terminal_fence(updated_job: Any) -> None:
        persisted = trainer_service.training_job_store.get(job_id)
        if persisted is not None and persisted.status == "cancelled":
            # The API/control plane owns cancellation. A late batch callback or
            # final worker result must never resurrect the job as running or
            # succeeded. Raising also asks Ultralytics to stop at the next
            # callback instead of continuing to consume GPU budget.
            updated_job.status = "cancelled"
            updated_job.error = persisted.error
            updated_job.error_message = persisted.error_message
            updated_job.finished_at = persisted.finished_at
            updated_job.progress = {**updated_job.progress, "stage": "cancelled"}
            raise trainer_runner.TrainingCancelled(
                persisted.error_message or persisted.error or "training job cancelled"
            )
        trainer_service.training_job_store.upsert(updated_job)

    result = trainer_runner.run_training_job(job, persist_with_terminal_fence)
    if result.status == "failed":
        raise RuntimeError(result.error_message or result.error or f"training job failed: {job_id}")
    return {
        "job_id": result.job_id,
        "status": result.status,
        "log_path": result.log_path,
        "artifact_uri": result.artifact_uri,
        "weights_path": result.weights_path,
        "metrics_path": result.metrics_path,
        "progress": result.progress,
        "result_metrics": result.result_metrics,
        "elapsed_ms": result.elapsed_ms,
        "error_message": result.error_message or result.error,
    }


def _job_belongs_to_training_agent(job_id: str) -> bool:
    job = trainer_service.training_job_store.get(job_id)
    return bool(job is not None and "training_agent_run=" in (job.notes or ""))


def _enqueue_campaign_advance(job_id: str) -> None:
    """Ask the agent control plane to converge the campaign after a training job.

    Only jobs submitted by an agent run carry ``training_agent_run=<run_id>``
    in their notes. Manual trainer jobs have no TrainingAgentRun, so enqueueing
    an advance for them only produces pointless retries and a failed Celery task.
    """
    if not _job_belongs_to_training_agent(job_id):
        return
    from backend.app.services.distributed import (
        distributed_execution_enabled,
        enqueue_distributed_task,
    )

    try:
        if distributed_execution_enabled():
            enqueue_distributed_task(
                aggregate_type="training_job",
                aggregate_id=job_id,
                operation="advance_campaign",
                task_name="gdsagent.advance_training_campaign_task",
                queue=settings.agent_control_task_queue,
                args=[job_id],
            )
        else:
            advance_training_campaign_task.delay(job_id)
    except Exception as exc:
        job = trainer_service.training_job_store.get(job_id)
        if job is not None:
            job.notes = (
                f"{job.notes}\ncampaign_advance_enqueue_failed={exc.__class__.__name__}: {exc}"
            ).strip()
            trainer_service.training_job_store.upsert(job)


def _run_train_yolo_task(job_id: str, celery_task_id: str | None) -> dict[str, Any]:
    try:
        return execute_train_yolo_task(job_id, celery_task_id=celery_task_id)
    finally:
        # Failed and cancelled jobs are terminal too: advancing persists the
        # run/experiment failure immediately instead of waiting for an API poll,
        # and is a no-op while the job is still non-terminal.
        _enqueue_campaign_advance(job_id)


@celery_app.task(bind=True, name="gdsagent.train_yolo_task", queue=settings.trainer_task_queue)
def train_yolo_task(
    self,
    job_id: str,
    execution_claim_id: str | None = None,
    execution_owner_id: str | None = None,
    execution_fencing_token: int | None = None,
) -> dict[str, Any]:
    from backend.app.services.distributed import fenced_execution

    with fenced_execution(execution_claim_id, execution_owner_id, execution_fencing_token):
        return _run_train_yolo_task(job_id, self.request.id)


# 【中文】Campaign 推进任务。注释里那句英文值得单独讲清楚，是个真实踩坑：
#   "当前任务本身就证明了消费 trainer 队列的 worker 是活的，
#    不要再主动探测队列可用性。"
# 原因：solo worker 在规划下一轮时**无法响应 Celery inspect**
# （单进程阻塞），此时探测会得到"队列不可用"的假阴性，
# 进而把一次正常的推进误判为失败。
# 所以这里直接信任"我正被消费 = 队列活着"，
# 真正的可用性判断交给下面的 Redis 派发——派发成功才是硬证据。
# 另外 run 尚未可见时用 self.retry(countdown=2, max_retries=5) 重试：
# 训练刚提交、Run 记录还没落库是常见的时序竞态，重试比直接失败合理。
def _mark_campaign_advance_failed(run_id: str, exc: Exception) -> None:
    """Persist a deterministic campaign-advance failure on run and experiment.

    Policy/dataset/artifact ValueErrors are raised before holdout evaluation
    starts. Without recording them, the run stays ``submitted`` with a queued
    evaluation flag; refresh never re-enqueues because the task id is already
    recorded, so the run would be stuck forever instead of exposing a retryable
    failure.
    """
    from backend.app.core.time import now_iso
    from backend.app.models.training_agent import ToolCallRecord
    from backend.app.services.agents import conversation_memory
    from backend.app.stores import experiment_store, training_agent_run_store

    message = f"campaign advance failed: {exc.__class__.__name__}: {exc}"
    run = training_agent_run_store.get(run_id)
    if run is None or run.status in {"completed", "failed", "rejected"}:
        return
    experiment = experiment_store.get(run.experiment_id) if run.experiment_id else None
    if experiment is not None and experiment.evidence.get("holdout_evaluation_status") == "succeeded":
        return
    if experiment is not None:
        experiment.status = "failed"
        experiment.decision = "stop"
        experiment.stop_reason = message
        experiment.evidence = {
            **experiment.evidence,
            "holdout_evaluation_status": "failed",
            "holdout_evaluation_error": message,
        }
        experiment.updated_at = now_iso()
        experiment_store.upsert(experiment)
    run.status = "failed"
    run.error = message
    run.updated_at = now_iso()
    run.tool_calls.append(ToolCallRecord(
        tool="evaluate_locked_holdout",
        outcome="failed",
        summary=message,
    ))
    training_agent_run_store.upsert(run)
    conversation_memory.record_run_memory(run)


def _execute_advance_training_campaign_task(self, job_id: str) -> dict[str, Any]:
    from backend.app.services.agents.training_agent import (
        advance_training_campaign,
        run_training_agent,
    )
    from backend.app.stores import training_agent_run_store

    run = next(
        (item for item in training_agent_run_store.list(lambda candidate: candidate.job_id == job_id)),
        None,
    )
    if run is None:
        job = trainer_service.training_job_store.get(job_id)
        if job is not None and "training_agent_run=" not in (job.notes or ""):
            return {
                "run_id": None,
                "status": job.status,
                "experiment_id": None,
                "error": None,
                "skipped": "training job is not owned by a training agent run",
            }
        raise self.retry(exc=RuntimeError(f"training agent run not yet visible for job {job_id}"), countdown=2, max_retries=5)
    # The current task proves that a worker consuming the trainer queue is
    # alive. A solo worker cannot answer Celery inspect while it is planning
    # the next round, so probing it here causes a false queue-unavailable
    # failure. Redis dispatch below remains the definitive availability check.
    def launch_from_worker(request):
        return run_training_agent(
            request,
            submitter=lambda submit_request: trainer_service.submit_job(
                submit_request,
                queue_prevalidated=True,
            ),
        )

    try:
        advanced = advance_training_campaign(run.run_id, launcher=launch_from_worker)
    except ValueError as exc:
        _mark_campaign_advance_failed(run.run_id, exc)
        raise
    if advanced.request.benchmark_id:
        from backend.app.services.benchmarks import advance_benchmark_for_run

        advance_benchmark_for_run(advanced, launcher=launch_from_worker)
    return {
        "run_id": advanced.run_id,
        "status": advanced.status,
        "experiment_id": advanced.experiment_id,
        "error": advanced.error,
    }


@celery_app.task(
    bind=True,
    name="gdsagent.advance_training_campaign_task",
    queue=settings.agent_control_task_queue,
)
def advance_training_campaign_task(
    self,
    job_id: str,
    execution_claim_id: str | None = None,
    execution_owner_id: str | None = None,
    execution_fencing_token: int | None = None,
) -> dict[str, Any]:
    from backend.app.services.distributed import fenced_execution

    with fenced_execution(execution_claim_id, execution_owner_id, execution_fencing_token):
        return _execute_advance_training_campaign_task(self, job_id)


@celery_app.task(
    bind=True,
    name="gdsagent.evaluate_benchmark_release_task",
    queue=settings.evaluation_task_queue,
)
def evaluate_benchmark_release_task(self, benchmark_id: str) -> dict[str, Any]:
    """Run the post-selection blind holdout exactly outside the API process."""
    from backend.app.services.benchmarks.benchmark_service import (
        evaluate_benchmark_release,
        fail_release_evaluation,
    )

    try:
        benchmark = evaluate_benchmark_release(
            benchmark_id,
            task_id=str(getattr(self.request, "id", "") or "") or None,
        )
    except Exception as exc:
        message = f"{exc.__class__.__name__}: {exc}"
        fail_release_evaluation(
            benchmark_id,
            message,
            task_id=str(getattr(self.request, "id", "") or "") or None,
        )
        raise
    return {
        "benchmark_id": benchmark.benchmark_id,
        "status": benchmark.status,
        "release_evaluation_status": benchmark.summary.get("release_evaluation_status"),
        "release_evaluation": benchmark.summary.get("release_evaluation"),
    }
