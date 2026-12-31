"""Autonomous YOLO training agent routes."""
import json
import logging
import time
import uuid

from fastapi import APIRouter, HTTPException, Query
from starlette.responses import StreamingResponse

from backend.app.core.config import settings
from backend.app.core.time import now_iso
from backend.app.models.benchmark import BenchmarkRequest, BenchmarkRun
from backend.app.models.experiment import CampaignState, ExperimentRecord
from backend.app.models.training_agent import (
    TrainingAgentApprovalDecision,
    TrainingAgentRequest,
    TrainingAgentRun,
    TrainingAgentThread,
    TrainingAgentThreadDetail,
)
from backend.app.services.agents import conversation_memory
from backend.app.services.agents.event_stream import AgentEventBroker
from backend.app.services.agents.training_agent import (
    decide_training_agent_approval,
    refresh_training_agent_run,
    retry_training_evaluation,
)
from backend.app.services.agents.training_decision_space import load_training_decision_space
from backend.app.services.benchmarks import create_benchmark
from backend.app.services.benchmarks.benchmark_service import (
    fail_release_evaluation,
    queue_release_evaluation,
)
from backend.app.services.experiments import best_baseline
from backend.app.stores import (
    benchmark_store,
    campaign_state_store,
    experiment_store,
    training_agent_run_store,
)

_LOGGER = logging.getLogger("gdsagent.api.training_agent")

router = APIRouter(prefix="/training-agent", tags=["training-agent"])


@router.get("/decision-space")
def get_training_decision_space() -> dict:
    """Expose the versioned base decision space for UI and audit tooling."""
    return load_training_decision_space().model_dump(mode="json")


@router.post("/benchmarks", response_model=BenchmarkRun)
def create_training_benchmark(payload: BenchmarkRequest) -> BenchmarkRun:
    try:
        return create_benchmark(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/benchmarks", response_model=list[BenchmarkRun])
def list_training_benchmarks(limit: int = Query(50, ge=1, le=200)) -> list[BenchmarkRun]:
    return benchmark_store.latest(limit)


@router.get("/benchmarks/{benchmark_id}", response_model=BenchmarkRun)
def get_training_benchmark(benchmark_id: str) -> BenchmarkRun:
    item = benchmark_store.get(benchmark_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"benchmark not found: {benchmark_id}")
    return item


@router.post("/benchmarks/{benchmark_id}/advance", response_model=BenchmarkRun)
def advance_training_benchmark(benchmark_id: str) -> BenchmarkRun:
    try:
        benchmark = benchmark_store.get(benchmark_id)
        if benchmark is None:
            raise ValueError(f"benchmark not found: {benchmark_id}")
        active = [
            item for item in benchmark.trials if item.status in {"submitted", "running"}
        ]
        pending = [item for item in benchmark.trials if item.status == "pending"]
        if active or not pending:
            return benchmark
        from backend.app.services.distributed import enqueue_distributed_task

        trial = pending[0]
        task_id, _ = enqueue_distributed_task(
            aggregate_type="benchmark_run",
            aggregate_id=benchmark_id,
            operation=f"advance_{trial.trial_id}",
            task_name="gdsagent.advance_benchmark_task",
            queue=settings.agent_control_task_queue,
            args=[benchmark_id],
        )
        benchmark.status = "running"
        benchmark.summary = {**benchmark.summary, "advance_task_id": task_id}
        benchmark.updated_at = now_iso()
        return benchmark_store.upsert(benchmark)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/benchmarks/{benchmark_id}/release-evaluate", response_model=BenchmarkRun)
def evaluate_training_benchmark_release(benchmark_id: str) -> BenchmarkRun:
    """Queue the statistically eligible winner for one blind release evaluation."""
    from backend.app.services.trainer.trainer_service import training_queue_available

    existing = benchmark_store.get(benchmark_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"benchmark not found: {benchmark_id}")
    if existing.summary.get("release_evaluation_status") in {
        "queued",
        "running",
        "succeeded",
        "rejected",
    }:
        return existing
    if not training_queue_available():
        raise HTTPException(status_code=503, detail="trainer queue is unavailable for release evaluation")
    task_id = f"benchmark-release-{uuid.uuid4().hex}"
    try:
        benchmark = queue_release_evaluation(benchmark_id, task_id=task_id)
        if benchmark.summary.get("release_evaluation_task_id") != task_id:
            return benchmark
        from backend.app.tasks.training_tasks import evaluate_benchmark_release_task

        evaluate_benchmark_release_task.apply_async(
            args=[benchmark_id],
            task_id=task_id,
        )
        return benchmark
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        try:
            fail_release_evaluation(
                benchmark_id,
                f"failed to enqueue release evaluation: {exc}",
                task_id=task_id,
            )
        except Exception:  # noqa: BLE001
            _LOGGER.warning(
                "failed to persist release-evaluation failure for benchmark %s", benchmark_id, exc_info=True
            )
        raise HTTPException(status_code=503, detail=f"failed to enqueue release evaluation: {exc}") from exc


@router.get("/campaigns", response_model=list[CampaignState])
def list_campaign_states(limit: int = Query(50, ge=1, le=200)) -> list[CampaignState]:
    return campaign_state_store.latest(limit)


@router.get("/campaigns/{campaign_id}", response_model=CampaignState)
def get_campaign_state(campaign_id: str) -> CampaignState:
    item = campaign_state_store.get(campaign_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"campaign not found: {campaign_id}")
    return item


def _sse(event: str, payload: dict, *, event_id: int | None = None) -> str:
    prefix = f"id: {event_id}\n" if event_id is not None else ""
    return f"{prefix}event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _run_event_generator(run_id: str, *, initial_cursor: int = 0, announce: bool = False):
    broker = AgentEventBroker()
    cursor = max(0, initial_cursor)
    if announce:
        yield _sse(
            "connected",
            {"status": "planning", "run_id": run_id, "cursor": cursor},
            event_id=cursor,
        )
    last_heartbeat = time.monotonic()
    last_store_poll = 0.0
    while True:
        start_cursor = cursor
        try:
            items, cursor = broker.read(run_id, cursor)
        except Exception as exc:
            current = training_agent_run_store.get(run_id)
            if current is not None and current.status != "planning":
                yield _sse("result", current.model_dump(mode="json"), event_id=cursor)
                break
            yield _sse(
                "warning",
                {"detail": f"event stream temporarily unavailable: {exc}"},
                event_id=cursor,
            )
            time.sleep(1)
            continue
        should_end = False
        for offset, item in enumerate(items):
            event = str(item["event"])
            event_cursor = int(item.get("_cursor") or start_cursor + offset + 1)
            if event == "end":
                should_end = True
                continue
            yield _sse(event, item.get("data") or {}, event_id=event_cursor)
        if should_end:
            break
        if time.monotonic() - last_store_poll >= 1:
            current = training_agent_run_store.get(run_id)
            if current is not None and current.status != "planning":
                yield _sse("result", current.model_dump(mode="json"), event_id=cursor)
                break
            last_store_poll = time.monotonic()
        if time.monotonic() - last_heartbeat >= 15:
            yield _sse("heartbeat", {"run_id": run_id, "cursor": cursor}, event_id=cursor)
            last_heartbeat = time.monotonic()
        time.sleep(0.2)


def _enqueue_training_agent_run(payload: TrainingAgentRequest) -> TrainingAgentRun:
    from backend.app.services.distributed import (
        distributed_execution_enabled,
        enqueue_distributed_task,
        stable_task_id,
    )
    from backend.app.tasks.training_tasks import run_training_agent_task

    run_id = f"train_agent_{uuid.uuid4().hex[:12]}"
    task_id = stable_task_id("plan", run_id)
    resolved_thread_id = payload.thread_id or payload.campaign_id
    if payload.thread_id != resolved_thread_id:
        payload = payload.model_copy(update={"thread_id": resolved_thread_id})
    run = TrainingAgentRun(
        run_id=run_id,
        status="planning",
        request=payload,
        planning_task_id=task_id,
    )
    training_agent_run_store.upsert(run)
    conversation_memory.record_run_memory(run)
    try:
        if distributed_execution_enabled():
            enqueue_distributed_task(
                aggregate_type="training_agent_run",
                aggregate_id=run_id,
                operation="plan",
                task_name="gdsagent.run_training_agent_task",
                queue=settings.agent_control_task_queue,
                args=[run_id, payload.model_dump(mode="json")],
                task_id=task_id,
            )
        else:
            run_training_agent_task.apply_async(
                args=[run_id, payload.model_dump(mode="json")],
                task_id=task_id,
            )
    except Exception as exc:
        run.status = "failed"
        run.error = f"failed to enqueue persistent Agent planning: {exc.__class__.__name__}: {exc}"
        run.updated_at = now_iso()
        training_agent_run_store.upsert(run)
        conversation_memory.record_run_memory(run)
        raise RuntimeError(run.error) from exc
    return run


@router.post("/runs", response_model=TrainingAgentRun)
def create_training_agent_run(payload: TrainingAgentRequest) -> TrainingAgentRun:
    # All externally submitted runs use the durable control queue. Keeping a
    # synchronous planning path here allowed API restarts to interrupt direct
    # clients even though the streaming endpoint was persistent.
    try:
        return _enqueue_training_agent_run(payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/runs/{run_id}/approval", response_model=TrainingAgentRun)
def decide_training_agent_run_approval(
    run_id: str,
    payload: TrainingAgentApprovalDecision,
) -> TrainingAgentRun:
    """Human decision at the plan→execute gate for a staged agent run."""
    if training_agent_run_store.get(run_id) is None:
        raise HTTPException(status_code=404, detail=f"training agent run not found: {run_id}")
    try:
        return decide_training_agent_approval(
            run_id,
            decision=payload.decision,
            note=payload.note,
            decided_by=payload.decided_by,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/runs/{run_id}/retry-evaluation", response_model=TrainingAgentRun)
def retry_agent_evaluation(run_id: str) -> TrainingAgentRun:
    try:
        return retry_training_evaluation(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/runs/stream")
def stream_training_agent_run(payload: TrainingAgentRequest) -> StreamingResponse:
    try:
        run = _enqueue_training_agent_run(payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return StreamingResponse(
        _run_event_generator(run.run_id, announce=True),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/runs/{run_id}/events")
def reconnect_training_agent_events(
    run_id: str,
    cursor: int = Query(0, ge=0),
) -> StreamingResponse:
    if training_agent_run_store.get(run_id) is None:
        raise HTTPException(status_code=404, detail=f"training agent run not found: {run_id}")
    return StreamingResponse(
        _run_event_generator(run_id, initial_cursor=cursor, announce=True),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/runs", response_model=list[TrainingAgentRun])
def list_training_agent_runs(limit: int = Query(20, ge=1, le=200)) -> list[TrainingAgentRun]:
    items = training_agent_run_store.latest(limit=limit)
    return [
        refresh_training_agent_run(item.run_id)
        if item.status in {"planning", "executing"}
        else item
        for item in items
    ]


@router.get("/threads", response_model=list[TrainingAgentThread])
def list_training_agent_threads(limit: int = Query(50, ge=1, le=200)) -> list[TrainingAgentThread]:
    return conversation_memory.list_threads(limit)


@router.get("/threads/{thread_id}", response_model=TrainingAgentThreadDetail)
def get_training_agent_thread(thread_id: str) -> TrainingAgentThreadDetail:
    detail = conversation_memory.get_thread_detail(thread_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"training agent thread not found: {thread_id}")
    return detail


@router.delete("/threads/{thread_id}", status_code=204)
def delete_training_agent_thread(thread_id: str) -> None:
    try:
        deleted = conversation_memory.delete_thread(thread_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail="该会话仍有进行中的 Agent 运行，请等待完成或取消后再删除",
        ) from exc
    if deleted is None:
        raise HTTPException(status_code=404, detail=f"training agent thread not found: {thread_id}")


@router.get("/experiments", response_model=list[ExperimentRecord])
def list_experiments(
    task: str | None = None,
    dataset_lineage_root: str | None = None,
    limit: int = Query(50, ge=1, le=500),
) -> list[ExperimentRecord]:
    items = sorted(experiment_store.list(), key=lambda item: item.created_at, reverse=True)
    if task:
        items = [item for item in items if item.task == task]
    if dataset_lineage_root:
        items = [item for item in items if item.dataset_lineage_root == dataset_lineage_root]
    return items[:limit]


@router.get("/experiments/best", response_model=ExperimentRecord | None)
def get_best_experiment(task: str, dataset_lineage_root: str, metric: str = "map50_95") -> ExperimentRecord | None:
    return best_baseline(task, dataset_lineage_root, metric)


@router.get("/experiments/{experiment_id}", response_model=ExperimentRecord)
def get_experiment(experiment_id: str) -> ExperimentRecord:
    item = experiment_store.get(experiment_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"experiment not found: {experiment_id}")
    return item


@router.get("/runs/{run_id}", response_model=TrainingAgentRun)
def get_training_agent_run(run_id: str, refresh: bool = True) -> TrainingAgentRun:
    try:
        if refresh:
            return refresh_training_agent_run(run_id)
        run = training_agent_run_store.get(run_id)
        if run is None:
            raise ValueError(f"training agent run not found: {run_id}")
        return run
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
