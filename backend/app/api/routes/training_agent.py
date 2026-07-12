"""Autonomous YOLO training agent routes."""
import json
import queue
import threading

from fastapi import APIRouter, HTTPException, Query
from starlette.responses import StreamingResponse

from backend.app.models.training_agent import TrainingAgentRequest, TrainingAgentRun
from backend.app.models.experiment import ExperimentRecord
from backend.app.services.experiments import best_baseline
from backend.app.services.agents.training_agent import refresh_training_agent_run, run_training_agent
from backend.app.services.agents.training_decision_space import load_training_decision_space
from backend.app.stores import experiment_store, training_agent_run_store


router = APIRouter(prefix="/training-agent", tags=["training-agent"])


@router.get("/decision-space")
def get_training_decision_space() -> dict:
    """Expose the versioned base decision space for UI and audit tooling."""
    return load_training_decision_space().model_dump(mode="json")


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/runs", response_model=TrainingAgentRun)
def create_training_agent_run(payload: TrainingAgentRequest) -> TrainingAgentRun:
    run = run_training_agent(payload)
    if run.status == "failed":
        raise HTTPException(status_code=400, detail=run.model_dump(mode="json"))
    return run


@router.post("/runs/stream")
def stream_training_agent_run(payload: TrainingAgentRequest) -> StreamingResponse:
    events: queue.Queue[tuple[str, dict] | None] = queue.Queue()

    def emit(event: str, data: dict) -> None:
        events.put((event, data))

    def worker() -> None:
        try:
            run = run_training_agent(payload, on_event=emit)
            events.put(("result", run.model_dump(mode="json")))
        except Exception as exc:  # pragma: no cover - final isolation boundary
            events.put(("error", {"detail": f"{exc.__class__.__name__}: {exc}"}))
        finally:
            events.put(None)

    threading.Thread(target=worker, name="training-agent-stream", daemon=True).start()

    def generate():
        yield _sse("connected", {"status": "planning"})
        while True:
            item = events.get()
            if item is None:
                break
            event, data = item
            yield _sse(event, data)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/runs", response_model=list[TrainingAgentRun])
def list_training_agent_runs(limit: int = Query(20, ge=1, le=200)) -> list[TrainingAgentRun]:
    return training_agent_run_store.latest(limit=limit)


@router.get("/experiments", response_model=list[ExperimentRecord])
def list_experiments(
    task: str | None = None,
    dataset_lineage_root: str | None = None,
    limit: int = Query(50, ge=1, le=500),
) -> list[ExperimentRecord]:
    items = experiment_store.latest(limit=500)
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
        raise HTTPException(status_code=404, detail=str(exc))
