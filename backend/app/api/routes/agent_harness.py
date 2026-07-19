from fastapi import APIRouter, HTTPException, Query

from backend.app.models.agent_harness import (
    CaptureHarnessCaseRequest,
    CaptureHarnessMatrixRequest,
    HarnessCase,
    HarnessExecution,
    HarnessSuiteResult,
    HarnessVersion,
    ReplayHarnessCaseRequest,
    ReplayHarnessSuiteRequest,
)
from backend.app.services.harness import (
    capture_harness_matrix,
    capture_historical_run,
    current_harness_version,
    reconcile_stale_harness_executions,
    replay_harness_case,
    run_harness_suite,
)
from backend.app.stores import harness_case_store, harness_execution_store

router = APIRouter(prefix="/agent-harness", tags=["agent-harness"])


@router.get("/version", response_model=HarnessVersion)
def get_harness_version() -> HarnessVersion:
    return current_harness_version()


@router.post("/cases/capture", response_model=HarnessCase)
def capture_case(payload: CaptureHarnessCaseRequest) -> HarnessCase:
    try:
        return capture_historical_run(
            payload.run_id,
            name=payload.name,
            case_type=payload.case_type,
            inject_tool_failure=payload.inject_tool_failure,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/cases/matrix", response_model=list[HarnessCase])
def capture_case_matrix(payload: CaptureHarnessMatrixRequest) -> list[HarnessCase]:
    try:
        return capture_harness_matrix(payload.run_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/cases", response_model=list[HarnessCase])
def list_cases(
    limit: int = Query(50, ge=1, le=200),
    active_only: bool = True,
) -> list[HarnessCase]:
    items = harness_case_store.latest(limit)
    return [item for item in items if item.active] if active_only else items


@router.get("/cases/{case_id}", response_model=HarnessCase)
def get_case(case_id: str) -> HarnessCase:
    item = harness_case_store.get(case_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"harness case not found: {case_id}")
    return item


@router.post("/cases/{case_id}/replay", response_model=HarnessExecution)
def replay_case(case_id: str, payload: ReplayHarnessCaseRequest) -> HarnessExecution:
    try:
        return replay_harness_case(
            case_id,
            candidate_run_id=payload.candidate_run_id,
            inject_tool_failure=payload.inject_tool_failure,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/executions", response_model=list[HarnessExecution])
def list_executions(limit: int = Query(50, ge=1, le=200)) -> list[HarnessExecution]:
    reconcile_stale_harness_executions()
    return harness_execution_store.latest(limit)


@router.get("/executions/{execution_id}", response_model=HarnessExecution)
def get_execution(execution_id: str) -> HarnessExecution:
    item = harness_execution_store.get(execution_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"harness execution not found: {execution_id}")
    return item


@router.post("/suites/replay", response_model=HarnessSuiteResult)
def replay_suite(payload: ReplayHarnessSuiteRequest) -> HarnessSuiteResult:
    try:
        return run_harness_suite(
            case_ids=payload.case_ids,
            active_only=payload.active_only,
            thresholds=payload.thresholds,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
