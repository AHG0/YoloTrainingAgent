from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.app.models.trace import AgentRun, AgentRunTrace, Artifact, ToolInvocation
from backend.app.stores import agent_run_store, artifact_store, tool_invocation_store

router = APIRouter(prefix="/trace", tags=["trace"])


@router.get("/runs", response_model=list[AgentRun])
def list_agent_runs(limit: int = Query(20, ge=1, le=200)) -> list[AgentRun]:
    return agent_run_store.latest(limit=limit)


@router.get("/runs/{run_id}", response_model=AgentRunTrace)
def get_agent_run_trace(run_id: str) -> AgentRunTrace:
    agent_run = agent_run_store.get(run_id)
    if agent_run is None:
        raise HTTPException(status_code=404, detail=f"agent run not found: {run_id}")
    return AgentRunTrace(
        agent_run=agent_run,
        tool_invocations=tool_invocation_store.by_run(run_id),
        artifacts=artifact_store.by_run(run_id),
    )


@router.get("/runs/{run_id}/tools", response_model=list[ToolInvocation])
def list_tool_invocations(run_id: str) -> list[ToolInvocation]:
    if agent_run_store.get(run_id) is None:
        raise HTTPException(status_code=404, detail=f"agent run not found: {run_id}")
    return tool_invocation_store.by_run(run_id)


@router.get("/runs/{run_id}/artifacts", response_model=list[Artifact])
def list_artifacts(run_id: str) -> list[Artifact]:
    if agent_run_store.get(run_id) is None:
        raise HTTPException(status_code=404, detail=f"agent run not found: {run_id}")
    return artifact_store.by_run(run_id)
