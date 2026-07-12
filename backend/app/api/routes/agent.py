from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

from backend.app.models.alarm import AgentAnalysisRequest, AgentAnalysisResponse
from backend.app.services.agent_service import agent_service
from backend.app.services.alarm_store import alarm_store

router = APIRouter(prefix="/agent", tags=["agent"])


class AgentBatchRequest(BaseModel):
    items: list[AgentAnalysisRequest] = Field(min_length=1, max_length=64)
    workers: int | None = Field(default=None, ge=1, le=32)


class AgentBatchResponse(BaseModel):
    results: list[AgentAnalysisResponse]


@router.post("/analyze", response_model=AgentAnalysisResponse)
def analyze_alarm(request: AgentAnalysisRequest) -> AgentAnalysisResponse:
    alarm = alarm_store.get_alarm(request.alarm_id)
    if alarm is None:
        raise HTTPException(status_code=404, detail="Alarm not found")

    return agent_service.analyze(alarm=alarm, question=request.question)


@router.post("/analyze/stream")
def stream_analyze_alarm(request: AgentAnalysisRequest) -> StreamingResponse:
    alarm = alarm_store.get_alarm(request.alarm_id)
    if alarm is None:
        raise HTTPException(status_code=404, detail="Alarm not found")

    return StreamingResponse(
        agent_service.stream_analyze(alarm=alarm, question=request.question),
        media_type="text/event-stream",
    )


@router.post("/analyze/batch", response_model=AgentBatchResponse)
def analyze_alarm_batch(request: AgentBatchRequest) -> AgentBatchResponse:
    pairs = []
    for item in request.items:
        alarm = alarm_store.get_alarm(item.alarm_id)
        if alarm is None:
            raise HTTPException(status_code=404, detail=f"Alarm not found: {item.alarm_id}")
        pairs.append((alarm, item.question))

    results = agent_service.analyze_batch(pairs, workers=request.workers)
    return AgentBatchResponse(results=results)
