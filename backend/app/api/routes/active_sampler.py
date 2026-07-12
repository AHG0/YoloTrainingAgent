from __future__ import annotations

from fastapi import APIRouter, Query

from backend.app.models.active_sampler import ActiveSamplerRun
from backend.app.services.active_sampler.sampler_service import ActiveSamplerRequest, run_active_sampler
from backend.app.stores import active_sampler_run_store

router = APIRouter(prefix="/active-sampler", tags=["active-sampler"])


@router.post("/run", response_model=ActiveSamplerRun)
def run_sampler(request: ActiveSamplerRequest) -> ActiveSamplerRun:
    return run_active_sampler(request)


@router.get("/results", response_model=list[ActiveSamplerRun])
def list_results(limit: int = Query(20, ge=1, le=200)) -> list[ActiveSamplerRun]:
    return active_sampler_run_store.latest(limit=limit)
