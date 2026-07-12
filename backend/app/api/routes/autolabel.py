from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.app.models.autolabel import (
    AutoLabelSample,
    BatchRun,
    ManifestRow,
    ReviewRecord,
)
from backend.app.services.agents.external_autolabel_tool import (
    ExternalAutolabelRequest,
    ExternalAutolabelResult,
    run_external_autolabel,
    sync_external_autolabel_runs,
)
from backend.app.services.agents import run_autolabel_agent
from backend.app.stores import (
    autolabel_sample_store,
    batch_run_store,
    review_store,
)

router = APIRouter(prefix="/autolabel", tags=["autolabel"])


class AutolabelRunRequest(BaseModel):
    manifest: list[ManifestRow] = Field(min_length=1, max_length=512)
    batch_id: str | None = None
    dry_run: bool | None = None


@router.post("/run", response_model=BatchRun)
def trigger_autolabel(request: AutolabelRunRequest) -> BatchRun:
    return run_autolabel_agent(
        manifest=request.manifest,
        batch_id=request.batch_id,
        dry_run=request.dry_run,
    )


@router.post("/external/run", response_model=ExternalAutolabelResult)
def trigger_external_autolabel(request: ExternalAutolabelRequest) -> ExternalAutolabelResult:
    try:
        return run_external_autolabel(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/batches", response_model=list[BatchRun])
def list_batches(limit: int = Query(100, ge=1, le=1000)) -> list[BatchRun]:
    sync_external_autolabel_runs()
    return batch_run_store.list_recent(limit=limit)


@router.get("/batches/{batch_id}", response_model=BatchRun)
def get_batch(batch_id: str) -> BatchRun:
    sync_external_autolabel_runs()
    item = batch_run_store.get(batch_id)
    if item is None:
        raise HTTPException(status_code=404, detail="batch not found")
    return item


class OpenBatchArtifactRequest(BaseModel):
    artifact_key: str = "image_sequence"


@router.post("/batches/{batch_id}/open-artifact")
def open_batch_artifact(batch_id: str, request: OpenBatchArtifactRequest) -> dict[str, str]:
    sync_external_autolabel_runs()
    item = batch_run_store.get(batch_id)
    if item is None:
        raise HTTPException(status_code=404, detail="batch not found")
    path_value = item.artifact_paths.get(request.artifact_key)
    if not path_value:
        raise HTTPException(status_code=404, detail=f"artifact not found: {request.artifact_key}")

    target = Path(path_value)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"path not found: {target}")
    open_target = target if target.is_dir() else target.parent
    subprocess.Popen(["explorer", str(open_target)], shell=False)
    return {"opened_path": str(open_target)}


@router.get("/samples", response_model=list[AutoLabelSample])
def list_samples(limit: int = Query(100, ge=1, le=1000)) -> list[AutoLabelSample]:
    return autolabel_sample_store.list()[:limit]


@router.get("/samples/{sample_id}", response_model=AutoLabelSample)
def get_sample(sample_id: str) -> AutoLabelSample:
    item = autolabel_sample_store.get(sample_id)
    if item is None:
        raise HTTPException(status_code=404, detail="sample not found")
    return item


@router.get("/reviews", response_model=list[ReviewRecord])
def list_reviews(
    status: Literal["pending", "approved", "rejected", "amended", "all"] = "pending",
    batch_id: str | None = None,
) -> list[ReviewRecord]:
    if batch_id:
        records = review_store.by_batch(batch_id)
    elif status == "all":
        records = review_store.list()
    else:
        records = review_store.list(predicate=lambda r: r.status == status)
    return records


class ReviewDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected", "amended"]
    reviewer: str
    note: str | None = None


@router.post("/reviews/{review_id}/decide", response_model=ReviewRecord)
def decide_review(review_id: str, request: ReviewDecisionRequest) -> ReviewRecord:
    record = review_store.get(review_id)
    if record is None:
        raise HTTPException(status_code=404, detail="review not found")
    from datetime import datetime, timezone

    record.status = request.decision
    record.reviewer = request.reviewer
    record.note = request.note
    record.decided_at = datetime.now(timezone.utc).isoformat()
    return review_store.upsert(record)
