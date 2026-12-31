from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.app.core.time import now_iso
from backend.app.models.model_eval import (
    ErrorCase,
    EvalMetric,
    ModelEvalReport,
    ModelVersion,
)
from backend.app.services.agents import run_model_eval_agent
from backend.app.services.model_eval.eval_service import run_model_evaluation
from backend.app.stores import (
    dataset_version_store,
    error_case_store,
    eval_metric_store,
    model_eval_report_store,
    model_version_store,
)

router = APIRouter(prefix="/model-eval", tags=["model-eval"])


# ---------- Model Version CRUD ----------


@router.post("/versions", response_model=ModelVersion)
def upsert_version(payload: ModelVersion) -> ModelVersion:
    existing = model_version_store.get(payload.version_id)
    if payload.stage == "production" and (existing is None or existing.stage != "production"):
        raise HTTPException(
            status_code=400,
            detail="production stage is controlled by an allowed model-eval report",
        )
    return model_version_store.upsert(payload)


@router.get("/versions", response_model=list[ModelVersion])
def list_versions(task: str | None = None) -> list[ModelVersion]:
    if task:
        return model_version_store.by_task(task)
    return model_version_store.list()


@router.get("/versions/{version_id}", response_model=ModelVersion)
def get_version(version_id: str) -> ModelVersion:
    item = model_version_store.get(version_id)
    if item is None:
        raise HTTPException(status_code=404, detail="model version not found")
    return item


# ---------- Eval metrics ----------


@router.post("/metrics", response_model=EvalMetric)
def upsert_metric(payload: EvalMetric) -> EvalMetric:
    if model_version_store.get(payload.version_id) is None:
        raise HTTPException(status_code=400, detail=f"unknown version_id: {payload.version_id}")
    return eval_metric_store.upsert(payload)


@router.get("/metrics", response_model=list[EvalMetric])
def list_metrics(version_id: str | None = None) -> list[EvalMetric]:
    if version_id:
        return eval_metric_store.by_version(version_id)
    return eval_metric_store.list()


# ---------- Error cases ----------


@router.post("/errors", response_model=ErrorCase)
def upsert_error_case(payload: ErrorCase) -> ErrorCase:
    if model_version_store.get(payload.version_id) is None:
        raise HTTPException(status_code=400, detail=f"unknown version_id: {payload.version_id}")
    return error_case_store.upsert(payload)


@router.post("/errors/bulk", response_model=list[ErrorCase])
def upsert_error_cases(payload: list[ErrorCase]) -> list[ErrorCase]:
    unknown = sorted({item.version_id for item in payload if model_version_store.get(item.version_id) is None})
    if unknown:
        raise HTTPException(status_code=400, detail=f"unknown version_id: {', '.join(unknown)}")
    return error_case_store.upsert_many(payload)


@router.get("/errors", response_model=list[ErrorCase])
def list_error_cases(
    version_id: str | None = None,
    cluster_id: str | None = None,
    report_id: str | None = None,
) -> list[ErrorCase]:
    if report_id:
        return error_case_store.by_report(report_id)
    if version_id:
        return error_case_store.by_version(version_id)
    if cluster_id:
        return error_case_store.by_cluster(cluster_id)
    return error_case_store.list()


# ---------- Trigger model eval agent ----------


class ModelEvalRequest(BaseModel):
    base_version_id: str
    candidate_version_id: str
    report_id: str | None = None


class ModelEvalRunRequest(BaseModel):
    candidate_model_id: str
    base_model_id: str
    holdout_dataset_id: str
    critical_classes: list[str] | None = None
    report_id: str | None = None


@router.post("/runs", response_model=ModelEvalReport)
def create_eval_run(request: ModelEvalRunRequest) -> ModelEvalReport:
    try:
        return run_model_evaluation(
            candidate_model_id=request.candidate_model_id,
            base_model_id=request.base_model_id,
            holdout_dataset_id=request.holdout_dataset_id,
            critical_classes=request.critical_classes,
            report_id=request.report_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"model evaluation runtime is incomplete: {exc}; start FastAPI with the project virtual environment",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        detail = str(exc)
        raise HTTPException(status_code=404 if "not found" in detail else 400, detail=detail) from exc


@router.get("/reports/{report_id}", response_model=ModelEvalReport)
def get_report(report_id: str) -> ModelEvalReport:
    report = model_eval_report_store.get(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="eval report not found")
    return report


@router.get("/reports", response_model=list[ModelEvalReport])
def list_reports(limit: int = 20) -> list[ModelEvalReport]:
    bounded = max(1, min(limit, 200))
    return sorted(
        model_eval_report_store.list(),
        key=lambda item: item.created_at,
        reverse=True,
    )[:bounded]


@router.post("/reports/{report_id}/apply", response_model=ModelVersion)
def apply_allowed_report(report_id: str) -> ModelVersion:
    """Perform the only supported transition from staging to production."""
    report = model_eval_report_store.get(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="eval report not found")
    if report.deployment_decision != "allow":
        raise HTTPException(
            status_code=400,
            detail=f"release gate did not allow this candidate: {report.deployment_decision or 'unknown'}",
        )
    if report.audit.get("release_applied_at"):
        raise HTTPException(status_code=400, detail="this report has already been applied")
    holdout = dataset_version_store.get(report.holdout_dataset_id) if report.holdout_dataset_id else None
    if (
        holdout is None
        or holdout.evaluation_role != "release"
        or not holdout.blind
        or not holdout.is_holdout_locked
        or report.audit.get("holdout_blind") is not True
    ):
        raise HTTPException(
            status_code=400,
            detail="production promotion requires an allowed report evaluated on a blind release holdout",
        )
    candidate = model_version_store.get(report.candidate_version_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="candidate model version not found")
    if candidate.stage not in {"staging", "production"}:
        raise HTTPException(
            status_code=400,
            detail=f"candidate must be registered in staging before release; got {candidate.stage}",
        )

    archived: list[str] = []
    for item in model_version_store.by_task(candidate.task):
        if item.version_id != candidate.version_id and item.stage == "production":
            item.stage = "archived"
            model_version_store.upsert(item)
            archived.append(item.version_id)
    candidate.stage = "production"
    model_version_store.upsert(candidate)
    report.audit = {
        **report.audit,
        "release_applied_at": now_iso(),
        "released_version_id": candidate.version_id,
        "archived_production_version_ids": archived,
    }
    model_eval_report_store.upsert(report)
    return candidate


@router.post("/reports", response_model=ModelEvalReport)
def trigger_report(request: ModelEvalRequest) -> ModelEvalReport:
    try:
        return run_model_eval_agent(
            base_version_id=request.base_version_id,
            candidate_version_id=request.candidate_version_id,
            report_id=request.report_id,
        )
    except ValueError as exc:
        detail = str(exc)
        raise HTTPException(status_code=404 if "not found" in detail else 400, detail=detail) from exc
