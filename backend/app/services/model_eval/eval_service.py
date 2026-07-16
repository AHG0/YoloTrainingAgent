from __future__ import annotations

import uuid

from backend.app.models.model_eval import (
    DeploymentSuggestion,
    EvalMetric,
    ModelEvalReport,
    VersionComparison,
)
from backend.app.services.model_eval.deployment_gate import decide_deployment
from backend.app.services.model_eval.error_extractor import extract_error_cases
from backend.app.services.model_eval.eval_runner import YoloEvalResult, YoloEvaluationRunner
from backend.app.stores import dataset_version_store, error_case_store, eval_metric_store, model_version_store
from backend.app.stores.model_eval_report_store import model_eval_report_store


def _new_report_id() -> str:
    return f"eval_{uuid.uuid4().hex[:12]}"


def _metric_delta(candidate: float | None, base: float | None) -> float:
    if candidate is None or base is None:
        return 0.0
    return round(float(candidate) - float(base), 6)


def _to_metric(eval_id: str, version_id: str, dataset_id: str, result: YoloEvalResult) -> EvalMetric:
    f1 = None
    if result.precision is not None and result.recall is not None:
        denominator = float(result.precision) + float(result.recall)
        f1 = 2 * float(result.precision) * float(result.recall) / denominator if denominator else 0.0
    return EvalMetric(
        eval_id=eval_id,
        version_id=version_id,
        dataset_id=dataset_id,
        map50=result.map50,
        map50_95=result.map50_95,
        precision=result.precision,
        recall=result.recall,
        f1=f1,
        extra={"per_class": result.per_class, "raw": result.raw},
    )


def run_model_evaluation(
    *,
    candidate_model_id: str,
    base_model_id: str,
    holdout_dataset_id: str,
    critical_classes: list[str] | None = None,
    runner: YoloEvaluationRunner | None = None,
    report_id: str | None = None,
) -> ModelEvalReport:
    if candidate_model_id == base_model_id:
        raise ValueError("candidate and base model must be different versions")
    candidate = model_version_store.get(candidate_model_id)
    if candidate is None:
        raise ValueError(f"candidate model not found: {candidate_model_id}")
    base = model_version_store.get(base_model_id)
    if base is None:
        raise ValueError(f"base model not found: {base_model_id}")
    holdout = dataset_version_store.get(holdout_dataset_id)
    if holdout is None:
        raise ValueError(f"holdout dataset not found: {holdout_dataset_id}")
    if not holdout.is_holdout_locked or holdout.purpose != "holdout":
        raise ValueError(f"dataset is not a locked holdout-only version: {holdout_dataset_id}")
    if candidate.task != base.task or candidate.task != holdout.task:
        raise ValueError(
            f"task mismatch: candidate={candidate.task}, base={base.task}, holdout={holdout.task}"
        )

    report_id = report_id or _new_report_id()
    runner = runner or YoloEvaluationRunner()
    base_result = runner.evaluate(base, holdout)
    candidate_result = runner.evaluate(candidate, holdout)

    base_cases = extract_error_cases(
        report_id=f"{report_id}_base",
        version_id=base.version_id,
        task=holdout.task,
        result=base_result,
    )
    candidate_cases = extract_error_cases(
        report_id=report_id,
        version_id=candidate.version_id,
        task=holdout.task,
        result=candidate_result,
    )
    false_negative_count = sum(1 for case in candidate_cases if case.error_type == "false_negative")
    base_false_negative_count = sum(1 for case in base_cases if case.error_type == "false_negative")

    gate = decide_deployment(
        base=base_result,
        candidate=candidate_result,
        base_false_negative_count=base_false_negative_count,
        candidate_false_negative_count=false_negative_count,
        critical_classes=critical_classes or holdout.classes,
    )

    candidate_metric = _to_metric(
        f"{report_id}_candidate",
        candidate.version_id,
        holdout.dataset_id,
        candidate_result,
    )
    base_metric = _to_metric(
        f"{report_id}_base",
        base.version_id,
        holdout.dataset_id,
        base_result,
    )
    eval_metric_store.upsert(base_metric)
    eval_metric_store.upsert(candidate_metric)
    error_case_store.upsert_many(candidate_cases)

    deltas = {
        "map50_delta": _metric_delta(candidate_result.map50, base_result.map50),
        "map50_95_delta": _metric_delta(candidate_result.map50_95, base_result.map50_95),
        "precision_delta": _metric_delta(candidate_result.precision, base_result.precision),
        "recall_delta": _metric_delta(candidate_result.recall, base_result.recall),
        "false_negative_delta": float(false_negative_count - base_false_negative_count),
    }
    comparison = VersionComparison(
        base_version_id=base.version_id,
        candidate_version_id=candidate.version_id,
        metric_deltas=deltas,
        candidate_wins=gate.decision == "allow",
        rationale="; ".join(gate.reasons) if gate.reasons else "All deployment gates passed.",
    )
    suggestion_decision = {
        "allow": "promote",
        "needs_review": "hold",
        "reject": "rollback",
    }[gate.decision]
    deployment = DeploymentSuggestion(
        target_version_id=candidate.version_id,
        decision=suggestion_decision,  # type: ignore[arg-type]
        rationale=comparison.rationale,
        next_actions=_next_actions(gate.decision, gate.reasons),
    )
    report = ModelEvalReport(
        report_id=report_id,
        base_version_id=base.version_id,
        candidate_version_id=candidate.version_id,
        holdout_dataset_id=holdout.dataset_id,
        summary=_summary(gate.decision, deltas, len(candidate_cases)),
        version_comparison=comparison,
        deployment_suggestion=deployment,
        candidate_metric=candidate_metric,
        base_metric=base_metric,
        error_case_ids=[case.case_id for case in candidate_cases],
        deployment_decision=gate.decision,
        gate_reasons=gate.reasons,
        audit={
            "runner": runner.__class__.__name__,
            "critical_classes": critical_classes or holdout.classes,
            "candidate_error_count": len(candidate_cases),
            "candidate_false_negative_count": false_negative_count,
            "base_false_negative_count": base_false_negative_count,
        },
    )
    model_eval_report_store.upsert(report)
    return report


def _summary(decision: str, deltas: dict[str, float], error_count: int) -> str:
    return (
        f"deployment_decision={decision}; "
        f"mAP50-95 delta={deltas['map50_95_delta']:+.3f}; "
        f"Recall delta={deltas['recall_delta']:+.3f}; "
        f"candidate error cases={error_count}"
    )


def _next_actions(decision: str, reasons: list[str]) -> list[str]:
    if decision == "allow":
        return ["Register candidate as releasable after standard approval."]
    if decision == "needs_review":
        return ["Review gate risk reasons.", "Inspect false negative cases.", "Run targeted holdout replay."]
    return ["Reject promotion.", "Inspect regression cases.", "Add failed clusters to next labeling batch."] + reasons[:2]
