from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from backend.app.services.model_eval.eval_runner import YoloEvalResult


Decision = Literal["allow", "reject", "needs_review"]


@dataclass
class GateResult:
    decision: Decision
    reasons: list[str] = field(default_factory=list)


def decide_deployment(
    *,
    base: YoloEvalResult,
    candidate: YoloEvalResult,
    base_false_negative_count: int,
    candidate_false_negative_count: int,
    critical_classes: list[str],
) -> GateResult:
    reasons: list[str] = []
    severe = False

    base_map = base.map50_95
    cand_map = candidate.map50_95
    if base_map is not None and cand_map is not None:
        delta = cand_map - base_map
        if delta < -0.01:
            reasons.append(f"mAP50-95 dropped by {abs(delta):.3f}, exceeding 0.010 gate")
            if delta < -0.03:
                severe = True

    for class_name in critical_classes:
        base_recall = (base.per_class.get(class_name) or {}).get("recall")
        cand_recall = (candidate.per_class.get(class_name) or {}).get("recall")
        if base_recall is None or cand_recall is None:
            continue
        delta = cand_recall - base_recall
        if delta < -0.02:
            reasons.append(
                f"Critical class {class_name} Recall dropped by {abs(delta):.3f}, exceeding 0.020 gate"
            )
            if delta < -0.05:
                severe = True

    fn_delta = candidate_false_negative_count - base_false_negative_count
    obvious_fn_threshold = max(3, int(base_false_negative_count * 0.2))
    severe_fn_threshold = max(5, int(base_false_negative_count * 0.5))
    if fn_delta > obvious_fn_threshold:
        reasons.append(
            f"false negative count increased by {fn_delta}, threshold={obvious_fn_threshold}"
        )
        if fn_delta > severe_fn_threshold:
            severe = True

    if not reasons:
        return GateResult(decision="allow", reasons=[])
    return GateResult(decision="reject" if severe else "needs_review", reasons=reasons)
