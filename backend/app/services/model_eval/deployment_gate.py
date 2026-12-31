from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from backend.app.services.model_eval.eval_runner import YoloEvalResult

Decision = Literal["allow", "reject", "needs_review"]

DEFAULT_MIN_MAP50_95 = 0.05
DEFAULT_MAX_RELATIVE_MAP_DROP = 0.20
DEFAULT_SEVERE_RELATIVE_MAP_DROP = 0.40


@dataclass
class GateResult:
    decision: Decision
    reasons: list[str] = field(default_factory=list)


def candidate_wins(base_map50_95: float | None, candidate_map50_95: float | None) -> bool:
    """主指标必须严格提升；这是所有发布路径统一的胜负口径。"""
    return (
        base_map50_95 is not None
        and candidate_map50_95 is not None
        and candidate_map50_95 > base_map50_95
    )


def decide_deployment(
    *,
    base: YoloEvalResult,
    candidate: YoloEvalResult,
    base_false_negative_count: int,
    candidate_false_negative_count: int,
    critical_classes: list[str],
    min_map50_95: float = DEFAULT_MIN_MAP50_95,
    max_relative_drop: float = DEFAULT_MAX_RELATIVE_MAP_DROP,
    severe_relative_drop: float = DEFAULT_SEVERE_RELATIVE_MAP_DROP,
) -> GateResult:
    reasons: list[str] = []
    severe = False

    base_map = base.map50_95
    cand_map = candidate.map50_95
    if cand_map is None:
        reasons.append("candidate mAP50-95 is missing; cannot verify release quality")
        severe = True
    elif cand_map < min_map50_95:
        reasons.append(
            f"candidate mAP50-95={cand_map:.4f} is below the minimum release threshold {min_map50_95:.4f}"
        )
        severe = True

    if base_map is not None and cand_map is not None:
        delta = cand_map - base_map
        if delta < -0.01:
            reasons.append(f"mAP50-95 dropped by {abs(delta):.3f}, exceeding 0.010 gate")
            if delta < -0.03:
                severe = True
        if delta < 0 and base_map > 0:
            relative_drop = (base_map - cand_map) / base_map
            if relative_drop > max_relative_drop:
                reasons.append(
                    f"mAP50-95 dropped by {relative_drop:.1%}, exceeding {max_relative_drop:.0%} relative gate"
                )
                if relative_drop > severe_relative_drop:
                    severe = True
        if -0.01 <= delta <= 0:
            reasons.append("candidate did not improve mAP50-95 over the base version")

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
