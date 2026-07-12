from __future__ import annotations

from backend.app.models.model_eval import ErrorCase
from backend.app.services.model_eval.eval_runner import DetectionBox, YoloEvalResult


def iou_xyxy(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def extract_error_cases(
    *,
    report_id: str,
    version_id: str,
    task: str,
    result: YoloEvalResult,
    iou_threshold: float = 0.5,
) -> list[ErrorCase]:
    cases: list[ErrorCase] = []
    matched_pred_ids: set[int] = set()
    matched_gt_ids: set[int] = set()

    predictions = sorted(
        enumerate(result.predictions),
        key=lambda item: item[1].confidence if item[1].confidence is not None else 0.0,
        reverse=True,
    )
    ground_truths = list(enumerate(result.ground_truths))

    for pred_idx, pred in predictions:
        best_gt: tuple[int, DetectionBox, float] | None = None
        for gt_idx, gt in ground_truths:
            if gt_idx in matched_gt_ids:
                continue
            if pred.sample_id != gt.sample_id or pred.class_name != gt.class_name:
                continue
            overlap = iou_xyxy(pred.bbox, gt.bbox)
            if overlap >= iou_threshold and (best_gt is None or overlap > best_gt[2]):
                best_gt = (gt_idx, gt, overlap)
        if best_gt is not None:
            matched_pred_ids.add(pred_idx)
            matched_gt_ids.add(best_gt[0])

    for pred_idx, pred in enumerate(result.predictions):
        if pred_idx in matched_pred_ids:
            continue
        cases.append(
            ErrorCase(
                case_id=f"{report_id}_fp_{len(cases) + 1:04d}",
                report_id=report_id,
                version_id=version_id,
                sample_id=pred.sample_id,
                alarm_type=task,
                camera_area=pred.sample_id,
                error_type="false_positive",
                predicted_label=pred.class_name,
                predicted_confidence=pred.confidence,
                image_url=pred.image_path,
                bbox=[int(round(v)) for v in pred.bbox],
                tags=["model_eval", "holdout"],
            )
        )

    for gt_idx, gt in enumerate(result.ground_truths):
        if gt_idx in matched_gt_ids:
            continue
        cases.append(
            ErrorCase(
                case_id=f"{report_id}_fn_{len(cases) + 1:04d}",
                report_id=report_id,
                version_id=version_id,
                sample_id=gt.sample_id,
                alarm_type=task,
                camera_area=gt.sample_id,
                error_type="false_negative",
                ground_truth_label=gt.class_name,
                image_url=gt.image_path,
                bbox=[int(round(v)) for v in gt.bbox],
                tags=["model_eval", "holdout"],
            )
        )
    return cases
