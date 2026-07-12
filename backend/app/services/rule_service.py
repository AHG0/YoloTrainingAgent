from pydantic import BaseModel

from backend.app.models.alarm import Alarm, Detection


DEFAULT_IMAGE_WIDTH = 640
DEFAULT_IMAGE_HEIGHT = 480
MIN_BBOX_AREA_RATIO = 0.002


class RuleCheckResult(BaseModel):
    name: str
    passed: bool
    severity: str
    message: str


def _check_confidence(detection: Detection) -> RuleCheckResult:
    confidence = detection.confidence

    if confidence >= 0.75:
        return RuleCheckResult(
            name="confidence_threshold",
            passed=True,
            severity="info",
            message=f"模型置信度 {confidence:.2f}，高于 0.75，检测结果可信度较高。",
        )

    if confidence >= 0.5:
        return RuleCheckResult(
            name="confidence_threshold",
            passed=False,
            severity="warning",
            message=f"模型置信度 {confidence:.2f}，处于 0.50-0.75 区间，需要结合连续帧和现场情况确认。",
        )

    return RuleCheckResult(
        name="confidence_threshold",
        passed=False,
        severity="critical",
        message=f"模型置信度 {confidence:.2f}，低于 0.50，误报风险较高。",
    )


def _check_bbox_area(detection: Detection) -> RuleCheckResult:
    x1, y1, x2, y2 = detection.bbox
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)
    image_area = DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT
    area_ratio = (width * height) / image_area

    if area_ratio < MIN_BBOX_AREA_RATIO:
        return RuleCheckResult(
            name="bbox_area",
            passed=False,
            severity="warning",
            message=f"检测框面积占比 {area_ratio:.4f}，低于 {MIN_BBOX_AREA_RATIO:.4f}，疑似小目标误报。",
        )

    return RuleCheckResult(
        name="bbox_area",
        passed=True,
        severity="info",
        message=f"检测框面积占比 {area_ratio:.4f}，高于最小面积阈值，暂不属于小目标误报。",
    )


def _check_alarm_type_context(alarm: Alarm) -> RuleCheckResult:
    context_messages = {
        "water_leak": "漏水告警需要重点确认地面反光、空调冷凝水、管道附近积水和连续帧水迹变化。",
        "sleep": "睡岗告警需要结合连续帧确认人员姿态、值守工位位置和短时低头等正常动作。",
        "fall": "跌倒告警需要确认人体姿态、遮挡情况、倒地持续时间和周边人员处置情况。",
        "person_detect": "人员检测告警需要结合真实验证集指标、图像级误报率、截断人体和小目标比例综合判断可靠性。",
    }

    message = context_messages.get(
        alarm.alarm_type,
        f"{alarm.alarm_type} 告警暂无专用上下文规则，需要结合模型置信度、检测框和现场信息人工确认。",
    )

    return RuleCheckResult(
        name="alarm_type_context",
        passed=True,
        severity="info",
        message=message,
    )


def check_alarm_rules(alarm: Alarm) -> list[RuleCheckResult]:
    results: list[RuleCheckResult] = []

    for detection in alarm.detections:
        results.append(_check_confidence(detection))
        results.append(_check_bbox_area(detection))

    results.append(_check_alarm_type_context(alarm))

    return results
