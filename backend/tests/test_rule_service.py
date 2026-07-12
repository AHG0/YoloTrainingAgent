from backend.app.models.alarm import Alarm, Detection
from backend.app.services.rule_service import check_alarm_rules


def make_alarm(
    alarm_type: str = "water_leak",
    confidence: float = 0.87,
    bbox: list[int] | None = None,
) -> Alarm:
    return Alarm(
        id="alarm_test",
        alarm_type=alarm_type,
        camera_area="A区机柜通道",
        timestamp="2026-05-11 10:30:00",
        image_url="/sample/alarm_test.jpg",
        detections=[
            Detection(
                label=alarm_type,
                confidence=confidence,
                bbox=bbox or [120, 240, 330, 410],
            )
        ],
    )


def test_confidence_rule_marks_high_confidence_as_passed() -> None:
    results = check_alarm_rules(make_alarm(confidence=0.87))

    confidence = next(item for item in results if item.name == "confidence_threshold")

    assert confidence.passed is True
    assert confidence.severity == "info"
    assert "0.87" in confidence.message


def test_confidence_rule_marks_low_confidence_as_critical() -> None:
    results = check_alarm_rules(make_alarm(confidence=0.42))

    confidence = next(item for item in results if item.name == "confidence_threshold")

    assert confidence.passed is False
    assert confidence.severity == "critical"
    assert "0.42" in confidence.message


def test_bbox_area_rule_flags_tiny_boxes() -> None:
    results = check_alarm_rules(make_alarm(bbox=[10, 10, 20, 20]))

    bbox_area = next(item for item in results if item.name == "bbox_area")

    assert bbox_area.passed is False
    assert bbox_area.severity == "warning"
    assert "小目标误报" in bbox_area.message


def test_alarm_type_context_rule_describes_water_leak_checks() -> None:
    results = check_alarm_rules(make_alarm(alarm_type="water_leak"))

    context = next(item for item in results if item.name == "alarm_type_context")

    assert context.passed is True
    assert context.severity == "info"
    assert "地面反光" in context.message
    assert "空调冷凝水" in context.message
