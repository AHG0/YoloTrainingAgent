from __future__ import annotations

from backend.app.models.alarm import Alarm
from backend.app.services.alarm_store import AlarmStore


def _alarm(alarm_id: str) -> Alarm:
    return Alarm(
        id=alarm_id,
        alarm_type="water_leak",
        camera_area="A1",
        timestamp="2026-07-12T00:00:00+00:00",
        image_url="/uploads/test.jpg",
        detections=[],
    )


def test_imported_alarm_survives_store_restart(tmp_path) -> None:
    sample_path = tmp_path / "sample.json"
    imported_path = tmp_path / "imported.json"
    sample_path.write_text("[]", encoding="utf-8")
    first = AlarmStore(sample_path, imported_path)
    first.import_alarm(_alarm("alarm_persisted"))

    second = AlarmStore(sample_path, imported_path)

    loaded = second.get_alarm("alarm_persisted")
    assert loaded is not None
    assert loaded.camera_area == "A1"
