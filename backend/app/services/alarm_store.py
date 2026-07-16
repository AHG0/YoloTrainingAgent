import json
import threading
import uuid
from pathlib import Path

from backend.app.core.config import PROJECT_ROOT
from backend.app.models.alarm import Alarm


class AlarmStore:
    def __init__(self, data_path: Path, imported_path: Path | None = None) -> None:
        self.data_path = data_path
        self.imported_path = imported_path or data_path.with_name("imported_alarms.json")
        self._lock = threading.RLock()
        self.imported_alarms: dict[str, Alarm] = self._load_imported_alarms()

    def _load_imported_alarms(self) -> dict[str, Alarm]:
        if not self.imported_path.exists():
            return {}
        try:
            payload = json.loads(self.imported_path.read_text(encoding="utf-8"))
            items = [Alarm.model_validate(item) for item in payload]
            return {item.id: item for item in items}
        except (OSError, ValueError, json.JSONDecodeError):
            return {}

    def _persist_imported_alarms(self) -> None:
        self.imported_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.imported_path.with_name(f".{self.imported_path.stem}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(
                    [item.model_dump(mode="json") for item in self.imported_alarms.values()],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            temporary.replace(self.imported_path)
        finally:
            temporary.unlink(missing_ok=True)

    def list_alarms(self) -> list[Alarm]:
        alarms = self._load_sample_alarms()
        imported_ids = {alarm.id for alarm in alarms}

        with self._lock:
            for alarm_id, alarm in self.imported_alarms.items():
                if alarm_id not in imported_ids:
                    alarms.append(alarm)

        return alarms

    def _load_sample_alarms(self) -> list[Alarm]:
        if not self.data_path.exists():
            return []

        payload = json.loads(self.data_path.read_text(encoding="utf-8"))
        return [Alarm.model_validate(item) for item in payload]

    def get_alarm(self, alarm_id: str) -> Alarm | None:
        return next((alarm for alarm in self.list_alarms() if alarm.id == alarm_id), None)

    def import_alarm(self, alarm: Alarm) -> Alarm:
        with self._lock:
            self.imported_alarms[alarm.id] = alarm
            self._persist_imported_alarms()
        return alarm


alarm_store = AlarmStore(
    PROJECT_ROOT / "data" / "sample_alarms.json",
    PROJECT_ROOT / "data" / "imported_alarms.json",
)
