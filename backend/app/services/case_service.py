import json
from pathlib import Path

from pydantic import BaseModel

from backend.app.core.config import PROJECT_ROOT
from backend.app.models.alarm import Alarm


class HistoricalCase(BaseModel):
    case_id: str
    alarm_type: str
    camera_area: str
    detection_label: str
    confidence: float
    rule_summary: str
    final_result: str
    root_cause: str
    resolution: str
    created_at: str


class SimilarCase(BaseModel):
    case: HistoricalCase
    score: float
    match_reason: str


class CaseService:
    def __init__(self, data_path: Path | None = None) -> None:
        self.data_path = data_path or PROJECT_ROOT / "data" / "historical_cases.json"
        self.cases = self._load_cases()

    def _load_cases(self) -> list[HistoricalCase]:
        if not self.data_path.exists():
            return []

        payload = json.loads(self.data_path.read_text(encoding="utf-8"))
        return [HistoricalCase.model_validate(item) for item in payload]

    def retrieve_similar_cases(self, alarm: Alarm, top_k: int = 3) -> list[SimilarCase]:
        scored_cases: list[SimilarCase] = []

        for case in self.cases:
            score, reasons = self._score_case(alarm, case)
            if score <= 0:
                continue

            scored_cases.append(
                SimilarCase(
                    case=case,
                    score=score,
                    match_reason="、".join(reasons),
                )
            )

        return sorted(scored_cases, key=lambda item: item.score, reverse=True)[:top_k]

    def _score_case(self, alarm: Alarm, case: HistoricalCase) -> tuple[float, list[str]]:
        score = 0.0
        reasons: list[str] = []
        primary_detection = alarm.detections[0] if alarm.detections else None

        if case.alarm_type == alarm.alarm_type:
            score += 0.5
            reasons.append("告警类型一致")

        if primary_detection and case.detection_label == primary_detection.label:
            score += 0.2
            reasons.append("检测类别一致")

        if case.camera_area == alarm.camera_area:
            score += 0.2
            reasons.append("摄像头区域一致")

        if primary_detection and abs(case.confidence - primary_detection.confidence) <= 0.15:
            score += 0.1
            reasons.append("置信度接近")

        return score, reasons


case_service = CaseService()
