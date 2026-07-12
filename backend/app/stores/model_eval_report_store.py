from __future__ import annotations

from pathlib import Path

from backend.app.models.model_eval import ModelEvalReport
from backend.app.stores._base import JsonFileStore, shared_storage_root


class ModelEvalReportStore(JsonFileStore[ModelEvalReport]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "model_eval_reports",
            ModelEvalReport,
            id_attr="report_id",
        )

    def by_candidate(self, candidate_version_id: str) -> list[ModelEvalReport]:
        return self.list(predicate=lambda r: r.candidate_version_id == candidate_version_id)


model_eval_report_store = ModelEvalReportStore()
