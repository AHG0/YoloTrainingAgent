from __future__ import annotations

from pathlib import Path

from backend.app.models.model_eval import ErrorCase
from backend.app.stores._base import JsonFileStore, shared_storage_root


class ErrorCaseStore(JsonFileStore[ErrorCase]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "error_cases",
            ErrorCase,
            id_attr="case_id",
        )

    def by_version(self, version_id: str) -> list[ErrorCase]:
        return self.list(predicate=lambda c: c.version_id == version_id)

    def by_report(self, report_id: str) -> list[ErrorCase]:
        return self.list(predicate=lambda c: c.report_id == report_id)

    def by_cluster(self, cluster_id: str) -> list[ErrorCase]:
        return self.list(predicate=lambda c: c.cluster_id == cluster_id)


error_case_store = ErrorCaseStore()
