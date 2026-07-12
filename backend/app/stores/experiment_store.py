from __future__ import annotations

from pathlib import Path

from backend.app.models.experiment import ExperimentRecord
from backend.app.stores._base import JsonFileStore, shared_storage_root


class ExperimentStore(JsonFileStore[ExperimentRecord]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(directory or shared_storage_root() / "experiments", ExperimentRecord, "experiment_id")

    def latest(self, limit: int = 50) -> list[ExperimentRecord]:
        return sorted(self.list(), key=lambda item: item.created_at, reverse=True)[:limit]

    def by_task_and_lineage(self, task: str, lineage_root: str) -> list[ExperimentRecord]:
        return sorted(
            self.list(lambda item: item.task == task and item.dataset_lineage_root == lineage_root),
            key=lambda item: item.created_at,
        )


experiment_store = ExperimentStore()
