from __future__ import annotations

from pathlib import Path

from backend.app.models.dataset import DatasetVersion
from backend.app.stores._base import JsonFileStore, shared_storage_root


class DatasetVersionStore(JsonFileStore[DatasetVersion]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "dataset_versions",
            DatasetVersion,
            id_attr="dataset_id",
        )

    def by_task(self, task: str) -> list[DatasetVersion]:
        return self.list(predicate=lambda v: v.task == task)

    def latest_for_task(self, task: str) -> DatasetVersion | None:
        candidates = sorted(self.by_task(task), key=lambda v: v.created_at, reverse=True)
        return candidates[0] if candidates else None


dataset_version_store = DatasetVersionStore()
