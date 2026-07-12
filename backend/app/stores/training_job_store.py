from __future__ import annotations

from pathlib import Path

from backend.app.models.training import TrainingJob
from backend.app.stores._base import JsonFileStore, shared_storage_root


class TrainingJobStore(JsonFileStore[TrainingJob]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "training_jobs",
            TrainingJob,
            id_attr="job_id",
        )

    def by_dataset(self, dataset_id: str) -> list[TrainingJob]:
        return self.list(predicate=lambda j: j.dataset_id == dataset_id)

    def latest(self, limit: int = 20) -> list[TrainingJob]:
        return sorted(self.list(), key=lambda j: j.created_at, reverse=True)[:limit]


training_job_store = TrainingJobStore()
