from __future__ import annotations

from pathlib import Path

from backend.app.models.autolabel import BatchRun
from backend.app.stores._base import JsonFileStore, shared_storage_root


class BatchRunStore(JsonFileStore[BatchRun]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "batch_runs",
            BatchRun,
            id_attr="batch_id",
        )

    def list_recent(self, limit: int = 20) -> list[BatchRun]:
        items = self.list()
        items.sort(key=lambda item: item.started_at, reverse=True)
        return items[:limit]


batch_run_store = BatchRunStore()
