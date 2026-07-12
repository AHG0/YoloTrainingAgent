from __future__ import annotations

from pathlib import Path

from backend.app.models.autolabel import ReviewRecord
from backend.app.stores._base import JsonFileStore, shared_storage_root


class ReviewStore(JsonFileStore[ReviewRecord]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "review_queue",
            ReviewRecord,
            id_attr="review_id",
        )

    def pending(self) -> list[ReviewRecord]:
        return self.list(predicate=lambda r: r.status == "pending")

    def by_batch(self, batch_id: str) -> list[ReviewRecord]:
        return self.list(predicate=lambda r: r.batch_id == batch_id)


review_store = ReviewStore()
