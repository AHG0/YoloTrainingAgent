from __future__ import annotations

from pathlib import Path

from backend.app.models.active_sampler import ActiveSamplerRun
from backend.app.stores._base import JsonFileStore, shared_storage_root


class ActiveSamplerRunStore(JsonFileStore[ActiveSamplerRun]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "active_sampler_runs",
            ActiveSamplerRun,
            id_attr="run_id",
        )

    def latest(self, limit: int = 20) -> list[ActiveSamplerRun]:
        return sorted(self.list(), key=lambda run: run.created_at, reverse=True)[:limit]


active_sampler_run_store = ActiveSamplerRunStore()
