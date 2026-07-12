from __future__ import annotations

from pathlib import Path

from backend.app.models.model_eval import EvalMetric, ModelVersion
from backend.app.stores._base import JsonFileStore, shared_storage_root


class ModelVersionStore(JsonFileStore[ModelVersion]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "model_versions",
            ModelVersion,
            id_attr="version_id",
        )

    def by_task(self, task: str) -> list[ModelVersion]:
        return self.list(predicate=lambda v: v.task == task)


class EvalMetricStore(JsonFileStore[EvalMetric]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "eval_metrics",
            EvalMetric,
            id_attr="eval_id",
        )

    def by_version(self, version_id: str) -> list[EvalMetric]:
        return self.list(predicate=lambda m: m.version_id == version_id)


model_version_store = ModelVersionStore()
eval_metric_store = EvalMetricStore()
