from __future__ import annotations

from pathlib import Path

from backend.app.models.autolabel import AutoLabelSample
from backend.app.stores._base import JsonFileStore, shared_storage_root


class AutoLabelSampleStore(JsonFileStore[AutoLabelSample]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "autolabel_samples",
            AutoLabelSample,
            id_attr="sample_id",
        )

    def by_batch(self, batch_id: str) -> list[AutoLabelSample]:
        # batch_id 不在 sample 上直接存储；这里提供按 prefix 的简易查询入口
        # 真正的关联在 BatchRun.samples 里，这个方法主要给"全量浏览"使用
        return self.list()


autolabel_sample_store = AutoLabelSampleStore()
