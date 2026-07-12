"""数据集版本化领域模型 (Phase 0)。

每次训练前 snapshot 一个 DatasetVersion，把当前 AutoLabelSample 池冻成不可变快照。
后续训练 / 评估 / 错误归因都引用这个 dataset_id，让"v2 比 v1 好"可归因。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatasetSplit(BaseModel):
    """train / val / holdout 三段切分。

    - holdout 永远人工标注，一旦冻结不再变（is_holdout_locked），
      避免自动标注 noise 进入评估集导致 confirmation bias。
    """

    train_sample_ids: list[str] = Field(default_factory=list)
    val_sample_ids: list[str] = Field(default_factory=list)
    holdout_sample_ids: list[str] = Field(default_factory=list)


class DatasetVersion(BaseModel):
    dataset_id: str
    task: Literal[
        "person_detect", "water_leak", "sleep", "fall", "ppe", "custom"
    ] = "person_detect"
    source_type: Literal["autolabel_snapshot", "external_yolo"] = "autolabel_snapshot"
    purpose: Literal["training", "mixed", "holdout"] = "training"
    source_uri: str | None = None
    data_yaml_path: str | None = None
    parent_dataset_id: str | None = None
    sample_count: int = 0
    manifest_hash: str = ""
    classes: list[str] = Field(default_factory=list)
    split: DatasetSplit = Field(default_factory=DatasetSplit)
    is_holdout_locked: bool = False
    notes: str = ""
    created_at: str = Field(default_factory=_now_iso)
