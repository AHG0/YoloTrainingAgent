"""数据集版本化领域模型 (Phase 0)。

每次训练前 snapshot 一个 DatasetVersion，把当前 AutoLabelSample 池冻成不可变快照。
后续训练 / 评估 / 错误归因都引用这个 dataset_id，让"v2 比 v1 好"可归因。
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from backend.app.core.time import now_iso


def _now_iso() -> str:
    return now_iso()


class DatasetSplit(BaseModel):
    """train / val / holdout 三段切分。

    - holdout 永远人工标注，一旦冻结不再变（is_holdout_locked），
      避免自动标注 noise 进入评估集导致 confirmation bias。
    """

    train_sample_ids: list[str] = Field(default_factory=list)
    val_sample_ids: list[str] = Field(default_factory=list)
    holdout_sample_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_disjoint_splits(self) -> "DatasetSplit":
        groups = {
            "train": self.train_sample_ids,
            "val": self.val_sample_ids,
            "holdout": self.holdout_sample_ids,
        }
        for name, values in groups.items():
            if len(values) != len(set(values)):
                raise ValueError(f"{name}_sample_ids contains duplicate sample IDs")
        overlaps = {
            "train/val": set(self.train_sample_ids) & set(self.val_sample_ids),
            "train/holdout": set(self.train_sample_ids) & set(self.holdout_sample_ids),
            "val/holdout": set(self.val_sample_ids) & set(self.holdout_sample_ids),
        }
        leaked = {name: sorted(values)[:5] for name, values in overlaps.items() if values}
        if leaked:
            raise ValueError(f"dataset splits must be disjoint: {leaked}")
        return self


class DatasetVersion(BaseModel):
    dataset_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.@-]*$",
    )
    task: Literal[
        "person_detect", "water_leak", "sleep", "fall", "ppe", "custom"
    ] = "person_detect"
    source_type: Literal["autolabel_snapshot", "external_yolo"] = "autolabel_snapshot"
    purpose: Literal["training", "mixed", "holdout"] = "training"
    evaluation_role: Literal["none", "development", "release"] = "none"
    blind: bool = False
    source_uri: str | None = None
    data_yaml_path: str | None = None
    parent_dataset_id: str | None = Field(
        default=None,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.@-]*$",
    )
    sample_count: int = Field(default=0, ge=0)
    manifest_hash: str = ""
    classes: list[str] = Field(default_factory=list)
    split: DatasetSplit = Field(default_factory=DatasetSplit)
    is_holdout_locked: bool = False
    notes: str = ""
    created_at: str = Field(default_factory=_now_iso)

    @model_validator(mode="after")
    def validate_version_semantics(self) -> "DatasetVersion":
        if self.parent_dataset_id == self.dataset_id:
            raise ValueError("parent_dataset_id cannot reference the dataset itself")
        if self.purpose == "holdout" and not self.is_holdout_locked:
            raise ValueError("holdout dataset versions must be immutable (is_holdout_locked=true)")
        if self.evaluation_role != "none" and self.purpose != "holdout":
            raise ValueError("evaluation datasets must use purpose='holdout'")
        if self.evaluation_role != "none" and not self.is_holdout_locked:
            raise ValueError("development and release evaluation datasets must be immutable")
        if self.evaluation_role == "release" and not self.blind:
            raise ValueError("release holdout datasets must be blind")
        if self.blind and self.evaluation_role != "release":
            raise ValueError("blind=true is reserved for release holdout datasets")
        return self


class DatasetLeakageReport(BaseModel):
    """Auditable overlap check between training data and an evaluation corpus."""

    report_id: str
    training_dataset_id: str
    evaluation_dataset_id: str
    status: Literal["passed", "failed", "incomplete"]
    content_hash_checked: bool = False
    training_file_count: int = Field(default=0, ge=0)
    evaluation_file_count: int = Field(default=0, ge=0)
    overlapping_sample_ids: list[str] = Field(default_factory=list)
    overlapping_paths: list[str] = Field(default_factory=list)
    overlapping_content_hashes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now_iso)

    @property
    def blocking(self) -> bool:
        return self.status != "passed"
