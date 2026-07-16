"""共享标注领域模型。

字段集合直接对齐 auto-label-project/schemas/autolabel_sample.schema.json，
但选择了 GDSAgent 当前会真正消费的最小子集，避免无意义的胖契约。
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.core.time import now_iso


def _now_iso() -> str:
    return now_iso()


SAFE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,199}$"


# ---------- AutoLabelSample 及其子结构 ----------


class ImageAsset(BaseModel):
    image_id: str = Field(pattern=SAFE_ID_PATTERN)
    image_uri: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_type: Literal["manual_upload", "video_frame", "generated"] = "manual_upload"


class BoxXYXY(BaseModel):
    format: Literal["xyxy"] = "xyxy"
    x1: int
    y1: int
    x2: int
    y2: int


class CropInfo(BaseModel):
    crop_id: str
    crop_uri: str = ""
    is_valid_crop: bool = True


class ClassificationLabel(BaseModel):
    label_key: str
    label_value: str
    confidence: float | None = None


class ClassificationResult(BaseModel):
    multi_labels: list[ClassificationLabel] = Field(default_factory=list)
    classifier_type: Literal["vlm", "cls", "rule"] = "vlm"
    classifier_name: str | None = None


class QualityCheck(BaseModel):
    qc_status: Literal["passed", "failed", "pending"] = "pending"
    issue_flags: list[str] = Field(default_factory=list)
    reviewer: str | None = None
    comment: str | None = None


class LabelObject(BaseModel):
    object_id: str = Field(pattern=SAFE_ID_PATTERN)
    object_type: str
    box: BoxXYXY
    geometry_source: Literal["detector", "vlm_detector", "manual"] = "vlm_detector"
    geometry_model: dict[str, Any] | None = None
    crop: CropInfo | None = None
    classification: ClassificationResult = Field(default_factory=ClassificationResult)
    quality_check: QualityCheck | None = None


class WorkflowState(BaseModel):
    workflow_status: Literal[
        "raw", "boxed", "cropped", "classified", "reviewed", "exported"
    ] = "raw"
    pipeline_id: str = "gds_autolabel_agent"
    pipeline_version: str = "0.1.0"
    created_time: str = Field(default_factory=_now_iso)
    updated_time: str = Field(default_factory=_now_iso)


class ExportState(BaseModel):
    export_format: Literal["labelstudio", "coco", "yolo"] = "labelstudio"
    export_status: Literal["not_exported", "exported"] = "not_exported"
    export_uri: str | None = None


class AutoLabelSample(BaseModel):
    sample_id: str = Field(pattern=SAFE_ID_PATTERN)
    image_asset: ImageAsset
    objects: list[LabelObject] = Field(default_factory=list)
    workflow: WorkflowState = Field(default_factory=WorkflowState)
    export: ExportState = Field(default_factory=ExportState)


# ---------- Manifest 输入 ----------


class ManifestRow(BaseModel):
    """对应 auto-label-project manifest.csv 的一行，作为 agent 输入。"""

    sample_id: str = Field(pattern=SAFE_ID_PATTERN)
    image_id: str = Field(pattern=SAFE_ID_PATTERN)
    image_uri: str
    source_type: Literal["manual_upload", "video_frame", "generated"] = "manual_upload"
    task_mode: Literal["direct", "generation"] = "direct"
    task_key: str = "ppe_person"
    object_type: str = "person"
    width: int | None = None
    height: int | None = None


# ---------- BatchRun（批次注册表） ----------


class BatchSampleSummary(BaseModel):
    sample_id: str
    status: Literal["ok", "no_box", "qc_failed", "json_error"]
    object_count: int = 0
    issue_flags: list[str] = Field(default_factory=list)


class BatchRun(BaseModel):
    batch_id: str = Field(pattern=SAFE_ID_PATTERN)
    pipeline_id: str = "gds_autolabel_agent"
    pipeline_version: str = "0.1.0"
    started_at: str = Field(default_factory=_now_iso)
    finished_at: str | None = None
    total_rows: int = 0
    ok_count: int = 0
    no_box_count: int = 0
    qc_failed_count: int = 0
    json_error_count: int = 0
    samples: list[BatchSampleSummary] = Field(default_factory=list)
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    export_uri: str | None = None
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    qc_report: dict[str, Any] | None = None


# ---------- 人工审核队列 ----------


class ReviewRecord(BaseModel):
    review_id: str = Field(pattern=SAFE_ID_PATTERN)
    sample_id: str = Field(pattern=SAFE_ID_PATTERN)
    batch_id: str = Field(pattern=SAFE_ID_PATTERN)
    enqueued_at: str = Field(default_factory=_now_iso)
    priority: Literal["low", "medium", "high"] = "medium"
    reason: str
    priority_score: float | None = None
    sampler_version: str | None = None
    related_error_cluster_id: str | None = None
    issue_flags: list[str] = Field(default_factory=list)
    status: Literal["pending", "approved", "rejected", "amended"] = "pending"
    reviewer: str | None = None
    decided_at: str | None = None
    note: str | None = None
