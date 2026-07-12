"""共享底座中的"模型 + 错误分析"领域模型。

字段对齐数据中心视觉巡检里关心的真实指标：
  - 训练配置：dataset_version, augmentation, lr, epoch
  - 评估指标：mAP50/Precision/Recall/F1/图像级误报率/RPS
  - 错误样本：FP/FN，带 alarm_type/camera_area，方便和 GDSAgent 已有数据契合
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrainingConfig(BaseModel):
    dataset_version: str
    dataset_size: int = 0
    augmentation: list[str] = Field(default_factory=list)
    lr: float | None = None
    epoch: int | None = None
    notes: str | None = None


class EvalMetric(BaseModel):
    """单次评估的核心指标，可对照 person_detect / water_leak 等业务。"""

    eval_id: str
    version_id: str
    dataset_id: str
    map50: float | None = None
    map50_95: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    image_level_fp_rate: float | None = None
    rps: float | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
    evaluated_at: str = Field(default_factory=_now_iso)


class ModelVersion(BaseModel):
    version_id: str
    model_name: str
    task: Literal["person_detect", "water_leak", "sleep", "fall", "ppe", "custom"] = "person_detect"
    stage: Literal["dev", "staging", "production", "archived"] = "dev"
    training_config: TrainingConfig
    created_at: str = Field(default_factory=_now_iso)
    parent_version_id: str | None = None
    description: str = ""


class ErrorCase(BaseModel):
    """单个 FP/FN 样本，作为后续聚类/补数据建议的最小单元。"""

    case_id: str
    version_id: str
    report_id: str | None = None
    sample_id: str | None = None
    alarm_type: str
    camera_area: str
    error_type: Literal["false_positive", "false_negative", "boundary"] = "false_positive"
    predicted_label: str | None = None
    predicted_confidence: float | None = None
    ground_truth_label: str | None = None
    image_url: str | None = None
    bbox: list[int] | None = None
    iou: float | None = None
    cluster_id: str | None = None
    cluster_label: str | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now_iso)


# ---------- Agent 输出契约 ----------


class ErrorCluster(BaseModel):
    cluster_id: str
    label: str
    size: int
    representative_case_ids: list[str] = Field(default_factory=list)
    dominant_alarm_type: str | None = None
    dominant_error_type: str | None = None
    description: str = ""


class VersionComparison(BaseModel):
    base_version_id: str
    candidate_version_id: str
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    candidate_wins: bool = False
    rationale: str = ""


class DeploymentSuggestion(BaseModel):
    target_version_id: str
    decision: Literal["promote", "hold", "rollback"]
    rationale: str
    next_actions: list[str] = Field(default_factory=list)


class NextDataSuggestion(BaseModel):
    cluster_id: str
    needed_samples: int
    rationale: str
    suggested_sources: list[str] = Field(default_factory=list)


class ModelEvalReport(BaseModel):
    report_id: str
    base_version_id: str
    candidate_version_id: str
    holdout_dataset_id: str | None = None
    summary: str
    version_comparison: VersionComparison
    error_clusters: list[ErrorCluster] = Field(default_factory=list)
    deployment_suggestion: DeploymentSuggestion
    next_data_suggestions: list[NextDataSuggestion] = Field(default_factory=list)
    candidate_metric: EvalMetric | None = None
    base_metric: EvalMetric | None = None
    error_case_ids: list[str] = Field(default_factory=list)
    deployment_decision: Literal["allow", "reject", "needs_review"] | None = None
    gate_reasons: list[str] = Field(default_factory=list)
    audit: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_now_iso)
