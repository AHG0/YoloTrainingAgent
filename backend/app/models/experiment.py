"""Structured experiment memory for history-driven autonomous training."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.models.training import TrainingHyperParams


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExperimentBudget(BaseModel):
    max_rounds: int = Field(default=3, ge=1, le=20)
    max_total_epochs: int = Field(default=150, ge=1, le=2000)
    min_improvement: float = Field(default=0.005, ge=0, le=1)
    primary_metric: Literal["map50", "map50_95", "precision", "recall", "f1", "fitness"] = "map50_95"


class ExperimentRecord(BaseModel):
    experiment_id: str
    run_id: str
    campaign_id: str = "legacy"
    job_id: str | None = None
    task: str
    dataset_id: str
    dataset_lineage_root: str
    holdout_dataset_id: str
    holdout_locked: bool
    round_index: int = Field(default=1, ge=1)
    baseline_experiment_id: str | None = None
    hypothesis: str
    changed_fields: list[str] = Field(default_factory=list)
    hyper_params: TrainingHyperParams
    status: Literal["planned", "running", "evaluating", "succeeded", "failed", "rejected"] = "planned"
    metrics: dict[str, float] = Field(default_factory=dict)
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    improved: bool | None = None
    decision: Literal["pending", "keep", "reject", "stop"] = "pending"
    stop_reason: str | None = None
    budget: ExperimentBudget = Field(default_factory=ExperimentBudget)
    evidence: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)
