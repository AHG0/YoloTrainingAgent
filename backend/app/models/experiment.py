"""Structured experiment memory for history-driven autonomous training."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.core.time import now_iso
from backend.app.models.training import TrainingHyperParams


def _now_iso() -> str:
    return now_iso()


class ExperimentBudget(BaseModel):
    max_rounds: int = Field(default=3, ge=1, le=20)
    max_total_epochs: int = Field(default=150, ge=1, le=2000)
    max_gpu_hours: float = Field(default=24.0, gt=0, le=10_000)
    max_failed_rounds: int = Field(default=2, ge=0, le=20)
    no_improvement_patience: int = Field(default=2, ge=1, le=20)
    prune_regression_margin: float = Field(default=0.15, ge=0, le=1)
    min_improvement: float = Field(default=0.005, ge=0, le=1)
    primary_metric: Literal["map50", "map50_95", "precision", "recall", "f1", "fitness"] = "map50_95"
    search_strategy: Literal["llm_guided", "optuna_tpe", "hybrid"] = "hybrid"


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
    development_dataset_id: str | None = None
    release_holdout_dataset_id: str | None = None
    evaluation_protocol: Literal["legacy_locked_holdout", "separated_v2"] = "legacy_locked_holdout"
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


class CampaignState(BaseModel):
    """Durable controller state reconstructed from, and persisted beside, experiments."""

    campaign_id: str
    task: str
    dataset_id: str
    status: Literal["active", "stopped", "completed", "failed"] = "active"
    budget: ExperimentBudget = Field(default_factory=ExperimentBudget)
    used_rounds: int = Field(default=0, ge=0)
    used_epochs: int = Field(default=0, ge=0)
    used_gpu_hours: float = Field(default=0, ge=0)
    failed_rounds: int = Field(default=0, ge=0)
    consecutive_no_improvement: int = Field(default=0, ge=0)
    best_experiment_id: str | None = None
    best_metric: float | None = None
    last_experiment_id: str | None = None
    next_action: Literal["launch", "wait", "release_review", "stop"] = "launch"
    stop_reason: str | None = None
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)


class ParameterEffectMemory(BaseModel):
    """Observed outcome of changing one parameter in comparable experiments.

    A multi-parameter experiment contributes evidence to every changed field, so
    ``confounded_trials`` makes that limitation explicit to the planner.
    """

    parameter: str
    trials: int = 0
    comparable_trials: int = 0
    improved_trials: int = 0
    confounded_trials: int = 0
    average_metric_delta: float | None = None
    best_metric_delta: float | None = None
    worst_metric_delta: float | None = None
    last_experiment_id: str | None = None


class FailureReasonMemory(BaseModel):
    category: Literal[
        "infrastructure",
        "training_runtime",
        "evaluation",
        "policy",
        "optimization_no_gain",
        "unknown",
    ]
    count: int = 0
    examples: list[str] = Field(default_factory=list)


class ExperimentMemorySnapshot(BaseModel):
    """Bounded, auditable experiment memory supplied to the planner."""

    task: str
    dataset_lineage_root: str
    match_scope: Literal["exact_task_and_dataset_lineage"] = "exact_task_and_dataset_lineage"
    primary_metric: str
    total_experiments: int = 0
    successful_experiments: int = 0
    failed_experiments: int = 0
    comparable_experiments: int = 0
    excluded_experiments: int = 0
    best_baseline_experiment_id: str | None = None
    parameter_effects: list[ParameterEffectMemory] = Field(default_factory=list)
    failure_reasons: list[FailureReasonMemory] = Field(default_factory=list)
    top_configurations: list[dict[str, Any]] = Field(default_factory=list)
    experiments: list[dict[str, Any]] = Field(default_factory=list)
