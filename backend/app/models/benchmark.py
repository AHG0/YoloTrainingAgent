"""Fair, budgeted benchmark contracts for autonomous training strategies."""
from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from backend.app.core.time import now_iso
from backend.app.models.training import TrainingHyperParams

BenchmarkStrategy = Literal["agent", "fixed", "optuna_tpe"]


class BenchmarkRequest(BaseModel):
    task: str
    dataset_id: str
    development_dataset_id: str
    release_holdout_dataset_id: str
    primary_metric: Literal["map50", "map50_95", "precision", "recall", "f1", "fitness"] = "map50_95"
    strategies: list[BenchmarkStrategy] = Field(default_factory=lambda: ["agent", "fixed", "optuna_tpe"])
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4], min_length=1, max_length=20)
    epochs_per_trial: int = Field(default=10, ge=1, le=500)
    rounds_per_strategy: int = Field(
        default=1,
        ge=1,
        le=20,
        description="Search rounds allocated equally to every strategy and seed.",
    )
    max_batch: int = Field(default=16, ge=1, le=256)
    max_gpu_hours: float = Field(default=24, gt=0, le=10_000)
    max_gpu_hours_per_strategy_seed: float | None = Field(
        default=None,
        gt=0,
        le=10_000,
        description="Optional identical GPU-hour cap for every strategy/seed search arm.",
    )
    minimum_evidence_seeds: int = Field(
        default=5,
        ge=3,
        le=20,
        description="Minimum paired seeds required before strategy evidence is release-eligible.",
    )
    confidence_level: Literal[0.95] = 0.95
    require_paired_evidence_for_release: bool = True
    max_release_generalization_gap: float = Field(default=0.05, ge=0, le=1)
    minimum_release_recall: float = Field(default=0.30, ge=0, le=1)
    minimum_round_improvement: float = Field(
        default=0.001,
        ge=0,
        le=1,
        description="Minimum development-metric gain required to replace the current champion.",
    )
    fixed_hyper_params: TrainingHyperParams | None = None

    @model_validator(mode="after")
    def validate_design(self) -> "BenchmarkRequest":
        self.strategies = list(dict.fromkeys(self.strategies))
        self.seeds = list(dict.fromkeys(self.seeds))
        if not self.strategies:
            raise ValueError("benchmark requires at least one strategy")
        if any(seed < 0 for seed in self.seeds):
            raise ValueError("benchmark seeds must be non-negative")
        if self.development_dataset_id == self.release_holdout_dataset_id:
            raise ValueError("development and release holdout datasets must be different")
        return self


class BenchmarkTrial(BaseModel):
    trial_id: str = Field(default_factory=lambda: f"trial_{uuid.uuid4().hex[:12]}")
    strategy: BenchmarkStrategy
    seed: int = Field(ge=0)
    round_index: int = Field(default=1, ge=1)
    arm_id: str = ""
    status: Literal[
        "pending", "submitted", "running", "succeeded", "failed", "pruned",
        "budget_exhausted",
    ] = "pending"
    run_id: str | None = None
    run_ids: list[str] = Field(default_factory=list)
    experiment_id: str | None = None
    experiment_ids: list[str] = Field(default_factory=list)
    best_experiment_id: str | None = None
    job_id: str | None = None
    hyper_params: TrainingHyperParams | None = None
    metric: float | None = None
    elapsed_ms: int = Field(default=0, ge=0)
    epoch_budget: int = Field(default=0, ge=0)
    gpu_hour_budget: float = Field(default=0, ge=0)
    rounds_completed: int = Field(default=0, ge=0)
    epochs_consumed: int = Field(default=0, ge=0)
    error: str | None = None


class BenchmarkRun(BaseModel):
    benchmark_id: str = Field(default_factory=lambda: f"benchmark_{uuid.uuid4().hex[:12]}")
    request: BenchmarkRequest
    status: Literal["planned", "running", "completed", "failed", "budget_exhausted"] = "planned"
    trials: list[BenchmarkTrial] = Field(default_factory=list)
    summary: dict = Field(default_factory=dict)
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)
