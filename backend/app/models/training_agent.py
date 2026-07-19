"""Contracts for the autonomous YOLO training agent."""
from __future__ import annotations

import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.core.time import now_iso
from backend.app.models.agent_harness import HarnessVersion
from backend.app.models.experiment import ExperimentBudget
from backend.app.models.training import TrainingHyperParams


def _now_iso() -> str:
    return now_iso()


def _new_campaign_id() -> str:
    return f"campaign_{uuid.uuid4().hex[:12]}"


class TrainingAgentConstraints(BaseModel):
    max_epochs: int = Field(default=100, ge=1, le=500)
    max_batch: int = Field(default=32, ge=1, le=256)
    preferred_model: str | None = None
    device: str = "auto"
    seed: int = Field(default=0, ge=0, le=2_147_483_647)


class TrainingAgentRequest(BaseModel):
    task: Literal["person_detect", "water_leak", "sleep", "fall", "ppe", "custom"]
    campaign_id: str = Field(default_factory=_new_campaign_id, min_length=1, max_length=100)
    objective: str = "maximize balanced detection quality"
    dataset_id: str | None = None
    mode: Literal["plan", "execute"] = "plan"
    use_llm_planner: bool = True
    constraints: TrainingAgentConstraints = Field(default_factory=TrainingAgentConstraints)
    holdout_dataset_id: str | None = None
    development_dataset_id: str | None = None
    release_holdout_dataset_id: str | None = None
    evaluation_protocol: Literal["auto", "legacy_locked_holdout", "separated_v2"] = "auto"
    baseline_experiment_id: str | None = None
    benchmark_id: str | None = None
    benchmark_trial_id: str | None = None
    history_cutoff_at: str | None = None
    planner_strategy: Literal["agent", "fixed", "optuna_tpe"] = "agent"
    candidate_hyper_params: TrainingHyperParams | None = None
    experiment_budget: ExperimentBudget = Field(default_factory=ExperimentBudget)


class ToolCallRecord(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    outcome: Literal["succeeded", "failed", "skipped"] = "succeeded"
    summary: str = ""
    result: Any | None = None
    origin: Literal[
        "legacy",
        "llm_native",
        "llm_json_contract",
        "llm_content_recovery",
        "llm_json_recovery",
        "protocol_recovery",
        "runtime_controlled",
        "policy",
        "system",
    ] = "legacy"
    execution_source: Literal["legacy", "live", "harness_cassette", "internal"] = "legacy"
    decision_turn: int | None = Field(default=None, ge=1)
    call_id: str | None = None
    latency_ms: int | None = Field(default=None, ge=0)


class DatasetDecision(BaseModel):
    dataset_id: str
    score: float
    reasons: list[str] = Field(default_factory=list)
    rejected_candidates: list[str] = Field(default_factory=list)


class TrainingPlan(BaseModel):
    task: str
    objective: str
    dataset: DatasetDecision
    hyper_params: TrainingHyperParams
    model_name: str
    planner: str = "deterministic"
    planner_rationale: str = ""
    planner_trace: dict[str, Any] = Field(default_factory=dict)
    safeguards: list[str] = Field(default_factory=list)


class TrainingResultAnalysis(BaseModel):
    job_id: str
    status: str
    headline: str
    normalized_metrics: dict[str, float] = Field(default_factory=dict)
    strengths: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)
    ready_for_review: bool = False


class TrainingAgentRun(BaseModel):
    run_id: str
    status: Literal["planning", "planned", "submitted", "completed", "failed"]
    request: TrainingAgentRequest
    plan: TrainingPlan | None = None
    job_id: str | None = None
    experiment_id: str | None = None
    analysis: TrainingResultAnalysis | None = None
    planning_task_id: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    runtime_version: HarnessVersion | None = None
    decision_context: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)
