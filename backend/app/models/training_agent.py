"""Contracts for the autonomous YOLO training agent."""
from __future__ import annotations

import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.core.time import now_iso
from backend.app.models.agent_harness import HarnessVersion
from backend.app.models.experiment import ExperimentBudget
from backend.app.models.training import TrainingHyperParams


def _new_campaign_id() -> str:
    return f"campaign_{uuid.uuid4().hex[:12]}"


def _new_thread_id() -> str:
    return f"thread_{uuid.uuid4().hex[:12]}"


class TrainingAgentConstraints(BaseModel):
    max_epochs: int = Field(default=100, ge=1, le=500)
    max_batch: int = Field(default=32, ge=1, le=256)
    preferred_model: str | None = None
    device: str = "auto"
    seed: int = Field(default=0, ge=0, le=2_147_483_647)


class TrainingAgentRequest(BaseModel):
    task: Literal["person_detect", "water_leak", "sleep", "fall", "ppe", "custom"]
    campaign_id: str = Field(default_factory=_new_campaign_id, min_length=1, max_length=100)
    # Conversation thread the run belongs to. When omitted the campaign id is
    # used, which keeps historical runs groupable without a migration.
    thread_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,99}$",
    )
    objective: str = "maximize balanced detection quality"
    dataset_id: str | None = None
    mode: Literal["plan", "execute"] = "plan"
    # ``manual`` pauses execute-mode runs at the plan→execute boundary until a
    # human approves the frozen plan. ``auto`` is reserved for bounded internal
    # orchestrators (benchmarks, synchronous acceptance scripts) and records an
    # explicit policy approval for audit.
    approval_policy: Literal["manual", "auto"] = "manual"
    use_llm_planner: bool = True
    constraints: TrainingAgentConstraints = Field(default_factory=TrainingAgentConstraints)
    holdout_dataset_id: str | None = None
    development_dataset_id: str | None = None
    release_holdout_dataset_id: str | None = None
    evaluation_protocol: Literal["auto", "legacy_locked_holdout", "separated_v2"] = "auto"
    baseline_experiment_id: str | None = None
    benchmark_id: str | None = None
    benchmark_trial_id: str | None = None
    # Set by the campaign controller when it auto-launches the next round of an
    # already submitted turn. Such a run is a continuation, not a new user
    # message, so conversation memory and the chat transcript must not repeat
    # the original objective for it.
    continued_from_run_id: str | None = Field(default=None, min_length=1, max_length=100)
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


class TrainingAgentApproval(BaseModel):
    """Human decision that gates the transition from the plan to execute phase."""

    approval_id: str = Field(default_factory=lambda: f"approval_{uuid.uuid4().hex[:12]}")
    stage: Literal["execute"] = "execute"
    status: Literal["pending", "approved", "rejected"] = "pending"
    requested_at: str = Field(default_factory=now_iso)
    decided_at: str | None = None
    decided_by: str | None = None
    note: str = ""


class TrainingAgentApprovalDecision(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = Field(default="", max_length=1000)
    decided_by: str | None = Field(default=None, max_length=100)


class TrainingAgentThread(BaseModel):
    """A conversation thread that groups runs and remembers earlier turns."""

    thread_id: str = Field(default_factory=_new_thread_id, min_length=1, max_length=100)
    title: str = "新对话"
    task: str = "custom"
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)
    last_run_id: str | None = None
    last_status: str | None = None
    run_ids: list[str] = Field(default_factory=list)
    run_count: int = 0
    message_count: int = 0
    summary: str = ""
    summarized_message_count: int = 0
    # Soft-delete tombstone: the thread stays hidden and lazy reconciliation
    # must not recreate it from historical runs that remain in the run center.
    deleted_at: str | None = None


class TrainingAgentMessage(BaseModel):
    """One persisted user or assistant turn inside a conversation thread."""

    message_id: str
    thread_id: str
    role: Literal["user", "assistant"]
    content: str = ""
    run_id: str | None = None
    created_at: str = Field(default_factory=now_iso)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TrainingAgentRun(BaseModel):
    run_id: str
    status: Literal[
        "planning",
        "planned",
        "awaiting_approval",
        "executing",
        "rejected",
        "submitted",
        "completed",
        "failed",
    ]
    request: TrainingAgentRequest
    phase: Literal["plan", "execute"] = "plan"
    plan: TrainingPlan | None = None
    approval: TrainingAgentApproval | None = None
    job_id: str | None = None
    experiment_id: str | None = None
    analysis: TrainingResultAnalysis | None = None
    planning_task_id: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    runtime_version: HarnessVersion | None = None
    decision_context: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)


class TrainingAgentThreadDetail(BaseModel):
    thread: TrainingAgentThread
    messages: list[TrainingAgentMessage] = Field(default_factory=list)
    runs: list[TrainingAgentRun] = Field(default_factory=list)
