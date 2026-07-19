"""Versioned, deterministic regression contracts for the Training Agent."""
from __future__ import annotations

import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.core.time import now_iso


class HarnessVersion(BaseModel):
    agent_version: str
    prompt_version: str
    context_builder_version: str
    decision_space_version: str
    tool_schema_version: str
    evaluation_version: str
    llm_provider: str
    llm_model: str


class HarnessCassetteEntry(BaseModel):
    sequence_no: int = Field(ge=0)
    tool: str
    arguments_hash: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    outcome: Literal["succeeded", "failed", "skipped"]
    result: Any | None = None


class HarnessCase(BaseModel):
    case_id: str = Field(default_factory=lambda: f"hcase_{uuid.uuid4().hex[:12]}")
    name: str
    task: str
    case_type: Literal[
        "normal",
        "boundary",
        "fault",
        "historical_run",
        "golden",
    ] = "normal"
    source_run_id: str | None = None
    scenario_key: str = "default"
    request_snapshot: dict[str, Any] = Field(default_factory=dict)
    context_snapshot: dict[str, Any] = Field(default_factory=dict)
    context_hash: str
    revision: int = Field(default=1, ge=1)
    content_hash: str = ""
    captured_version_inferred: bool = False
    expected_invariants: dict[str, Any] = Field(default_factory=dict)
    tool_cassette: list[HarnessCassetteEntry] = Field(default_factory=list)
    captured_version: HarnessVersion
    active: bool = True
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)


class HarnessAssertion(BaseModel):
    rule: str
    passed: bool
    severity: Literal["hard", "quality"] = "hard"
    expected: Any | None = None
    actual: Any | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)


class HarnessExecution(BaseModel):
    execution_id: str = Field(default_factory=lambda: f"hexec_{uuid.uuid4().hex[:12]}")
    case_id: str
    mode: Literal["replay", "shadow", "live", "fault"] = "replay"
    status: Literal["running", "passed", "failed", "error"] = "running"
    source_run_id: str | None = None
    candidate_run_id: str | None = None
    replay_kind: Literal["candidate_llm", "trace_compare"] = "candidate_llm"
    candidate_version: HarnessVersion
    baseline_version: HarnessVersion
    assertions: list[HarnessAssertion] = Field(default_factory=list)
    score_summary: dict[str, Any] = Field(default_factory=dict)
    candidate_plan: dict[str, Any] | None = None
    candidate_tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    decision_context: dict[str, Any] = Field(default_factory=dict)
    lifecycle_nodes: list[dict[str, Any]] = Field(default_factory=list)
    fault_injection: dict[str, Any] | None = None
    error: str | None = None
    started_at: str = Field(default_factory=now_iso)
    finished_at: str | None = None


class CaptureHarnessCaseRequest(BaseModel):
    run_id: str
    name: str | None = None
    case_type: Literal["normal", "boundary", "fault"] = "normal"
    inject_tool_failure: Literal[
        "list_dataset_versions",
        "inspect_dataset_quality",
        "inspect_training_runtime",
        "list_training_history",
    ] | None = None

    def case_invariants(self) -> dict[str, Any]:
        if self.case_type != "fault":
            return {}
        return {"inject_tool_failure": self.inject_tool_failure or "inspect_dataset_quality"}


class ReplayHarnessCaseRequest(BaseModel):
    candidate_run_id: str | None = None
    inject_tool_failure: Literal[
        "list_dataset_versions",
        "inspect_dataset_quality",
        "inspect_training_runtime",
        "list_training_history",
    ] | None = None


class HarnessSuiteThresholds(BaseModel):
    minimum_total_cases: int = Field(default=1, ge=1, le=10_000)
    minimum_cases_per_required_type: int = Field(default=1, ge=1, le=10_000)
    minimum_case_pass_rate: float = Field(default=1.0, ge=0, le=1)
    minimum_hard_gate_pass_rate: float = Field(default=1.0, ge=0, le=1)
    minimum_protocol_completion_rate: float = Field(default=0.95, ge=0, le=1)
    minimum_tool_success_rate: float = Field(default=0.95, ge=0, le=1)
    required_case_types: list[Literal["normal", "boundary", "fault"]] = Field(
        default_factory=lambda: ["normal", "boundary", "fault"]
    )


class ReplayHarnessSuiteRequest(BaseModel):
    case_ids: list[str] = Field(default_factory=list, max_length=500)
    active_only: bool = True
    thresholds: HarnessSuiteThresholds = Field(default_factory=HarnessSuiteThresholds)


class CaptureHarnessMatrixRequest(BaseModel):
    run_ids: list[str] = Field(min_length=1, max_length=500)


class HarnessSuiteResult(BaseModel):
    suite_id: str = Field(default_factory=lambda: f"hsuite_{uuid.uuid4().hex[:12]}")
    status: Literal["passed", "failed", "error"]
    thresholds: HarnessSuiteThresholds
    case_ids: list[str] = Field(default_factory=list)
    execution_ids: list[str] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    violations: list[str] = Field(default_factory=list)
    started_at: str = Field(default_factory=now_iso)
    finished_at: str = Field(default_factory=now_iso)
