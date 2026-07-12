"""Agent execution trace models.

These records are the shared observability contract for all agents. They keep
pipeline decisions, tool calls, and generated files inspectable without tying
the project to a database or tracing vendor.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


AgentRunStatus = Literal["pending", "running", "succeeded", "failed", "canceled"]
ToolInvocationStatus = Literal["running", "succeeded", "failed"]
ArtifactType = Literal[
    "image_folder",
    "manifest",
    "labelstudio_export",
    "yolo_dataset",
    "model_weight",
    "train_log",
    "eval_report",
    "error_case_pack",
    "dataset_version",
    "model_version",
    "pipeline_run",
    "other",
]


class AgentRun(BaseModel):
    run_id: str
    agent_name: str
    status: AgentRunStatus = "pending"
    input_ref: dict[str, Any] = Field(default_factory=dict)
    output_ref: dict[str, Any] = Field(default_factory=dict)
    current_step: str | None = None
    started_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)
    finished_at: str | None = None
    error_message: str | None = None
    trace_id: str


class ToolInvocation(BaseModel):
    invocation_id: str
    run_id: str
    tool_name: str
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    artifact_refs: list[str] = Field(default_factory=list)
    latency_ms: int | None = None
    retry_count: int = 0
    status: ToolInvocationStatus = "running"
    error_type: str | None = None
    error_message: str | None = None
    started_at: str = Field(default_factory=_now_iso)
    finished_at: str | None = None


class Artifact(BaseModel):
    artifact_id: str
    artifact_type: ArtifactType
    uri: str
    sha256: str | None = None
    producer_run_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_now_iso)


class AgentRunTrace(BaseModel):
    agent_run: AgentRun
    tool_invocations: list[ToolInvocation] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
