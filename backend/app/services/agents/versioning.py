"""Build identity captured at the moment an Agent run starts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.models.agent_harness import HarnessVersion
from backend.app.services.agents.training_decision_space import load_training_decision_space

CONTEXT_BUILDER_VERSION = "training-context-v2"
EVALUATION_VERSION = "hard-rules-v3-attribution"


def _hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _manifest_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode())
        try:
            digest.update(path.read_bytes())
        except OSError:
            digest.update(b"unavailable")
    return digest.hexdigest()[:16]


def _git_revision() -> str | None:
    configured = os.getenv("GIT_COMMIT_SHA") or os.getenv("GITHUB_SHA")
    if configured:
        return configured[:40]
    head = PROJECT_ROOT / ".git" / "HEAD"
    try:
        value = head.read_text(encoding="utf-8").strip()
        if value.startswith("ref: "):
            value = (PROJECT_ROOT / ".git" / value[5:]).read_text(encoding="utf-8").strip()
        return value[:40] if value else None
    except OSError:
        return None


def current_agent_version() -> HarnessVersion:
    decision_space = load_training_decision_space()
    manifest = [
        PROJECT_ROOT / "backend/app/services/agents/training_agent.py",
        PROJECT_ROOT / "backend/app/services/adapters/llm_adapter.py",
        PROJECT_ROOT / "backend/app/services/agents/training_decision_space.py",
        PROJECT_ROOT / "backend/app/services/agents/decision_runtime.py",
        PROJECT_ROOT / "backend/app/services/agents/context_snapshot.py",
        PROJECT_ROOT / "backend/app/services/harness/harness_service.py",
        PROJECT_ROOT / "backend/app/services/benchmarks/benchmark_service.py",
        PROJECT_ROOT / "backend/app/services/experiments/experiment_service.py",
        PROJECT_ROOT / "backend/app/services/experiments/optimization_controller.py",
        PROJECT_ROOT / "backend/app/services/model_eval/deployment_gate.py",
        PROJECT_ROOT / "backend/app/models/training_agent.py",
        PROJECT_ROOT / "backend/app/models/agent_harness.py",
        PROJECT_ROOT / "configs/agent.yaml",
        PROJECT_ROOT / "configs/training_decision_space.yaml",
    ]
    source_hash = _manifest_hash(manifest)
    decision_payload = decision_space.model_dump(mode="json")
    tool_contract = {
        "required": decision_payload["required_discovery_tools"],
        "parameters": decision_payload["parameters"],
    }
    return HarnessVersion(
        agent_version=f"{_git_revision() or 'uncommitted'}+manifest-{source_hash}",
        prompt_version=f"training-planner-{source_hash}",
        context_builder_version=CONTEXT_BUILDER_VERSION,
        decision_space_version=decision_space.version,
        tool_schema_version=_hash(tool_contract)[:16],
        evaluation_version=EVALUATION_VERSION,
        llm_provider=settings.llm_provider,
        llm_model=settings.training_agent_llm_model,
    )
