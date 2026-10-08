"""Framework-neutral decision trace metrics shared by Agent runtime and Harness."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from backend.app.models.training_agent import ToolCallRecord

DISCOVERY_TOOL_NAMES = frozenset({
    "list_dataset_versions",
    "inspect_dataset_quality",
    "inspect_training_runtime",
    "list_training_history",
})
FINAL_TOOL_NAMES = frozenset({"finalize_training_plan", "submit_yolo_training"})
DECISION_TOOL_NAMES = DISCOVERY_TOOL_NAMES | FINAL_TOOL_NAMES
MODEL_ORIGINS = frozenset({
    "llm_native",
    "llm_json_contract",
    "llm_content_recovery",
    "llm_json_recovery",
})
RECOVERY_ORIGINS = frozenset({
    "llm_content_recovery",
    "llm_json_recovery",
    "protocol_recovery",
})


def summarize_decision_trace(calls: Iterable[ToolCallRecord]) -> dict[str, Any]:
    records = list(calls)
    decision_calls = [call for call in records if call.tool in DECISION_TOOL_NAMES]
    successful = [call for call in decision_calls if call.outcome == "succeeded"]
    model_selected = [call for call in decision_calls if call.origin in MODEL_ORIGINS]
    recovery_selected = [call for call in decision_calls if call.origin in RECOVERY_ORIGINS]
    native_selected = [call for call in decision_calls if call.origin == "llm_native"]
    cassette_executed = [call for call in decision_calls if call.execution_source == "harness_cassette"]
    latencies = [call.latency_ms for call in decision_calls if call.latency_ms is not None]
    denominator = len(decision_calls)
    return {
        "decision_tool_calls": denominator,
        "successful_decision_tool_calls": len(successful),
        "tool_success_rate": len(successful) / denominator if denominator else 0.0,
        "model_selected_calls": len(model_selected),
        "autonomy_ratio": len(model_selected) / denominator if denominator else 0.0,
        "native_tool_calls": len(native_selected),
        "native_tool_call_rate": len(native_selected) / denominator if denominator else 0.0,
        "recovery_selected_calls": len(recovery_selected),
        "recovery_dependency_ratio": len(recovery_selected) / denominator if denominator else 0.0,
        "cassette_executed_calls": len(cassette_executed),
        "origin_counts": dict(Counter(call.origin for call in decision_calls)),
        "execution_source_counts": dict(Counter(call.execution_source for call in decision_calls)),
        "decision_tool_latency_ms": sum(latencies),
    }
