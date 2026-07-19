from backend.app.models.training_agent import ToolCallRecord
from backend.app.services.agents.decision_runtime import summarize_decision_trace


def test_decision_trace_separates_selection_origin_from_execution_source() -> None:
    calls = [
        ToolCallRecord(
            tool="list_dataset_versions",
            origin="llm_native",
            execution_source="harness_cassette",
            latency_ms=3,
        ),
        ToolCallRecord(
            tool="inspect_dataset_quality",
            origin="protocol_recovery",
            execution_source="harness_cassette",
            latency_ms=2,
        ),
        ToolCallRecord(
            tool="finalize_training_plan",
            origin="llm_json_recovery",
            execution_source="internal",
            latency_ms=1,
        ),
        ToolCallRecord(
            tool="rank_training_candidate",
            origin="policy",
            execution_source="internal",
        ),
    ]

    summary = summarize_decision_trace(calls)

    assert summary["decision_tool_calls"] == 3
    assert summary["model_selected_calls"] == 2
    assert summary["autonomy_ratio"] == 2 / 3
    assert summary["native_tool_call_rate"] == 1 / 3
    assert summary["recovery_dependency_ratio"] == 2 / 3
    assert summary["cassette_executed_calls"] == 2
    assert summary["decision_tool_latency_ms"] == 6
