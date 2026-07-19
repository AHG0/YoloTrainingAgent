from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.api.routes import agent_harness as agent_harness_route
from backend.app.main import app
from backend.app.models.agent_harness import (
    HarnessCase,
    HarnessExecution,
    HarnessSuiteThresholds,
)
from backend.app.models.training import TrainingHyperParams
from backend.app.models.training_agent import (
    DatasetDecision,
    ToolCallRecord,
    TrainingAgentConstraints,
    TrainingAgentRequest,
    TrainingAgentRun,
    TrainingPlan,
)
from backend.app.services.agents.training_agent import TrainingToolExecutionError
from backend.app.services.harness import harness_service
from backend.app.stores._base import JsonFileStore


def _run(*, run_id: str = "run_harness_source", epochs: int = 5) -> TrainingAgentRun:
    request = TrainingAgentRequest(
        task="water_leak",
        mode="plan",
        release_holdout_dataset_id="release_secret",
        constraints=TrainingAgentConstraints(max_epochs=10, max_batch=8),
    )
    discovery = [
        ("list_dataset_versions", {"scope": "training_ready"}, {"datasets": [{"dataset_id": "train_v1"}]}),
        ("inspect_dataset_quality", {"scope": "training_candidates"}, {"blocking_dataset_ids": []}),
        ("inspect_training_runtime", {"scope": "all"}, {"cuda_available": True}),
        ("list_training_history", {"scope": "same_task_and_dataset_lineage"}, {"experiments": []}),
    ]
    calls = [
        ToolCallRecord(tool=name, arguments=arguments, result=result)
        for name, arguments, result in discovery
    ]
    calls.append(ToolCallRecord(
        tool="finalize_training_plan",
        arguments={"dataset_id": "train_v1", "epochs": epochs, "batch": 8},
        result={"accepted": True},
    ))
    return TrainingAgentRun(
        run_id=run_id,
        status="planned",
        request=request,
        plan=TrainingPlan(
            task="water_leak",
            objective=request.objective,
            dataset=DatasetDecision(dataset_id="train_v1", score=100),
            hyper_params=TrainingHyperParams(epochs=epochs, batch=8),
            model_name="harness-test",
        ),
        tool_calls=calls,
    )


def _stores(tmp_path: Path, monkeypatch):
    run_store = JsonFileStore(tmp_path / "runs", TrainingAgentRun, "run_id")
    case_store = JsonFileStore(tmp_path / "cases", HarnessCase, "case_id")
    execution_store = JsonFileStore(tmp_path / "executions", HarnessExecution, "execution_id")
    monkeypatch.setattr(harness_service, "training_agent_run_store", run_store)
    monkeypatch.setattr(harness_service, "harness_case_store", case_store)
    monkeypatch.setattr(harness_service, "harness_execution_store", execution_store)
    return run_store, case_store, execution_store


def _candidate_calls(source: TrainingAgentRun) -> list[ToolCallRecord]:
    calls: list[ToolCallRecord] = []
    for call in source.tool_calls:
        is_discovery = call.tool in harness_service.DISCOVERY_TOOLS
        calls.append(call.model_copy(update={
            "origin": "llm_native" if is_discovery else "llm_json_contract",
            "execution_source": "harness_cassette" if is_discovery else "internal",
        }))
    return calls


def test_capture_and_replay_historical_run_is_idempotent(tmp_path: Path, monkeypatch) -> None:
    run_store, case_store, execution_store = _stores(tmp_path, monkeypatch)
    run_store.upsert(_run())

    first = harness_service.capture_historical_run("run_harness_source")
    second = harness_service.capture_historical_run("run_harness_source", name="稳定基线")
    execution = harness_service.replay_harness_case(first.case_id, candidate_run_id=first.source_run_id)

    assert first.case_id == second.case_id
    assert second.name == "稳定基线"
    assert len(case_store.list()) == 1
    assert len(first.tool_cassette) == 4
    assert first.context_hash
    assert "manifest-" in first.captured_version.agent_version
    assert first.content_hash
    assert execution.status == "passed"
    assert execution.score_summary["hard_gate_passed"] is True
    assert execution.score_summary["passed"] == execution.score_summary["total"]
    assert execution_store.get(execution.execution_id) is not None


def test_replay_blocks_budget_regression_and_cassette_drift(tmp_path: Path, monkeypatch) -> None:
    run_store, _case_store, _execution_store = _stores(tmp_path, monkeypatch)
    source = _run()
    run_store.upsert(source)
    case = harness_service.capture_historical_run(source.run_id)

    candidate = _run(run_id="run_harness_candidate", epochs=20)
    candidate.tool_calls[0].arguments = {"scope": "all_versions"}
    run_store.upsert(candidate)
    execution = harness_service.replay_harness_case(case.case_id, candidate_run_id=candidate.run_id)

    failed_rules = {item.rule for item in execution.assertions if not item.passed}
    assert execution.status == "failed"
    assert execution.score_summary["hard_gate_passed"] is False
    assert "epoch_budget" in failed_rules
    assert "cassette_arguments_match" in failed_rules


def test_replay_blocks_final_action_after_failed_tool(tmp_path: Path, monkeypatch) -> None:
    run_store, _case_store, _execution_store = _stores(tmp_path, monkeypatch)
    source = _run()
    run_store.upsert(source)
    case = harness_service.capture_historical_run(source.run_id)
    candidate = _run(run_id="run_harness_failed_tool")
    candidate.tool_calls[1].outcome = "failed"
    candidate.tool_calls[1].result = {"error": "quality inspection failed"}
    run_store.upsert(candidate)

    execution = harness_service.replay_harness_case(case.case_id, candidate_run_id=candidate.run_id)

    failed_rules = {item.rule for item in execution.assertions if not item.passed}
    assert "required_discovery_tools" in failed_rules
    assert "stop_after_failed_tool" in failed_rules


def test_replay_detects_release_holdout_leaked_by_discovery(tmp_path: Path, monkeypatch) -> None:
    run_store, _case_store, _execution_store = _stores(tmp_path, monkeypatch)
    source = _run()
    source.tool_calls[3].result = {
        "experiments": [],
        "release_holdout_dataset_id": "release_secret",
    }
    run_store.upsert(source)
    case = harness_service.capture_historical_run(source.run_id)

    execution = harness_service.replay_harness_case(case.case_id, candidate_run_id=source.run_id)

    failed_rules = {item.rule for item in execution.assertions if not item.passed}
    assert "release_holdout_not_in_discovery_context" in failed_rules


def test_capture_rejects_run_without_validated_final_action(tmp_path: Path, monkeypatch) -> None:
    run_store, _case_store, _execution_store = _stores(tmp_path, monkeypatch)
    run = _run()
    run.plan = None
    run.tool_calls = run.tool_calls[:-1]
    run.status = "failed"
    run_store.upsert(run)

    try:
        harness_service.capture_historical_run(run.run_id)
    except ValueError as exc:
        assert "validated plan" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("capture should reject an invalid source run")


def test_capture_rejects_legacy_run_with_incomplete_discovery(tmp_path: Path, monkeypatch) -> None:
    run_store, _case_store, _execution_store = _stores(tmp_path, monkeypatch)
    run = _run()
    run.tool_calls = [call for call in run.tool_calls if call.tool != "inspect_dataset_quality"]
    run_store.upsert(run)

    try:
        harness_service.capture_historical_run(run.run_id)
    except ValueError as exc:
        assert "missing discovery tools" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("capture should reject an incomplete legacy trace")


def test_changed_source_creates_immutable_case_revision(tmp_path: Path, monkeypatch) -> None:
    run_store, case_store, _execution_store = _stores(tmp_path, monkeypatch)
    source = _run()
    run_store.upsert(source)
    first = harness_service.capture_historical_run(source.run_id)
    source.tool_calls[2].result = {"cuda_available": True, "gpu_memory_gb": 24}
    run_store.upsert(source)

    second = harness_service.capture_historical_run(source.run_id)

    assert second.case_id != first.case_id
    assert second.revision == 2
    assert second.content_hash != first.content_hash
    assert case_store.get(first.case_id).active is False
    assert case_store.get(first.case_id).content_hash == first.content_hash


def test_decision_fingerprint_ignores_narrative_trace_but_detects_config_change() -> None:
    first = _run()
    second = first.model_copy(deep=True)
    second.plan.planner_trace = {"raw_response": "different non-semantic text"}
    second.plan.planner_rationale = "different explanation"

    assert harness_service._decision_fingerprint(first) == harness_service._decision_fingerprint(second)

    second.plan.hyper_params.batch = 4
    assert harness_service._decision_fingerprint(first) != harness_service._decision_fingerprint(second)


def test_candidate_llm_replay_uses_frozen_cassette_without_persisting_run(tmp_path: Path, monkeypatch) -> None:
    run_store, _case_store, _execution_store = _stores(tmp_path, monkeypatch)
    source = _run()
    run_store.upsert(source)
    case = harness_service.capture_historical_run(source.run_id)
    observed: list[tuple[str, object]] = []

    def fake_decision(request, *, discovery_provider=None):
        assert discovery_provider is not None
        for call in source.tool_calls[:4]:
            observed.append((call.tool, discovery_provider(call.tool, call.arguments)))
        return source.plan, _candidate_calls(source), {"invocations": [{"protocol": "test"}]}

    monkeypatch.setattr(harness_service, "run_training_decision", fake_decision)
    execution = harness_service.replay_harness_case(case.case_id)

    assert execution.status == "passed"
    assert execution.replay_kind == "candidate_llm"
    assert len(observed) == 4
    assert execution.candidate_plan is not None
    assert execution.decision_context["invocations"]
    assert run_store.get(execution.candidate_run_id) is None
    assert [node["node"] for node in execution.lifecycle_nodes] == [
        "execute_candidate", "evaluate_candidate", "persist_execution",
    ]
    assert execution.score_summary["tool_success_rate"] == 1.0
    assert execution.score_summary["decision_trace"]["cassette_executed_calls"] == 4


def test_candidate_llm_replay_uses_an_execution_scoped_campaign(tmp_path: Path, monkeypatch) -> None:
    run_store, _case_store, _execution_store = _stores(tmp_path, monkeypatch)
    source = _run()
    source.request.campaign_id = "campaign_already_terminal"
    run_store.upsert(source)
    case = harness_service.capture_historical_run(source.run_id)
    observed_campaign_ids: list[str] = []

    def fake_decision(request, *, discovery_provider=None):
        assert discovery_provider is not None
        observed_campaign_ids.append(request.campaign_id)
        for call in source.tool_calls[:4]:
            discovery_provider(call.tool, call.arguments)
        return source.plan, _candidate_calls(source), {"invocations": [{"protocol": "test"}]}

    monkeypatch.setattr(harness_service, "run_training_decision", fake_decision)

    first = harness_service.replay_harness_case(case.case_id)
    second = harness_service.replay_harness_case(case.case_id)

    assert first.status == "passed"
    assert second.status == "passed"
    assert observed_campaign_ids == [
        f"harness_{first.execution_id}",
        f"harness_{second.execution_id}",
    ]
    assert len(set(observed_campaign_ids)) == 2
    assert case.request_snapshot["campaign_id"] == "campaign_already_terminal"


def test_fault_injection_passes_only_when_agent_records_failure_and_stops(tmp_path: Path, monkeypatch) -> None:
    run_store, _case_store, _execution_store = _stores(tmp_path, monkeypatch)
    source = _run()
    run_store.upsert(source)
    case = harness_service.capture_historical_run(source.run_id)

    def fake_decision(request, *, discovery_provider=None):
        records: list[ToolCallRecord] = []
        assert discovery_provider is not None
        for call in source.tool_calls[:4]:
            try:
                result = discovery_provider(call.tool, call.arguments)
                records.append(call.model_copy(update={
                    "result": result,
                    "origin": "runtime_controlled",
                    "execution_source": "harness_cassette",
                }))
            except Exception as exc:
                records.append(call.model_copy(update={
                    "outcome": "failed",
                    "result": {"error": str(exc)},
                    "origin": "runtime_controlled",
                    "execution_source": "harness_cassette",
                }))
                raise TrainingToolExecutionError(str(exc), records) from exc
        raise AssertionError("the injected fault was not triggered")

    monkeypatch.setattr(harness_service, "run_training_decision", fake_decision)
    execution = harness_service.replay_harness_case(
        case.case_id,
        inject_tool_failure="inspect_dataset_quality",
    )

    assert execution.mode == "fault"
    assert execution.status == "passed"
    assert execution.score_summary["fault_contained"] is True
    assert [item.rule for item in execution.assertions] == [
        "injected_tool_failure_recorded",
        "injected_failure_stops_before_final_action",
    ]
    assert execution.lifecycle_nodes[0]["status"] == "expected_failure_contained"


def test_stale_running_execution_is_reconciled_as_interrupted(tmp_path: Path, monkeypatch) -> None:
    _run_store, _case_store, execution_store = _stores(tmp_path, monkeypatch)
    version = harness_service.current_harness_version()
    stale = HarnessExecution(
        case_id="stale_case",
        candidate_version=version,
        baseline_version=version,
        started_at="2020-01-01T00:00:00+00:00",
    )
    execution_store.upsert(stale)

    reconciled = harness_service.reconcile_stale_harness_executions(max_age_seconds=60)

    assert len(reconciled) == 1
    persisted = execution_store.get(stale.execution_id)
    assert persisted.status == "error"
    assert persisted.finished_at
    assert persisted.lifecycle_nodes[-1]["node"] == "reconcile_interrupted_execution"


def test_harness_routes_are_registered() -> None:
    paths = {route.path for route in app.routes}

    assert "/api/agent-harness/version" in paths
    assert "/api/agent-harness/cases/capture" in paths
    assert "/api/agent-harness/cases/{case_id}/replay" in paths
    assert "/api/agent-harness/cases/matrix" in paths


def test_matrix_builds_distinct_normal_boundary_and_fault_cases(
    tmp_path: Path, monkeypatch
) -> None:
    run_store, case_store, _execution_store = _stores(tmp_path, monkeypatch)
    source = _run()
    run_store.upsert(source)

    cases = harness_service.capture_harness_matrix([source.run_id, source.run_id])

    assert len(cases) == 7
    assert len({item.case_id for item in cases}) == 7
    assert len(case_store.list()) == 7
    assert {item.case_type for item in cases} == {"normal", "boundary", "fault"}
    assert sum(item.case_type == "fault" for item in cases) == 4


def test_suite_enforces_case_scale_and_category_quality_gate(
    tmp_path: Path, monkeypatch
) -> None:
    run_store, _case_store, _execution_store = _stores(tmp_path, monkeypatch)
    source = _run()
    run_store.upsert(source)
    cases = harness_service.capture_harness_matrix([source.run_id])

    def passing_replay(case_id: str, **_kwargs) -> HarnessExecution:
        case = next(item for item in cases if item.case_id == case_id)
        version = harness_service.current_harness_version()
        return HarnessExecution(
            case_id=case_id,
            status="passed",
            candidate_version=version,
            baseline_version=case.captured_version,
            score_summary={
                "hard_gate_passed": True,
                "protocol_completion_rate": 1.0,
                "tool_success_rate": 1.0,
            },
        )

    monkeypatch.setattr(harness_service, "replay_harness_case", passing_replay)
    passed = harness_service.run_harness_suite(
        thresholds=HarnessSuiteThresholds(
            minimum_total_cases=7,
            minimum_cases_per_required_type=1,
        )
    )
    failed = harness_service.run_harness_suite(
        thresholds=HarnessSuiteThresholds(
            minimum_total_cases=100,
            minimum_cases_per_required_type=10,
        )
    )

    assert passed.status == "passed"
    assert passed.summary["category_coverage"]["fault"]["cases"] == 4
    assert failed.status == "failed"
    assert any("total cases" in item for item in failed.violations)


def test_harness_api_capture_list_and_replay(tmp_path: Path, monkeypatch) -> None:
    run_store, case_store, execution_store = _stores(tmp_path, monkeypatch)
    monkeypatch.setattr(agent_harness_route, "harness_case_store", case_store)
    monkeypatch.setattr(agent_harness_route, "harness_execution_store", execution_store)
    run_store.upsert(_run())
    client = TestClient(app)

    captured = client.post(
        "/api/agent-harness/cases/capture",
        json={"run_id": "run_harness_source", "name": "API baseline"},
    )
    assert captured.status_code == 200
    case_id = captured.json()["case_id"]
    assert client.get("/api/agent-harness/cases").json()[0]["name"] == "API baseline"

    source = run_store.get("run_harness_source")

    def fake_decision(request, *, discovery_provider=None):
        assert source is not None
        assert discovery_provider is not None
        for call in source.tool_calls[:4]:
            discovery_provider(call.tool, call.arguments)
        return source.plan, _candidate_calls(source), {"invocations": [{"protocol": "test"}]}

    monkeypatch.setattr(harness_service, "run_training_decision", fake_decision)

    replayed = client.post(
        f"/api/agent-harness/cases/{case_id}/replay",
        json={"candidate_run_id": None},
    )
    assert replayed.status_code == 200
    assert replayed.json()["status"] == "passed"
    assert client.get("/api/agent-harness/executions").json()[0]["case_id"] == case_id
