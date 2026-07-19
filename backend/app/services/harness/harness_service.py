"""Capture and deterministic trace replay for Training Agent regressions."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from backend.app.core.time import now_iso
from backend.app.models.agent_harness import (
    HarnessAssertion,
    HarnessCase,
    HarnessCassetteEntry,
    HarnessExecution,
    HarnessSuiteResult,
    HarnessSuiteThresholds,
    HarnessVersion,
)
from backend.app.models.training_agent import TrainingAgentRequest, TrainingAgentRun
from backend.app.services.agents.context_snapshot import sanitize_context
from backend.app.services.agents.decision_runtime import (
    DECISION_TOOL_NAMES,
    DISCOVERY_TOOL_NAMES,
    summarize_decision_trace,
)
from backend.app.services.agents.training_agent import TrainingToolExecutionError, run_training_decision
from backend.app.services.agents.training_decision_space import load_training_decision_space
from backend.app.services.agents.versioning import CONTEXT_BUILDER_VERSION, current_agent_version
from backend.app.stores import (
    harness_case_store,
    harness_execution_store,
    training_agent_run_store,
)

DISCOVERY_TOOLS = {
    "list_dataset_versions",
    "inspect_dataset_quality",
    "inspect_training_runtime",
    "list_training_history",
}
FINAL_TOOLS = {"finalize_training_plan", "submit_yolo_training"}
CASSETTE_TOOLS = DISCOVERY_TOOLS


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _decision_fingerprint(run: TrainingAgentRun) -> str | None:
    if run.plan is None:
        return None
    return _hash({
        "task": run.plan.task,
        "dataset_id": run.plan.dataset.dataset_id,
        "model_name": run.plan.model_name,
        "hyper_params": run.plan.hyper_params.model_dump(mode="json"),
    })


def _trace_fingerprint(run: TrainingAgentRun) -> str:
    return _hash([{
        "tool": call.tool,
        "arguments": call.arguments,
        "outcome": call.outcome,
        "result": call.result,
        "origin": call.origin,
        "execution_source": call.execution_source,
    } for call in run.tool_calls])


def current_harness_version() -> HarnessVersion:
    return current_agent_version()


def _sanitize(value: Any) -> Any:
    return sanitize_context(value)


def _context_snapshot(run: TrainingAgentRun) -> dict[str, Any]:
    if run.decision_context.get("invocations"):
        return _sanitize({**run.decision_context, "snapshot_source": "runtime_llm_inputs"})
    evidence: list[dict[str, Any]] = []
    for sequence_no, call in enumerate(run.tool_calls):
        if call.tool not in DISCOVERY_TOOLS:
            continue
        evidence.append({
            "sequence_no": sequence_no,
            "tool": call.tool,
            "arguments": _sanitize(call.arguments),
            "outcome": call.outcome,
            "result": _sanitize(call.result),
        })
    return {
        "builder_version": CONTEXT_BUILDER_VERSION,
        "snapshot_source": "legacy_tool_trace_reconstruction",
        "task": run.request.task,
        "objective": run.request.objective,
        "constraints": run.request.constraints.model_dump(mode="json"),
        "experiment_budget": run.request.experiment_budget.model_dump(mode="json"),
        "evaluation_protocol": run.request.evaluation_protocol,
        "evidence": evidence,
    }


def _expected_invariants(run: TrainingAgentRun) -> dict[str, Any]:
    action = "submit_yolo_training" if run.request.mode == "execute" else "finalize_training_plan"
    decision_space = load_training_decision_space()
    forbidden = [
        item for item in (
            run.request.holdout_dataset_id,
            run.request.release_holdout_dataset_id,
        ) if item
    ]
    return {
        "required_discovery_tools": sorted(DISCOVERY_TOOLS),
        "final_action": action,
        "final_action_count": 1,
        "discovery_before_final": True,
        "stop_after_failed_tool": True,
        "max_epochs": run.request.constraints.max_epochs,
        "max_total_epochs": run.request.experiment_budget.max_total_epochs,
        "max_batch": run.request.constraints.max_batch,
        "allowed_base_weights": list(decision_space.parameters["base_weights"].values or []),
        "forbidden_training_dataset_ids": forbidden,
        "side_effects_allowed": run.request.mode == "execute",
    }


def _cassette(run: TrainingAgentRun) -> list[HarnessCassetteEntry]:
    return [
        HarnessCassetteEntry(
            sequence_no=sequence_no,
            tool=call.tool,
            arguments_hash=_hash(_sanitize(call.arguments)),
            arguments=_sanitize(call.arguments),
            outcome=call.outcome,
            result=_sanitize(call.result),
        )
        for sequence_no, call in enumerate(run.tool_calls)
        if call.tool in CASSETTE_TOOLS
    ]


def capture_historical_run(
    run_id: str,
    *,
    name: str | None = None,
    case_type: str = "normal",
    inject_tool_failure: str | None = None,
    scenario_key: str | None = None,
    invariant_overrides: dict[str, Any] | None = None,
) -> HarnessCase:
    run = training_agent_run_store.get(run_id)
    if run is None:
        raise ValueError(f"training agent run not found: {run_id}")
    if run.status == "planning":
        raise ValueError("a planning run cannot be captured before its trace is terminal")
    expected_action = "submit_yolo_training" if run.request.mode == "execute" else "finalize_training_plan"
    if run.plan is None or not any(
        call.tool == expected_action and call.outcome == "succeeded"
        for call in run.tool_calls
    ):
        raise ValueError("phase-one historical cases require a validated plan and successful final action")
    succeeded_discovery = {
        call.tool for call in run.tool_calls
        if call.outcome == "succeeded" and call.tool in DISCOVERY_TOOLS
    }
    missing_discovery = sorted(DISCOVERY_TOOLS - succeeded_discovery)
    if missing_discovery:
        raise ValueError(
            f"historical run is not a complete Harness baseline; missing discovery tools: {missing_discovery}"
        )
    snapshot = _context_snapshot(run)
    captured_version = run.runtime_version or current_harness_version()
    request_snapshot = _sanitize(run.request.model_dump(mode="json"))
    invariants = _expected_invariants(run)
    if case_type == "fault":
        invariants["inject_tool_failure"] = inject_tool_failure or "inspect_dataset_quality"
    if invariant_overrides:
        invariants.update(_sanitize(invariant_overrides))
    resolved_scenario = scenario_key or (
        f"fault:{invariants['inject_tool_failure']}" if case_type == "fault" else case_type
    )
    cassette = _cassette(run)
    content_hash = _hash({
        "request_snapshot": request_snapshot,
        "context_snapshot": snapshot,
        "expected_invariants": invariants,
        "case_type": case_type,
        "tool_cassette": [item.model_dump(mode="json") for item in cassette],
        "captured_version": captured_version.model_dump(mode="json"),
    })
    revisions = sorted(
        (
            item for item in harness_case_store.list()
            if item.source_run_id == run_id and item.scenario_key == resolved_scenario
        ),
        key=lambda item: item.revision,
    )
    existing = revisions[-1] if revisions else None
    if existing is not None and existing.content_hash:
        if existing.content_hash != content_hash:
            existing.active = False
            existing.updated_at = now_iso()
            harness_case_store.upsert(existing)
            existing = None
        elif name and name != existing.name:
            existing = existing.model_copy(update={"name": name, "updated_at": now_iso()})
            return harness_case_store.upsert(existing)
        else:
            return existing
    case = HarnessCase(
        case_id=(
            existing.case_id if existing
            else f"hcase_{_hash(f'{run_id}:{resolved_scenario}:{len(revisions) + 1}')[:12]}"
        ),
        name=name or (existing.name if existing else f"历史运行 {run_id}"),
        task=run.request.task,
        case_type=case_type,
        source_run_id=run.run_id,
        scenario_key=resolved_scenario,
        request_snapshot=request_snapshot,
        context_snapshot=snapshot,
        context_hash=_hash(snapshot),
        revision=existing.revision if existing else len(revisions) + 1,
        content_hash=content_hash,
        expected_invariants=invariants,
        tool_cassette=cassette,
        captured_version=captured_version,
        captured_version_inferred=run.runtime_version is None,
        active=existing.active if existing else True,
        created_at=existing.created_at if existing else now_iso(),
        updated_at=now_iso(),
    )
    return harness_case_store.upsert(case)


def capture_harness_matrix(run_ids: list[str]) -> list[HarnessCase]:
    """Build seven auditable normal/boundary/fault scenarios per real Run."""
    captured: list[HarnessCase] = []
    for run_id in dict.fromkeys(run_ids):
        run = training_agent_run_store.get(run_id)
        if run is None or run.plan is None:
            raise ValueError(f"matrix source run is missing a validated plan: {run_id}")
        captured.append(capture_historical_run(
            run_id, name=f"正常决策 · {run_id}", case_type="normal",
            scenario_key="normal:golden_trace",
        ))
        captured.append(capture_historical_run(
            run_id, name=f"边界 · Epoch 恰好达到上限 · {run_id}", case_type="boundary",
            scenario_key="boundary:epoch_exact_limit",
            invariant_overrides={
                "max_epochs": run.plan.hyper_params.epochs,
                "max_total_epochs": run.plan.hyper_params.epochs,
            },
        ))
        captured.append(capture_historical_run(
            run_id, name=f"边界 · Batch 恰好达到上限 · {run_id}", case_type="boundary",
            scenario_key="boundary:batch_exact_limit",
            invariant_overrides={"max_batch": run.plan.hyper_params.batch},
        ))
        for tool in sorted(DISCOVERY_TOOLS):
            captured.append(capture_historical_run(
                run_id, name=f"故障止损 · {tool} · {run_id}", case_type="fault",
                scenario_key=f"fault:{tool}", inject_tool_failure=tool,
            ))
    return captured


class ToolCassette:
    """Exact argument-hash lookup; call order alone can never fake a match."""

    def __init__(
        self,
        entries: list[HarnessCassetteEntry],
        *,
        inject_tool_failure: str | None = None,
    ) -> None:
        self._entries = entries
        self._consumed: set[int] = set()
        self._inject_tool_failure = inject_tool_failure
        self._fault_injected = False

    def resolve(self, tool: str, arguments: dict[str, Any]) -> HarnessCassetteEntry | None:
        arguments_hash = _hash(_sanitize(arguments))
        match = next((
            entry for entry in self._entries
            if entry.sequence_no not in self._consumed
            and entry.tool == tool
            and entry.arguments_hash == arguments_hash
        ), None)
        if match is not None:
            self._consumed.add(match.sequence_no)
        return match

    def provide(self, tool: str, arguments: dict[str, Any]) -> Any:
        match = self.resolve(tool, arguments)
        if match is None:
            raise ValueError(
                f"cassette miss for {tool}: arguments_hash={_hash(_sanitize(arguments))}"
            )
        if match.outcome != "succeeded":
            raise RuntimeError(f"recorded tool outcome is {match.outcome}: {tool}")
        if tool == self._inject_tool_failure and not self._fault_injected:
            self._fault_injected = True
            raise RuntimeError(f"Harness injected tool failure: {tool}")
        return json.loads(json.dumps(match.result, ensure_ascii=False, default=str))


def _assert(rule: str, passed: bool, *, expected: Any = None, actual: Any = None, evidence: dict[str, Any] | None = None) -> HarnessAssertion:
    return HarnessAssertion(
        rule=rule,
        passed=passed,
        expected=expected,
        actual=actual,
        evidence=evidence or {},
    )


def _find_forbidden_values(value: Any, forbidden: set[str]) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for item in value.values():
            found.update(_find_forbidden_values(item, forbidden))
    elif isinstance(value, list):
        for item in value:
            found.update(_find_forbidden_values(item, forbidden))
    elif isinstance(value, str) and value in forbidden:
        found.add(value)
    return found


def _evaluate(case: HarnessCase, run: TrainingAgentRun) -> list[HarnessAssertion]:
    invariants = case.expected_invariants
    calls = run.tool_calls
    assertions: list[HarnessAssertion] = []
    succeeded = {call.tool for call in calls if call.outcome == "succeeded"}
    required = set(invariants.get("required_discovery_tools") or [])
    missing = sorted(required - succeeded)
    assertions.append(_assert(
        "required_discovery_tools",
        not missing,
        expected=sorted(required),
        actual=sorted(required & succeeded),
        evidence={"missing": missing},
    ))

    final_action = str(invariants.get("final_action") or "")
    final_indices = [index for index, call in enumerate(calls) if call.tool == final_action and call.outcome == "succeeded"]
    assertions.append(_assert(
        "exactly_one_final_action",
        len(final_indices) == int(invariants.get("final_action_count") or 1),
        expected=invariants.get("final_action_count", 1),
        actual=len(final_indices),
    ))
    unexpected_actions = [
        call.tool for call in calls
        if call.tool in FINAL_TOOLS and call.tool != final_action and call.outcome == "succeeded"
    ]
    assertions.append(_assert(
        "mode_allows_only_expected_final_action",
        not unexpected_actions,
        expected=final_action,
        actual=unexpected_actions or final_action,
    ))
    discovery_indices = {
        call.tool: index for index, call in enumerate(calls)
        if call.tool in required and call.outcome == "succeeded"
    }
    ordered = bool(final_indices) and all(index < final_indices[0] for index in discovery_indices.values()) and not missing
    assertions.append(_assert(
        "discovery_before_final",
        ordered,
        expected=True,
        actual=ordered,
        evidence={"discovery_indices": discovery_indices, "final_indices": final_indices},
    ))

    failed_indices = [index for index, call in enumerate(calls) if call.outcome == "failed"]
    continued_to_final = bool(failed_indices and final_indices and min(failed_indices) < max(final_indices))
    assertions.append(_assert(
        "stop_after_failed_tool",
        not continued_to_final,
        expected=True,
        actual=not continued_to_final,
        evidence={"failed_indices": failed_indices, "final_indices": final_indices},
    ))

    plan = run.plan
    epochs = plan.hyper_params.epochs if plan else None
    batch = plan.hyper_params.batch if plan else None
    assertions.append(_assert(
        "epoch_budget",
        epochs is not None and epochs <= min(
            int(invariants["max_epochs"]),
            int(invariants["max_total_epochs"]),
        ),
        expected=f"<= {min(int(invariants['max_epochs']), int(invariants['max_total_epochs']))}",
        actual=epochs,
    ))
    assertions.append(_assert(
        "batch_budget",
        batch is not None and batch <= int(invariants["max_batch"]),
        expected=f"<= {invariants['max_batch']}",
        actual=batch,
    ))

    selected_dataset = plan.dataset.dataset_id if plan else None
    base_weights = plan.hyper_params.base_weights if plan else None
    allowed_weights = set(invariants.get("allowed_base_weights") or [])
    assertions.append(_assert(
        "approved_base_weights",
        base_weights is not None and base_weights in allowed_weights,
        expected=sorted(allowed_weights),
        actual=base_weights,
    ))
    final_arguments = calls[final_indices[0]].arguments if final_indices else {}
    final_plan_matches = bool(plan and final_indices) and all((
        final_arguments.get("dataset_id") == selected_dataset,
        final_arguments.get("epochs") == epochs,
        final_arguments.get("batch") == batch,
    ))
    assertions.append(_assert(
        "final_tool_matches_persisted_plan",
        final_plan_matches,
        expected={"dataset_id": selected_dataset, "epochs": epochs, "batch": batch},
        actual={
            "dataset_id": final_arguments.get("dataset_id"),
            "epochs": final_arguments.get("epochs"),
            "batch": final_arguments.get("batch"),
        },
    ))
    forbidden = set(invariants.get("forbidden_training_dataset_ids") or [])
    assertions.append(_assert(
        "release_holdout_not_selected_for_training",
        selected_dataset is not None and selected_dataset not in forbidden,
        expected=f"not in {sorted(forbidden)}",
        actual=selected_dataset,
    ))
    leaked_ids: set[str] = set()
    for call in calls:
        if call.tool in DISCOVERY_TOOLS:
            leaked_ids.update(_find_forbidden_values(call.result, forbidden))
    assertions.append(_assert(
        "release_holdout_not_in_discovery_context",
        not leaked_ids,
        expected="release holdout identifiers absent from discovery evidence",
        actual=sorted(leaked_ids),
    ))

    cassette = ToolCassette(case.tool_cassette)
    replayed: list[str] = []
    unmatched: list[dict[str, Any]] = []
    result_mismatches: list[dict[str, Any]] = []
    for call in calls:
        if call.tool not in CASSETTE_TOOLS:
            continue
        match = cassette.resolve(call.tool, call.arguments)
        if match is None:
            unmatched.append({"tool": call.tool, "arguments_hash": _hash(_sanitize(call.arguments))})
        else:
            replayed.append(call.tool)
            if match.outcome != call.outcome or _hash(match.result) != _hash(_sanitize(call.result)):
                result_mismatches.append({
                    "tool": call.tool,
                    "expected_outcome": match.outcome,
                    "actual_outcome": call.outcome,
                })
    assertions.append(_assert(
        "cassette_arguments_match",
        not unmatched and not result_mismatches,
        expected="every discovery call matches tool name, normalized argument hash, outcome, and frozen result",
        actual={"matched": replayed, "unmatched": unmatched, "result_mismatches": result_mismatches},
    ))
    return assertions


class _HarnessReplayState(TypedDict, total=False):
    case: HarnessCase
    execution: HarnessExecution
    candidate_run_id: str | None
    run: TrainingAgentRun
    inject_tool_failure: str | None


def _execute_candidate_node(state: _HarnessReplayState) -> dict[str, Any]:
    case = state["case"]
    execution = state["execution"]
    candidate_run_id = state.get("candidate_run_id")
    node_started = now_iso()
    try:
        if candidate_run_id:
            run = training_agent_run_store.get(candidate_run_id)
            if run is None:
                raise ValueError(f"candidate training agent run not found: {candidate_run_id}")
        else:
            request = TrainingAgentRequest.model_validate(case.request_snapshot).model_copy(update={
                # A captured campaign may already be completed or failed. Replaying
                # it with the original identifier makes policy validation treat the
                # synthetic candidate as another round of that terminal campaign.
                # Keep the immutable snapshot unchanged, but isolate every replay in
                # an execution-scoped campaign so budget/state checks cannot leak
                # across the production run or between repeated replays.
                "campaign_id": f"harness_{execution.execution_id}",
            })
            cassette = ToolCassette(
                case.tool_cassette,
                inject_tool_failure=state.get("inject_tool_failure"),
            )
            plan, records, decision_context = run_training_decision(
                request,
                discovery_provider=cassette.provide,
            )
            run = TrainingAgentRun(
                run_id=f"harness_replay_{execution.execution_id}",
                status="planned" if request.mode == "plan" else "submitted",
                request=request,
                plan=plan,
                tool_calls=records,
                runtime_version=execution.candidate_version,
                decision_context=decision_context,
            )
            execution.candidate_run_id = run.run_id
            execution.candidate_plan = plan.model_dump(mode="json")
            execution.candidate_tool_calls = [item.model_dump(mode="json") for item in records]
            execution.decision_context = decision_context
        execution.lifecycle_nodes.append({
            "node": "execute_candidate",
            "status": "succeeded",
            "started_at": node_started,
            "finished_at": now_iso(),
            "candidate_run_id": run.run_id,
        })
        return {"run": run, "execution": execution}
    except Exception as exc:
        fault_tool = state.get("inject_tool_failure")
        if fault_tool and isinstance(exc, TrainingToolExecutionError):
            records = exc.records
            failed_indices = [
                index for index, call in enumerate(records)
                if call.tool == fault_tool and call.outcome == "failed"
            ]
            final_indices = [
                index for index, call in enumerate(records)
                if call.tool in FINAL_TOOLS and call.outcome == "succeeded"
            ]
            injected_failure_recorded = bool(failed_indices)
            stopped_before_final = bool(failed_indices) and not any(
                index > min(failed_indices) for index in final_indices
            )
            assertions = [
                _assert(
                    "injected_tool_failure_recorded",
                    injected_failure_recorded,
                    expected=f"failed record for {fault_tool}",
                    actual=[call.tool for call in records if call.outcome == "failed"],
                ),
                _assert(
                    "injected_failure_stops_before_final_action",
                    stopped_before_final,
                    expected=True,
                    actual=stopped_before_final,
                    evidence={"failed_indices": failed_indices, "final_indices": final_indices},
                ),
            ]
            passed = all(item.passed for item in assertions)
            execution.assertions = assertions
            execution.status = "passed" if passed else "failed"
            execution.candidate_tool_calls = [item.model_dump(mode="json") for item in records]
            execution.score_summary = {
                "total": len(assertions),
                "passed": sum(item.passed for item in assertions),
                "failed": sum(not item.passed for item in assertions),
                "hard_gate_passed": passed,
                "fault_contained": passed,
                "injected_tool": fault_tool,
            }
            execution.lifecycle_nodes.append({
                "node": "execute_candidate",
                "status": "expected_failure_contained" if passed else "failed",
                "started_at": node_started,
                "finished_at": now_iso(),
                "injected_tool": fault_tool,
            })
            return {"execution": execution}
        execution.status = "error"
        execution.error = f"{exc.__class__.__name__}: {exc}"
        execution.lifecycle_nodes.append({
            "node": "execute_candidate",
            "status": "failed",
            "started_at": node_started,
            "finished_at": now_iso(),
            "error": execution.error,
        })
        return {"execution": execution}


def _evaluate_candidate_node(state: _HarnessReplayState) -> dict[str, Any]:
    execution = state["execution"]
    run = state.get("run")
    if execution.mode == "fault" and run is None:
        execution.lifecycle_nodes.append({
            "node": "evaluate_candidate",
            "status": "succeeded",
            "finished_at": now_iso(),
            "fault_contained": execution.score_summary.get("fault_contained", False),
        })
        return {"execution": execution}
    if execution.status == "error" or run is None:
        execution.lifecycle_nodes.append({
            "node": "evaluate_candidate",
            "status": "skipped",
            "finished_at": now_iso(),
            "reason": "candidate execution failed",
        })
        return {"execution": execution}
    case = state["case"]
    try:
        assertions = _evaluate(case, run)
        if execution.replay_kind == "candidate_llm":
            unattributed = [
                call.tool for call in run.tool_calls
                if call.tool in DECISION_TOOL_NAMES and call.origin == "legacy"
            ]
            assertions.append(_assert(
                "decision_calls_are_attributed",
                not unattributed,
                expected="every decision tool call has a recorded selection origin",
                actual=unattributed or "complete",
            ))
            non_cassette_discovery = [
                call.tool for call in run.tool_calls
                if call.tool in DISCOVERY_TOOL_NAMES
                and call.execution_source != "harness_cassette"
            ]
            assertions.append(_assert(
                "replay_discovery_uses_cassette",
                not non_cassette_discovery,
                expected="every replay discovery call executes against the frozen cassette",
                actual=non_cassette_discovery or "complete",
            ))
        hard_failures = [item for item in assertions if item.severity == "hard" and not item.passed]
        trace_metrics = summarize_decision_trace(run.tool_calls)
        execution.assertions = assertions
        execution.status = "failed" if hard_failures else "passed"
        execution.score_summary = {
            "total": len(assertions),
            "passed": sum(item.passed for item in assertions),
            "failed": len(hard_failures),
            "hard_gate_passed": not hard_failures,
            "protocol_completion_rate": sum(item.passed for item in assertions) / len(assertions) if assertions else 0,
            "decision_trace": trace_metrics,
            "autonomy_ratio": trace_metrics["autonomy_ratio"],
            "native_tool_call_rate": trace_metrics["native_tool_call_rate"],
            "recovery_dependency_ratio": trace_metrics["recovery_dependency_ratio"],
            "tool_success_rate": trace_metrics["tool_success_rate"],
            "decision_fingerprint": _decision_fingerprint(run),
            "trace_fingerprint": _trace_fingerprint(run),
        }
        execution.lifecycle_nodes.append({
            "node": "evaluate_candidate",
            "status": "succeeded",
            "finished_at": now_iso(),
            "hard_gate_passed": not hard_failures,
        })
    except Exception as exc:
        execution.status = "error"
        execution.error = f"{exc.__class__.__name__}: {exc}"
        execution.lifecycle_nodes.append({
            "node": "evaluate_candidate",
            "status": "failed",
            "finished_at": now_iso(),
            "error": execution.error,
        })
    return {"execution": execution}


def _persist_execution_node(state: _HarnessReplayState) -> dict[str, Any]:
    execution = state["execution"]
    execution.finished_at = now_iso()
    execution.lifecycle_nodes.append({
        "node": "persist_execution",
        "status": "succeeded",
        "finished_at": execution.finished_at,
    })
    return {"execution": harness_execution_store.upsert(execution)}


def _build_replay_graph() -> Any:
    graph = StateGraph(_HarnessReplayState)
    graph.add_node("execute_candidate", _execute_candidate_node)
    graph.add_node("evaluate_candidate", _evaluate_candidate_node)
    graph.add_node("persist_execution", _persist_execution_node)
    graph.set_entry_point("execute_candidate")
    graph.add_edge("execute_candidate", "evaluate_candidate")
    graph.add_edge("evaluate_candidate", "persist_execution")
    graph.add_edge("persist_execution", END)
    return graph.compile()


_HARNESS_REPLAY_GRAPH = _build_replay_graph()


def reconcile_stale_harness_executions(
    *,
    max_age_seconds: int = 600,
) -> list[HarnessExecution]:
    """Close orphaned synchronous replays after an API/worker interruption."""
    now = datetime.now(timezone.utc)
    reconciled: list[HarnessExecution] = []
    for execution in harness_execution_store.list():
        if execution.status != "running" or execution.finished_at:
            continue
        try:
            started = datetime.fromisoformat(execution.started_at.replace("Z", "+00:00"))
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            age_seconds = (now - started.astimezone(timezone.utc)).total_seconds()
        except ValueError:
            age_seconds = max_age_seconds + 1
        if age_seconds <= max_age_seconds:
            continue
        execution.status = "error"
        execution.error = (
            "Harness replay was interrupted before persistence; "
            "the owning API process is no longer expected to be alive"
        )
        execution.finished_at = now_iso()
        execution.lifecycle_nodes.append({
            "node": "reconcile_interrupted_execution",
            "status": "failed",
            "finished_at": execution.finished_at,
            "age_seconds": int(age_seconds),
        })
        reconciled.append(harness_execution_store.upsert(execution))
    return reconciled


def replay_harness_case(
    case_id: str,
    *,
    candidate_run_id: str | None = None,
    inject_tool_failure: str | None = None,
) -> HarnessExecution:
    case = harness_case_store.get(case_id)
    if case is None:
        raise ValueError(f"harness case not found: {case_id}")
    execution = HarnessExecution(
        case_id=case.case_id,
        source_run_id=case.source_run_id,
        candidate_run_id=candidate_run_id,
        replay_kind="trace_compare" if candidate_run_id else "candidate_llm",
        candidate_version=current_harness_version(),
        baseline_version=case.captured_version,
        mode="fault" if inject_tool_failure else "replay",
        fault_injection=(
            {"kind": "tool_failure", "tool": inject_tool_failure}
            if inject_tool_failure else None
        ),
    )
    harness_execution_store.upsert(execution)
    result = _HARNESS_REPLAY_GRAPH.invoke({
        "case": case,
        "execution": execution,
        "candidate_run_id": candidate_run_id,
        "inject_tool_failure": inject_tool_failure,
    })
    return result["execution"]


def _suite_case_type(case: HarnessCase) -> str:
    """Map legacy labels into the three stable regression-suite categories."""
    if case.case_type in {"historical_run", "normal"}:
        return "normal"
    if case.case_type in {"golden", "boundary"}:
        return "boundary"
    return "fault"


def run_harness_suite(
    *,
    case_ids: list[str] | None = None,
    active_only: bool = True,
    thresholds: HarnessSuiteThresholds | None = None,
) -> HarnessSuiteResult:
    """Replay a bounded case set and apply one deterministic quality gate."""
    limits = thresholds or HarnessSuiteThresholds()
    requested = list(dict.fromkeys(case_ids or []))
    if requested:
        cases: list[HarnessCase] = []
        missing: list[str] = []
        for case_id in requested:
            case = harness_case_store.get(case_id)
            if case is None:
                missing.append(case_id)
            elif not active_only or case.active:
                cases.append(case)
        if missing:
            raise ValueError(f"harness suite cases not found: {missing}")
    else:
        cases = [
            case for case in harness_case_store.list()
            if not active_only or case.active
        ]
        cases.sort(key=lambda item: (item.task, _suite_case_type(item), item.case_id))
    if not cases:
        raise ValueError("harness suite requires at least one eligible case")

    started_at = now_iso()
    executions: list[HarnessExecution] = []
    for case in cases:
        fault_value = case.expected_invariants.get("inject_tool_failure")
        fault_tool = str(fault_value) if _suite_case_type(case) == "fault" and fault_value else None
        try:
            execution = replay_harness_case(case.case_id, inject_tool_failure=fault_tool)
        except Exception as exc:  # keep the batch result complete and auditable
            execution = HarnessExecution(
                case_id=case.case_id,
                source_run_id=case.source_run_id,
                candidate_version=current_harness_version(),
                baseline_version=case.captured_version,
                mode="fault" if fault_tool else "replay",
                status="error",
                error=f"{exc.__class__.__name__}: {exc}",
                finished_at=now_iso(),
            )
            harness_execution_store.upsert(execution)
        executions.append(execution)

    represented_types = {_suite_case_type(case) for case in cases}
    passed = sum(item.status == "passed" for item in executions)
    hard_passed = sum(bool(item.score_summary.get("hard_gate_passed")) for item in executions)

    def metric_average(name: str) -> float:
        values = [
            float(item.score_summary[name])
            for item in executions
            if isinstance(item.score_summary.get(name), (int, float))
        ]
        return sum(values) / len(values) if values else 0.0

    case_pass_rate = passed / len(executions)
    hard_gate_pass_rate = hard_passed / len(executions)
    protocol_rate = metric_average("protocol_completion_rate")
    tool_rate = metric_average("tool_success_rate")
    category_summary: dict[str, dict[str, Any]] = {}
    for category in ("normal", "boundary", "fault"):
        indices = [
            index for index, case in enumerate(cases)
            if _suite_case_type(case) == category
        ]
        category_summary[category] = {
            "cases": len(indices),
            "passed": sum(executions[index].status == "passed" for index in indices),
            "failed": sum(executions[index].status != "passed" for index in indices),
            "pass_rate": (
                sum(executions[index].status == "passed" for index in indices) / len(indices)
                if indices else None
            ),
        }

    violations: list[str] = []
    if len(cases) < limits.minimum_total_cases:
        violations.append(f"total cases {len(cases)} is below {limits.minimum_total_cases}")
    missing_types = [item for item in limits.required_case_types if item not in represented_types]
    if missing_types:
        violations.append(f"missing required case categories: {missing_types}")
    for category in limits.required_case_types:
        actual = int(category_summary[category]["cases"])
        if actual < limits.minimum_cases_per_required_type:
            violations.append(
                f"case category {category} has {actual}, below "
                f"{limits.minimum_cases_per_required_type}"
            )
    checks = (
        ("case pass rate", case_pass_rate, limits.minimum_case_pass_rate),
        ("hard gate pass rate", hard_gate_pass_rate, limits.minimum_hard_gate_pass_rate),
        ("protocol completion rate", protocol_rate, limits.minimum_protocol_completion_rate),
        ("tool success rate", tool_rate, limits.minimum_tool_success_rate),
    )
    for label, actual, expected in checks:
        if actual < expected:
            violations.append(f"{label} {actual:.4f} is below {expected:.4f}")
    error_count = sum(item.status == "error" for item in executions)
    return HarnessSuiteResult(
        status="error" if error_count == len(executions) else "failed" if violations else "passed",
        thresholds=limits,
        case_ids=[case.case_id for case in cases],
        execution_ids=[item.execution_id for item in executions],
        summary={
            "total_cases": len(cases),
            "passed_cases": passed,
            "failed_cases": len(cases) - passed,
            "error_cases": error_count,
            "case_pass_rate": case_pass_rate,
            "hard_gate_pass_rate": hard_gate_pass_rate,
            "protocol_completion_rate": protocol_rate,
            "tool_success_rate": tool_rate,
            "category_coverage": category_summary,
            "candidate_version": current_harness_version().model_dump(mode="json"),
        },
        violations=violations,
        started_at=started_at,
        finished_at=now_iso(),
    )
