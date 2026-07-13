from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.models.experiment import ExperimentBudget, ExperimentRecord
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.models.training_agent import TrainingAgentConstraints, TrainingAgentRequest, TrainingAgentRun
from backend.app.services.agents import training_agent
from backend.app.services.agents.training_agent import analyze_training_job, build_training_plan, run_training_agent


@pytest.fixture(autouse=True)
def _avoid_persisting_agent_runs(monkeypatch):
    monkeypatch.setattr(training_agent.training_agent_run_store, "upsert", lambda run: run)


def _dataset(dataset_id: str, *, task: str = "water_leak", count: int = 1200) -> DatasetVersion:
    return DatasetVersion(
        dataset_id=dataset_id,
        task=task,
        sample_count=count,
        classes=["water_leak"],
        split=DatasetSplit(
            train_sample_ids=[f"train_{i}" for i in range(max(1, count - 20))],
            val_sample_ids=[f"val_{i}" for i in range(20)],
        ),
        is_holdout_locked=False,
    )


def test_agent_selects_best_dataset_and_clamps_parameters(monkeypatch):
    datasets = [_dataset("small", count=100), _dataset("large", count=2500)]
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: datasets)
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda item_id: next(d for d in datasets if d.dataset_id == item_id))
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": False})

    plan, calls = build_training_plan(
        TrainingAgentRequest(
            task="water_leak",
            use_llm_planner=False,
            constraints=TrainingAgentConstraints(max_epochs=40, max_batch=6, seed=17),
        )
    )

    assert plan.dataset.dataset_id == "large"
    assert plan.hyper_params.epochs == 40
    assert plan.hyper_params.batch == 4
    assert plan.hyper_params.seed == 17
    assert any(call.tool == "select_dataset" for call in calls)


def test_agent_rejects_task_mismatch(monkeypatch):
    dataset = _dataset("wrong", task="person_detect")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)

    run = run_training_agent(TrainingAgentRequest(task="water_leak", dataset_id="wrong", use_llm_planner=False))

    assert run.status == "failed"
    assert "task mismatch" in (run.error or "")


def test_execute_exports_submits_and_analyzes(monkeypatch, tmp_path: Path):
    dataset = _dataset("selected")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": False})
    experiment = type("Experiment", (), {"experiment_id": "exp_test", "job_id": None, "status": "planned"})()
    monkeypatch.setattr(training_agent, "create_experiment", lambda *_args, **_kwargs: experiment)
    monkeypatch.setattr(training_agent.experiment_store, "upsert", lambda item: item)
    monkeypatch.setattr(training_agent, "complete_experiment", lambda item, job, metrics: item)
    monkeypatch.setattr(
        training_agent,
        "export_dataset",
        lambda _: type("Export", (), {"train_count": 1180, "val_count": 20})(),
    )

    def submit(req):
        return TrainingJob(
            job_id="job_agent_test",
            dataset_id=req.dataset_id,
            task=req.task,
            status="succeeded",
            dry_run=True,
            result_metrics={"metrics/mAP50(B)": 0.86, "metrics/precision(B)": 0.91, "metrics/recall(B)": 0.70},
        )

    monkeypatch.setattr(training_agent, "reconcile_job", lambda job: job)
    run = run_training_agent(
        TrainingAgentRequest(task="water_leak", mode="execute", dry_run=True, use_llm_planner=False),
        submitter=submit,
    )

    assert run.status == "completed"
    assert run.job_id == "job_agent_test"
    assert run.analysis is not None
    assert run.analysis.normalized_metrics["map50"] == 0.86
    assert any("recall trails precision" in risk for risk in run.analysis.risks)
    assert [call.tool for call in run.tool_calls][-2:] == ["export_yolo_dataset", "submit_yolo_training"]


def test_submission_failure_rejects_planned_experiment(monkeypatch):
    dataset = _dataset("selected")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True})
    experiment = type("Experiment", (), {
        "experiment_id": "exp_failed_submit", "job_id": None, "status": "planned",
        "decision": "pending", "stop_reason": None, "updated_at": "",
    })()
    persisted = []
    monkeypatch.setattr(training_agent, "create_experiment", lambda *_args, **_kwargs: experiment)
    monkeypatch.setattr(training_agent.experiment_store, "upsert", lambda item: persisted.append(item) or item)
    monkeypatch.setattr(
        training_agent,
        "export_dataset",
        lambda _: type("Export", (), {"train_count": 1180, "val_count": 20})(),
    )

    run = run_training_agent(
        TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=False),
        submitter=lambda _req: (_ for _ in ()).throw(RuntimeError("queue unavailable")),
    )

    assert run.status == "failed"
    assert experiment.status == "rejected"
    assert experiment.decision == "stop"
    assert "queue unavailable" in experiment.stop_reason
    assert persisted[-1] is experiment


def test_analysis_reports_failed_job(monkeypatch):
    job = TrainingJob(job_id="failed", dataset_id="ds", status="failed", error="CUDA out of memory")
    monkeypatch.setattr(training_agent, "reconcile_job", lambda value: value)

    report = analyze_training_job(job)

    assert report.ready_for_review is False
    assert "CUDA out of memory" in report.risks
    assert report.next_actions


def test_analysis_treats_cancelled_job_as_terminal(monkeypatch):
    job = TrainingJob(job_id="cancelled", dataset_id="ds", status="cancelled")
    monkeypatch.setattr(training_agent, "reconcile_job", lambda value: value)

    report = analyze_training_job(job)

    assert report.status == "cancelled"
    assert report.headline == "Training was cancelled."
    assert report.ready_for_review is False


def test_plan_endpoint(monkeypatch):
    dataset = _dataset("api_ds")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": False})

    response = TestClient(app).post(
        "/api/training-agent/runs",
        json={"task": "water_leak", "mode": "plan", "use_llm_planner": False, "constraints": {"max_epochs": 25}},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "planned"
    assert payload["plan"]["dataset"]["dataset_id"] == "api_ds"
    assert payload["plan"]["hyper_params"]["epochs"] == 25


def test_plan_stream_emits_stages_and_result(monkeypatch):
    dataset = _dataset("stream_ds")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": False})

    response = TestClient(app).post(
        "/api/training-agent/runs/stream",
        json={"task": "water_leak", "mode": "plan", "use_llm_planner": False},
    )

    assert response.status_code == 200
    assert "event: stage" in response.text
    assert "正在检查候选数据集" in response.text
    assert "event: result" in response.text


def test_llm_planner_refines_valid_plan(monkeypatch):
    datasets = [_dataset("baseline", count=500), _dataset("llm_choice", count=1800)]
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: datasets)
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda item_id: next(d for d in datasets if d.dataset_id == item_id))
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True})

    class FakePlanner:
        def invoke_json(self, *_args, **kwargs):
            payload = {
                "dataset_id": "llm_choice", "base_weights": "yolov8s.pt", "epochs": 35,
                "imgsz": 640, "batch": 8, "lr0": 0.006, "patience": 12,
                "rationale": "数据量更大且验证集可用，使用小模型控制显存。",
            }
            kwargs["validator"](payload)
            invocation = type("Invocation", (), {"model_name": "qwen3:8b", "attempts": 1, "elapsed_ms": 42})()
            return payload, invocation

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: FakePlanner())
    plan, calls = build_training_plan(TrainingAgentRequest(task="water_leak"))

    assert plan.planner == "ollama:qwen3:8b"
    assert plan.dataset.dataset_id == "llm_choice"
    assert plan.hyper_params.base_weights == "yolov8s.pt"
    assert plan.hyper_params.epochs == 35
    assert any(call.tool == "ollama_training_planner" and call.outcome == "succeeded" for call in calls)


def test_llm_planner_failure_falls_back(monkeypatch):
    dataset = _dataset("fallback", count=800)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": False})
    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: (_ for _ in ()).throw(RuntimeError("ollama offline")))

    plan, calls = build_training_plan(TrainingAgentRequest(task="water_leak"))

    assert plan.planner == "deterministic"
    assert plan.dataset.dataset_id == "fallback"
    assert any(call.tool == "ollama_training_planner" and call.outcome == "failed" for call in calls)


def test_native_tool_agent_discovers_and_submits(monkeypatch):
    dataset = _dataset("native_ds", count=1800)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True, "cuda_device_count": 1})
    monkeypatch.setattr(training_agent, "history_snapshot", lambda *_args: {"experiments": [], "best_baseline_experiment_id": None})
    monkeypatch.setattr(training_agent, "validate_experiment_policy", lambda *_args: (dataset, None, [], 1))
    experiment = type("Experiment", (), {"experiment_id": "exp_native", "job_id": None, "status": "planned"})()
    monkeypatch.setattr(training_agent, "create_experiment", lambda *_args, **_kwargs: experiment)
    monkeypatch.setattr(training_agent.experiment_store, "upsert", lambda item: item)
    monkeypatch.setattr(training_agent, "export_dataset", lambda _: type("Export", (), {"train_count": 1780, "val_count": 20})())

    class Message:
        def __init__(self, calls):
            self.content = ""
            self.tool_calls = calls

    class NativePlanner:
        def __init__(self):
            self.turn = 0

        def invoke_tool_step(self, _messages, _tools):
            self.turn += 1
            if self.turn == 1:
                return Message([
                    {"id": "d1", "name": "list_dataset_versions", "args": {}},
                    {"id": "r1", "name": "inspect_training_runtime", "args": {}},
                    {"id": "h1", "name": "list_training_history", "args": {}},
                ])
            return Message([{"id": "s1", "name": "submit_yolo_training", "args": {
                "dataset_id": "native_ds", "base_weights": "yolo11s.pt", "epochs": 24,
                "imgsz": 640, "batch": 8, "lr0": 0.006, "patience": 10,
                "rationale": "GPU is available and the medium dataset supports a small YOLO11 model.",
            }}])

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: NativePlanner())
    captured = []
    events = []

    def submit(req):
        captured.append(req)
        return TrainingJob(job_id="native_job", dataset_id=req.dataset_id, status="pending")

    run = run_training_agent(
        TrainingAgentRequest(task="water_leak", mode="execute", dry_run=True),
        submitter=submit,
        on_event=lambda event, payload: events.append((event, payload)),
    )

    assert run.status == "submitted"
    assert run.plan is not None and run.plan.planner == "ollama-native-tools"
    assert run.plan.hyper_params.base_weights == "yolo11s.pt"
    assert run.job_id == "native_job"
    assert len(captured) == 1
    successful = [call.tool for call in run.tool_calls if call.outcome == "succeeded"]
    assert successful.count("submit_yolo_training") == 1
    assert "export_yolo_dataset" in successful
    assert any(event == "decision" for event, _ in events)
    assert any(event == "reasoning" and payload["node"] == "decision" for event, payload in events)


def test_final_plan_tool_summary_is_not_truncated():
    result = {"accepted": True, "plan": {"planner_rationale": "r" * 800}}

    summary = training_agent._tool_result_summary("finalize_training_plan", result)

    assert len(summary) > 500
    assert json.loads(summary) == result


def test_tool_record_preserves_complete_structured_result():
    result = {"datasets": [{"dataset_id": f"dataset-{index}", "description": "x" * 100} for index in range(10)]}

    record = training_agent._record(
        "list_dataset_versions",
        {"task": "person_detect"},
        training_agent._tool_result_summary("list_dataset_versions", result),
        result=result,
    )

    assert len(record.summary) == 500
    assert record.result == result
    assert record.model_dump(mode="json")["result"]["datasets"][-1]["dataset_id"] == "dataset-9"


def test_native_tool_agent_rejects_unapproved_weights_and_stops(monkeypatch):
    dataset = _dataset("safe_ds", count=800)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": False})

    class Message:
        content = ""

        def __init__(self, tool_calls):
            self.tool_calls = tool_calls

    class BadPlanner:
        calls = 0

        def invoke_tool_step(self, _messages, _tools):
            self.calls += 1
            if self.calls == 1:
                return Message([
                    {"id": "datasets", "name": "list_dataset_versions", "args": {"scope": "training_ready"}},
                    {"id": "runtime", "name": "inspect_training_runtime", "args": {"scope": "all"}},
                    {"id": "history", "name": "list_training_history", "args": {"scope": "same_task_and_dataset_lineage"}},
                ])
            return Message([{"id": "bad", "name": "finalize_training_plan", "args": {
                "dataset_id": "safe_ds", "base_weights": "evil.pt", "epochs": 10,
                "imgsz": 640, "batch": 2, "lr0": 0.01, "patience": 5, "rationale": "bad",
            }}])

    planner = BadPlanner()
    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: planner)
    run = run_training_agent(TrainingAgentRequest(task="water_leak", mode="plan"))

    assert run.status == "failed"
    assert run.plan is None
    assert "approved YOLO allowlist" in (run.error or "")
    assert any(call.tool == "finalize_training_plan" and call.outcome == "failed" for call in run.tool_calls)
    assert planner.calls == 2


def test_native_result_reviewer_uses_metrics_tool(monkeypatch):
    class Message:
        def __init__(self, calls):
            self.content = ""
            self.tool_calls = calls

    class Reviewer:
        def __init__(self):
            self.turn = 0

        def invoke_tool_step(self, _messages, _tools):
            self.turn += 1
            if self.turn == 1:
                return Message([{"id": "inspect", "name": "inspect_training_result", "args": {}}])
            return Message([{"id": "final", "name": "finalize_training_analysis", "args": {
                "headline": "Strong mAP but recall needs review.",
                "strengths": ["mAP50 is 0.86"],
                "risks": ["recall is below precision"],
                "next_actions": ["evaluate on locked holdout"],
                "ready_for_review": True,
            }}])

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: Reviewer())
    job = TrainingJob(
        job_id="review_job", dataset_id="ds", status="succeeded", dry_run=False,
        result_metrics={"metrics/mAP50(B)": 0.86, "metrics/precision(B)": 0.9, "metrics/recall(B)": 0.7},
    )
    analysis, calls = training_agent._review_training_result_with_tools(job)

    assert analysis.ready_for_review is True
    assert analysis.normalized_metrics["map50"] == 0.86
    assert [call.tool for call in calls] == ["inspect_training_result", "finalize_training_analysis"]


def test_native_result_reviewer_retries_plain_text_response(monkeypatch):
    class Message:
        def __init__(self, calls=None, content=""):
            self.content = content
            self.tool_calls = calls or []

    class Reviewer:
        turn = 0

        def invoke_tool_step(self, _messages, _tools):
            self.turn += 1
            if self.turn == 1:
                return Message(content="The result looks good.")
            if self.turn == 2:
                return Message([{"id": "inspect", "name": "inspect_training_result", "args": {}}])
            return Message([{"id": "final", "name": "finalize_training_analysis", "args": {
                "headline": "Review recovered after protocol correction.",
                "strengths": ["mAP50 is 0.86"], "risks": [],
                "next_actions": ["evaluate on locked holdout"], "ready_for_review": True,
            }}])

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: Reviewer())
    job = TrainingJob(job_id="retry_review", dataset_id="ds", status="succeeded", dry_run=False,
                      result_metrics={"metrics/mAP50(B)": 0.86})
    analysis, calls = training_agent._review_training_result_with_tools(job)

    assert analysis.ready_for_review is True
    assert calls[0].tool == "result_reviewer_protocol"
    assert calls[0].outcome == "failed"
    assert [call.tool for call in calls[-2:]] == ["inspect_training_result", "finalize_training_analysis"]


def test_refresh_keeps_success_when_result_reviewer_protocol_fails(monkeypatch):
    run = TrainingAgentRun(
        run_id="review_fallback_run", status="submitted",
        request=TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=True),
        job_id="review_fallback_job",
    )
    job = TrainingJob(
        job_id="review_fallback_job", dataset_id="ds", status="succeeded", dry_run=False,
        result_metrics={"metrics/mAP50(B)": 0.75}, weights_path="best.pt",
    )
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", lambda _run_id: run)
    monkeypatch.setattr(training_agent.training_agent_run_store, "upsert", lambda value: value)
    monkeypatch.setattr(training_agent.training_job_store, "get", lambda _job_id: job)
    monkeypatch.setattr(training_agent, "_review_training_result_with_tools", lambda _job: (_ for _ in ()).throw(RuntimeError("no tool call")))

    refreshed = training_agent.refresh_training_agent_run(run.run_id)

    assert refreshed.status == "completed"
    assert refreshed.error is None
    assert refreshed.analysis is not None
    assert refreshed.analysis.normalized_metrics["map50"] == 0.75
    assert any(call.tool == "native_result_review_loop" and call.outcome == "failed" for call in refreshed.tool_calls)
    assert any(call.tool == "deterministic_training_analysis" and call.outcome == "succeeded" for call in refreshed.tool_calls)


def test_refresh_queues_holdout_evaluation_after_successful_resume(monkeypatch):
    run = TrainingAgentRun(
        run_id="resumed_run", status="failed",
        request=TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=False),
        job_id="resumed_job", experiment_id="resumed_experiment",
    )
    job = TrainingJob(
        job_id="resumed_job", dataset_id="ds", status="succeeded", dry_run=False,
        result_metrics={"metrics/mAP50(B)": 0.82}, weights_path="best.pt",
    )
    experiment = ExperimentRecord(
        experiment_id="resumed_experiment", run_id=run.run_id, campaign_id=run.request.campaign_id,
        job_id=job.job_id, task="water_leak", dataset_id="ds", dataset_lineage_root="ds",
        holdout_dataset_id="holdout", holdout_locked=True, hypothesis="resume",
        hyper_params=TrainingHyperParams(), status="failed",
    )
    queued = []
    class Task:
        id = "eval-task"
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", lambda _run_id: run)
    monkeypatch.setattr(training_agent.training_job_store, "get", lambda _job_id: job)
    monkeypatch.setattr(training_agent.experiment_store, "get", lambda _experiment_id: experiment)
    monkeypatch.setattr(training_agent.experiment_store, "upsert", lambda item: item)
    from backend.app.tasks import training_tasks
    monkeypatch.setattr(training_tasks.advance_training_campaign_task, "delay", lambda job_id: queued.append(job_id) or Task())

    refreshed = training_agent.refresh_training_agent_run(run.run_id)

    assert refreshed.status == "submitted"
    assert refreshed.analysis is not None and refreshed.analysis.status == "evaluating"
    assert queued == [job.job_id]
    assert experiment.status == "evaluating"
    assert experiment.evidence["holdout_evaluation_status"] == "queued"


def test_campaign_uses_holdout_metrics_and_launches_next_round_idempotently(monkeypatch, tmp_path):
    request = TrainingAgentRequest(
        task="water_leak", mode="execute", use_llm_planner=False,
        holdout_dataset_id="holdout",
        constraints=TrainingAgentConstraints(max_epochs=20),
        experiment_budget=ExperimentBudget(max_rounds=3, max_total_epochs=30, primary_metric="recall"),
    )
    run = TrainingAgentRun(run_id="round1", status="submitted", request=request, job_id="job1", experiment_id="exp1")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    job = TrainingJob(
        job_id="job1", dataset_id="train", task="water_leak", model_name="candidate",
        status="succeeded", weights_path=str(weights),
        hyper_params=TrainingHyperParams(epochs=10),
        result_metrics={"metrics/recall(B)": 0.50, "metrics/mAP50(B)": 0.60},
    )
    holdout = DatasetVersion(
        dataset_id="holdout", task="water_leak", purpose="holdout", source_type="external_yolo",
        sample_count=10, classes=["leak"], is_holdout_locked=True,
    )
    experiment = ExperimentRecord(
        experiment_id="exp1", run_id=run.run_id, campaign_id=request.campaign_id,
        job_id=job.job_id, task="water_leak", dataset_id="train", dataset_lineage_root="train",
        holdout_dataset_id=holdout.dataset_id, holdout_locked=True, hypothesis="round one",
        hyper_params=job.hyper_params, budget=request.experiment_budget, status="running",
    )
    launches = []
    child = TrainingAgentRun(run_id="round2", status="submitted", request=request)
    result = type("Eval", (), {
        "map50": 0.80, "map50_95": 0.70, "precision": 0.75, "recall": 0.85,
        "per_class": {"leak": {"recall": 0.85}}, "raw": {"runner": "fake"},
    })()
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", lambda _id: run)
    monkeypatch.setattr(training_agent.training_agent_run_store, "upsert", lambda item: item)
    monkeypatch.setattr(training_agent.training_job_store, "get", lambda _id: job)
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _id: holdout)
    monkeypatch.setattr(training_agent.experiment_store, "get", lambda _id: experiment)
    monkeypatch.setattr(training_agent.experiment_store, "latest", lambda limit=500: [experiment])
    monkeypatch.setattr(training_agent.experiment_store, "upsert", lambda item: item)
    monkeypatch.setattr(training_agent.experiment_store, "root", lambda: tmp_path)

    first = training_agent.advance_training_campaign(
        run.run_id, evaluator=lambda **_kwargs: result,
        launcher=lambda next_request: launches.append(next_request) or child,
    )
    second = training_agent.advance_training_campaign(
        run.run_id, evaluator=lambda **_kwargs: result,
        launcher=lambda next_request: launches.append(next_request) or child,
    )

    assert first.status == second.status == "completed"
    assert experiment.metrics["recall"] == 0.85
    assert experiment.evidence["metric_source"] == "locked_holdout"
    assert experiment.evidence["training_metrics"]["recall"] == 0.5
    assert experiment.evidence["next_run_id"] == child.run_id
    assert len(launches) == 1
    assert launches[0].constraints.max_epochs == 20


def test_campaign_stops_at_round_budget_without_launching(monkeypatch, tmp_path):
    request = TrainingAgentRequest(
        task="water_leak", mode="execute", use_llm_planner=False,
        experiment_budget=ExperimentBudget(max_rounds=1, max_total_epochs=10, primary_metric="recall"),
    )
    run = TrainingAgentRun(run_id="only_round", status="submitted", request=request, job_id="job", experiment_id="exp")
    job = TrainingJob(job_id="job", dataset_id="train", task="water_leak", status="succeeded", weights_path="best.pt", hyper_params=TrainingHyperParams(epochs=10))
    holdout = DatasetVersion(dataset_id="holdout", task="water_leak", purpose="holdout", sample_count=1, classes=["leak"], is_holdout_locked=True)
    experiment = ExperimentRecord(
        experiment_id="exp", run_id=run.run_id, campaign_id=request.campaign_id, job_id=job.job_id,
        task="water_leak", dataset_id="train", dataset_lineage_root="train", holdout_dataset_id="holdout",
        holdout_locked=True, round_index=1, hypothesis="one", hyper_params=job.hyper_params,
        budget=request.experiment_budget, status="running",
    )
    result = type("Eval", (), {"map50": .7, "map50_95": .6, "precision": .7, "recall": .8, "per_class": {}, "raw": {}})()
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", lambda _id: run)
    monkeypatch.setattr(training_agent.training_agent_run_store, "upsert", lambda item: item)
    monkeypatch.setattr(training_agent.training_job_store, "get", lambda _id: job)
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _id: holdout)
    monkeypatch.setattr(training_agent.experiment_store, "get", lambda _id: experiment)
    monkeypatch.setattr(training_agent.experiment_store, "latest", lambda limit=500: [experiment])
    monkeypatch.setattr(training_agent.experiment_store, "upsert", lambda item: item)
    monkeypatch.setattr(training_agent.experiment_store, "root", lambda: tmp_path)

    training_agent.advance_training_campaign(
        run.run_id, evaluator=lambda **_kwargs: result,
        launcher=lambda _request: pytest.fail("budget-exhausted campaign must not launch another round"),
    )

    assert "round budget exhausted" in experiment.evidence["campaign_stop_reason"]
