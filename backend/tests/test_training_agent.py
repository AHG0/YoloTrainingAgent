from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.app.api.routes import training_agent as training_agent_route
from backend.app.main import app
from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.models.experiment import ExperimentBudget, ExperimentRecord
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.models.training_agent import (
    TrainingAgentApproval,
    TrainingAgentConstraints,
    TrainingAgentRequest,
    TrainingAgentRun,
)
from backend.app.services.agents import event_stream, training_agent
from backend.app.services.agents.training_agent import (
    analyze_training_job,
    build_training_plan,
    run_training_agent,
)
from backend.app.tasks.training_tasks import execute_training_agent_task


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


def _approval_memory_store(monkeypatch) -> dict[str, TrainingAgentRun]:
    """Persist runs in memory so approval/gate transitions can be re-read."""
    runs: dict[str, TrainingAgentRun] = {}
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", lambda run_id: runs.get(run_id))
    monkeypatch.setattr(
        training_agent.training_agent_run_store,
        "upsert",
        lambda run: runs.__setitem__(run.run_id, run) or run,
    )
    monkeypatch.setattr(training_agent, "_publish_run_event", lambda *_args, **_kwargs: None)
    return runs


def _capture_execute_enqueue(monkeypatch) -> list[tuple[list[str], str]]:
    from backend.app.tasks import training_tasks

    queued: list[tuple[list[str], str]] = []

    class Task:
        id = "execute-task"

    monkeypatch.setattr(
        training_tasks.resume_training_agent_task,
        "apply_async",
        lambda *, args, task_id: queued.append((args, task_id)) or Task(),
    )
    return queued


def _stub_execute_environment(monkeypatch, dataset_id: str = "approval_ds"):
    dataset = _dataset(dataset_id)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True})
    experiment = type("Experiment", (), {
        "experiment_id": f"exp_{dataset_id}",
        "job_id": None,
        "status": "planned",
        "evidence": {},
        "updated_at": "",
        "decision": "pending",
        "stop_reason": None,
    })()
    created: list[object] = []
    monkeypatch.setattr(
        training_agent,
        "create_experiment",
        lambda *_args, **_kwargs: created.append(experiment) or experiment,
    )
    monkeypatch.setattr(training_agent.experiment_store, "upsert", lambda item: item)
    monkeypatch.setattr(
        training_agent,
        "export_dataset",
        lambda _: type("Export", (), {"train_count": 1180, "val_count": 20})(),
    )
    return dataset, experiment, created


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


def test_compact_planner_context_preserves_structured_experiment_memory():
    context = training_agent._compact_discovery_context({
        "list_training_history": {
            "match_scope": "exact_task_and_dataset_lineage",
            "total_experiments": 4,
            "best_baseline_experiment_id": "exp_best",
            "parameter_effects": [{"parameter": "epochs", "average_metric_delta": 0.04}],
            "failure_reasons": [{"category": "infrastructure", "count": 2}],
            "experiments": [{
                "experiment_id": "exp_latest", "status": "succeeded", "decision": "keep",
                "changed_fields": ["epochs"], "metric_delta": 0.04, "metrics": {"map50_95": 0.4},
                "hyper_params": {"epochs": 30}, "stop_reason": None,
            }],
        },
    })

    history = context["history"]
    assert history["match_scope"] == "exact_task_and_dataset_lineage"
    assert history["parameter_effects"][0]["average_metric_delta"] == 0.04
    assert history["failure_reasons"][0]["category"] == "infrastructure"
    assert history["experiments"][0]["changed_fields"] == ["epochs"]


def test_compact_planner_context_excludes_history_outside_current_decision_space(monkeypatch):
    dataset = _dataset("dataset")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    request = TrainingAgentRequest(
        task="water_leak",
        dataset_id="dataset",
        constraints=TrainingAgentConstraints(max_epochs=2, max_batch=8, preferred_model="yolo11n.pt"),
    )
    valid = {
        "base_weights": "yolo11n.pt", "epochs": 2, "imgsz": 320,
        "batch": 8, "lr0": 0.02, "patience": 2,
    }
    invalid = {**valid, "lr0": 0.1}
    context = training_agent._compact_discovery_context({
        "list_training_history": {
            "top_configurations": [
                {"experiment_ids": ["exp_invalid"], "hyper_params": invalid},
                {"experiment_ids": ["exp_valid"], "hyper_params": valid},
            ],
            "experiments": [
                {"experiment_id": "exp_invalid", "hyper_params": invalid},
                {"experiment_id": "exp_valid", "hyper_params": valid},
            ],
        },
    }, request=request)

    assert [item["experiment_ids"][0] for item in context["history"]["top_configurations"]] == ["exp_valid"]
    assert [item["experiment_id"] for item in context["history"]["experiments"]] == ["exp_valid"]


def test_campaign_novelty_guard_changes_duplicate_candidate(monkeypatch):
    request = TrainingAgentRequest(
        task="water_leak",
        campaign_id="campaign-novelty",
        dataset_id="dataset",
        constraints=TrainingAgentConstraints(max_epochs=20, max_batch=16, preferred_model="yolo11n.pt"),
    )
    previous = SimpleNamespace(
        campaign_id="campaign-novelty",
        experiment_id="exp_previous",
        dataset_id="dataset",
        hyper_params=TrainingHyperParams(
            base_weights="yolo11n.pt", epochs=2, imgsz=320, batch=8,
            lr0=0.02, patience=2, device="0", seed=1,
        ),
    )
    monkeypatch.setattr(training_agent.experiment_store, "list", lambda: [previous])
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [_dataset("dataset")])
    candidate = {
        "dataset_id": "dataset", "base_weights": "yolo11n.pt", "epochs": 2,
        "imgsz": 320, "batch": 8, "lr0": 0.02, "patience": 2,
        "optimizer": "SGD", "freeze": 0, "augmentation_profile": "balanced",
        "rationale": "使用历史证据建立受控训练方案",
    }

    selected, audit = training_agent._ensure_campaign_novelty(request, candidate)

    assert audit["applied"] is True
    assert audit["changed_group"] == "epochs"
    assert selected["epochs"] == 4
    assert selected["rationale"].startswith("检测到当前 Campaign")


def test_campaign_novelty_guard_uses_recall_feedback(monkeypatch):
    request = TrainingAgentRequest(
        task="water_leak",
        campaign_id="campaign-recall",
        dataset_id="dataset",
        constraints=TrainingAgentConstraints(max_epochs=8, max_batch=16, preferred_model="yolo11n.pt"),
    )
    previous = SimpleNamespace(
        campaign_id="campaign-recall",
        experiment_id="exp_recall",
        dataset_id="dataset",
        job_id=None,
        metrics={"map50_95": 0.4, "precision": 0.9, "recall": 0.5},
        hyper_params=TrainingHyperParams(
            base_weights="yolo11n.pt", epochs=4, imgsz=320, batch=8,
            lr0=0.02, patience=2, device="0", seed=1,
        ),
    )
    monkeypatch.setattr(training_agent.experiment_store, "list", lambda: [previous])
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [_dataset("dataset")])
    candidate = {
        "dataset_id": "dataset", "base_weights": "yolo11n.pt", "epochs": 4,
        "imgsz": 320, "batch": 8, "lr0": 0.02, "patience": 2,
        "optimizer": "SGD", "freeze": 0, "augmentation_profile": "balanced",
        "rationale": "继续探索当前训练配置",
    }

    selected, audit = training_agent._ensure_campaign_novelty(request, candidate)

    assert audit["applied"] is True
    assert audit["changed_group"] == "augmentation_profile"
    assert selected["augmentation_profile"] == "small_object"
    assert "召回率低于精确率" in audit["selection_reason"]


def test_history_reranker_exploits_best_same_budget_configuration():
    request = TrainingAgentRequest(
        task="water_leak",
        benchmark_id="benchmark_test",
        constraints=TrainingAgentConstraints(max_epochs=2, max_batch=8),
    )
    proposal = {
        "dataset_id": "dataset",
        "base_weights": "yolo11n.pt",
        "epochs": 2,
        "imgsz": 320,
        "batch": 8,
        "lr0": 0.02,
        "patience": 2,
        "rationale": "模型根据数据规模生成训练方案",
    }
    history = {
        "top_configurations": [
            {
                "hyper_params": {
                    "base_weights": "yolo11s.pt", "epochs": 2, "imgsz": 640,
                    "batch": 8, "lr0": 0.016, "patience": 1, "extra": {},
                },
                "observations": 2,
                "mean_metric": 0.56,
                "confidence_adjusted_metric": 0.53,
                "experiment_ids": ["exp_best_1", "exp_best_2"],
            },
            {
                "hyper_params": {
                    "base_weights": "yolo11n.pt", "epochs": 2, "imgsz": 320,
                    "batch": 8, "lr0": 0.01, "patience": 2, "extra": {},
                },
                "observations": 3,
                "mean_metric": 0.39,
                "confidence_adjusted_metric": 0.38,
                "experiment_ids": ["exp_fixed"],
            },
        ],
    }

    selected, audit = training_agent._history_guided_candidate(request, proposal, history)

    assert audit["applied"] is True
    assert audit["mode"] == "same_budget_exploitation"
    assert selected["base_weights"] == "yolo11s.pt"
    assert selected["imgsz"] == 640
    assert selected["lr0"] == pytest.approx(0.016)
    assert audit["evidence_experiment_ids"] == ["exp_best_1", "exp_best_2"]


def test_history_reranker_guards_cold_start_learning_rate_boundary():
    request = TrainingAgentRequest(
        task="water_leak",
        benchmark_id="benchmark_cold",
        constraints=TrainingAgentConstraints(max_epochs=2, max_batch=8),
    )
    proposal = {
        "dataset_id": "dataset", "base_weights": "yolo11n.pt", "epochs": 2,
        "imgsz": 320, "batch": 8, "lr0": 0.02, "patience": 2,
        "rationale": "使用边界参数验证约束规则",
    }

    selected, audit = training_agent._history_guided_candidate(request, proposal, {"top_configurations": []})

    assert audit["applied"] is True
    assert audit["mode"] == "cold_start_control_replication"
    assert selected["lr0"] == pytest.approx(0.01)
    assert selected["base_weights"] == "yolo11n.pt"
    assert selected["imgsz"] == 320
    assert selected["batch"] == 8
    assert selected["warmup_epochs"] == pytest.approx(3.0)


def test_history_reranker_enforces_batch_floor_on_cold_start():
    request = TrainingAgentRequest(
        task="water_leak",
        planner_strategy="agent",
        constraints=TrainingAgentConstraints(max_epochs=2, max_batch=8),
    )
    proposal = {
        "dataset_id": "dataset", "base_weights": "yolo11n.pt", "epochs": 2,
        "imgsz": 320, "batch": 1, "lr0": 0.01, "patience": 2,
        "rationale": "显存保守",
    }

    selected, audit = training_agent._history_guided_candidate(request, proposal, {"top_configurations": []})

    assert selected["batch"] == 8
    assert audit["mode"] == "cold_start_hardware_guard"
    assert audit["changed_fields"] == ["batch"]


def test_history_reranker_uses_cost_efficiency_when_objective_requests_it():
    request = TrainingAgentRequest(
        task="water_leak",
        objective="maximize GPU-hour efficiency without changing the two epoch budget",
        benchmark_id="benchmark_cost",
        constraints=TrainingAgentConstraints(max_epochs=2, max_batch=8),
    )
    proposal = {
        "dataset_id": "dataset", "base_weights": "yolo11s.pt", "epochs": 2,
        "imgsz": 640, "batch": 8, "lr0": 0.016, "patience": 1, "rationale": "验证数据质量约束",
    }
    history = {"top_configurations": [
        {
            "hyper_params": {"base_weights": "yolo11s.pt", "epochs": 2, "imgsz": 640, "batch": 8, "lr0": 0.016, "patience": 1},
            "observations": 3, "mean_metric": 0.48, "confidence_adjusted_metric": 0.45,
            "metric_per_gpu_hour": 6.3, "experiment_ids": ["exp_quality"],
        },
        {
            "hyper_params": {"base_weights": "yolo11n.pt", "epochs": 2, "imgsz": 320, "batch": 8, "lr0": 0.01, "patience": 2},
            "observations": 3, "mean_metric": 0.39, "confidence_adjusted_metric": 0.37,
            "metric_per_gpu_hour": 10.1, "experiment_ids": ["exp_efficient"],
        },
    ]}

    selected, audit = training_agent._history_guided_candidate(request, proposal, history)

    assert audit["objective_mode"] == "quality_per_gpu_hour"
    assert audit["evidence_experiment_ids"] == ["exp_efficient"]
    assert selected["base_weights"] == "yolo11n.pt"


def test_agent_rejects_task_mismatch(monkeypatch):
    dataset = _dataset("wrong", task="person_detect")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)

    run = run_training_agent(TrainingAgentRequest(task="water_leak", dataset_id="wrong", use_llm_planner=False))

    assert run.status == "failed"
    assert "task mismatch" in (run.error or "")


def test_execute_exports_submits_and_analyzes(monkeypatch, tmp_path: Path):
    _approval_memory_store(monkeypatch)
    queued = _capture_execute_enqueue(monkeypatch)
    dataset = _dataset("selected")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": False})
    experiment = type("Experiment", (), {
        "experiment_id": "exp_test", "job_id": None, "status": "planned",
        "evidence": {}, "updated_at": None,
    })()
    created: list[str] = []
    monkeypatch.setattr(
        training_agent,
        "create_experiment",
        lambda *_args, **_kwargs: created.append("created") or experiment,
    )
    monkeypatch.setattr(training_agent.experiment_store, "upsert", lambda item: item)
    monkeypatch.setattr(training_agent, "complete_experiment", lambda item, job, metrics: item)
    monkeypatch.setattr(
        training_agent,
        "export_dataset",
        lambda _: type("Export", (), {"train_count": 1180, "val_count": 20})(),
    )

    submitted = []

    def submit(req):
        submitted.append(req)
        return TrainingJob(
            job_id="job_agent_test",
            dataset_id=req.dataset_id,
            task=req.task,
            status="succeeded",
            result_metrics={"metrics/mAP50(B)": 0.86, "metrics/precision(B)": 0.91, "metrics/recall(B)": 0.70},
        )

    monkeypatch.setattr(training_agent, "reconcile_job", lambda job: job)
    run = run_training_agent(
        TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=False),
        submitter=submit,
    )

    assert run.status == "awaiting_approval"
    assert run.phase == "plan"
    assert run.plan is not None
    assert run.approval is not None and run.approval.status == "pending"
    assert run.job_id is None and run.experiment_id is None
    assert created == [] and submitted == [] and queued == []

    approved = training_agent.decide_training_agent_approval(
        run.run_id, decision="approve", decided_by="qa", note="方案确认",
    )
    assert approved.status == "executing"
    assert approved.phase == "execute"
    assert approved.approval.status == "approved"
    assert approved.approval.decided_by == "qa"
    assert len(queued) == 1 and queued[0][0] == [run.run_id]
    assert queued[0][1].startswith("gds-execute-")

    executed = training_agent.resume_training_agent_execution(run.run_id, submitter=submit)
    assert executed.status == "submitted"
    assert executed.job_id == "job_agent_test"
    assert executed.analysis is not None
    assert executed.analysis.normalized_metrics["map50"] == 0.86
    assert any("召回率明显低于精确率" in risk for risk in executed.analysis.risks)
    assert experiment.status == "evaluating"
    assert experiment.evidence["holdout_evaluation_status"] == "pending"
    assert experiment.evidence["approval_id"] == approved.approval.approval_id
    assert [call.tool for call in executed.tool_calls][-2:] == ["export_yolo_dataset", "submit_yolo_training"]
    # Redelivery of the execute phase is idempotent and never submits twice.
    assert training_agent.resume_training_agent_execution(run.run_id, submitter=submit).job_id == "job_agent_test"
    assert len(submitted) == 1


def test_submission_failure_rejects_planned_experiment(monkeypatch):
    _approval_memory_store(monkeypatch)
    _capture_execute_enqueue(monkeypatch)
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
    assert run.status == "awaiting_approval"
    training_agent.decide_training_agent_approval(run.run_id, decision="approve", decided_by="qa")
    failed = training_agent.resume_training_agent_execution(
        run.run_id,
        submitter=lambda _req: (_ for _ in ()).throw(RuntimeError("queue unavailable")),
    )

    assert failed.status == "failed"
    assert experiment.status == "rejected"
    assert experiment.decision == "stop"
    assert "queue unavailable" in experiment.stop_reason
    assert persisted[-1] is experiment


def test_execute_rejection_blocks_training_submission(monkeypatch):
    runs = _approval_memory_store(monkeypatch)
    queued = _capture_execute_enqueue(monkeypatch)
    _dataset_obj, _experiment, created = _stub_execute_environment(monkeypatch, "reject_ds")
    submitted = []
    run = run_training_agent(
        TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=False),
        submitter=lambda req: submitted.append(req),
    )
    assert run.status == "awaiting_approval"

    rejected = training_agent.decide_training_agent_approval(
        run.run_id, decision="reject", decided_by="reviewer", note="预算未批准",
    )
    assert rejected.status == "rejected"
    assert rejected.phase == "plan"
    assert rejected.approval is not None and rejected.approval.status == "rejected"
    assert rejected.approval.decided_by == "reviewer"
    assert rejected.approval.note == "预算未批准"
    assert rejected.job_id is None and rejected.experiment_id is None
    assert created == [] and submitted == [] and queued == []
    assert runs[run.run_id].status == "rejected"
    assert any(call.tool == "training_agent_approval" and call.outcome == "succeeded" for call in rejected.tool_calls)
    # Rejecting again is idempotent; execution can never be approved afterwards.
    assert training_agent.decide_training_agent_approval(run.run_id, decision="reject").status == "rejected"
    with pytest.raises(ValueError, match="not awaiting approval"):
        training_agent.decide_training_agent_approval(run.run_id, decision="approve")
    assert created == [] and submitted == []


def test_plan_stage_can_be_approved_into_execute_phase(monkeypatch):
    _approval_memory_store(monkeypatch)
    queued = _capture_execute_enqueue(monkeypatch)
    _stub_execute_environment(monkeypatch, "staged_ds")
    planned = run_training_agent(
        TrainingAgentRequest(task="water_leak", mode="plan", use_llm_planner=False),
        submitter=lambda _req: pytest.fail("plan mode must not submit training"),
    )
    assert planned.status == "planned"
    assert planned.phase == "plan"
    assert planned.approval is None and planned.plan is not None

    approved = training_agent.decide_training_agent_approval(
        planned.run_id, decision="approve", decided_by="operator",
    )
    assert approved.status == "executing"
    assert approved.phase == "execute"
    assert approved.approval is not None and approved.approval.status == "approved"
    assert queued and queued[0][0] == [planned.run_id]

    submitted = []
    executed = training_agent.resume_training_agent_execution(
        planned.run_id,
        submitter=lambda req: submitted.append(req) or TrainingJob(
            job_id="staged_job", dataset_id=req.dataset_id, status="pending",
        ),
    )
    assert executed.status == "submitted"
    assert executed.job_id == "staged_job"
    assert executed.plan is not None and executed.plan.hyper_params == planned.plan.hyper_params
    assert len(submitted) == 1


def test_auto_approval_policy_executes_with_audited_policy_approval(monkeypatch):
    _approval_memory_store(monkeypatch)
    _capture_execute_enqueue(monkeypatch)
    _stub_execute_environment(monkeypatch, "auto_ds")
    submitted = []
    run = run_training_agent(
        TrainingAgentRequest(
            task="water_leak", mode="execute", approval_policy="auto", use_llm_planner=False,
        ),
        submitter=lambda req: submitted.append(req) or TrainingJob(
            job_id="auto_job", dataset_id=req.dataset_id, status="pending",
        ),
    )
    assert run.status == "submitted"
    assert run.phase == "execute"
    assert run.job_id == "auto_job"
    assert run.approval is not None
    assert run.approval.status == "approved"
    assert run.approval.decided_by == "policy:auto"
    assert len(submitted) == 1


def test_approval_enqueue_failure_keeps_gate_retryable(monkeypatch):
    _approval_memory_store(monkeypatch)
    _stub_execute_environment(monkeypatch, "enqueue_fail_ds")
    from backend.app.tasks import training_tasks

    def fail_enqueue(**_kwargs):
        raise RuntimeError("broker offline")

    monkeypatch.setattr(training_tasks.resume_training_agent_task, "apply_async", fail_enqueue)
    run = run_training_agent(
        TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=False),
        submitter=lambda _req: pytest.fail("training must not submit without an execution task"),
    )
    with pytest.raises(RuntimeError, match="broker offline"):
        training_agent.decide_training_agent_approval(run.run_id, decision="approve", decided_by="qa")
    stored = training_agent.training_agent_run_store.get(run.run_id)
    assert stored.status == "awaiting_approval"
    assert stored.phase == "plan"
    assert stored.approval is not None and stored.approval.status == "pending"
    assert stored.approval.decided_by is None
    assert stored.tool_calls[-1].tool == "training_agent_approval"
    assert stored.tool_calls[-1].outcome == "failed"


def test_approval_endpoint_records_decision_and_validates_state(monkeypatch):
    runs = _approval_memory_store(monkeypatch)
    _capture_execute_enqueue(monkeypatch)
    runs["train_agent_approval_api"] = TrainingAgentRun(
        run_id="train_agent_approval_api",
        status="awaiting_approval",
        phase="plan",
        request=TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=False),
        approval=TrainingAgentApproval(stage="execute", status="pending"),
    )
    client = TestClient(app)

    response = client.post(
        "/api/training-agent/runs/train_agent_approval_api/approval",
        json={"decision": "approve", "decided_by": "api-user", "note": "允许训练"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "executing"
    assert payload["phase"] == "execute"
    assert payload["approval"]["status"] == "approved"
    assert payload["approval"]["decided_by"] == "api-user"

    conflict = client.post(
        "/api/training-agent/runs/train_agent_approval_api/approval",
        json={"decision": "reject"},
    )
    assert conflict.status_code == 400
    assert "not awaiting approval" in conflict.json()["detail"]

    missing = client.post(
        "/api/training-agent/runs/missing_run/approval",
        json={"decision": "approve"},
    )
    assert missing.status_code == 404


def test_analysis_reports_failed_job(monkeypatch):
    job = TrainingJob(job_id="failed", dataset_id="ds", status="failed", error="CUDA out of memory")
    monkeypatch.setattr(training_agent, "reconcile_job", lambda value: value)

    report = analyze_training_job(job)

    assert report.ready_for_review is False
    assert any("CUDA out of memory" in risk for risk in report.risks)
    assert report.next_actions


def test_analysis_treats_cancelled_job_as_terminal(monkeypatch):
    job = TrainingJob(job_id="cancelled", dataset_id="ds", status="cancelled")
    monkeypatch.setattr(training_agent, "reconcile_job", lambda value: value)

    report = analyze_training_job(job)

    assert report.status == "cancelled"
    assert report.headline == "训练已取消。"
    assert report.ready_for_review is False


def test_plan_endpoint(monkeypatch):
    from backend.app.tasks import training_tasks

    queued: list[tuple[list[object], str]] = []

    class Task:
        id = "plan-task"

    monkeypatch.setattr(
        training_tasks.run_training_agent_task,
        "apply_async",
        lambda *, args, task_id: queued.append((args, task_id)) or Task(),
    )

    response = TestClient(app).post(
        "/api/training-agent/runs",
        json={"task": "water_leak", "mode": "plan", "use_llm_planner": False, "constraints": {"max_epochs": 25}},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "planning"
    assert payload["planning_task_id"]
    assert queued and queued[0][0][0] == payload["run_id"]


def test_plan_stream_emits_stages_and_result(monkeypatch):
    dataset = _dataset("stream_ds")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": False})

    class MemoryBroker:
        def __init__(self) -> None:
            self.events: dict[str, list[dict]] = {}

        def publish(self, run_id: str, event: str, data: dict) -> None:
            self.events.setdefault(run_id, []).append({"event": event, "data": data})

        def read(self, run_id: str, cursor: int):
            rows = self.events.get(run_id, [])[cursor:]
            return rows, cursor + len(rows)

    broker = MemoryBroker()

    def enqueue(payload: TrainingAgentRequest) -> TrainingAgentRun:
        run_id = "train_agent_stream_test"
        run = run_training_agent(
            payload,
            run_id=run_id,
            on_event=lambda event, data: broker.publish(run_id, event, data),
        )
        broker.publish(run_id, "result", run.model_dump(mode="json"))
        broker.publish(run_id, "end", {"run_id": run_id})
        return run

    monkeypatch.setattr(training_agent_route, "_enqueue_training_agent_run", enqueue)
    monkeypatch.setattr(training_agent_route, "AgentEventBroker", lambda: broker)

    response = TestClient(app).post(
        "/api/training-agent/runs/stream",
        json={"task": "water_leak", "mode": "plan", "use_llm_planner": False},
    )

    assert response.status_code == 200
    assert "event: stage" in response.text
    assert "正在检查候选数据集" in response.text
    assert "event: result" in response.text


def test_reserved_run_id_is_preserved_by_persistent_planner(monkeypatch):
    dataset = _dataset("reserved_ds")
    request = TrainingAgentRequest(task="water_leak", mode="plan", use_llm_planner=False)
    reserved = TrainingAgentRun(
        run_id="train_agent_reserved",
        status="planning",
        request=request,
        planning_task_id="planning-task-1",
    )
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", lambda run_id: reserved if run_id == reserved.run_id else None)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": False})

    completed = run_training_agent(request, run_id=reserved.run_id)

    assert completed.run_id == reserved.run_id
    assert completed.planning_task_id == "planning-task-1"
    assert completed.status == "planned"


def test_persistent_planner_task_publishes_reconnectable_events(monkeypatch):
    dataset = _dataset("worker_planner_ds")
    request = TrainingAgentRequest(task="water_leak", mode="plan", use_llm_planner=False)
    reserved = TrainingAgentRun(
        run_id="train_agent_worker_planner",
        status="planning",
        request=request,
        planning_task_id="planning-task-worker",
    )
    published: list[tuple[str, dict]] = []

    class MemoryBroker:
        def publish(self, _run_id: str, event: str, data: dict) -> None:
            published.append((event, data))

    monkeypatch.setattr(event_stream, "AgentEventBroker", MemoryBroker)
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", lambda run_id: reserved if run_id == reserved.run_id else None)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": False})

    result = execute_training_agent_task(reserved.run_id, request.model_dump(mode="json"))

    assert result["status"] == "planned"
    assert any(event == "stage" for event, _data in published)
    assert [event for event, _data in published][-2:] == ["result", "end"]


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
    _approval_memory_store(monkeypatch)
    queued = _capture_execute_enqueue(monkeypatch)
    dataset = _dataset("native_ds", count=1800)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True, "cuda_device_count": 1})
    monkeypatch.setattr(training_agent, "history_snapshot", lambda *_args: {"experiments": [], "best_baseline_experiment_id": None})
    monkeypatch.setattr(training_agent, "validate_experiment_policy", lambda *_args: (dataset, None, [], 1))
    experiment = type("Experiment", (), {
        "experiment_id": "exp_native",
        "job_id": None,
        "status": "planned",
        "evidence": {},
    })()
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
                        {"id": "q1", "name": "inspect_dataset_quality", "args": {}},
                        {"id": "r1", "name": "inspect_training_runtime", "args": {}},
                    {"id": "h1", "name": "list_training_history", "args": {}},
                ])
            return Message([{"id": "s1", "name": "submit_yolo_training", "args": {
                "dataset_id": "native_ds", "base_weights": "yolo11s.pt", "epochs": 24,
                "imgsz": 640, "batch": 8, "lr0": 0.006, "patience": 10,
                "rationale": "GPU 资源可用，中等规模数据集适合使用 YOLO11 小模型。",
            }}])

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: NativePlanner())
    captured = []
    events = []

    def submit(req):
        captured.append(req)
        return TrainingJob(job_id="native_job", dataset_id=req.dataset_id, status="pending")

    run = run_training_agent(
        TrainingAgentRequest(task="water_leak", mode="execute"),
        submitter=submit,
        on_event=lambda event, payload: events.append((event, payload)),
    )

    assert run.status == "awaiting_approval"
    assert run.phase == "plan"
    assert run.plan is not None and run.plan.planner == "ollama-native-tools"
    assert run.plan.hyper_params.base_weights == "yolo11s.pt"
    assert run.approval is not None and run.approval.status == "pending"
    assert run.job_id is None and captured == [] and queued == []
    assert any(event == "decision" for event, _payload in events)
    assert any(event == "reasoning" and payload["node"] == "decision" for event, payload in events)
    assert any(event == "approval_required" and payload["stage"] == "execute" for event, payload in events)

    training_agent.decide_training_agent_approval(run.run_id, decision="approve", decided_by="qa")
    assert queued and queued[0][0] == [run.run_id]
    executed = training_agent.resume_training_agent_execution(run.run_id, submitter=submit)
    assert executed.status == "submitted"
    assert executed.job_id == "native_job"
    assert len(captured) == 1
    successful = [call.tool for call in executed.tool_calls if call.outcome == "succeeded"]
    assert successful.count("submit_yolo_training") == 1
    assert "export_yolo_dataset" in successful
    assert any(call.tool == "training_agent_approval" and call.outcome == "succeeded" for call in executed.tool_calls)


def test_native_tool_agent_recovers_plain_text_without_repeating_discovery(monkeypatch):
    dataset = _dataset("retry_ds", count=1600)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent.dataset_version_store, "root", lambda: Path("datasets.json"))
    monkeypatch.setattr(training_agent.experiment_store, "root", lambda: Path("experiments.json"))
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True, "recommended_device": "0"})
    monkeypatch.setattr(training_agent, "history_snapshot", lambda *_args: {"experiments": [], "best_baseline_experiment_id": None})

    class Message:
        def __init__(self, calls=None, content=""):
            self.content = content
            self.tool_calls = calls or []

    class Planner:
        turn = 0

        def invoke_tool_step(self, _messages, _tools):
            self.turn += 1
            if self.turn == 1:
                return Message(content="I should inspect the available evidence first.")
            return Message([{"id": "final", "name": "finalize_training_plan", "args": {
                "dataset_id": dataset.dataset_id, "base_weights": "yolo11n.pt", "epochs": 20,
                "imgsz": 640, "batch": 8, "lr0": 0.005, "patience": 8,
                "rationale": "使用可用 GPU 和小模型建立成本受限的训练基线。",
            }}])

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: Planner())

    run = run_training_agent(TrainingAgentRequest(task="water_leak", mode="plan"))

    assert run.status == "planned"
    assert run.plan is not None and run.plan.dataset.dataset_id == dataset.dataset_id
    protocol = next(call for call in run.tool_calls if call.tool == "training_agent_protocol")
    recovery = next(call for call in run.tool_calls if call.tool == "training_agent_protocol_recovery")
    assert protocol.outcome == "skipped"
    assert protocol.result["native_tool_call"] is False
    assert recovery.outcome == "skipped"
    assert recovery.result["recovery"] == "mandatory_discovery"
    assert [call.tool for call in run.tool_calls if call.tool in {"list_dataset_versions", "inspect_training_runtime", "list_training_history"}] == [
        "list_dataset_versions", "inspect_training_runtime", "list_training_history",
    ]


def test_native_tool_agent_uses_read_only_and_json_protocol_recovery(monkeypatch):
    dataset = _dataset("recovery_ds", count=1600)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent.dataset_version_store, "root", lambda: Path("datasets.json"))
    monkeypatch.setattr(training_agent.experiment_store, "root", lambda: Path("experiments.json"))
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True, "recommended_device": "0"})
    monkeypatch.setattr(training_agent, "history_snapshot", lambda *_args: {"experiments": [], "best_baseline_experiment_id": None})

    class Message:
        content = "plain text without a tool call"
        tool_calls = []

    class Invocation:
        model_name = "qwen3:4b"
        attempts = 1

    class Planner:
        def invoke_tool_step(self, _messages, _tools):
            return Message()

        def invoke_json(self, _system, _human, **kwargs):
            proposal = {
                "dataset_id": dataset.dataset_id, "base_weights": "yolo11n.pt", "epochs": 20,
                "imgsz": 640, "batch": 8, "lr0": 0.005, "patience": 8,
                "rationale": "恢复后的 JSON 仍由模型决策，并通过相同策略约束。",
            }
            kwargs["validator"](proposal)
            return proposal, Invocation()

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: Planner())

    run = run_training_agent(TrainingAgentRequest(task="water_leak", mode="plan"))

    assert run.status == "planned"
    assert run.plan is not None and run.plan.hyper_params.epochs == 20
    assert run.plan.planner == "ollama-constrained-recovery"
    assert run.plan.planner_trace["recovery_kind"] == "validated_json"
    successful = [call for call in run.tool_calls if call.outcome == "succeeded"]
    assert sum(call.tool == "training_agent_protocol_recovery" and call.outcome == "skipped" for call in run.tool_calls) == 2
    assert {call.tool for call in successful}.issuperset({
        "list_dataset_versions", "inspect_training_runtime", "list_training_history", "finalize_training_plan",
    })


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
                    {"id": "quality", "name": "inspect_dataset_quality", "args": {"scope": "training_candidates"}},
                    {"id": "runtime", "name": "inspect_training_runtime", "args": {"scope": "all"}},
                    {"id": "history", "name": "list_training_history", "args": {"scope": "same_task_and_dataset_lineage"}},
                ])
            return Message([{"id": "bad", "name": "finalize_training_plan", "args": {
                "dataset_id": "safe_ds", "base_weights": "evil.pt", "epochs": 10,
                "imgsz": 640, "batch": 2, "lr0": 0.01, "patience": 5, "rationale": "测试非法权重是否被阻断",
            }}])

    planner = BadPlanner()
    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: planner)
    run = run_training_agent(TrainingAgentRequest(task="water_leak", mode="plan"))

    assert run.status == "failed"
    assert run.plan is None
    assert "approved YOLO allowlist" in (run.error or "")
    assert any(call.tool == "finalize_training_plan" and call.outcome == "failed" for call in run.tool_calls)
    assert planner.calls == 2


def _native_plan_env(monkeypatch, dataset):
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _id: dataset)
    monkeypatch.setattr(training_agent.dataset_version_store, "root", lambda: Path("datasets.json"))
    monkeypatch.setattr(training_agent.experiment_store, "root", lambda: Path("experiments.json"))
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True, "recommended_device": "0"})
    monkeypatch.setattr(training_agent, "history_snapshot", lambda *_args, **_kwargs: {"experiments": [], "best_baseline_experiment_id": None})


def _native_message(calls):
    class Message:
        content = ""

        def __init__(self, tool_calls):
            self.tool_calls = tool_calls

    return Message(calls)


def _discovery_batch():
    return [
        {"id": "d", "name": "list_dataset_versions", "args": {"scope": "training_ready"}},
        {"id": "q", "name": "inspect_dataset_quality", "args": {"scope": "training_candidates"}},
        {"id": "r", "name": "inspect_training_runtime", "args": {"scope": "all"}},
        {"id": "h", "name": "list_training_history", "args": {"scope": "same_task_and_dataset_lineage"}},
    ]


def _valid_final_args(dataset_id: str, **overrides):
    payload = {
        "dataset_id": dataset_id, "base_weights": "yolo11n.pt", "epochs": 12,
        "imgsz": 640, "batch": 8, "lr0": 0.005, "patience": 6,
        "rationale": "先补齐证据再提交完整配置。",
    }
    payload.update(overrides)
    return payload


def test_native_tool_agent_self_heals_unknown_tool_and_premature_final_action(monkeypatch):
    dataset = _dataset("heal_ds", count=1200)
    _native_plan_env(monkeypatch, dataset)

    class Planner:
        def __init__(self):
            self.turn = 0
            self.seen_messages = []

        def invoke_tool_step(self, messages, _tools):
            self.turn += 1
            self.seen_messages = list(messages)
            if self.turn == 1:
                return _native_message([{"id": "unknown", "name": "inspect_gpu_memory", "args": {}}])
            if self.turn == 2:
                return _native_message([{"id": "early", "name": "finalize_training_plan", "args": _valid_final_args(dataset.dataset_id)}])
            if self.turn == 3:
                return _native_message(_discovery_batch())
            return _native_message([{"id": "final", "name": "finalize_training_plan", "args": _valid_final_args(dataset.dataset_id)}])

    planner = Planner()
    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: planner)

    run = run_training_agent(TrainingAgentRequest(task="water_leak", mode="plan"))

    assert run.status == "planned"
    assert planner.turn == 4
    tool_messages = [message for message in planner.seen_messages if getattr(message, "tool_call_id", None)]
    assert any("unknown training tool" in str(message.content) for message in tool_messages)
    assert any("required discovery tools not called" in str(message.content) for message in tool_messages)
    assert all('"recoverable": true' in str(message.content) for message in tool_messages if "error" in str(message.content))
    failed = [call for call in run.tool_calls if call.outcome == "failed"]
    assert {call.tool for call in failed} == {"inspect_gpu_memory", "finalize_training_plan"}
    recoveries = [call for call in run.tool_calls if call.tool == "training_agent_tool_recovery"]
    assert [call.result["attempt"] for call in recoveries] == [1, 2]
    assert run.plan is not None and run.plan.hyper_params.imgsz == 640


def test_native_tool_agent_self_heals_invalid_final_arguments(monkeypatch):
    dataset = _dataset("arg_heal_ds", count=1200)
    _native_plan_env(monkeypatch, dataset)

    class Planner:
        def __init__(self):
            self.turn = 0

        def invoke_tool_step(self, _messages, _tools):
            self.turn += 1
            if self.turn == 1:
                return _native_message(_discovery_batch())
            if self.turn == 2:
                args = _valid_final_args(dataset.dataset_id)
                args.pop("rationale")
                return _native_message([{"id": "schema_bad", "name": "finalize_training_plan", "args": args}])
            if self.turn == 3:
                return _native_message([{
                    "id": "space_bad", "name": "finalize_training_plan",
                    "args": _valid_final_args(dataset.dataset_id, imgsz=500),
                }])
            return _native_message([{"id": "good", "name": "finalize_training_plan", "args": _valid_final_args(dataset.dataset_id)}])

    planner = Planner()
    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: planner)

    run = run_training_agent(TrainingAgentRequest(task="water_leak", mode="plan"))

    assert run.status == "planned"
    assert planner.turn == 4
    failed = [call for call in run.tool_calls if call.outcome == "failed"]
    assert len(failed) == 2
    assert "ValidationError" in failed[0].summary
    assert "decision violates registered decision space" in failed[1].summary
    assert "approved YOLO allowlist" not in failed[1].summary
    recoveries = [call for call in run.tool_calls if call.tool == "training_agent_tool_recovery"]
    assert len(recoveries) == 2
    # Rejected final actions must not leave duplicate rank/decision records.
    assert sum(call.tool == "rank_training_candidate" for call in run.tool_calls) == 1
    assert run.plan is not None and run.plan.hyper_params.imgsz == 640


def test_native_tool_agent_stops_after_recoverable_error_budget(monkeypatch):
    dataset = _dataset("budget_ds", count=1200)
    _native_plan_env(monkeypatch, dataset)

    class Planner:
        def __init__(self):
            self.turn = 0

        def invoke_tool_step(self, _messages, _tools):
            self.turn += 1
            if self.turn == 1:
                return _native_message(_discovery_batch())
            return _native_message([{
                "id": f"bad_{self.turn}", "name": "finalize_training_plan",
                "args": _valid_final_args(dataset.dataset_id, imgsz=500),
            }])

    planner = Planner()
    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: planner)

    run = run_training_agent(TrainingAgentRequest(task="water_leak", mode="plan"))

    assert run.status == "failed"
    assert run.plan is None
    assert planner.turn == 5
    assert "decision violates registered decision space" in (run.error or "")
    recoveries = [call for call in run.tool_calls if call.tool == "training_agent_tool_recovery"]
    assert len(recoveries) == 3
    assert [call.result["attempt"] for call in recoveries] == [1, 2, 3]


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
                "headline": "mAP 表现较好，但召回率仍需复核。",
                "strengths": ["mAP50 达到 0.86"],
                "risks": ["召回率低于精确率"],
                "next_actions": ["在锁定的独立验证集上评估"],
                "ready_for_review": True,
            }}])

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: Reviewer())
    job = TrainingJob(
        job_id="review_job", dataset_id="ds", status="succeeded",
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
                "headline": "协议修正后已恢复结果复盘。",
                "strengths": ["mAP50 达到 0.86"], "risks": [],
                "next_actions": ["在锁定的独立验证集上评估"], "ready_for_review": True,
            }}])

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: Reviewer())
    job = TrainingJob(job_id="retry_review", dataset_id="ds", status="succeeded",
                      result_metrics={"metrics/mAP50(B)": 0.86})
    analysis, calls = training_agent._review_training_result_with_tools(job)

    assert analysis.ready_for_review is True
    assert calls[0].tool == "result_reviewer_protocol"
    assert calls[0].outcome == "skipped"
    assert [call.tool for call in calls[-2:]] == ["inspect_training_result", "finalize_training_analysis"]


def test_refresh_keeps_success_when_result_reviewer_protocol_fails(monkeypatch):
    run = TrainingAgentRun(
        run_id="review_fallback_run", status="submitted",
        request=TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=True),
        job_id="review_fallback_job",
    )
    job = TrainingJob(
        job_id="review_fallback_job", dataset_id="ds", status="succeeded",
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
    assert any(call.tool == "native_result_review_loop" and call.outcome == "skipped" for call in refreshed.tool_calls)
    assert any(call.tool == "deterministic_training_analysis" and call.outcome == "succeeded" for call in refreshed.tool_calls)


def test_refresh_queues_holdout_evaluation_after_successful_resume(monkeypatch):
    run = TrainingAgentRun(
        run_id="resumed_run", status="failed",
        request=TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=False),
        job_id="resumed_job", experiment_id="resumed_experiment",
    )
    job = TrainingJob(
        job_id="resumed_job", dataset_id="ds", status="succeeded",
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


def test_refresh_clears_stale_error_when_resumed_training_job_is_active(monkeypatch):
    run = TrainingAgentRun(
        run_id="resumed_active_run",
        status="failed",
        error="Training cancelled: previous attempt",
        request=TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=False),
        job_id="resumed_active_job",
    )
    job = TrainingJob(
        job_id="resumed_active_job",
        dataset_id="ds",
        status="running",
        execution_backend="celery",
        celery_task_id="resumed-active-task",
        result_metrics={},
    )
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", lambda _run_id: run)
    monkeypatch.setattr(training_agent.training_job_store, "get", lambda _job_id: job)

    refreshed = training_agent.refresh_training_agent_run(run.run_id)

    assert refreshed.status == "submitted"
    assert refreshed.error is None


def test_refresh_surfaces_error_from_failed_training_job(monkeypatch):
    run = TrainingAgentRun(
        run_id="failed_job_run",
        status="submitted",
        request=TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=False),
        job_id="failed_job",
    )
    job = TrainingJob(
        job_id="failed_job",
        dataset_id="ds",
        status="failed",
        error_message="CUDA out of memory during epoch 2",
    )
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", lambda _run_id: run)
    monkeypatch.setattr(training_agent.training_job_store, "get", lambda _job_id: job)

    refreshed = training_agent.refresh_training_agent_run(run.run_id)

    assert refreshed.status == "failed"
    assert refreshed.error == "CUDA out of memory during epoch 2"


def test_separated_protocol_accepts_training_versions_internal_val() -> None:
    development = DatasetVersion(
        dataset_id="train_with_val",
        task="water_leak",
        source_type="external_yolo",
        data_yaml_path="data.yaml",
        sample_count=10,
        classes=["leak"],
    )
    experiment = ExperimentRecord(
        experiment_id="exp_internal_val",
        run_id="run_internal_val",
        task="water_leak",
        dataset_id=development.dataset_id,
        dataset_lineage_root=development.dataset_id,
        holdout_dataset_id=development.dataset_id,
        holdout_locked=True,
        development_dataset_id=development.dataset_id,
        release_holdout_dataset_id="release_blind",
        evaluation_protocol="separated_v2",
        hypothesis="evaluate versioned val",
        hyper_params=TrainingHyperParams(epochs=2),
    )

    assert training_agent._evaluation_dataset_ready(experiment, development) is True


def test_failed_evaluation_retry_reuses_existing_weights(monkeypatch, tmp_path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    request = TrainingAgentRequest(task="water_leak", mode="execute", use_llm_planner=False)
    run = TrainingAgentRun(
        run_id="retry_eval_run",
        status="failed",
        error="CUDA out of memory",
        request=request,
        job_id="retry_eval_job",
        experiment_id="retry_eval_exp",
    )
    job = TrainingJob(
        job_id=run.job_id,
        dataset_id="train",
        task="water_leak",
        status="succeeded",
        weights_path=str(weights),
    )
    experiment = ExperimentRecord(
        experiment_id=run.experiment_id,
        run_id=run.run_id,
        campaign_id=request.campaign_id,
        job_id=job.job_id,
        task="water_leak",
        dataset_id="train",
        dataset_lineage_root="train",
        holdout_dataset_id="train",
        holdout_locked=True,
        development_dataset_id="train",
        release_holdout_dataset_id="release",
        evaluation_protocol="separated_v2",
        hypothesis="retry evaluation only",
        hyper_params=TrainingHyperParams(epochs=2),
        status="failed",
        decision="stop",
        stop_reason="CUDA out of memory",
        evidence={
            "holdout_evaluation_status": "failed",
            "holdout_evaluation_error": "CUDA out of memory",
        },
    )
    queued = []
    class Task:
        id = "retry-task"
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", lambda _id: run)
    monkeypatch.setattr(training_agent.training_agent_run_store, "upsert", lambda item: item)
    monkeypatch.setattr(training_agent.training_job_store, "get", lambda _id: job)
    monkeypatch.setattr(training_agent.experiment_store, "get", lambda _id: experiment)
    monkeypatch.setattr(training_agent.experiment_store, "upsert", lambda item: item)
    from backend.app.tasks import training_tasks
    monkeypatch.setattr(
        training_tasks.advance_training_campaign_task,
        "delay",
        lambda job_id: queued.append(job_id) or Task(),
    )

    retried = training_agent.retry_training_evaluation(run.run_id)

    assert queued == [job.job_id]
    assert retried.status == "submitted" and retried.error is None
    assert experiment.status == "evaluating" and experiment.decision == "pending"
    assert experiment.evidence["holdout_evaluation_retry_count"] == 1
    assert experiment.evidence["campaign_advance_task_id"] == "retry-task"
    assert any(call.tool == "retry_development_evaluation" for call in retried.tool_calls)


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
    monkeypatch.setattr(
        training_agent.experiment_store,
        "list",
        lambda predicate=None: [item for item in [experiment] if predicate is None or predicate(item)],
    )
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
    # Rounds launched by the campaign controller continue the original turn
    # instead of reading as a new user message in conversation memory.
    assert launches[0].continued_from_run_id == run.run_id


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
    monkeypatch.setattr(
        training_agent.experiment_store,
        "list",
        lambda predicate=None: [item for item in [experiment] if predicate is None or predicate(item)],
    )
    monkeypatch.setattr(training_agent.experiment_store, "upsert", lambda item: item)
    monkeypatch.setattr(training_agent.experiment_store, "root", lambda: tmp_path)

    training_agent.advance_training_campaign(
        run.run_id, evaluator=lambda **_kwargs: result,
        launcher=lambda _request: pytest.fail("budget-exhausted campaign must not launch another round"),
    )

    assert "实验次数预算已用完" in experiment.evidence["campaign_stop_reason"]


def test_auto_protocol_reads_development_history_when_separated_ids_are_present(monkeypatch):
    dataset = _dataset("train")
    captured = {}

    def snapshot(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return {"experiments": []}

    monkeypatch.setattr(training_agent, "history_snapshot", snapshot)
    request = TrainingAgentRequest(
        task="water_leak",
        evaluation_protocol="auto",
        development_dataset_id="development",
        release_holdout_dataset_id="release",
    )

    training_agent._history_for_request(request, dataset)

    assert captured["kwargs"]["metric_source"] == "development_validation"
    assert captured["kwargs"]["evaluation_dataset_id"] == "development"


def test_supplied_optimizer_candidate_cannot_override_device_or_seed(monkeypatch):
    dataset = _dataset("candidate_ds")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _id: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True})
    request = TrainingAgentRequest(
        task="water_leak",
        dataset_id=dataset.dataset_id,
        use_llm_planner=False,
        planner_strategy="optuna_tpe",
        constraints=TrainingAgentConstraints(max_epochs=20, device="0", seed=7),
        candidate_hyper_params=TrainingHyperParams(
            base_weights="yolo11n.pt", epochs=10, imgsz=640, batch=4,
            lr0=0.01, patience=5, device="cpu", seed=999,
        ),
    )

    plan, _ = build_training_plan(request)

    assert plan.hyper_params.device == "0"
    assert plan.hyper_params.seed == 7


def test_initial_plan_is_capped_by_total_campaign_epoch_budget(monkeypatch):
    dataset = _dataset("budget_capped_ds")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _id: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True})

    plan, _ = build_training_plan(TrainingAgentRequest(
        task="water_leak",
        use_llm_planner=False,
        constraints=TrainingAgentConstraints(max_epochs=100),
        experiment_budget=ExperimentBudget(max_rounds=2, max_total_epochs=5),
    ))

    assert plan.hyper_params.epochs == 5
    assert plan.hyper_params.patience <= 5


def test_json_contract_mode_uses_one_llm_decision_without_native_tool_probe(monkeypatch):
    dataset = _dataset("json_contract_ds")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _id: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True})
    monkeypatch.setattr(training_agent, "history_snapshot", lambda *_args, **_kwargs: {"experiments": []})

    class Planner:
        model_config = {"tool_call_mode": "json_contract"}
        policy = {}
        json_calls = 0

        def invoke_tool_step(self, *_args, **_kwargs):
            pytest.fail("json_contract capability mode must not probe native tool calling")

        def invoke_json(self, _system, _human, **kwargs):
            self.json_calls += 1
            proposal = {
                "dataset_id": dataset.dataset_id, "base_weights": "yolo11n.pt",
                "epochs": 10, "imgsz": 640, "batch": 4, "lr0": 0.01,
                "patience": 5, "rationale": "采用单次推理生成成本受限的训练决策",
            }
            kwargs["validator"](proposal)
            invocation = type("Invocation", (), {
                "model_name": "qwen3:4b", "attempts": 1, "elapsed_ms": 12,
            })()
            return proposal, invocation

    planner = Planner()
    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: planner)

    run = run_training_agent(TrainingAgentRequest(task="water_leak", mode="plan"))

    assert run.status == "planned"
    assert planner.json_calls == 1
    assert run.plan is not None and run.plan.planner == "ollama-json-contract"
    protocol = next(call for call in run.tool_calls if call.tool == "training_agent_protocol")
    assert protocol.result["native_tool_call_attempted"] is False
    assert [
        call.tool for call in run.tool_calls
        if call.tool in {"list_dataset_versions", "inspect_training_runtime", "list_training_history"}
    ] == ["list_dataset_versions", "inspect_training_runtime", "list_training_history"]


def test_json_contract_final_plan_enforces_batch_floor(monkeypatch):
    dataset = _dataset("batch_floor_ds")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _id: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True})
    monkeypatch.setattr(training_agent, "history_snapshot", lambda *_args, **_kwargs: {"experiments": []})

    class Planner:
        model_config = {"tool_call_mode": "json_contract"}
        policy = {}

        def invoke_tool_step(self, *_args, **_kwargs):
            pytest.fail("json_contract capability mode must not probe native tool calling")

        def invoke_json(self, _system, _human, **kwargs):
            proposal = {
                "dataset_id": dataset.dataset_id, "base_weights": "yolov8n.pt",
                "epochs": 2, "imgsz": 320, "batch": 1, "lr0": 0.015,
                "patience": 2, "rationale": "显存保守，先以小批量试跑验证配置。",
            }
            kwargs["validator"](proposal)
            invocation = type("Invocation", (), {
                "model_name": "qwen3:4b", "attempts": 1, "elapsed_ms": 10,
            })()
            return proposal, invocation

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: Planner())

    run = run_training_agent(TrainingAgentRequest(
        task="water_leak", mode="plan",
        constraints=TrainingAgentConstraints(max_epochs=2, max_batch=16),
    ))

    assert run.status == "planned"
    assert run.plan is not None
    assert run.plan.hyper_params.batch == 8

    request = TrainingAgentRequest(
        task="water_leak", mode="plan",
        constraints=TrainingAgentConstraints(max_epochs=2, max_batch=16),
    )
    _dataset_version, direct_plan = training_agent._validated_tool_plan(request, {
        "dataset_id": dataset.dataset_id, "base_weights": "yolov8n.pt", "epochs": 2,
        "imgsz": 320, "batch": 1, "lr0": 0.015, "patience": 2,
        "warmup_epochs": 1.0, "rationale": "显存保守，先以小批量试跑验证配置。",
    })
    assert direct_plan.hyper_params.batch == 8
    assert direct_plan.planner_trace["batch_floor_applied"] == 8


def test_llm_planner_refine_enforces_batch_floor(monkeypatch):
    dataset = _dataset("refine_floor_ds", count=1800)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _id: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True})

    class FakePlanner:
        def invoke_json(self, *_args, **kwargs):
            payload = {
                "dataset_id": dataset.dataset_id, "base_weights": "yolov8n.pt", "epochs": 2,
                "imgsz": 320, "batch": 1, "lr0": 0.01, "patience": 2,
                "warmup_epochs": 1.0, "rationale": "使用小批量控制显存占用。",
            }
            kwargs["validator"](payload)
            invocation = type("Invocation", (), {"model_name": "qwen3:8b", "attempts": 1, "elapsed_ms": 20})()
            return payload, invocation

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: FakePlanner())
    plan, _calls = build_training_plan(TrainingAgentRequest(
        task="water_leak",
        constraints=TrainingAgentConstraints(max_epochs=2, max_batch=16),
    ))

    assert plan.hyper_params.batch == 8
    assert plan.planner_trace.get("batch_floor_applied") == 8


def test_json_contract_result_reviewer_uses_one_schema_call_without_native_probe(monkeypatch):
    class Reviewer:
        model_config = {"tool_call_mode": "json_contract"}
        policy = {}
        json_calls = 0

        def invoke_tool_step(self, *_args, **_kwargs):
            pytest.fail("json_contract reviewer must not probe native tool calling")

        def invoke_json(self, _system, _human, **kwargs):
            self.json_calls += 1
            review = {
                "headline": "已获得有效训练指标，可以进入评估。",
                "strengths": ["已获得 mAP50 指标"],
                "risks": [],
                "next_actions": ["在开发验证集上执行评估"],
                "ready_for_review": True,
            }
            kwargs["validator"](review)
            invocation = type("Invocation", (), {
                "model_name": "qwen3:4b", "attempts": 1, "elapsed_ms": 9,
            })()
            return review, invocation

    reviewer = Reviewer()
    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: reviewer)
    job = TrainingJob(
        job_id="json_review", dataset_id="train", status="succeeded",
        result_metrics={"metrics/mAP50(B)": 0.7},
    )

    analysis, calls = training_agent._review_training_result_with_tools(job)

    assert reviewer.json_calls == 1
    assert analysis.ready_for_review is True
    assert [call.tool for call in calls] == [
        "result_reviewer_protocol", "inspect_training_result", "finalize_training_analysis",
    ]
    assert calls[0].result["native_tool_call_attempted"] is False


def test_native_batch_executes_discovery_before_an_earlier_final_call(monkeypatch):
    dataset = _dataset("unordered_ds")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _id: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": True})
    monkeypatch.setattr(training_agent, "history_snapshot", lambda *_args, **_kwargs: {"experiments": []})

    class Message:
        content = ""
        tool_calls = [
            {"id": "final", "name": "finalize_training_plan", "args": {
                "dataset_id": dataset.dataset_id, "base_weights": "yolo11n.pt",
                "epochs": 10, "imgsz": 640, "batch": 4, "lr0": 0.01,
                "patience": 5, "rationale": "模型在一个无序批次中返回全部工具调用",
            }},
            {"id": "history", "name": "list_training_history", "args": {"scope": "same_task_and_dataset_lineage"}},
            {"id": "quality", "name": "inspect_dataset_quality", "args": {"scope": "training_candidates"}},
            {"id": "runtime", "name": "inspect_training_runtime", "args": {"scope": "all"}},
            {"id": "datasets", "name": "list_dataset_versions", "args": {"scope": "training_ready"}},
        ]

    class Planner:
        def invoke_tool_step(self, *_args, **_kwargs):
            return Message()

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: Planner())

    run = run_training_agent(TrainingAgentRequest(task="water_leak", mode="plan"))

    assert run.status == "planned"
    tool_order = [call.tool for call in run.tool_calls]
    assert tool_order.index("list_dataset_versions") < tool_order.index("finalize_training_plan")
    assert tool_order.index("inspect_training_runtime") < tool_order.index("finalize_training_plan")
    assert tool_order.index("list_training_history") < tool_order.index("finalize_training_plan")


def test_first_comparable_experiment_is_reported_as_baseline_not_regression():
    job = TrainingJob(job_id="baseline_job", dataset_id="train", status="succeeded")
    analysis = training_agent.analyze_training_job(job)
    experiment = ExperimentRecord(
        experiment_id="baseline_exp", run_id="baseline_run", campaign_id="baseline_campaign",
        job_id=job.job_id, task="water_leak", dataset_id="train", dataset_lineage_root="train",
        holdout_dataset_id="development", holdout_locked=True,
        development_dataset_id="development", release_holdout_dataset_id="release",
        evaluation_protocol="separated_v2", hypothesis="first bounded baseline",
        hyper_params=TrainingHyperParams(epochs=2), status="succeeded",
        metrics={"map50_95": 0.42}, improved=None, decision="keep",
        evidence={"metric_source": "development_validation"},
    )

    finalized = training_agent._finalize_experiment_analysis(analysis, experiment)

    assert finalized.ready_for_review is True
    assert "首个可比较基线" in finalized.headline
    assert not any("回退" in risk for risk in finalized.risks)
