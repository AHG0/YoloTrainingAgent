"""Policy-constrained agent that plans, launches, and reviews YOLO training."""
from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from filelock import FileLock
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, ConfigDict, Field

from backend.app.core.time import now_beijing, now_iso
from backend.app.models.dataset import DatasetVersion
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.models.training_agent import (
    DatasetDecision,
    ToolCallRecord,
    TrainingAgentRequest,
    TrainingAgentRun,
    TrainingPlan,
    TrainingResultAnalysis,
)
from backend.app.services.adapters.llm_adapter import build_training_planner_llm, extract_json_block
from backend.app.services.agents.dataset_quality import inspect_training_candidates
from backend.app.services.agents.training_decision_space import (
    effective_decision_space,
    final_action_schema,
    load_training_decision_space,
    validate_decision,
    validate_recoverable_decision,
)
from backend.app.services.datasets import export_dataset
from backend.app.services.experiments import (
    complete_experiment,
    create_experiment,
    dataset_lineage_root,
    history_snapshot,
    sync_campaign_state,
    validate_experiment_policy,
)
from backend.app.services.model_eval.eval_runner import evaluate_weights_on_holdout
from backend.app.services.trainer import SubmitTrainingRequest, submit_job
from backend.app.services.trainer.trainer_runner import runtime_snapshot
from backend.app.services.trainer.trainer_service import reconcile_job
from backend.app.stores import (
    dataset_version_store,
    experiment_store,
    training_agent_run_store,
    training_job_store,
)


def _now_iso() -> str:
    return now_iso()


def _history_for_request(request: TrainingAgentRequest, dataset: DatasetVersion) -> dict[str, Any]:
    args = (
        request.task,
        dataset_lineage_root(dataset),
        request.experiment_budget.primary_metric,
    )
    separated = request.evaluation_protocol == "separated_v2" or (
        request.evaluation_protocol == "auto"
        and bool(request.development_dataset_id or request.release_holdout_dataset_id)
    )
    if not separated and not request.history_cutoff_at:
        return history_snapshot(*args)
    return history_snapshot(
        *args,
        created_before=request.history_cutoff_at,
        metric_source=(
            "development_validation" if separated else "locked_holdout"
        ),
        evaluation_dataset_id=(
            request.development_dataset_id or dataset.dataset_id
            if separated else None
        ),
    )


def _record(tool: str, arguments: dict[str, Any], summary: str, result: Any | None = None) -> ToolCallRecord:
    return ToolCallRecord(tool=tool, arguments=arguments, summary=summary, result=result)


def _tool_result_summary(tool: str, result: Any) -> str:
    serialized = json.dumps(result, ensure_ascii=False)
    if tool in {"finalize_training_plan", "submit_yolo_training"}:
        return serialized
    return serialized[:500]


def _response_text(response: Any) -> str:
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in content]
        return "\n".join(part for part in parts if part).strip()
    return str(content or "").strip()


def _recover_tool_calls_from_text(content: str, *, final_action: str | None = None) -> list[dict[str, Any]]:
    """Recover tool calls when an Ollama model serializes them into message content."""
    if not content:
        return []
    try:
        payload = extract_json_block(content)
    except ValueError:
        return []
    entries = payload.get("tool_calls") if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        entries = [entries]
    recovered: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        function = entry.get("function") if isinstance(entry.get("function"), dict) else entry
        name = function.get("name") or function.get("tool")
        args = function.get("args", function.get("arguments", function.get("parameters")))
        if not name and final_action and {"dataset_id", "base_weights", "epochs", "batch"}.issubset(function):
            name, args = final_action, function
        if not name or not isinstance(args, dict):
            continue
        recovered.append({"id": str(entry.get("id") or f"recovered_{index}_{name}"), "name": str(name), "args": args})
    return recovered


def _compact_discovery_context(discovery_results: dict[str, Any]) -> dict[str, Any]:
    datasets = discovery_results.get("list_dataset_versions", {}).get("datasets", [])
    runtime = discovery_results.get("inspect_training_runtime", {})
    history = discovery_results.get("list_training_history", {})
    quality = discovery_results.get("inspect_dataset_quality", {})
    experiments = history.get("experiments", []) if isinstance(history, dict) else []
    return {
        "datasets": [
            {key: item.get(key) for key in ("dataset_id", "sample_count", "classes", "train_count", "val_count")}
            for item in datasets[:10]
            if isinstance(item, dict)
        ],
        "runtime": {
            key: runtime.get(key)
            for key in ("cuda_available", "cuda_device_name", "cuda_total_memory_gb", "recommended_device")
        },
        "dataset_quality": [
            {
                key: item.get(key)
                for key in (
                    "dataset_id", "status", "quality_score", "annotation_count",
                    "invalid_annotation_rows", "small_object_ratio",
                    "class_imbalance_ratio", "blocking_issues", "warnings",
                    "recommended_actions",
                )
            }
            for item in quality.get("profiles", [])[:10]
            if isinstance(item, dict)
        ],
        "history": {
            "match_scope": history.get("match_scope") if isinstance(history, dict) else None,
            "total_experiments": history.get("total_experiments", 0) if isinstance(history, dict) else 0,
            "comparable_experiments": history.get("comparable_experiments", 0) if isinstance(history, dict) else 0,
            "excluded_experiments": history.get("excluded_experiments", 0) if isinstance(history, dict) else 0,
            "best_baseline_experiment_id": history.get("best_baseline_experiment_id") if isinstance(history, dict) else None,
            "top_configurations": history.get("top_configurations", [])[:5] if isinstance(history, dict) else [],
            "parameter_effects": history.get("parameter_effects", []) if isinstance(history, dict) else [],
            "failure_reasons": history.get("failure_reasons", []) if isinstance(history, dict) else [],
            "experiments": [
                {key: item.get(key) for key in ("experiment_id", "status", "decision", "changed_fields", "metrics", "metric_delta", "hyper_params", "stop_reason")}
                for item in experiments[-5:]
                if isinstance(item, dict)
            ],
        },
    }


def _decision_constraints(request: TrainingAgentRequest) -> Any:
    """Apply request-level cost caps before asking the model for a proposal."""
    return request.constraints.model_copy(update={
        "max_epochs": min(
            request.constraints.max_epochs,
            request.experiment_budget.max_total_epochs,
        ),
    })


def _history_guided_candidate(
    request: TrainingAgentRequest,
    proposal: dict[str, Any],
    history: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rerank an LLM proposal with protocol-compatible empirical evidence.

    The LLM still generates a complete bounded configuration. This policy
    layer only exploits an observed configuration when its epoch budget is
    directly comparable, or applies a conservative learning-rate prior for a
    cold-start benchmark. Multi-round follow-up experiments remain free to
    explore because they carry an explicit baseline experiment.
    """
    selected = dict(proposal)
    audit: dict[str, Any] = {
        "policy": "history_evidence_reranker_v1",
        "applied": False,
        "mode": "advisory",
        "original_proposal": dict(proposal),
        "selected_configuration": dict(proposal),
        "evidence_experiment_ids": [],
        "reason": "LLM proposal retained",
    }
    if request.planner_strategy != "agent":
        audit["reason"] = f"planner strategy {request.planner_strategy} bypasses the Agent evidence reranker"
        return selected, audit
    if request.baseline_experiment_id:
        audit["mode"] = "follow_up_exploration"
        audit["reason"] = "explicit follow-up baseline retained LLM exploration autonomy"
        return selected, audit

    top_configurations = history.get("top_configurations", []) if isinstance(history, dict) else []
    feasible: list[dict[str, Any]] = []
    objective = request.objective.lower()
    cost_sensitive = any(token in objective for token in (
        "cost", "gpu hour", "gpu-hour", "efficiency", "throughput", "latency",
        "成本", "效率", "吞吐", "时延", "耗时",
    ))
    audit["objective_mode"] = "quality_per_gpu_hour" if cost_sensitive else "primary_metric_quality"
    proposal_epochs = int(proposal.get("epochs") or 0)
    target_epochs = request.constraints.max_epochs if request.benchmark_id else proposal_epochs
    for item in top_configurations:
        if not isinstance(item, dict) or not isinstance(item.get("hyper_params"), dict):
            continue
        hp = item["hyper_params"]
        try:
            if int(hp.get("epochs", 0)) != target_epochs:
                continue
            historical_candidate = dict(proposal)
            historical_candidate.update({
                key: hp[key]
                for key in ("base_weights", "epochs", "imgsz", "batch", "lr0", "patience")
                if key in hp
            })
            validate_decision(
                historical_candidate,
                constraints=_decision_constraints(request),
                dataset_ids=[str(proposal.get("dataset_id") or "")],
            )
        except (TypeError, ValueError):
            # Old experiments can predate the current policy version. They
            # remain visible in audit history but must not be replayed into a
            # stricter current decision space.
            continue
        feasible.append(item)

    if feasible:
        def ranking_key(item: dict[str, Any]) -> tuple[float, float, int]:
            efficiency = item.get("metric_per_gpu_hour")
            confidence = item.get("confidence_adjusted_metric")
            observed_mean = item.get("mean_metric")
            primary = (
                float(efficiency)
                if cost_sensitive and efficiency is not None
                else float(confidence) if confidence is not None else float("-inf")
            )
            return (
                primary,
                float(observed_mean) if observed_mean is not None else float("-inf"),
                int(item.get("observations") or 0),
            )

        best = max(
            feasible,
            key=ranking_key,
        )
        hp = best["hyper_params"]
        for key in ("base_weights", "epochs", "imgsz", "batch", "lr0", "patience"):
            if key in hp:
                selected[key] = hp[key]
        experiment_ids = [str(value) for value in best.get("experiment_ids", [])]
        selected["rationale"] = (
            f"历史证据重排：复用 {experiment_ids[0] if experiment_ids else '可比实验'} 的同预算高分配置，"
            f"{request.experiment_budget.primary_metric} 均值={float(best.get('mean_metric') or 0):.4f}，"
            f"观测数={int(best.get('observations') or 0)}。"
        )
        audit.update({
            "applied": True,
            "mode": "same_budget_exploitation",
            "selected_configuration": dict(selected),
            "evidence_experiment_ids": experiment_ids,
            "evidence_summary": best,
            "reason": (
                "selected the highest metric-per-GPU-hour configuration with an identical epoch budget"
                if cost_sensitive else
                "selected the highest confidence-adjusted configuration with an identical epoch budget"
            ),
            "changed_fields": [
                key for key in ("base_weights", "epochs", "imgsz", "batch", "lr0", "patience")
                if proposal.get(key) != selected.get(key)
            ],
        })
        return selected, audit

    # At a new evaluation protocol's cold start, the maximum allowed learning
    # rate is an unnecessarily risky boundary choice. Preserve all semantic
    # model/data decisions but fall back to the established YOLO prior.
    lr0 = float(selected.get("lr0") or 0)
    if request.benchmark_id and lr0 >= 0.0195:
        selected["lr0"] = 0.01
        selected["rationale"] = "冷启动证据不足，保留模型与分辨率决策，并采用保守 lr0=0.01 控制训练不稳定风险。"
        audit.update({
            "applied": True,
            "mode": "cold_start_boundary_guard",
            "selected_configuration": dict(selected),
            "reason": "no comparable evidence supported the maximum learning-rate boundary",
            "changed_fields": ["lr0"],
        })
    return selected, audit


def _compact_final_contract(request: TrainingAgentRequest) -> dict[str, Any]:
    schema = final_action_schema(constraints=_decision_constraints(request), dataset_ids=_decision_candidate_ids(request))
    properties = schema.get("properties", {})
    constraint_keys = ("type", "enum", "minimum", "maximum", "multipleOf", "minLength", "maxLength")
    return {
        "required": schema.get("required", []),
        "fields": {
            name: {key: definition[key] for key in constraint_keys if key in definition}
            for name, definition in properties.items()
            if isinstance(definition, dict)
        },
    }


class TrainingToolExecutionError(RuntimeError):
    """A terminal tool failure carrying the audit records collected so far."""

    def __init__(self, message: str, records: list[ToolCallRecord]):
        super().__init__(message)
        self.records = list(records)


def _dataset_usable(dataset: DatasetVersion) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if dataset.purpose == "holdout":
        reasons.append("locked holdout cannot be used for training")
    if dataset.sample_count <= 0:
        reasons.append("empty dataset")
    if not dataset.classes:
        reasons.append("class list is empty")
    if dataset.source_type == "external_yolo":
        if not dataset.data_yaml_path or not Path(dataset.data_yaml_path).exists():
            reasons.append("external data.yaml is missing")
    elif not dataset.split.train_sample_ids:
        reasons.append("training split is empty")
    return not reasons, reasons


def select_dataset(task: str, requested_id: str | None = None) -> tuple[DatasetDecision, list[ToolCallRecord]]:
    candidates = dataset_version_store.list()
    calls = [_record("list_datasets", {"task": task}, f"found {len(candidates)} dataset versions")]
    if requested_id:
        dataset = dataset_version_store.get(requested_id)
        if dataset is None:
            raise ValueError(f"dataset not found: {requested_id}")
        if dataset.task != task:
            raise ValueError(f"dataset task mismatch: expected {task}, got {dataset.task}")
        usable, problems = _dataset_usable(dataset)
        if not usable:
            raise ValueError(f"dataset is not training-ready: {', '.join(problems)}")
        calls.append(_record("inspect_dataset", {"dataset_id": requested_id}, "requested dataset is training-ready"))
        return DatasetDecision(dataset_id=dataset.dataset_id, score=100.0, reasons=["explicitly requested", "training-ready"]), calls

    ranked: list[tuple[float, DatasetVersion, list[str]]] = []
    rejected: list[str] = []
    for dataset in candidates:
        if dataset.task != task:
            continue
        usable, problems = _dataset_usable(dataset)
        if not usable:
            rejected.append(f"{dataset.dataset_id}: {', '.join(problems)}")
            continue
        score = min(60.0, math.log10(max(dataset.sample_count, 1) + 1) * 20.0)
        reasons = [f"{dataset.sample_count} samples", f"{len(dataset.classes)} classes"]
        if dataset.is_holdout_locked or dataset.source_type == "external_yolo":
            score += 15.0
            reasons.append("stable evaluation split or external YOLO layout")
        if dataset.data_yaml_path:
            score += 10.0
            reasons.append("data.yaml available")
        score += min(10.0, len(dataset.split.val_sample_ids) / 10.0)
        ranked.append((score, dataset, reasons))
    if not ranked:
        raise ValueError(f"no training-ready dataset found for task={task}")
    score, selected, reasons = max(ranked, key=lambda item: (item[0], item[1].created_at))
    calls.append(_record("select_dataset", {"task": task}, f"selected {selected.dataset_id} with score {score:.1f}"))
    return DatasetDecision(
        dataset_id=selected.dataset_id,
        score=round(score, 2),
        reasons=reasons,
        rejected_candidates=rejected,
    ), calls


def choose_hyper_params(dataset: DatasetVersion, request: TrainingAgentRequest) -> tuple[TrainingHyperParams, ToolCallRecord]:
    runtime = runtime_snapshot()
    cuda_available = bool(runtime.get("cuda_available"))
    size = dataset.sample_count
    if size < 500:
        epochs, batch, patience = 100, 8, 25
    elif size < 3000:
        epochs, batch, patience = 70, 16, 20
    else:
        epochs, batch, patience = 50, 16, 15
    device = request.constraints.device
    if device == "auto" and not cuda_available:
        batch = min(batch, 4)
    epochs = min(
        epochs,
        request.constraints.max_epochs,
        request.experiment_budget.max_total_epochs,
    )
    batch = min(batch, request.constraints.max_batch)
    weights = request.constraints.preferred_model or ("yolov8s.pt" if cuda_available and size >= 1500 else "yolov8n.pt")
    hp = TrainingHyperParams(
        base_weights=weights,
        epochs=epochs,
        imgsz=640,
        batch=batch,
        lr0=0.01 if size >= 500 else 0.005,
        patience=min(patience, epochs),
        device=device,
        seed=request.constraints.seed,
        extra={"close_mosaic": min(10, max(0, epochs // 5)), "workers": 4 if cuda_available else 2},
    )
    summary = f"selected {weights}, epochs={epochs}, batch={batch}, device={device}; cuda_available={cuda_available}"
    return hp, _record("inspect_runtime_and_plan_hyperparameters", {"sample_count": size}, summary)


class _LLMTrainingProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    base_weights: str
    epochs: int
    imgsz: int
    batch: int
    lr0: float
    patience: int
    optimizer: str = "SGD"
    weight_decay: float = 0.0005
    warmup_epochs: float = 3.0
    freeze: int = 0
    augmentation_profile: str = "balanced"
    rationale: str = Field(min_length=1, max_length=240)


def _proposal_training_extra(proposal: _LLMTrainingProposal) -> dict[str, Any]:
    profiles: dict[str, dict[str, Any]] = {
        "balanced": {"mosaic": 1.0, "mixup": 0.0, "close_mosaic": 10},
        "conservative": {"mosaic": 0.2, "mixup": 0.0, "close_mosaic": 5},
        "small_object": {"mosaic": 1.0, "mixup": 0.1, "scale": 0.7, "close_mosaic": 10},
    }
    extra = {
        "optimizer": proposal.optimizer,
        "weight_decay": proposal.weight_decay,
        "warmup_epochs": proposal.warmup_epochs,
        **profiles[proposal.augmentation_profile],
    }
    if proposal.freeze > 0:
        extra["freeze"] = proposal.freeze
    return extra


class _LLMTrainingReview(BaseModel):
    headline: str = Field(min_length=1, max_length=300)
    strengths: list[str] = Field(default_factory=list, max_length=6)
    risks: list[str] = Field(default_factory=list, max_length=6)
    next_actions: list[str] = Field(default_factory=list, max_length=6)
    ready_for_review: bool = False


def _llm_refine_plan(
    request: TrainingAgentRequest,
    baseline_dataset: DatasetVersion,
    baseline_hp: TrainingHyperParams,
    on_token: Callable[[str], None] | None = None,
) -> tuple[DatasetVersion, TrainingHyperParams, ToolCallRecord, str, str, dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for item in dataset_version_store.list():
        usable, problems = _dataset_usable(item)
        if (
            item.task == request.task
            and usable
            and (request.dataset_id is None or item.dataset_id == request.dataset_id)
        ):
            candidates.append({
                "dataset_id": item.dataset_id,
                "sample_count": item.sample_count,
                "classes": item.classes,
                "source_type": item.source_type,
                "train_count": len(item.split.train_sample_ids),
                "val_count": len(item.split.val_sample_ids),
                "holdout_locked": item.is_holdout_locked,
                "problems": problems,
            })
    allowed_ids = {item["dataset_id"] for item in candidates}
    def validate(payload: Any) -> None:
        proposal = _LLMTrainingProposal.model_validate(payload)
        validate_decision(proposal.model_dump(mode="json"), constraints=_decision_constraints(request), dataset_ids=sorted(allowed_ids))

    runtime = runtime_snapshot()
    memory = _history_for_request(request, baseline_dataset)
    system_prompt = (
        "You are a YOLO training planner. Select one provided dataset and conservative parameters. "
        "Optimize the user's objective while avoiding overfitting and GPU OOM. Return JSON only. "
        "Use structured_experiment_memory as evidence: prefer repeatable positive parameter effects, "
        "treat confounded trials as weak evidence, and avoid recorded failure causes. "
        "Allowed base_weights are yolov8n.pt, yolov8s.pt, yolov8m.pt, yolo11n.pt, yolo11s.pt, and yolo11m.pt. "
        "Never invent paths or datasets."
    )
    human_prompt = json.dumps({
        "task": request.task,
        "objective": request.objective,
        "runtime": runtime,
        "hard_constraints": request.constraints.model_dump(),
        "candidate_datasets": candidates,
        "deterministic_baseline": {
            "dataset_id": baseline_dataset.dataset_id,
            **baseline_hp.model_dump(),
        },
        "structured_experiment_memory": memory,
        "required_output": {
            "dataset_id": "string",
            "base_weights": "approved YOLOv8 or YOLO11 checkpoint",
            "epochs": "integer",
            "imgsz": "integer divisible by 32",
            "batch": "integer",
            "lr0": "float",
            "patience": "integer",
            "optimizer": "SGD or AdamW",
            "weight_decay": "0.0 to 0.01",
            "warmup_epochs": "0.0 to 5.0",
            "freeze": "0 to 20 layers",
            "augmentation_profile": "balanced, conservative, or small_object",
            "rationale": "short Chinese explanation",
        },
    }, ensure_ascii=False)
    llm = build_training_planner_llm()
    if on_token is None:
        payload, invocation = llm.invoke_json(system_prompt, human_prompt, validator=validate, max_attempts=2)
    else:
        invocation = llm.stream_text(system_prompt, human_prompt, on_token)
        payload = extract_json_block(invocation.raw_text)
        validate(payload)
    proposal = _LLMTrainingProposal.model_validate(payload)
    dataset = dataset_version_store.get(proposal.dataset_id)
    if dataset is None:
        raise ValueError(f"planner dataset disappeared: {proposal.dataset_id}")
    hp = baseline_hp.model_copy(deep=True)
    hp.base_weights = proposal.base_weights
    hp.epochs = proposal.epochs
    hp.imgsz = proposal.imgsz
    hp.batch = proposal.batch
    hp.lr0 = proposal.lr0
    hp.patience = min(proposal.patience, proposal.epochs)
    hp.extra = _proposal_training_extra(proposal)
    hp.device = request.constraints.device
    hp.seed = request.constraints.seed
    call = _record(
        "ollama_training_planner",
        {"model": invocation.model_name, "candidate_count": len(candidates)},
        f"model={invocation.model_name}, attempts={invocation.attempts}, elapsed_ms={invocation.elapsed_ms}",
        result={
            "validated_proposal": proposal.model_dump(mode="json"),
            "structured_experiment_memory": memory,
        },
    )
    trace = {
        "provider": "ollama",
        "model": invocation.model_name,
        "attempts": invocation.attempts,
        "elapsed_ms": invocation.elapsed_ms,
        "candidate_datasets": candidates,
        "raw_response": getattr(invocation, "raw_text", json.dumps(payload, ensure_ascii=False)),
        "validated_proposal": proposal.model_dump(mode="json"),
        "structured_experiment_memory": memory,
        "validation": "passed",
        "decision_space": effective_decision_space(constraints=_decision_constraints(request), dataset_ids=sorted(allowed_ids)),
    }
    return dataset, hp, call, invocation.model_name, proposal.rationale, trace


def build_training_plan(
    request: TrainingAgentRequest,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> tuple[TrainingPlan, list[ToolCallRecord]]:
    emit = on_event or (lambda _event, _payload: None)
    emit("stage", {"key": "dataset", "label": "正在检查候选数据集"})
    decision, calls = select_dataset(request.task, request.dataset_id)
    dataset = dataset_version_store.get(decision.dataset_id)
    if dataset is None:
        raise ValueError(f"selected dataset disappeared: {decision.dataset_id}")
    hp, hp_call = choose_hyper_params(dataset, request)
    calls.append(hp_call)
    emit("stage", {"key": "baseline", "label": "已生成确定性参数基线"})
    planner = "deterministic"
    planner_rationale = "Deterministic fallback based on dataset size and runtime capacity."
    planner_trace: dict[str, Any] = {
        "provider": "deterministic",
        "validation": "not_requested" if not request.use_llm_planner else "pending",
    }
    if request.candidate_hyper_params is not None:
        payload = {
            "dataset_id": dataset.dataset_id,
            **request.candidate_hyper_params.model_dump(mode="json", exclude={"extra", "device", "seed"}),
        }
        validation = validate_decision(
            payload,
            constraints=_decision_constraints(request),
            dataset_ids=[dataset.dataset_id],
        )
        hp = request.candidate_hyper_params.model_copy(deep=True)
        # Placement and reproducibility are user-controlled constraints.  A
        # supplied optimizer/fixed candidate may choose tunable fields only.
        hp.device = request.constraints.device
        hp.seed = request.constraints.seed
        planner = f"{'benchmark' if request.benchmark_id else 'optimizer'}-{request.planner_strategy}"
        planner_rationale = (
            f"Fair benchmark candidate supplied by {request.planner_strategy}; "
            "the same registered decision-space validation is enforced."
        )
        planner_trace = {**validation, "provider": request.planner_strategy, "benchmark_id": request.benchmark_id}
        calls.append(_record(
            "validate_benchmark_candidate",
            {"strategy": request.planner_strategy, "candidate": payload},
            "benchmark candidate passed the registered decision space",
            result=planner_trace,
        ))
    if request.use_llm_planner:
        try:
            emit("stage", {"key": "llm", "label": "Ollama 正在生成训练方案"})
            dataset, hp, llm_call, model_name, planner_rationale, planner_trace = _llm_refine_plan(
                request,
                dataset,
                hp,
                on_token=lambda token: emit("token", {"text": token}),
            ) if on_event is not None else _llm_refine_plan(request, dataset, hp)
            calls.append(llm_call)
            planner = f"ollama:{model_name}"
            decision, selection_calls = select_dataset(request.task, dataset.dataset_id)
            calls.extend(selection_calls[-1:])
            emit("stage", {"key": "validate", "label": "大模型方案已通过策略校验"})
        except Exception as exc:
            planner_trace = {
                "provider": "ollama",
                "validation": "failed",
                "fallback": "deterministic",
                "error": f"{exc.__class__.__name__}: {exc}",
            }
            calls.append(ToolCallRecord(
                tool="ollama_training_planner",
                arguments={},
                outcome="failed",
                summary=f"{exc.__class__.__name__}: {exc}; deterministic fallback retained",
            ))
            emit("stage", {"key": "fallback", "label": "大模型方案不可用，已回退确定性方案"})
    final_payload = {
        "dataset_id": dataset.dataset_id,
        **hp.model_dump(mode="json", exclude={"extra", "device", "seed"}),
        "rationale": planner_rationale,
    }
    final_validation = validate_decision(
        final_payload,
        constraints=_decision_constraints(request),
        dataset_ids=[dataset.dataset_id],
    )
    planner_trace = {**planner_trace, "final_policy_validation": final_validation}
    calls.append(_record(
        "validate_training_plan",
        {"candidate": final_payload},
        "final training configuration passed the registered decision space",
        result=final_validation,
    ))
    plan = TrainingPlan(
        task=request.task,
        objective=request.objective,
        dataset=decision,
        hyper_params=hp,
        model_name=f"{Path(hp.base_weights).stem}_{request.task}_agent",
        planner=planner,
        planner_rationale=planner_rationale,
        planner_trace=planner_trace,
        safeguards=[
            "dataset task and non-empty splits validated",
            "hyperparameters clamped by request constraints",
            "deterministic seed recorded",
            "production promotion requires a separate review step",
        ],
    )
    emit("stage", {"key": "complete", "label": "训练方案已完成"})
    return plan, calls


_METRIC_ALIASES = {
    "map50": ("map50", "metrics/mAP50(B)"),
    "map50_95": ("map50_95", "metrics/mAP50-95(B)"),
    "precision": ("precision", "metrics/precision(B)"),
    "recall": ("recall", "metrics/recall(B)"),
    "fitness": ("fitness",),
}


def _normalize_metrics(raw: dict[str, float]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for target, aliases in _METRIC_ALIASES.items():
        for alias in aliases:
            if alias in raw:
                value = float(raw[alias])
                if math.isfinite(value):
                    normalized[target] = round(value, 6)
                break
    if "precision" in normalized and "recall" in normalized:
        p, r = normalized["precision"], normalized["recall"]
        normalized["f1"] = round(2 * p * r / (p + r), 6) if p + r else 0.0
    return normalized


def analyze_training_job(job: TrainingJob) -> TrainingResultAnalysis:
    job = reconcile_job(job)
    metrics = _normalize_metrics(job.result_metrics)
    strengths: list[str] = []
    risks: list[str] = []
    actions: list[str] = []
    if job.status in {"failed", "cancelled"}:
        risks.append(job.error_message or job.error or ("training was cancelled" if job.status == "cancelled" else "training failed without an error message"))
        actions.extend(["inspect the training log and data.yaml", "verify labels, class indices, and device availability", "retry only after the root cause is fixed"])
        headline = "Training was cancelled." if job.status == "cancelled" else "Training failed and requires intervention."
        return TrainingResultAnalysis(job_id=job.job_id, status=job.status, headline=headline, normalized_metrics=metrics, risks=risks, next_actions=actions)
    if job.status in {"pending", "running"}:
        return TrainingResultAnalysis(job_id=job.job_id, status=job.status, headline="Training is still in progress.", normalized_metrics=metrics, next_actions=["poll the job again after more epochs complete"])
    precision, recall = metrics.get("precision"), metrics.get("recall")
    map50 = metrics.get("map50")
    if map50 is not None and map50 >= 0.8:
        strengths.append(f"mAP50 is strong at {map50:.3f}")
    elif map50 is not None:
        risks.append(f"mAP50 is only {map50:.3f}")
        actions.append("inspect per-class AP and add hard examples for weak classes")
    if precision is not None and recall is not None:
        if precision - recall > 0.12:
            risks.append("recall trails precision, indicating likely false-negative pressure")
            actions.append("add missed positives and review confidence/augmentation settings")
        elif recall - precision > 0.12:
            risks.append("precision trails recall, indicating likely false-positive pressure")
            actions.append("mine hard negatives and review confusing backgrounds")
        else:
            strengths.append("precision and recall are reasonably balanced")
    if not metrics:
        risks.append("no recognized Ultralytics metrics were found")
        actions.append("verify results.csv and metrics artifact collection")
    actions.extend(["evaluate best.pt on a locked holdout set", "compare against the current baseline before promotion"])
    ready = job.status == "succeeded" and bool(metrics) and not any("no recognized" in risk for risk in risks)
    return TrainingResultAnalysis(
        job_id=job.job_id,
        status=job.status,
        headline="Training completed; holdout review is required before promotion." if ready else "Training completed with quality risks to review.",
        normalized_metrics=metrics,
        strengths=strengths,
        risks=risks,
        next_actions=list(dict.fromkeys(actions)),
        ready_for_review=ready,
    )


_APPROVED_YOLO_WEIGHTS = set(load_training_decision_space().parameters["base_weights"].values)
_REQUIRED_TRAINING_DISCOVERY = tuple(load_training_decision_space().required_discovery_tools)


def _candidate_dataset_versions(request: TrainingAgentRequest) -> list[DatasetVersion]:
    candidates: list[DatasetVersion] = []
    for dataset in dataset_version_store.list():
        usable, _ = _dataset_usable(dataset)
        if (
            dataset.task == request.task
            and usable
            and (request.dataset_id is None or dataset.dataset_id == request.dataset_id)
        ):
            candidates.append(dataset)
    return sorted(candidates, key=lambda item: item.created_at, reverse=True)


def _decision_candidate_ids(request: TrainingAgentRequest) -> list[str]:
    return sorted({dataset.dataset_id for dataset in _candidate_dataset_versions(request)})


def _selected_quality_profile(quality: dict[str, Any] | None, dataset_id: str) -> dict[str, Any]:
    profiles = quality.get("profiles", []) if isinstance(quality, dict) else []
    profile = next(
        (item for item in profiles if isinstance(item, dict) and item.get("dataset_id") == dataset_id),
        None,
    )
    if profile is None:
        raise ValueError(f"dataset quality evidence missing for selected dataset: {dataset_id}")
    if profile.get("blocking_issues"):
        raise ValueError(
            f"selected dataset failed the quality gate: {profile['blocking_issues']}"
        )
    return profile


def _training_tool_schemas(request: TrainingAgentRequest) -> list[dict[str, Any]]:
    common = [
        {
            "type": "function",
            "function": {
                "name": "list_dataset_versions",
                "description": "List training-ready dataset versions for the requested detection task.",
                "parameters": {"type": "object", "properties": {"scope": {"type": "string", "enum": ["training_ready"]}}, "required": ["scope"], "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_dataset_quality",
                "description": "Inspect annotation validity, class balance, object sizes, and actionable data risks for candidate datasets.",
                "parameters": {"type": "object", "properties": {"scope": {"type": "string", "enum": ["training_candidates"]}}, "required": ["scope"], "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_training_history",
                "description": "Inspect prior experiments, the best comparable baseline, changed variables, failures, and stop reasons.",
                "parameters": {"type": "object", "properties": {"scope": {"type": "string", "enum": ["same_task_and_dataset_lineage"]}}, "required": ["scope"], "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_training_runtime",
                "description": "Inspect Ultralytics, CPU and CUDA availability before choosing model size and batch.",
                "parameters": {"type": "object", "properties": {"scope": {"type": "string", "enum": ["all"]}}, "required": ["scope"], "additionalProperties": False},
            },
        },
    ]
    action_name = "submit_yolo_training" if request.mode == "execute" else "finalize_training_plan"
    common.append({
        "type": "function",
        "function": {
            "name": action_name,
            "description": (
                "Validate and submit the selected YOLO training job. This is the only side-effecting tool."
                if request.mode == "execute" else "Validate and return the final training plan without starting training."
            ),
            "parameters": final_action_schema(constraints=_decision_constraints(request), dataset_ids=_decision_candidate_ids(request)),
        },
    })
    return common


def _validated_tool_plan(request: TrainingAgentRequest, args: dict[str, Any]) -> tuple[DatasetVersion, TrainingPlan]:
    raw_proposal = _LLMTrainingProposal.model_validate(args)
    normalized_payload, validation_evidence = validate_recoverable_decision(
        raw_proposal.model_dump(mode="json"),
        constraints=_decision_constraints(request),
        dataset_ids=_decision_candidate_ids(request),
    )
    proposal = _LLMTrainingProposal.model_validate(normalized_payload)
    dataset = dataset_version_store.get(proposal.dataset_id)
    if dataset is None or dataset.task != request.task:
        raise ValueError("selected dataset does not exist or has the wrong task")
    usable, problems = _dataset_usable(dataset)
    if not usable:
        raise ValueError(f"selected dataset is not training-ready: {', '.join(problems)}")
    hp = TrainingHyperParams(
        base_weights=proposal.base_weights,
        epochs=proposal.epochs,
        imgsz=proposal.imgsz,
        batch=proposal.batch,
        lr0=proposal.lr0,
        patience=min(proposal.patience, proposal.epochs),
        device=request.constraints.device,
        seed=request.constraints.seed,
        extra=_proposal_training_extra(proposal),
    )
    plan = TrainingPlan(
        task=request.task,
        objective=request.objective,
        dataset=DatasetDecision(dataset_id=dataset.dataset_id, score=100, reasons=["selected through native LLM tool calling"]),
        hyper_params=hp,
        model_name=f"{Path(hp.base_weights).stem}_{request.task}_agent",
        planner="ollama-native-tools",
        planner_rationale=proposal.rationale,
        planner_trace={
            "provider": "ollama",
            "validation": "passed",
            "protocol": "native_tool_calling",
            **validation_evidence,
        },
        safeguards=["approved YOLO weights only", "dataset and task validated", "user limits enforced", "production promotion remains separate"],
    )
    return dataset, plan


def _planner_tool_call_mode(llm: Any) -> str:
    """Resolve the configured protocol without guessing for test doubles.

    ``auto`` uses native tools unless the model registry explicitly marks the
    model as not supporting them.  Deployments with a known small-model
    capability profile can select ``json_contract`` and avoid a predictably
    empty native-tool turn.
    """
    model_config = getattr(llm, "model_config", {}) or {}
    policy = getattr(llm, "policy", {}) or {}
    mode = str(
        model_config.get("tool_call_mode")
        or policy.get("tool_call_mode")
        or "auto"
    ).strip().lower()
    if mode not in {"auto", "native_tools", "json_contract"}:
        raise ValueError(f"unsupported training planner tool_call_mode: {mode}")
    if mode == "auto":
        return "json_contract" if model_config.get("supports_native_tool_calls") is False else "native_tools"
    return mode


def _run_json_contract_training_tools(
    request: TrainingAgentRequest,
    llm: Any,
    on_event: Callable[[str, dict[str, Any]], None] | None,
) -> tuple[TrainingPlan, TrainingJob | None, list[ToolCallRecord]]:
    """Run mandatory read-only discovery, then make one bounded LLM decision."""
    emit = on_event or (lambda _event, _payload: None)
    records: list[ToolCallRecord] = [ToolCallRecord(
        tool="training_agent_protocol",
        arguments={"mode": "json_contract"},
        outcome="skipped",
        summary="capability profile selected the single-inference JSON contract protocol",
        result={
            "mode": "json_contract",
            "native_tool_call_attempted": False,
            "controlled_discovery": True,
        },
    )]
    discovery_results: dict[str, Any] = {}
    discovery_specs = (
        ("list_dataset_versions", {"scope": "training_ready"}),
        ("inspect_dataset_quality", {"scope": "training_candidates"}),
        ("inspect_training_runtime", {"scope": "all"}),
        ("list_training_history", {"scope": "same_task_and_dataset_lineage"}),
    )
    try:
        for name, arguments in discovery_specs:
            if name == "list_dataset_versions":
                datasets = []
                for item in dataset_version_store.list():
                    usable, problems = _dataset_usable(item)
                    if item.task == request.task and usable and (
                        not request.dataset_id or item.dataset_id == request.dataset_id
                    ):
                        datasets.append({
                            "dataset_id": item.dataset_id,
                            "sample_count": item.sample_count,
                            "classes": item.classes,
                            "source_type": item.source_type,
                            "train_count": len(item.split.train_sample_ids),
                            "val_count": len(item.split.val_sample_ids),
                            "data_yaml_path": item.data_yaml_path,
                            "problems": problems,
                        })
                result: dict[str, Any] = {"datasets": datasets}
            elif name == "inspect_dataset_quality":
                result = inspect_training_candidates(_candidate_dataset_versions(request))
            elif name == "inspect_training_runtime":
                result = runtime_snapshot()
            else:
                requested = dataset_version_store.get(request.dataset_id) if request.dataset_id else None
                if requested is None:
                    decision, _ = select_dataset(request.task, request.dataset_id)
                    requested = dataset_version_store.get(decision.dataset_id)
                if requested is None:
                    raise ValueError("no dataset is available for training history lookup")
                result = _history_for_request(request, requested)
            discovery_results[name] = result
            records.append(_record(name, arguments, _tool_result_summary(name, result), result=result))
            emit("tool", {"name": name, "arguments": arguments, "outcome": "succeeded", "result": result})
    except Exception as exc:
        error = f"{exc.__class__.__name__}: {exc}"
        records.append(ToolCallRecord(
            tool=name,
            arguments=arguments,
            outcome="failed",
            summary=error,
            result={"error": error},
        ))
        emit("tool", {"name": name, "arguments": arguments, "outcome": "failed", "result": {"error": error}})
        raise TrainingToolExecutionError(error, records) from exc

    emit("stage", {"key": "tool_reasoning", "label": "LLM is selecting one bounded training configuration"})
    recovery_validation: dict[str, Any] = {}

    def validate_proposal(value: Any) -> None:
        proposal = _LLMTrainingProposal.model_validate(value)
        normalized, evidence = validate_recoverable_decision(
            proposal.model_dump(mode="json"),
            constraints=_decision_constraints(request),
            dataset_ids=_decision_candidate_ids(request),
        )
        value.clear()
        value.update(normalized)
        recovery_validation.clear()
        recovery_validation.update(evidence)

    try:
        proposal, invocation = llm.invoke_json(
            "/no_think\nYou are a policy-constrained YOLO experiment planner. Return only one complete flat JSON training configuration. Use the verified discovery evidence and never invent datasets, weights, or metrics.",
            (
                f"Task: {request.task}\nObjective: {request.objective}\nMode: {request.mode}\n"
                f"Verified discovery: {json.dumps(_compact_discovery_context(discovery_results), ensure_ascii=False)}\n"
                f"Allowed field contract: {json.dumps(_compact_final_contract(request), ensure_ascii=False)}\n"
                "Choose the complete core configuration and, when evidence supports it, optimizer, weight_decay, warmup_epochs, freeze, and augmentation_profile. Add a concise falsifiable rationale."
            ),
            retry_prompt=(
                "Return only the required flat fields and obey every numeric bound. "
                "Do not wrap the configuration in another object."
            ),
            max_attempts=3,
            validator=validate_proposal,
            response_schema=final_action_schema(
                constraints=_decision_constraints(request),
                dataset_ids=_decision_candidate_ids(request),
            ),
        )
        ranked_args, ranking = _history_guided_candidate(
            request,
            dict(proposal),
            discovery_results.get("list_training_history"),
        )
        records.append(_record(
            "rank_training_candidate",
            {"proposal": proposal, "primary_metric": request.experiment_budget.primary_metric},
            ranking["reason"],
            result=ranking,
        ))
        emit("tool", {
            "name": "rank_training_candidate",
            "arguments": {"proposal": proposal, "primary_metric": request.experiment_budget.primary_metric},
            "outcome": "succeeded",
            "result": ranking,
        })
        dataset, plan = _validated_tool_plan(request, ranked_args)
        quality_profile = _selected_quality_profile(
            discovery_results.get("inspect_dataset_quality"),
            dataset.dataset_id,
        )
        plan.planner = "ollama-json-contract"
        plan.planner_trace.update({
            "protocol": "json_contract",
            "native_tool_call_attempted": False,
            "model": getattr(invocation, "model_name", "unknown"),
            "attempts": getattr(invocation, "attempts", 1),
            "elapsed_ms": getattr(invocation, "elapsed_ms", 0),
            "json_contract_validation": recovery_validation,
            "history_evidence_ranking": ranking,
            "dataset_quality": quality_profile,
        })
        if ranking["applied"]:
            plan.planner = f"{plan.planner}+evidence-reranked"
            plan.planner_rationale = str(ranked_args["rationale"])
        action_name = "submit_yolo_training" if request.mode == "execute" else "finalize_training_plan"
        if request.mode == "execute":
            validate_experiment_policy(request, dataset, plan.hyper_params)
            result = {
                "accepted": True,
                "status": "policy_validated",
                "submission": "deferred_until_experiment_is_persisted",
            }
        else:
            result = {"accepted": True, "plan": plan.model_dump(mode="json")}
        records.append(_record(action_name, dict(ranked_args), _tool_result_summary(action_name, result), result=result))
        emit("decision", {"plan": plan.model_dump(mode="json")})
        emit("tool", {
            "name": action_name,
            "arguments": dict(ranked_args),
            "outcome": "succeeded",
            "result": result,
        })
        return plan, None, records
    except TrainingToolExecutionError:
        raise
    except Exception as exc:
        error = f"{exc.__class__.__name__}: {exc}"
        records.append(ToolCallRecord(
            tool="training_agent_json_contract",
            arguments={"mode": "json_contract"},
            outcome="failed",
            summary=error,
            result={"error": error},
        ))
        raise TrainingToolExecutionError(error, records) from exc


def _run_native_training_tools(
    request: TrainingAgentRequest,
    submitter: Callable[[SubmitTrainingRequest], TrainingJob],
    on_event: Callable[[str, dict[str, Any]], None] | None,
) -> tuple[TrainingPlan, TrainingJob | None, list[ToolCallRecord]]:
    llm = build_training_planner_llm()
    if _planner_tool_call_mode(llm) == "json_contract":
        return _run_json_contract_training_tools(request, llm, on_event)
    tools = _training_tool_schemas(request)
    action_name = "submit_yolo_training" if request.mode == "execute" else "finalize_training_plan"
    emit = on_event or (lambda _event, _payload: None)
    messages: list[Any] = [
        SystemMessage(content=(
            "/no_think\nYou are an autonomous but policy-constrained YOLO training agent. "
            "You MUST call list_dataset_versions, inspect_dataset_quality, inspect_training_runtime, and list_training_history before the final action tool. "
            "Call one or more missing read-only discovery tools each turn until all required discovery succeeds, then call the final action tool. "
            "Never repeat a tool whose successful result is already present. "
            "Choose the dataset version, YOLO generation/size, and safe parameters for the objective. "
            "Use the data-quality profile, reported GPU memory, and dataset size to choose a safe configuration. "
            "Prefer larger images when small objects dominate, avoid blocked datasets, and treat severe class imbalance as a data risk. "
            "If a baseline exists, return a coherent full training configuration and state a falsifiable hypothesis. "
            "Use history.parameter_effects as empirical evidence, discount confounded trials, and avoid history.failure_reasons. "
            "Use only history.experiments and history.top_configurations as comparable metric evidence; excluded experiments are audit counts, not optimization evidence. "
            "Prefer the highest confidence-adjusted same-budget configuration unless you are running an explicit follow-up hypothesis. "
            "You may change multiple parameters together when the runtime, dataset, or objective justifies it. "
            "Use only tool calls; do not merely describe what should be done."
        )),
        HumanMessage(content=json.dumps({
            "task": request.task,
            "objective": request.objective,
            "requested_dataset_id": request.dataset_id,
            "mode": request.mode,
            "constraints": request.constraints.model_dump(mode="json"),
        }, ensure_ascii=False)),
    ]
    records: list[ToolCallRecord] = []
    inspected: set[str] = set()
    evidence_sources: list[str] = []
    discovery_results: dict[str, Any] = {}
    final_plan: TrainingPlan | None = None
    final_recovery_kind: str | None = None
    submitted: TrainingJob | None = None
    for turn in range(8):
        emit("stage", {"key": "tool_reasoning", "label": f"LLM tool-calling turn {turn + 1}"})
        response = llm.invoke_tool_step(messages, tools)
        messages.append(response)
        calls = list(getattr(response, "tool_calls", None) or [])
        if not calls:
            content = _response_text(response)
            final_name = action_name if len(inspected) == len(_REQUIRED_TRAINING_DISCOVERY) else None
            calls = _recover_tool_calls_from_text(content, final_action=final_name)
            if calls:
                if any(str(call.get("name")) == action_name for call in calls):
                    final_recovery_kind = "content_json"
                messages[-1] = AIMessage(content="", tool_calls=calls)
                records.append(ToolCallRecord(
                    tool="training_agent_protocol",
                    arguments={"turn": turn + 1, "recovery": "content_json", "native_tool_call": False},
                    outcome="skipped",
                    summary="protocol adapter recovered and validated a structured tool call from model content",
                    result={
                        "response": content,
                        "recovered_calls": calls,
                        "recovery": "content_json",
                        "native_tool_call": False,
                    },
                ))
                emit("tool", {
                    "name": "training_agent_protocol",
                    "arguments": {"turn": turn + 1, "recovery": "content_json", "native_tool_call": False},
                    "outcome": "skipped",
                    "result": {
                        "recovery": "content_json",
                        "native_tool_call": False,
                        "calls": [call["name"] for call in calls],
                    },
                })
            else:
                protocol_result = {
                    "response": content,
                    "retry": False,
                    "turn": turn + 1,
                    "recovery": "bounded_protocol_recovery",
                    "native_tool_call": False,
                }
                records.append(ToolCallRecord(
                    tool="training_agent_protocol",
                    arguments={"turn": turn + 1, "native_tool_call": False},
                    outcome="skipped",
                    summary="protocol adapter detected the missing native tool call and started bounded recovery",
                    result=protocol_result,
                ))
                emit("tool", {
                    "name": "training_agent_protocol",
                    "arguments": {"turn": turn + 1, "native_tool_call": False},
                    "outcome": "skipped",
                    "result": protocol_result,
                })
                missing = set(_REQUIRED_TRAINING_DISCOVERY) - inspected
                if missing:
                    recovery_args = {
                        "list_dataset_versions": {"scope": "training_ready"},
                        "inspect_dataset_quality": {"scope": "training_candidates"},
                        "inspect_training_runtime": {"scope": "all"},
                        "list_training_history": {"scope": "same_task_and_dataset_lineage"},
                    }
                    calls = [
                        {"id": f"protocol_{turn}_{name}", "name": name, "args": recovery_args[name]}
                        for name in _REQUIRED_TRAINING_DISCOVERY
                        if name in missing
                    ]
                    messages[-1] = AIMessage(content="", tool_calls=calls)
                    records.append(ToolCallRecord(
                        tool="training_agent_protocol_recovery",
                        arguments={"turn": turn + 1, "recovery": "mandatory_discovery"},
                        outcome="skipped",
                        summary="executing mandatory read-only discovery tools after a protocol miss",
                        result={
                            "recovery": "mandatory_discovery",
                            "recovered_calls": [call["name"] for call in calls],
                        },
                    ))
                    emit("tool", {
                        "name": "training_agent_protocol_recovery",
                        "arguments": {"turn": turn + 1, "recovery": "mandatory_discovery"},
                        "outcome": "skipped",
                        "result": {
                            "recovery": "mandatory_discovery",
                            "calls": [call["name"] for call in calls],
                        },
                    })
                else:
                    invoke_json = getattr(llm, "invoke_json", None)
                    if not callable(invoke_json):
                        raise TrainingToolExecutionError("training agent returned no tool call and structured recovery is unavailable", records)
                    try:
                        response_schema = final_action_schema(constraints=_decision_constraints(request), dataset_ids=_decision_candidate_ids(request))
                        discovery_context = _compact_discovery_context(discovery_results)
                        recovery_validation: dict[str, Any] = {}

                        def validate_recovery(value: Any) -> None:
                            proposal = _LLMTrainingProposal.model_validate(value)
                            normalized, evidence = validate_recoverable_decision(
                                proposal.model_dump(mode="json"),
                                constraints=_decision_constraints(request),
                                dataset_ids=_decision_candidate_ids(request),
                            )
                            # invoke_json returns this same parsed object. Mutating it ensures
                            # the subsequently executed tool receives only the validated form.
                            value.clear()
                            value.update(normalized)
                            recovery_validation.clear()
                            recovery_validation.update(evidence)

                        proposal, invocation = invoke_json(
                            "/no_think\nYou are selecting one bounded YOLO experiment. Return only the flat training-configuration object required by the supplied JSON Schema. Never copy the evidence wrapper and never add commentary.",
                            (
                                f"Task: {request.task}\nObjective: {request.objective}\nMode: {request.mode}\n"
                                f"User limits: {json.dumps(request.constraints.model_dump(mode='json'), ensure_ascii=False)}\n"
                                f"Verified evidence: {json.dumps(discovery_context, ensure_ascii=False)}\n"
                                f"Allowed field contract: {json.dumps(_compact_final_contract(request), ensure_ascii=False)}\n"
                                "Choose one dataset and one complete parameter set. Return the flat object now."
                            ),
                            retry_prompt=(
                                "The previous object did not match the schema. Return only the required flat fields: "
                                "dataset_id, base_weights, epochs, imgsz, batch, lr0, patience, rationale; optional strategy fields must also follow the schema. "
                                "Use the exact numeric bounds from the field contract and keep rationale under 240 characters."
                            ),
                            max_attempts=3,
                            validator=validate_recovery,
                            response_schema=response_schema,
                        )
                        calls = [{"id": f"json_fallback_{turn}_{action_name}", "name": action_name, "args": dict(proposal)}]
                        final_recovery_kind = "validated_json"
                        messages[-1] = AIMessage(content="", tool_calls=calls)
                        records.append(ToolCallRecord(
                            tool="training_agent_protocol_recovery",
                            arguments={"turn": turn + 1, "recovery": "validated_json"},
                            outcome="skipped",
                            summary="recovered final LLM decision through schema-validated JSON",
                            result={
                                "model": getattr(invocation, "model_name", "unknown"),
                                "attempts": getattr(invocation, "attempts", 1),
                                "proposal": proposal,
                                "validation_evidence": recovery_validation,
                            },
                        ))
                        emit("tool", {
                            "name": "training_agent_protocol_recovery",
                            "arguments": {"turn": turn + 1, "recovery": "validated_json"},
                            "outcome": "skipped",
                            "result": {"recovery": "validated_json", "action": action_name},
                        })
                    except Exception as exc:
                        error = f"{exc.__class__.__name__}: {exc}"
                        records.append(ToolCallRecord(tool="training_agent_protocol_recovery", arguments={"turn": turn + 1, "recovery": "validated_json"}, outcome="failed", summary=error, result={"error": error}))
                        raise TrainingToolExecutionError("training agent returned no tool call and structured recovery failed", records) from exc
        # Providers are allowed to return several calls in one assistant
        # message.  Treat the set as a tiny dependency graph: all read-only
        # discovery must complete before the final action, irrespective of the
        # array order chosen by the model.
        discovery_names = {
            *_REQUIRED_TRAINING_DISCOVERY,
        }
        calls = sorted(
            calls,
            key=lambda item: (
                0 if str(item.get("name")) in discovery_names
                else 2 if str(item.get("name")) == action_name
                else 1
            ),
        )
        for call in calls:
            name = str(call.get("name"))
            args = dict(call.get("args") or {})
            call_id = str(call.get("id") or f"tool_{turn}_{name}")
            try:
                if name == "list_dataset_versions":
                    payload = []
                    for item in dataset_version_store.list():
                        usable, problems = _dataset_usable(item)
                        if item.task == request.task and usable and (not request.dataset_id or item.dataset_id == request.dataset_id):
                            payload.append({"dataset_id": item.dataset_id, "sample_count": item.sample_count, "classes": item.classes, "source_type": item.source_type, "train_count": len(item.split.train_sample_ids), "val_count": len(item.split.val_sample_ids), "data_yaml_path": item.data_yaml_path, "problems": problems})
                    inspected.add(name)
                    result: dict[str, Any] = {"datasets": payload}
                    evidence_sources = [str(dataset_version_store.root().resolve())]
                    evidence_sources.extend(str(Path(item["data_yaml_path"]).resolve()) for item in payload if item.get("data_yaml_path"))
                elif name == "inspect_dataset_quality":
                    inspected.add(name)
                    result = inspect_training_candidates(_candidate_dataset_versions(request))
                    for profile in result.get("profiles", []):
                        dataset = dataset_version_store.get(str(profile.get("dataset_id") or ""))
                        if dataset and dataset.data_yaml_path:
                            source = str(Path(dataset.data_yaml_path).resolve())
                            if source not in evidence_sources:
                                evidence_sources.append(source)
                elif name == "inspect_training_runtime":
                    inspected.add(name)
                    result = runtime_snapshot()
                    if "runtime://torch.cuda" not in evidence_sources:
                        evidence_sources.append("runtime://torch.cuda")
                elif name == "list_training_history":
                    requested_dataset = request.dataset_id
                    dataset = dataset_version_store.get(requested_dataset) if requested_dataset else None
                    if dataset is None:
                        decision, _ = select_dataset(request.task, requested_dataset)
                        dataset = dataset_version_store.get(decision.dataset_id)
                    if dataset is None:
                        raise ValueError("no dataset is available for training history lookup")
                    inspected.add(name)
                    result = _history_for_request(request, dataset)
                    history_source = str(experiment_store.root().resolve())
                    if history_source not in evidence_sources:
                        evidence_sources.append(history_source)
                elif name in {"finalize_training_plan", "submit_yolo_training"}:
                    if name != action_name:
                        raise ValueError(
                            f"invalid final action for mode={request.mode}: expected {action_name}, got {name}"
                        )
                    if final_plan is not None:
                        raise ValueError("training agent emitted more than one final action")
                    missing = set(_REQUIRED_TRAINING_DISCOVERY) - inspected
                    if missing:
                        raise ValueError(f"required discovery tools not called: {sorted(missing)}")
                    ranked_args, ranking = _history_guided_candidate(
                        request,
                        args,
                        discovery_results.get("list_training_history"),
                    )
                    records.append(_record(
                        "rank_training_candidate",
                        {"proposal": args, "primary_metric": request.experiment_budget.primary_metric},
                        ranking["reason"],
                        result=ranking,
                    ))
                    emit("tool", {
                        "name": "rank_training_candidate",
                        "arguments": {"proposal": args, "primary_metric": request.experiment_budget.primary_metric},
                        "outcome": "succeeded",
                        "result": ranking,
                    })
                    dataset, candidate_plan = _validated_tool_plan(request, ranked_args)
                    quality_profile = _selected_quality_profile(
                        discovery_results.get("inspect_dataset_quality"),
                        dataset.dataset_id,
                    )
                    # The canonical final tool record must describe the
                    # configuration that will actually run after evidence
                    # reranking, while rank_training_candidate retains the raw
                    # model proposal for provenance.
                    args = ranked_args
                    if final_recovery_kind:
                        candidate_plan.planner = "ollama-constrained-recovery"
                        candidate_plan.planner_trace["protocol"] = "bounded_protocol_recovery"
                        candidate_plan.planner_trace["recovery_kind"] = final_recovery_kind
                    if ranking["applied"]:
                        candidate_plan.planner = f"{candidate_plan.planner}+evidence-reranked"
                        candidate_plan.planner_rationale = str(ranked_args["rationale"])
                    candidate_plan.planner_trace["history_evidence_ranking"] = ranking
                    candidate_plan.planner_trace["dataset_quality"] = quality_profile
                    emit("decision", {"plan": candidate_plan.model_dump(mode="json")})
                    if name == "submit_yolo_training":
                        emit("stage", {"key": "submit", "label": "训练方案已通过策略门禁，正在提交训练"})
                        validate_experiment_policy(request, dataset, candidate_plan.hyper_params)
                        result = {"accepted": True, "status": "policy_validated", "submission": "deferred_until_experiment_is_persisted"}
                    else:
                        result = {"accepted": True, "plan": candidate_plan.model_dump(mode="json")}
                    final_plan = candidate_plan
                else:
                    raise ValueError(f"unknown training tool: {name}")
                records.append(_record(name, args, _tool_result_summary(name, result), result=result))
                if name in set(_REQUIRED_TRAINING_DISCOVERY):
                    discovery_results[name] = result
                messages.append(ToolMessage(content=json.dumps(result, ensure_ascii=False), tool_call_id=call_id))
                emit("tool", {"name": name, "arguments": args, "outcome": "succeeded", "result": result})
                if name == "list_dataset_versions":
                    emit("reasoning", {"node": "data", "summary": f"发现 {len(result['datasets'])} 个符合任务且可训练的数据集版本。", "sources": evidence_sources.copy(), "observations": [f"任务={request.task}", f"候选版本数={len(result['datasets'])}"]})
                elif name == "inspect_dataset_quality":
                    blocked = len(result.get("blocking_dataset_ids", []))
                    emit("reasoning", {"node": "data", "summary": f"已完成 {result.get('inspected', 0)} 个候选数据集的标注质量检查。", "sources": evidence_sources.copy(), "observations": [f"阻断数据集={blocked}", f"检查数量={result.get('inspected', 0)}"]})
                elif name == "inspect_training_runtime":
                    emit("reasoning", {"node": "context", "summary": f"运行环境建议设备为 {result.get('recommended_device', 'unknown')}，CUDA 可用={result.get('cuda_available', False)}。", "sources": ["runtime://torch.cuda"], "observations": [f"CUDA 可用={result.get('cuda_available', False)}", f"建议设备={result.get('recommended_device', 'unknown')}"]})
                elif name == "list_training_history":
                    emit("reasoning", {"node": "context", "summary": f"读取 {len(result.get('experiments', []))} 条可比历史，最佳基线={result.get('best_baseline_experiment_id') or '尚未建立'}。", "sources": [str(experiment_store.root().resolve())], "observations": [f"可比实验数={len(result.get('experiments', []))}", f"最佳基线={result.get('best_baseline_experiment_id') or '无'}"]})
                elif name in {"finalize_training_plan", "submit_yolo_training"}:
                    emit("reasoning", {"node": "decision", "summary": candidate_plan.planner_rationale, "sources": evidence_sources.copy(), "observations": [f"数据集={candidate_plan.dataset.dataset_id}", f"权重={candidate_plan.hyper_params.base_weights}", f"epochs={candidate_plan.hyper_params.epochs}", f"batch={candidate_plan.hyper_params.batch}"], "evidence": candidate_plan.model_dump(mode="json")})
            except Exception as exc:
                error = {"error": f"{exc.__class__.__name__}: {exc}"}
                records.append(ToolCallRecord(tool=name, arguments=args, outcome="failed", summary=error["error"], result=error))
                emit("tool", {"name": name, "arguments": args, "outcome": "failed", "result": error, **error})
                raise TrainingToolExecutionError(error["error"], records) from exc
        if final_plan is not None:
            return final_plan, submitted, records
    raise RuntimeError("training agent exceeded the maximum tool-calling turns")


def _review_training_result_with_tools(
    job: TrainingJob,
    experiment: Any | None = None,
) -> tuple[TrainingResultAnalysis, list[ToolCallRecord]]:
    """Let the LLM inspect persisted training and holdout evidence before reviewing it."""
    llm = build_training_planner_llm()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "inspect_training_result",
                "description": "Read terminal training, locked-holdout, baseline, artifact, and gate evidence.",
                "parameters": {"type": "object", "properties": {"scope": {"type": "string", "enum": ["metrics_and_artifacts"]}}, "required": ["scope"], "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finalize_training_analysis",
                "description": "Return the final evidence-grounded training review and recommended next actions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "headline": {"type": "string"},
                        "strengths": {"type": "array", "items": {"type": "string"}},
                        "risks": {"type": "array", "items": {"type": "string"}},
                        "next_actions": {"type": "array", "items": {"type": "string"}},
                        "ready_for_review": {"type": "boolean"},
                    },
                    "required": ["headline", "strengths", "risks", "next_actions", "ready_for_review"],
                    "additionalProperties": False,
                },
            },
        },
    ]
    messages: list[Any] = [
        SystemMessage(content=(
            "/no_think\nYou are a YOLO training result reviewer. First call inspect_training_result. "
            "Then call finalize_training_analysis. Base every claim on returned metrics and gate evidence. "
            "Never recommend production promotion unless locked-holdout evidence exists and the experiment gate kept it."
        )),
        HumanMessage(content=f"Review training job {job.job_id}."),
    ]
    records: list[ToolCallRecord] = []
    inspected = False
    holdout_ready = bool(
        experiment is not None
        and experiment.evidence.get("holdout_evaluation_status") == "succeeded"
        and experiment.metrics
    )
    normalized = dict(experiment.metrics) if holdout_ready else _normalize_metrics(job.result_metrics)
    if _planner_tool_call_mode(llm) == "json_contract":
        records.append(ToolCallRecord(
            tool="result_reviewer_protocol",
            arguments={"mode": "json_contract"},
            outcome="skipped",
            summary="capability profile selected the single-inference result-review JSON contract",
            result={
                "mode": "json_contract",
                "native_tool_call_attempted": False,
                "controlled_inspection": True,
            },
        ))
        inspection = {
            "job_id": job.job_id,
            "status": job.status,
            "metrics": normalized,
            "raw_metrics": job.result_metrics,
            "error": job.error_message or job.error,
            "weights_path": job.weights_path,
            "artifact_uri": job.artifact_uri,
            "metric_source": (
                "development_validation"
                if holdout_ready and experiment is not None and experiment.evaluation_protocol == "separated_v2"
                else "locked_holdout" if holdout_ready
                else "training_validation"
            ),
            "experiment": (
                {
                    "experiment_id": experiment.experiment_id,
                    "baseline_experiment_id": experiment.baseline_experiment_id,
                    "development_dataset_id": experiment.development_dataset_id,
                    "release_holdout_dataset_id": experiment.release_holdout_dataset_id,
                    "holdout_dataset_id": experiment.holdout_dataset_id,
                    "metrics": experiment.metrics,
                    "baseline_metrics": experiment.evidence.get("baseline_metrics", {}),
                    "metric_deltas": experiment.metric_deltas,
                    "improved": experiment.improved,
                    "decision": experiment.decision,
                    "stop_reason": experiment.stop_reason,
                }
                if experiment is not None else None
            ),
        }
        records.append(_record(
            "inspect_training_result",
            {"scope": "metrics_and_artifacts"},
            _tool_result_summary("inspect_training_result", inspection),
            result=inspection,
        ))
        review_schema = {
            "type": "object",
            "properties": {
                "headline": {"type": "string", "minLength": 1, "maxLength": 300},
                "strengths": {"type": "array", "maxItems": 6, "items": {"type": "string", "maxLength": 240}},
                "risks": {"type": "array", "maxItems": 6, "items": {"type": "string", "maxLength": 240}},
                "next_actions": {"type": "array", "maxItems": 6, "items": {"type": "string", "maxLength": 240}},
                "ready_for_review": {"type": "boolean"},
            },
            "required": ["headline", "strengths", "risks", "next_actions", "ready_for_review"],
            "additionalProperties": False,
        }

        def validate_json_review(value: Any) -> None:
            validated = _LLMTrainingReview.model_validate(value)
            value.clear()
            value.update(validated.model_dump(mode="json"))

        proposal, invocation = llm.invoke_json(
            "/no_think\nYou review one completed YOLO experiment. Return only the required JSON review object. Ground every claim in verified evidence and never approve a rejected experiment.",
            f"Verified evidence: {json.dumps(inspection, ensure_ascii=False)}",
            retry_prompt="Return only a valid concise review object matching the schema; do not invent metrics.",
            max_attempts=3,
            validator=validate_json_review,
            response_schema=review_schema,
        )
        review = _LLMTrainingReview.model_validate(proposal)
        analysis = TrainingResultAnalysis(
            job_id=job.job_id,
            status=job.status,
            headline=review.headline,
            normalized_metrics=normalized,
            strengths=review.strengths,
            risks=review.risks,
            next_actions=review.next_actions,
            ready_for_review=(
                review.ready_for_review
                and job.status == "succeeded"
                and (
                    experiment is None
                    or (holdout_ready and experiment.decision == "keep")
                )
            ),
        )
        records.append(_record(
            "finalize_training_analysis",
            review.model_dump(mode="json"),
            analysis.headline,
            result={
                **analysis.model_dump(mode="json"),
                "protocol": "json_contract",
                "model": getattr(invocation, "model_name", "unknown"),
                "attempts": getattr(invocation, "attempts", 1),
                "elapsed_ms": getattr(invocation, "elapsed_ms", 0),
            },
        ))
        return analysis, records
    for turn in range(4):
        response = llm.invoke_tool_step(messages, tools)
        messages.append(response)
        calls = list(getattr(response, "tool_calls", None) or [])
        if not calls:
            content = str(getattr(response, "content", "") or "")
            records.append(ToolCallRecord(
                tool="result_reviewer_protocol",
                arguments={"turn": turn + 1},
                outcome="skipped",
                summary="reviewer omitted a native tool call; bounded protocol recovery took over",
                result={"response": content, "retry": True},
            ))
            if not inspected:
                calls = [{
                    "id": f"review_recovery_{turn}_inspect",
                    "name": "inspect_training_result",
                    "args": {"scope": "metrics_and_artifacts"},
                }]
                messages[-1] = AIMessage(content="", tool_calls=calls)
                records.append(ToolCallRecord(
                    tool="result_reviewer_protocol_recovery",
                    arguments={"turn": turn + 1, "recovery": "mandatory_inspection"},
                    outcome="skipped",
                    summary="executed the required read-only result inspection after a protocol miss",
                    result={"recovered_calls": ["inspect_training_result"]},
                ))
            else:
                invoke_json = getattr(llm, "invoke_json", None)
                if not callable(invoke_json):
                    raise RuntimeError("result reviewer structured recovery is unavailable")
                review_schema = {
                    "type": "object",
                    "properties": {
                        "headline": {"type": "string", "minLength": 1, "maxLength": 300},
                        "strengths": {"type": "array", "maxItems": 6, "items": {"type": "string", "maxLength": 240}},
                        "risks": {"type": "array", "maxItems": 6, "items": {"type": "string", "maxLength": 240}},
                        "next_actions": {"type": "array", "maxItems": 6, "items": {"type": "string", "maxLength": 240}},
                        "ready_for_review": {"type": "boolean"},
                    },
                    "required": ["headline", "strengths", "risks", "next_actions", "ready_for_review"],
                    "additionalProperties": False,
                }
                evidence = {
                    "job_id": job.job_id,
                    "status": job.status,
                    "metrics": normalized,
                    "metric_source": (
                        "development_validation"
                        if holdout_ready and experiment is not None and experiment.evaluation_protocol == "separated_v2"
                        else "locked_holdout" if holdout_ready
                        else "training_validation"
                    ),
                    "experiment_decision": getattr(experiment, "decision", None),
                    "metric_deltas": getattr(experiment, "metric_deltas", {}),
                    "stop_reason": getattr(experiment, "stop_reason", None),
                }

                def validate_review(value: Any) -> None:
                    validated = _LLMTrainingReview.model_validate(value)
                    value.clear()
                    value.update(validated.model_dump(mode="json"))

                proposal, invocation = invoke_json(
                    "/no_think\nYou review one completed YOLO experiment. Return only the required JSON review object. Ground every claim in the supplied evidence and never approve a rejected experiment.",
                    f"Verified evidence: {json.dumps(evidence, ensure_ascii=False)}",
                    retry_prompt="Return only a valid review object matching the schema. Keep every list item concise and do not invent metrics.",
                    max_attempts=3,
                    validator=validate_review,
                    response_schema=review_schema,
                )
                calls = [{
                    "id": f"review_recovery_{turn}_finalize",
                    "name": "finalize_training_analysis",
                    "args": dict(proposal),
                }]
                messages[-1] = AIMessage(content="", tool_calls=calls)
                records.append(ToolCallRecord(
                    tool="result_reviewer_protocol_recovery",
                    arguments={"turn": turn + 1, "recovery": "validated_json"},
                    outcome="skipped",
                    summary="recovered the final LLM review through schema-validated JSON",
                    result={
                        "model": getattr(invocation, "model_name", "unknown"),
                        "attempts": getattr(invocation, "attempts", 1),
                        "review": proposal,
                    },
                ))
        for call in calls:
            name = str(call.get("name"))
            args = dict(call.get("args") or {})
            call_id = str(call.get("id") or f"review_{turn}_{name}")
            if name == "inspect_training_result":
                inspected = True
                result = {
                    "job_id": job.job_id,
                    "status": job.status,
                    "metrics": normalized,
                    "raw_metrics": job.result_metrics,
                    "error": job.error_message or job.error,
                    "weights_path": job.weights_path,
                    "artifact_uri": job.artifact_uri,
                    "metric_source": "locked_holdout" if holdout_ready else "training_validation",
                    "experiment": (
                        {
                            "experiment_id": experiment.experiment_id,
                            "baseline_experiment_id": experiment.baseline_experiment_id,
                            "holdout_dataset_id": experiment.holdout_dataset_id,
                            "holdout_locked": experiment.holdout_locked,
                            "metrics": experiment.metrics,
                            "baseline_metrics": experiment.evidence.get("baseline_metrics", {}),
                            "metric_deltas": experiment.metric_deltas,
                            "improved": experiment.improved,
                            "decision": experiment.decision,
                            "stop_reason": experiment.stop_reason,
                        }
                        if experiment is not None
                        else None
                    ),
                }
                records.append(_record(name, args, _tool_result_summary(name, result), result=result))
                messages.append(ToolMessage(content=json.dumps(result, ensure_ascii=False), tool_call_id=call_id))
            elif name == "finalize_training_analysis":
                if not inspected:
                    raise RuntimeError("inspect_training_result must be called first")
                analysis = TrainingResultAnalysis(
                    job_id=job.job_id,
                    status=job.status,
                    headline=str(args.get("headline", "Training result reviewed.")),
                    normalized_metrics=normalized,
                    strengths=[str(v) for v in args.get("strengths", [])],
                    risks=[str(v) for v in args.get("risks", [])],
                    next_actions=[str(v) for v in args.get("next_actions", [])],
                    ready_for_review=(
                        bool(args.get("ready_for_review"))
                        and job.status == "succeeded"
                        and (
                            experiment is None
                            or (holdout_ready and experiment.decision == "keep")
                        )
                    ),
                )
                records.append(_record(name, args, analysis.headline, result=analysis.model_dump(mode="json")))
                return analysis, records
            else:
                raise RuntimeError(f"unknown review tool: {name}")
    raise RuntimeError("result reviewer exceeded the maximum tool-calling turns")


def _review_training_result_safely(
    job: TrainingJob,
    *,
    experiment: Any | None = None,
    force_fallback_reason: str | None = None,
) -> tuple[TrainingResultAnalysis, list[ToolCallRecord]]:
    """Keep a successful training/evaluation flow usable if reviewer protocol degrades."""
    try:
        if force_fallback_reason:
            raise RuntimeError(force_fallback_reason)
        return (
            _review_training_result_with_tools(job)
            if experiment is None
            else _review_training_result_with_tools(job, experiment)
        )
    except Exception as exc:
        review_error = f"result review degraded after error: {exc.__class__.__name__}: {exc}"
        analysis = analyze_training_job(job)
        return analysis, [
            ToolCallRecord(
                tool="native_result_review_loop",
                outcome="skipped",
                summary=review_error,
                result={"error": review_error, "fallback": "deterministic_training_analysis"},
            ),
            _record(
                "deterministic_training_analysis",
                {"job_id": job.job_id, "reason": "llm_reviewer_protocol_failure"},
                analysis.headline,
                result=analysis.model_dump(mode="json"),
            ),
        ]


def _finalize_experiment_analysis(
    analysis: TrainingResultAnalysis,
    experiment: Any,
) -> TrainingResultAnalysis:
    """Make locked-holdout evidence and the experiment gate the final source of truth."""
    primary = experiment.budget.primary_metric
    value = experiment.metrics.get(primary)
    delta = experiment.metric_deltas.get(primary)
    baseline_id = experiment.baseline_experiment_id or "none"
    separated = experiment.evaluation_protocol == "separated_v2"
    evaluation_name = "development evaluation" if separated else "locked holdout"
    evaluation_dataset_id = (
        experiment.development_dataset_id if separated else experiment.holdout_dataset_id
    )
    if value is not None and delta is not None:
        evidence = (
            f"{evaluation_name} {evaluation_dataset_id}: {primary}={value:.4f}, "
            f"delta={delta:+.4f} vs {baseline_id}"
        )
    elif value is not None:
        evidence = (
            f"{evaluation_name} {evaluation_dataset_id}: {primary}={value:.4f}; "
            "this is the first comparable campaign baseline"
        )
    else:
        evidence = f"{evaluation_name} {evaluation_dataset_id} did not produce comparable {primary} evidence"
    strengths = list(analysis.strengths)
    risks = list(analysis.risks)
    actions = [
        item for item in analysis.next_actions
        if "locked holdout" not in item.lower() and "baseline" not in item.lower()
    ]
    if experiment.decision == "keep" and experiment.improved:
        strengths.append(evidence)
        headline = f"{evaluation_name.title()} passed; the candidate is eligible for the separate release gate."
        actions.append("run the model release gate before any production transition")
    elif experiment.decision == "keep" and experiment.improved is None and value is not None:
        strengths.append(evidence)
        headline = (
            f"{evaluation_name.title()} established the first comparable baseline; "
            "it is eligible for the separate release gate."
        )
        actions.extend([
            "use this experiment as the baseline for the next bounded round",
            "run the model release gate before any production transition",
        ])
    elif experiment.decision == "stop":
        risks.extend([evidence, experiment.stop_reason or "experiment policy stopped the campaign"])
        headline = f"{evaluation_name.title()} could not produce an eligible candidate."
        actions.extend(["do not publish this candidate", "resolve the recorded stop reason before retrying"])
    else:
        risks.extend([evidence, experiment.stop_reason or "experiment improvement gate rejected the candidate"])
        headline = f"{evaluation_name.title()} rejected the experiment candidate."
        actions.extend([
            "do not publish this candidate",
            "inspect holdout false negatives and use them to design the next bounded experiment",
        ])
    return TrainingResultAnalysis(
        job_id=analysis.job_id,
        status=analysis.status,
        headline=headline,
        normalized_metrics=dict(experiment.metrics),
        strengths=list(dict.fromkeys(strengths)),
        risks=list(dict.fromkeys(risks)),
        next_actions=list(dict.fromkeys(actions)),
        ready_for_review=bool(experiment.decision == "keep" and value is not None),
    )


def run_training_agent(
    request: TrainingAgentRequest,
    *,
    submitter: Callable[[SubmitTrainingRequest], TrainingJob] = submit_job,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    run_id: str | None = None,
) -> TrainingAgentRun:
    existing = training_agent_run_store.get(run_id) if run_id else None
    if existing is not None:
        if existing.request != request:
            raise ValueError(f"reserved training agent run request changed: {run_id}")
        if existing.status != "planning":
            return existing
    run = TrainingAgentRun(
        run_id=run_id or f"train_agent_{uuid.uuid4().hex[:12]}",
        status="planning",
        request=request,
        planning_task_id=existing.planning_task_id if existing else None,
        created_at=existing.created_at if existing else _now_iso(),
    )
    # Persist intent before the potentially slow LLM call. If the API process
    # exits during planning, operators retain an auditable incomplete run
    # instead of losing the request entirely.
    training_agent_run_store.upsert(run)
    experiment = None
    try:
        submitted_job: TrainingJob | None = None
        if request.use_llm_planner:
            try:
                plan, submitted_job, calls = _run_native_training_tools(request, submitter, on_event)
            except TrainingToolExecutionError as exc:
                run.tool_calls.extend(exc.records)
                raise
        else:
            plan, calls = build_training_plan(request, on_event=on_event)
        run.plan = plan
        if request.mode == "plan":
            run.status = "planned"
        if on_event is not None and not any(
            call.tool in {"finalize_training_plan", "submit_yolo_training"}
            and call.outcome == "succeeded"
            for call in calls
        ):
            on_event("decision", {"plan": plan.model_dump(mode="json")})
        run.tool_calls.extend(calls)
        if request.mode == "execute":
            dataset_for_experiment = dataset_version_store.get(plan.dataset.dataset_id)
            if dataset_for_experiment is None:
                raise ValueError(f"dataset not found: {plan.dataset.dataset_id}")
            experiment = create_experiment(
                run.run_id,
                request,
                dataset_for_experiment,
                plan.hyper_params,
                plan.planner_rationale or "Evaluate the selected training configuration against the locked holdout.",
            )
            run.experiment_id = experiment.experiment_id
            job = submitted_job
            if job is None:
                dataset = dataset_version_store.get(plan.dataset.dataset_id)
                if dataset is None:
                    raise ValueError(f"dataset not found: {plan.dataset.dataset_id}")
                if dataset.source_type != "external_yolo" or not dataset.data_yaml_path:
                    exported = export_dataset(dataset.dataset_id)
                    run.tool_calls.append(_record("export_yolo_dataset", {"dataset_id": dataset.dataset_id}, f"exported train={exported.train_count}, val={exported.val_count}"))
                job = submitter(SubmitTrainingRequest(
                    dataset_id=dataset.dataset_id,
                    task=request.task,
                    model_name=plan.model_name,
                    hyper_params=plan.hyper_params,
                    notes=f"training_agent_run={run.run_id}; objective={request.objective}",
                ))
                if not any(call.tool == "submit_yolo_training" for call in run.tool_calls):
                    run.tool_calls.append(_record("submit_yolo_training", {"dataset_id": dataset.dataset_id}, f"submitted job {job.job_id}"))
            run.job_id = job.job_id
            experiment.job_id = job.job_id
            experiment.status = "running" if job.status in {"pending", "running"} else ("succeeded" if job.status == "succeeded" else "failed")
            experiment_store.upsert(experiment)
            run.status = "submitted"
            if job.status in {"succeeded", "failed", "cancelled"}:
                if job.status in {"failed", "cancelled"}:
                    run.analysis = analyze_training_job(job)
                elif request.use_llm_planner:
                    run.analysis, review_calls = _review_training_result_safely(job)
                    run.tool_calls.extend(review_calls)
                else:
                    run.analysis = analyze_training_job(job)
                if job.status == "succeeded":
                    experiment.status = "evaluating"
                    experiment.evidence = {
                        **experiment.evidence,
                        "holdout_evaluation_status": "pending",
                        "training_metrics": run.analysis.normalized_metrics,
                    }
                    experiment.updated_at = _now_iso()
                    experiment_store.upsert(experiment)
                    run.status = "submitted"
                else:
                    complete_experiment(experiment, job, run.analysis.normalized_metrics)
                    run.status = "completed" if job.status == "succeeded" else "failed"
        run.updated_at = _now_iso()
    except Exception as exc:
        if experiment is not None and experiment.job_id is None and experiment.status == "planned":
            experiment.status = "rejected"
            experiment.decision = "stop"
            experiment.stop_reason = f"submission did not start: {exc.__class__.__name__}: {exc}"
            experiment.updated_at = _now_iso()
            experiment_store.upsert(experiment)
        run.status = "failed"
        run.error = f"{exc.__class__.__name__}: {exc}"
        run.tool_calls.append(ToolCallRecord(tool="training_agent", outcome="failed", summary=run.error))
        run.updated_at = _now_iso()
    training_agent_run_store.upsert(run)
    return run


def _holdout_metric_dict(result: Any) -> dict[str, float]:
    metrics = {
        key: float(value)
        for key, value in {
            "map50": result.map50,
            "map50_95": result.map50_95,
            "precision": result.precision,
            "recall": result.recall,
        }.items()
        if value is not None and math.isfinite(float(value))
    }
    precision = metrics.get("precision")
    recall = metrics.get("recall")
    if precision is not None and recall is not None and precision + recall > 0:
        metrics["f1"] = round(2 * precision * recall / (precision + recall), 8)
    if "map50_95" in metrics:
        metrics["fitness"] = metrics["map50_95"]
    return metrics


def _campaign_stop_reason(experiment: Any) -> str | None:
    state = sync_campaign_state(experiment.campaign_id)
    if state is not None and state.status == "stopped":
        return state.stop_reason
    history = sorted(
        experiment_store.list(lambda item: item.campaign_id == experiment.campaign_id),
        key=lambda item: item.round_index,
    )
    consumed = [
        item for item in history
        if item.status in {"running", "evaluating", "succeeded"}
        or (item.status == "planned" and item.job_id is not None)
        or (item.status == "failed" and bool(item.metrics))
    ]
    if experiment.round_index >= experiment.budget.max_rounds:
        return f"round budget exhausted: {experiment.round_index}/{experiment.budget.max_rounds}"
    used_epochs = sum(item.hyper_params.epochs for item in consumed)
    if used_epochs >= experiment.budget.max_total_epochs:
        return f"epoch budget exhausted: {used_epochs}/{experiment.budget.max_total_epochs}"
    return None


def _evaluation_dataset_ready(experiment: Any, dataset: DatasetVersion) -> bool:
    """Accept a locked holdout or the versioned training dataset's own val view.

    In ``separated_v2`` the development surface may intentionally be the
    immutable val split declared by the selected training DatasetVersion. The
    release holdout remains a different locked, blind dataset and is validated
    before the experiment is created.
    """
    if dataset.is_holdout_locked:
        return True
    return bool(
        experiment.evaluation_protocol == "separated_v2"
        and experiment.development_dataset_id == dataset.dataset_id
        and experiment.dataset_id == dataset.dataset_id
        and (dataset.data_yaml_path or dataset.split.val_sample_ids)
    )


def advance_training_campaign(
    run_id: str,
    *,
    evaluator: Callable[..., Any] = evaluate_weights_on_holdout,
    launcher: Callable[[TrainingAgentRequest], TrainingAgentRun] | None = None,
) -> TrainingAgentRun:
    """Evaluate one terminal job on locked holdout and idempotently launch the next round."""
    lock_path = experiment_store.root() / f".campaign-{run_id}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_path), timeout=10):
        run = training_agent_run_store.get(run_id)
        if run is None:
            raise ValueError(f"training agent run not found: {run_id}")
        if not run.job_id or not run.experiment_id:
            raise ValueError(f"run is not an executable experiment: {run_id}")
        job = training_job_store.get(run.job_id)
        experiment = experiment_store.get(run.experiment_id)
        if job is None or experiment is None:
            raise ValueError("training job or experiment record is missing")
        if job.status not in {"succeeded", "failed", "cancelled"}:
            return run

        if job.status != "succeeded":
            run.analysis = analyze_training_job(job)
            run.status = "failed"
            run.error = job.error_message or job.error or "training failed"
            complete_experiment(
                experiment,
                job,
                run.analysis.normalized_metrics,
                metric_source="training_validation",
            )
            training_agent_run_store.upsert(run)
            return run

        already_evaluated = experiment.evidence.get("holdout_evaluation_status") == "succeeded"
        if not already_evaluated:
            holdout = dataset_version_store.get(experiment.holdout_dataset_id)
            if holdout is None or not _evaluation_dataset_ready(experiment, holdout):
                raise ValueError(
                    f"development evaluation dataset is unavailable: {experiment.holdout_dataset_id}"
                )
            if not job.weights_path:
                raise ValueError(f"training job has no weights artifact: {job.job_id}")
            experiment.status = "evaluating"
            experiment.evidence = {**experiment.evidence, "holdout_evaluation_status": "running"}
            experiment.updated_at = _now_iso()
            experiment_store.upsert(experiment)
            try:
                result = evaluator(
                    weights_path=job.weights_path,
                    model_name=job.model_name,
                    task=job.task,
                    training_dataset_id=job.dataset_id,
                    holdout=holdout,
                )
                holdout_metrics = _holdout_metric_dict(result)
                if experiment.budget.primary_metric not in holdout_metrics:
                    raise RuntimeError(
                        f"holdout evaluator did not return primary metric: {experiment.budget.primary_metric}"
                    )
                experiment.evidence = {
                    **experiment.evidence,
                    "holdout_evaluation_status": "succeeded",
                    "holdout_per_class": getattr(result, "per_class", {}),
                    "holdout_raw": getattr(result, "raw", {}),
                }
                complete_experiment(
                    experiment,
                    job,
                    holdout_metrics,
                    metric_source=(
                        "development_validation"
                        if experiment.evaluation_protocol == "separated_v2"
                        else "locked_holdout"
                    ),
                    training_metrics=_normalize_metrics(job.result_metrics),
                )
                primary_delta = experiment.metric_deltas.get(experiment.budget.primary_metric)
                if (
                    primary_delta is not None
                    and primary_delta <= -experiment.budget.prune_regression_margin
                ):
                    experiment.evidence = {
                        **experiment.evidence,
                        "pruned": True,
                        "prune_reason": (
                            f"{experiment.budget.primary_metric} regressed by "
                            f"{abs(primary_delta):.6f}, margin={experiment.budget.prune_regression_margin:.6f}"
                        ),
                    }
                    experiment_store.upsert(experiment)
                    run.tool_calls.append(_record(
                        "prune_experiment_candidate",
                        {"experiment_id": experiment.experiment_id, "metric_delta": primary_delta},
                        experiment.evidence["prune_reason"],
                        result={"pruned": True, "next_round_allowed": True},
                    ))
            except Exception as exc:
                experiment.status = "failed"
                experiment.decision = "stop"
                experiment.stop_reason = f"holdout evaluation failed: {exc.__class__.__name__}: {exc}"
                experiment.evidence = {
                    **experiment.evidence,
                    "holdout_evaluation_status": "failed",
                    "holdout_evaluation_error": experiment.stop_reason,
                }
                experiment.updated_at = _now_iso()
                experiment_store.upsert(experiment)
                run.status = "failed"
                run.error = experiment.stop_reason
                run.tool_calls.append(ToolCallRecord(
                    tool="evaluate_locked_holdout",
                    outcome="failed",
                    summary=experiment.stop_reason,
                ))
                run.updated_at = _now_iso()
                training_agent_run_store.upsert(run)
                return run

        has_final_review = any(
            call.tool == "finalize_experiment_analysis" and call.outcome == "succeeded"
            for call in run.tool_calls
        )
        if not has_final_review:
            if run.request.use_llm_planner:
                run.analysis, review_calls = _review_training_result_safely(job, experiment=experiment)
                run.tool_calls.extend(review_calls)
            else:
                run.analysis = analyze_training_job(job)
            run.analysis = _finalize_experiment_analysis(run.analysis, experiment)
            run.tool_calls.append(_record(
                "finalize_experiment_analysis",
                {
                    "experiment_id": experiment.experiment_id,
                    "baseline_experiment_id": experiment.baseline_experiment_id,
                    "development_dataset_id": experiment.development_dataset_id,
                    "release_holdout_dataset_id": experiment.release_holdout_dataset_id,
                },
                run.analysis.headline,
                result={
                    "analysis": run.analysis.model_dump(mode="json"),
                    "experiment_decision": experiment.decision,
                    "improved": experiment.improved,
                    "metric_deltas": experiment.metric_deltas,
                },
            ))
        run.status = "completed"
        run.error = None
        run.updated_at = _now_iso()
        if not any(
            call.tool == "evaluate_locked_holdout" and call.outcome == "succeeded"
            for call in run.tool_calls
        ):
            run.tool_calls.append(_record(
                "evaluate_locked_holdout",
                {"holdout_dataset_id": experiment.holdout_dataset_id},
                f"holdout evaluation completed for {experiment.experiment_id}",
                result={"metrics": experiment.metrics, "decision": experiment.decision},
            ))
        training_agent_run_store.upsert(run)

        if experiment.evidence.get("next_run_id") or experiment.evidence.get("campaign_stop_reason"):
            return run

        later_round = next((
            item for item in experiment_store.list()
            if item.campaign_id == experiment.campaign_id and item.round_index > experiment.round_index
        ), None)
        if later_round is not None:
            experiment.evidence = {**experiment.evidence, "next_run_id": later_round.run_id}
            experiment_store.upsert(experiment)
            return run

        stop_reason = _campaign_stop_reason(experiment)
        if stop_reason:
            experiment.evidence = {**experiment.evidence, "campaign_stop_reason": stop_reason}
            experiment_store.upsert(experiment)
            return run

        history = [
            item for item in experiment_store.list()
            if item.campaign_id == experiment.campaign_id and (
                item.status in {"running", "evaluating", "succeeded"}
                or (item.status == "planned" and item.job_id is not None)
                or (item.status == "failed" and bool(item.metrics))
            )
        ]
        used_epochs = sum(item.hyper_params.epochs for item in history)
        remaining_epochs = experiment.budget.max_total_epochs - used_epochs
        next_request = run.request.model_copy(deep=True)
        next_request.baseline_experiment_id = (
            experiment.experiment_id if experiment.decision == "keep"
            else experiment.baseline_experiment_id
        )
        next_request.holdout_dataset_id = experiment.holdout_dataset_id
        if experiment.evaluation_protocol == "separated_v2":
            next_request.development_dataset_id = experiment.development_dataset_id
            next_request.release_holdout_dataset_id = experiment.release_holdout_dataset_id
            next_request.evaluation_protocol = "separated_v2"
        next_request.constraints.max_epochs = min(next_request.constraints.max_epochs, remaining_epochs)
        next_round_index = experiment.round_index + 1
        use_optimizer = experiment.budget.search_strategy == "optuna_tpe" or (
            experiment.budget.search_strategy == "hybrid" and next_round_index % 2 == 0
        )
        try:
            if use_optimizer:
                from backend.app.services.experiments.optimization_controller import (
                    suggest_campaign_candidate,
                )

                next_request.candidate_hyper_params = suggest_campaign_candidate(
                    experiment,
                    next_request.constraints,
                    remaining_epochs=remaining_epochs,
                )
                next_request.use_llm_planner = False
                next_request.planner_strategy = "optuna_tpe"
            else:
                next_request.candidate_hyper_params = None
                next_request.use_llm_planner = run.request.use_llm_planner
                next_request.planner_strategy = "agent"
        except Exception as exc:
            stop_reason = f"next-round strategy selection failed: {exc.__class__.__name__}: {exc}"
            run.tool_calls.append(ToolCallRecord(
                tool="select_next_experiment_strategy",
                arguments={
                    "campaign_id": experiment.campaign_id,
                    "round_index": next_round_index,
                    "search_strategy": experiment.budget.search_strategy,
                },
                outcome="failed",
                summary=stop_reason,
                result={"error": stop_reason},
            ))
            experiment.evidence = {**experiment.evidence, "campaign_stop_reason": stop_reason}
            experiment.updated_at = _now_iso()
            training_agent_run_store.upsert(run)
            experiment_store.upsert(experiment)
            return run
        run.tool_calls.append(_record(
            "select_next_experiment_strategy",
            {
                "campaign_id": experiment.campaign_id,
                "round_index": next_round_index,
                "search_strategy": experiment.budget.search_strategy,
            },
            f"selected {'optuna_tpe' if use_optimizer else 'llm_guided'} for round {next_round_index}",
            result={
                "strategy": "optuna_tpe" if use_optimizer else "llm_guided",
                "candidate": (
                    next_request.candidate_hyper_params.model_dump(mode="json")
                    if next_request.candidate_hyper_params else None
                ),
                "remaining_epochs": remaining_epochs,
            },
        ))
        try:
            next_run = (launcher or run_training_agent)(next_request)
            if next_run.status == "failed":
                raise RuntimeError(next_run.error or "next run returned failed status")
        except Exception as exc:
            stop_reason = f"next round failed to start: {exc.__class__.__name__}: {exc}"
            experiment.evidence = {**experiment.evidence, "campaign_stop_reason": stop_reason}
            run.tool_calls.append(ToolCallRecord(
                tool="launch_next_experiment_round",
                arguments={"campaign_id": experiment.campaign_id, "remaining_epochs": remaining_epochs},
                outcome="failed",
                summary=stop_reason,
                result={"error": stop_reason},
            ))
        else:
            experiment.evidence = {**experiment.evidence, "next_run_id": next_run.run_id}
            run.tool_calls.append(_record(
                "launch_next_experiment_round",
                {"campaign_id": experiment.campaign_id, "remaining_epochs": remaining_epochs},
                f"launched {next_run.run_id}",
                result={"run_id": next_run.run_id, "experiment_id": next_run.experiment_id},
            ))
        training_agent_run_store.upsert(run)
        experiment.updated_at = _now_iso()
        experiment_store.upsert(experiment)
        return run


def retry_training_evaluation(run_id: str) -> TrainingAgentRun:
    """Retry only a failed development evaluation from an existing weight artifact."""
    run = training_agent_run_store.get(run_id)
    if run is None:
        raise ValueError(f"training agent run not found: {run_id}")
    if not run.job_id or not run.experiment_id:
        raise ValueError("run has no executable training experiment")
    job = training_job_store.get(run.job_id)
    experiment = experiment_store.get(run.experiment_id)
    if job is None or experiment is None:
        raise ValueError("training job or experiment record is missing")
    if job.status != "succeeded" or not job.weights_path or not Path(job.weights_path).is_file():
        raise ValueError("evaluation retry requires a succeeded job with an existing weights artifact")
    evaluation_status = experiment.evidence.get("holdout_evaluation_status")
    if evaluation_status != "failed":
        raise ValueError(f"evaluation is not retryable: status={evaluation_status or 'missing'}")

    previous_error = str(
        experiment.evidence.get("holdout_evaluation_error")
        or experiment.stop_reason
        or run.error
        or "unknown evaluation error"
    )
    evidence = {
        key: value
        for key, value in experiment.evidence.items()
        if key not in {
            "holdout_evaluation_error",
            "campaign_advance_task_id",
            "campaign_stop_reason",
        }
    }
    error_history = list(evidence.get("holdout_evaluation_error_history") or [])
    error_history.append(previous_error)
    evidence.update({
        "holdout_evaluation_status": "queued",
        "holdout_evaluation_retry_count": int(evidence.get("holdout_evaluation_retry_count") or 0) + 1,
        "holdout_evaluation_error_history": error_history[-10:],
    })
    experiment.status = "evaluating"
    experiment.decision = "pending"
    experiment.stop_reason = None
    experiment.evidence = evidence
    experiment.updated_at = _now_iso()
    run.status = "submitted"
    run.error = None
    run.updated_at = _now_iso()
    run.tool_calls.append(_record(
        "retry_development_evaluation",
        {"experiment_id": experiment.experiment_id, "job_id": job.job_id},
        "reusing the existing weights artifact; YOLO training will not be repeated",
        result={"previous_error": previous_error, "retry_count": evidence["holdout_evaluation_retry_count"]},
    ))
    experiment_store.upsert(experiment)
    training_agent_run_store.upsert(run)
    try:
        from backend.app.tasks.training_tasks import advance_training_campaign_task

        task = advance_training_campaign_task.delay(job.job_id)
        experiment.evidence = {
            **experiment.evidence,
            "campaign_advance_task_id": getattr(task, "id", None),
        }
        experiment_store.upsert(experiment)
    except Exception as exc:
        message = f"failed to enqueue evaluation retry: {exc.__class__.__name__}: {exc}"
        experiment.status = "failed"
        experiment.decision = "stop"
        experiment.stop_reason = message
        experiment.evidence = {
            **experiment.evidence,
            "holdout_evaluation_status": "failed",
            "holdout_evaluation_error": message,
        }
        run.status = "failed"
        run.error = message
        experiment_store.upsert(experiment)
        training_agent_run_store.upsert(run)
        raise RuntimeError(message) from exc
    return run


def refresh_training_agent_run(run_id: str) -> TrainingAgentRun:
    run = training_agent_run_store.get(run_id)
    if run is None:
        raise ValueError(f"training agent run not found: {run_id}")
    if run.status == "planning" and not run.job_id:
        try:
            created_at = datetime.fromisoformat(run.created_at)
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)
            planning_age = (now_beijing() - created_at).total_seconds()
        except ValueError:
            planning_age = 0
        if planning_age > 15 * 60:
            run.status = "failed"
            run.error = "planning was interrupted before a training plan was persisted"
            run.updated_at = _now_iso()
            run.tool_calls.append(ToolCallRecord(
                tool="training_agent",
                outcome="failed",
                summary=run.error,
                result={"error": run.error, "reconciled": True},
            ))
            training_agent_run_store.upsert(run)
        return run
    if not run.job_id:
        return run
    job = training_job_store.get(run.job_id)
    if job is None:
        run.status = "failed"
        run.error = f"training job not found: {run.job_id}"
        if run.experiment_id:
            experiment = experiment_store.get(run.experiment_id)
            if experiment is not None and experiment.status in {"planned", "running"}:
                experiment.status = "failed"
                experiment.decision = "stop"
                experiment.stop_reason = run.error
                experiment.updated_at = _now_iso()
                experiment_store.upsert(experiment)
    else:
        previous_status = run.analysis.status if run.analysis else None
        previous_headline = run.analysis.headline if run.analysis else None
        experiment = experiment_store.get(run.experiment_id) if run.experiment_id else None
        evaluation_status = (
            experiment.evidence.get("holdout_evaluation_status")
            if experiment is not None
            else None
        )
        has_final_review = any(
            call.tool == "finalize_experiment_analysis" and call.outcome == "succeeded"
            for call in run.tool_calls
        )
        has_llm_review = any(
            call.tool == "finalize_training_analysis" and call.outcome == "succeeded"
            for call in run.tool_calls
        )
        legacy_degraded_review = (
            has_final_review
            and not has_llm_review
            and any(call.tool == "deterministic_training_analysis" for call in run.tool_calls)
            and not any(call.tool == "repair_result_review" for call in run.tool_calls)
        )
        if job.status == "succeeded" and evaluation_status == "succeeded" and experiment is not None:
            if not has_final_review or run.analysis is None or legacy_degraded_review:
                legacy_review_failure = bool(run.error and "result review stopped after error" in run.error)
                if run.request.use_llm_planner:
                    run.analysis, review_calls = _review_training_result_safely(
                        job,
                        experiment=experiment,
                        force_fallback_reason=(
                            "repairing persisted result-review protocol failure"
                            if legacy_review_failure
                            else None
                        ),
                    )
                    run.tool_calls.extend(review_calls)
                    if legacy_degraded_review:
                        repaired = any(
                            call.tool == "finalize_training_analysis" and call.outcome == "succeeded"
                            for call in review_calls
                        )
                        run.tool_calls.append(ToolCallRecord(
                            tool="repair_result_review",
                            arguments={"experiment_id": experiment.experiment_id},
                            outcome="succeeded" if repaired else "skipped",
                            summary=(
                                "legacy degraded result review was replaced by a structured LLM review"
                                if repaired else "legacy result review repair remained on deterministic fallback"
                            ),
                            result={"repaired": repaired},
                        ))
                else:
                    run.analysis = analyze_training_job(job)
                run.analysis = _finalize_experiment_analysis(run.analysis, experiment)
                run.tool_calls.append(_record(
                    "finalize_experiment_analysis",
                    {
                        "experiment_id": experiment.experiment_id,
                        "baseline_experiment_id": experiment.baseline_experiment_id,
                        "holdout_dataset_id": experiment.holdout_dataset_id,
                    },
                    run.analysis.headline,
                    result={
                        "analysis": run.analysis.model_dump(mode="json"),
                        "experiment_decision": experiment.decision,
                        "improved": experiment.improved,
                        "metric_deltas": experiment.metric_deltas,
                    },
                ))
                run.error = None
        elif (
            job.status == "succeeded"
            and experiment is None
            and run.request.use_llm_planner
            and previous_status != "succeeded"
        ):
            run.analysis, review_calls = _review_training_result_safely(job)
            run.tool_calls.extend(review_calls)
            run.error = None
        elif not has_final_review:
            run.analysis = analyze_training_job(job)
        if experiment is not None and job.status in {"failed", "cancelled"}:
            if experiment.status != "failed":
                complete_experiment(
                    experiment,
                    job,
                    run.analysis.normalized_metrics,
                    metric_source="training_validation",
                )
        if experiment is not None and job.status == "succeeded":
            if evaluation_status == "failed":
                run.status = "failed"
                run.error = str(experiment.evidence.get("holdout_evaluation_error") or experiment.stop_reason)
                run.updated_at = _now_iso()
                training_agent_run_store.upsert(run)
                return run
            if evaluation_status != "succeeded":
                if not experiment.evidence.get("campaign_advance_task_id"):
                    try:
                        from backend.app.tasks.training_tasks import advance_training_campaign_task

                        task = advance_training_campaign_task.delay(job.job_id)
                        experiment.status = "evaluating"
                        experiment.evidence = {
                            **experiment.evidence,
                            "holdout_evaluation_status": "queued",
                            "campaign_advance_task_id": getattr(task, "id", None),
                        }
                        experiment.updated_at = _now_iso()
                        experiment_store.upsert(experiment)
                    except Exception as exc:
                        run.status = "failed"
                        run.error = f"failed to enqueue locked holdout evaluation: {exc.__class__.__name__}: {exc}"
                        experiment.status = "failed"
                        experiment.decision = "stop"
                        experiment.stop_reason = run.error
                        experiment.evidence = {
                            **experiment.evidence,
                            "holdout_evaluation_status": "failed",
                            "holdout_evaluation_error": run.error,
                        }
                        experiment.updated_at = _now_iso()
                        experiment_store.upsert(experiment)
                        run.updated_at = _now_iso()
                        training_agent_run_store.upsert(run)
                        return run
                run.status = "submitted"
                run.analysis = analyze_training_job(job)
                run.analysis.status = "evaluating"
                run.analysis.headline = (
                    "Training succeeded; development evaluation is pending."
                    if experiment.evaluation_protocol == "separated_v2"
                    else "Training succeeded; locked holdout evaluation is pending."
                )
                run.updated_at = _now_iso()
                training_agent_run_store.upsert(run)
                return run
        if job.status == "succeeded":
            run.status = "completed"
            run.error = None
        elif job.status in {"failed", "cancelled"}:
            run.status = "failed"
        else:
            run.status = "submitted"
        if run.analysis is None:
            run.analysis = analyze_training_job(job)
        if previous_status != run.analysis.status or previous_headline != run.analysis.headline:
            run.tool_calls.append(_record("analyze_training_result", {"job_id": job.job_id}, run.analysis.headline))
    run.updated_at = _now_iso()
    training_agent_run_store.upsert(run)
    return run
