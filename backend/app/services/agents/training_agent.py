"""Policy-constrained agent that plans, launches, and reviews YOLO training."""
from __future__ import annotations

import math
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from filelock import FileLock
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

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
from backend.app.services.datasets import export_dataset
from backend.app.services.adapters.llm_adapter import build_training_planner_llm, extract_json_block
from backend.app.services.agents.training_decision_space import (
    effective_decision_space,
    final_action_schema,
    load_training_decision_space,
    validate_decision,
)
from backend.app.services.trainer import SubmitTrainingRequest, submit_job
from backend.app.services.trainer.trainer_runner import runtime_snapshot
from backend.app.services.trainer.trainer_service import reconcile_job
from backend.app.services.model_eval.eval_runner import evaluate_weights_on_holdout
from backend.app.services.experiments import (
    complete_experiment,
    create_experiment,
    dataset_lineage_root,
    history_snapshot,
    validate_experiment_policy,
)
from backend.app.stores import dataset_version_store, experiment_store, training_agent_run_store, training_job_store


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record(tool: str, arguments: dict[str, Any], summary: str, result: Any | None = None) -> ToolCallRecord:
    return ToolCallRecord(tool=tool, arguments=arguments, summary=summary, result=result)


def _tool_result_summary(tool: str, result: Any) -> str:
    serialized = json.dumps(result, ensure_ascii=False)
    if tool in {"finalize_training_plan", "submit_yolo_training"}:
        return serialized
    return serialized[:500]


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
    epochs = min(epochs, request.constraints.max_epochs)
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
    dataset_id: str
    base_weights: str
    epochs: int
    imgsz: int
    batch: int
    lr0: float
    patience: int
    rationale: str


def _llm_refine_plan(
    request: TrainingAgentRequest,
    baseline_dataset: DatasetVersion,
    baseline_hp: TrainingHyperParams,
    on_token: Callable[[str], None] | None = None,
) -> tuple[DatasetVersion, TrainingHyperParams, ToolCallRecord, str, str, dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for item in dataset_version_store.list():
        usable, problems = _dataset_usable(item)
        if item.task == request.task and usable:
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
        validate_decision(proposal.model_dump(mode="json"), constraints=request.constraints, dataset_ids=sorted(allowed_ids))

    runtime = runtime_snapshot()
    system_prompt = (
        "You are a YOLO training planner. Select one provided dataset and conservative parameters. "
        "Optimize the user's objective while avoiding overfitting and GPU OOM. Return JSON only. "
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
        "required_output": {
            "dataset_id": "string",
            "base_weights": "approved YOLOv8 or YOLO11 checkpoint",
            "epochs": "integer",
            "imgsz": "integer divisible by 32",
            "batch": "integer",
            "lr0": "float",
            "patience": "integer",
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
    hp.device = request.constraints.device
    hp.seed = request.constraints.seed
    call = _record(
        "ollama_training_planner",
        {"model": invocation.model_name, "candidate_count": len(candidates)},
        f"model={invocation.model_name}, attempts={invocation.attempts}, elapsed_ms={invocation.elapsed_ms}",
    )
    trace = {
        "provider": "ollama",
        "model": invocation.model_name,
        "attempts": invocation.attempts,
        "elapsed_ms": invocation.elapsed_ms,
        "candidate_datasets": candidates,
        "raw_response": getattr(invocation, "raw_text", json.dumps(payload, ensure_ascii=False)),
        "validated_proposal": proposal.model_dump(mode="json"),
        "validation": "passed",
        "decision_space": effective_decision_space(constraints=request.constraints, dataset_ids=sorted(allowed_ids)),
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
                normalized[target] = round(float(raw[alias]), 6)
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


def _decision_candidate_ids(request: TrainingAgentRequest) -> list[str]:
    ids: list[str] = []
    for dataset in dataset_version_store.list():
        usable, _ = _dataset_usable(dataset)
        if dataset.task == request.task and usable:
            ids.append(dataset.dataset_id)
    return sorted(set(ids))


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
            "parameters": final_action_schema(constraints=request.constraints, dataset_ids=_decision_candidate_ids(request)),
        },
    })
    return common


def _validated_tool_plan(request: TrainingAgentRequest, args: dict[str, Any]) -> tuple[DatasetVersion, TrainingPlan]:
    proposal = _LLMTrainingProposal.model_validate(args)
    validation_evidence = validate_decision(
        proposal.model_dump(mode="json"),
        constraints=request.constraints,
        dataset_ids=_decision_candidate_ids(request),
    )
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


def _run_native_training_tools(
    request: TrainingAgentRequest,
    submitter: Callable[[SubmitTrainingRequest], TrainingJob],
    on_event: Callable[[str, dict[str, Any]], None] | None,
) -> tuple[TrainingPlan, TrainingJob | None, list[ToolCallRecord]]:
    llm = build_training_planner_llm()
    tools = _training_tool_schemas(request)
    emit = on_event or (lambda _event, _payload: None)
    messages: list[Any] = [
        SystemMessage(content=(
            "/no_think\nYou are an autonomous but policy-constrained YOLO training agent. "
            "You MUST call list_dataset_versions, inspect_training_runtime, and list_training_history before the final action tool. "
            "Call all three read-only discovery tools together in the first turn, then call the final action tool in the next turn. "
            "Do not split discovery across turns or repeat a tool whose successful result is already present. "
            "Choose the dataset version, YOLO generation/size, and safe parameters for the objective. "
            "Use the reported GPU memory and dataset size to choose a throughput-efficient batch within the user's maximum. "
            "If a baseline exists, return a coherent full training configuration and state a falsifiable hypothesis. "
            "You may change multiple parameters together when the runtime, dataset, or objective justifies it. "
            "Use only tool calls; do not merely describe what should be done."
        )),
        HumanMessage(content=json.dumps({
            "task": request.task,
            "objective": request.objective,
            "requested_dataset_id": request.dataset_id,
            "mode": request.mode,
            "dry_run": request.dry_run,
            "constraints": request.constraints.model_dump(mode="json"),
        }, ensure_ascii=False)),
    ]
    records: list[ToolCallRecord] = []
    inspected: set[str] = set()
    evidence_sources: list[str] = []
    final_plan: TrainingPlan | None = None
    submitted: TrainingJob | None = None
    for turn in range(8):
        emit("stage", {"key": "tool_reasoning", "label": f"LLM tool-calling turn {turn + 1}"})
        response = llm.invoke_tool_step(messages, tools)
        messages.append(response)
        calls = list(getattr(response, "tool_calls", None) or [])
        if not calls:
            raise RuntimeError("training agent returned no tool call")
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
                    result = history_snapshot(
                        request.task,
                        dataset_lineage_root(dataset),
                        request.experiment_budget.primary_metric,
                    )
                    history_source = str(experiment_store.root().resolve())
                    if history_source not in evidence_sources:
                        evidence_sources.append(history_source)
                elif name in {"finalize_training_plan", "submit_yolo_training"}:
                    missing = {"list_dataset_versions", "inspect_training_runtime", "list_training_history"} - inspected
                    if missing:
                        raise ValueError(f"required discovery tools not called: {sorted(missing)}")
                    dataset, candidate_plan = _validated_tool_plan(request, args)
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
                messages.append(ToolMessage(content=json.dumps(result, ensure_ascii=False), tool_call_id=call_id))
                emit("tool", {"name": name, "arguments": args, "outcome": "succeeded", "result": result})
                if name == "list_dataset_versions":
                    emit("reasoning", {"node": "data", "summary": f"发现 {len(result['datasets'])} 个符合任务且可训练的数据集版本。", "sources": evidence_sources.copy(), "observations": [f"任务={request.task}", f"候选版本数={len(result['datasets'])}"]})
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


def _review_training_result_with_tools(job: TrainingJob) -> tuple[TrainingResultAnalysis, list[ToolCallRecord]]:
    """Let the LLM inspect the persisted result and finalize a structured review."""
    llm = build_training_planner_llm()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "inspect_training_result",
                "description": "Read the terminal training status, metrics, artifact paths, and error.",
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
            "Then call finalize_training_analysis. Base every claim on returned metrics. "
            "Never recommend production promotion without locked-holdout evaluation."
        )),
        HumanMessage(content=f"Review training job {job.job_id}."),
    ]
    records: list[ToolCallRecord] = []
    inspected = False
    normalized = _normalize_metrics(job.result_metrics)
    empty_call_turns = 0
    for turn in range(4):
        response = llm.invoke_tool_step(messages, tools)
        messages.append(response)
        calls = list(getattr(response, "tool_calls", None) or [])
        if not calls:
            empty_call_turns += 1
            content = str(getattr(response, "content", "") or "")
            records.append(ToolCallRecord(
                tool="result_reviewer_protocol",
                arguments={"turn": turn + 1},
                outcome="failed",
                summary="reviewer returned no tool call; requesting protocol correction",
                result={"response": content, "retry": empty_call_turns < 2},
            ))
            if empty_call_turns >= 2:
                raise RuntimeError("result reviewer returned no tool call after protocol retry")
            messages.append(HumanMessage(content=(
                "Protocol correction: do not answer with plain text. Call inspect_training_result now; "
                "after receiving its tool result, call finalize_training_analysis."
            )))
            continue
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
                    "dry_run": job.dry_run,
                }
                records.append(_record(name, {}, _tool_result_summary(name, result), result=result))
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
                    ready_for_review=bool(args.get("ready_for_review")) and job.status == "succeeded" and not job.dry_run,
                )
                records.append(_record(name, args, analysis.headline, result=analysis.model_dump(mode="json")))
                return analysis, records
            else:
                raise RuntimeError(f"unknown review tool: {name}")
    raise RuntimeError("result reviewer exceeded the maximum tool-calling turns")


def run_training_agent(
    request: TrainingAgentRequest,
    *,
    submitter: Callable[[SubmitTrainingRequest], TrainingJob] = submit_job,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> TrainingAgentRun:
    run = TrainingAgentRun(run_id=f"train_agent_{uuid.uuid4().hex[:12]}", status="planned", request=request)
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
        if on_event is not None and plan.planner != "ollama-native-tools":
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
                    dry_run=request.dry_run,
                    notes=f"training_agent_run={run.run_id}; objective={request.objective}",
                ))
                if not any(call.tool == "submit_yolo_training" for call in run.tool_calls):
                    run.tool_calls.append(_record("submit_yolo_training", {"dataset_id": dataset.dataset_id, "dry_run": request.dry_run}, f"submitted job {job.job_id}"))
            run.job_id = job.job_id
            experiment.job_id = job.job_id
            experiment.status = "running" if job.status in {"pending", "running"} else ("succeeded" if job.status == "succeeded" else "failed")
            experiment_store.upsert(experiment)
            run.status = "submitted"
            if job.status in {"succeeded", "failed", "cancelled"}:
                if job.status in {"failed", "cancelled"}:
                    run.analysis = analyze_training_job(job)
                elif request.use_llm_planner:
                    run.analysis, review_calls = _review_training_result_with_tools(job)
                    run.tool_calls.extend(review_calls)
                else:
                    run.analysis = analyze_training_job(job)
                if job.status == "succeeded" and not request.dry_run:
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
        if value is not None
    }
    precision = metrics.get("precision")
    recall = metrics.get("recall")
    if precision is not None and recall is not None and precision + recall > 0:
        metrics["f1"] = round(2 * precision * recall / (precision + recall), 8)
    if "map50_95" in metrics:
        metrics["fitness"] = metrics["map50_95"]
    return metrics


def _campaign_stop_reason(experiment: Any) -> str | None:
    history = sorted(
        [item for item in experiment_store.latest(limit=500) if item.campaign_id == experiment.campaign_id],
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
    terminal = [item for item in history if item.status == "succeeded"]
    if len(terminal) >= 2 and all(item.improved is False for item in terminal[-2:]):
        return "two consecutive rounds did not meet the minimum improvement"
    return None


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

        if run.request.dry_run:
            run.analysis = analyze_training_job(job)
            run.status = "completed"
            experiment.status = "succeeded"
            experiment.decision = "stop"
            experiment.stop_reason = "dry-run completed; holdout evaluation and automatic next rounds are disabled"
            experiment.evidence = {**experiment.evidence, "holdout_evaluation_status": "skipped_dry_run"}
            experiment.updated_at = _now_iso()
            experiment_store.upsert(experiment)
            training_agent_run_store.upsert(run)
            return run

        already_evaluated = experiment.evidence.get("holdout_evaluation_status") == "succeeded"
        if not already_evaluated:
            holdout = dataset_version_store.get(experiment.holdout_dataset_id)
            if holdout is None or not holdout.is_holdout_locked:
                raise ValueError(f"locked holdout is unavailable: {experiment.holdout_dataset_id}")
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
                    metric_source="locked_holdout",
                    training_metrics=_normalize_metrics(job.result_metrics),
                )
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

        if run.analysis is None or run.analysis.status != "succeeded":
            run.analysis = analyze_training_job(job)
        run.status = "completed"
        run.error = None
        run.updated_at = _now_iso()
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
            item for item in experiment_store.latest(limit=500)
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
            item for item in experiment_store.latest(limit=500)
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
        next_request.constraints.max_epochs = min(next_request.constraints.max_epochs, remaining_epochs)
        next_run = (launcher or run_training_agent)(next_request)
        if next_run.status == "failed":
            stop_reason = f"next round failed to start: {next_run.error or 'unknown error'}"
            experiment.evidence = {**experiment.evidence, "campaign_stop_reason": stop_reason}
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


def refresh_training_agent_run(run_id: str) -> TrainingAgentRun:
    run = training_agent_run_store.get(run_id)
    if run is None:
        raise ValueError(f"training agent run not found: {run_id}")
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
        if job.status == "succeeded" and run.request.use_llm_planner and previous_status != "succeeded":
            legacy_review_failure = bool(run.error and "result review stopped after error" in run.error)
            try:
                if legacy_review_failure:
                    raise RuntimeError("repairing persisted result-review protocol failure")
                run.analysis, review_calls = _review_training_result_with_tools(job)
                run.tool_calls.extend(review_calls)
            except Exception as exc:
                review_error = f"result review degraded after error: {exc.__class__.__name__}: {exc}"
                run.tool_calls.append(ToolCallRecord(
                    tool="native_result_review_loop",
                    outcome="failed",
                    summary=review_error,
                    result={"error": review_error, "fallback": "deterministic_training_analysis"},
                ))
                run.analysis = analyze_training_job(job)
                run.tool_calls.append(_record(
                    "deterministic_training_analysis",
                    {"job_id": job.job_id, "reason": "llm_reviewer_protocol_failure"},
                    run.analysis.headline,
                    result=run.analysis.model_dump(mode="json"),
                ))
                run.error = None
        else:
            run.analysis = analyze_training_job(job)
        experiment = experiment_store.get(run.experiment_id) if run.experiment_id else None
        if experiment is not None and job.status in {"failed", "cancelled"}:
            if experiment.status != "failed":
                complete_experiment(
                    experiment,
                    job,
                    run.analysis.normalized_metrics,
                    metric_source="training_validation",
                )
        if experiment is not None and job.status == "succeeded" and not run.request.dry_run:
            evaluation_status = experiment.evidence.get("holdout_evaluation_status")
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
                        run.updated_at = _now_iso()
                        training_agent_run_store.upsert(run)
                        return run
                run.status = "submitted"
                run.analysis = analyze_training_job(job)
                run.analysis.status = "evaluating"
                run.analysis.headline = "Training succeeded; locked holdout evaluation is pending."
                run.updated_at = _now_iso()
                training_agent_run_store.upsert(run)
                return run
        if job.status == "succeeded":
            run.status = "completed"
        elif job.status in {"failed", "cancelled"}:
            run.status = "failed"
        else:
            run.status = "submitted"
        if previous_status != run.analysis.status or previous_headline != run.analysis.headline:
            run.tool_calls.append(_record("analyze_training_result", {"job_id": job.job_id}, run.analysis.headline))
    run.updated_at = _now_iso()
    training_agent_run_store.upsert(run)
    return run
