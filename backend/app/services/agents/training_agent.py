"""Policy-constrained agent that plans, launches, and reviews YOLO training."""

# ─────────────────────────────────────────────────────────────────────────────
# 【模块定位】自主 YOLO 训练 Agent 的决策中枢 —— 受策略约束，不是自由 Agent。
#
# 【核心设计契约：LLM 只负责"决策"，后端负责"边界"】
#   LLM 不能生成任意 shell 命令，也不能直接把超参写库。它只能通过一套受限
#   工具协议表达意图：
#     1) 四个"发现工具"（只读，且必须留下调用记录）：
#        list_dataset_versions / inspect_training_runtime /
#        list_training_history / inspect_dataset_quality
#     2) 一个"最终动作"：
#        finalize_training_plan —— plan 模式，只出方案不落地
#        submit_yolo_training   —— execute 模式，真实提交 GPU 训练
#   所有工具参数先过 training_decision_space 校验：类型、上下界、倍数约束
#   （imgsz 必须是 32 的倍数）、关联规则（patience ≤ epochs）、权重白名单、
#   用户预算上限。未知字段与越界值在提交训练之前就被拒绝。
#
# 【三条执行链路】
#   build_training_plan()   —— 纯确定性方案，不调 LLM
#   run_training_decision() —— 只决策不落地，不建实验、不占 GPU
#   run_training_agent()    —— 完整链路：建实验 → 提交 GPU → 复盘 → 决策
#
# 【关键不变量（改动前务必确认）】
#   - 复盘失败绝不能把已成功的真实训练任务改成 failed
#     （见 _review_training_result_safely，降级只降级"文字"，不降级"事实"）
#   - keep/reject 只看锁定 Holdout 指标，训练期 val 指标仅作诊断
#   - 盲测发布集（blind=True）的路径与样本 ID 不进入 LLM 上下文
#
# 【三级降级策略】协议纠正重试 → 确定性指标分析兜底 → 立即失败停止
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filelock import FileLock
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from backend.app import observability_langfuse as lf
from backend.app.core.time import now_beijing, now_iso
from backend.app.models.dataset import DatasetVersion
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.models.training_agent import (
    DatasetDecision,
    ToolCallRecord,
    TrainingAgentApproval,
    TrainingAgentRequest,
    TrainingAgentRun,
    TrainingPlan,
    TrainingResultAnalysis,
)
from backend.app.services.adapters.llm_adapter import build_training_planner_llm, extract_json_block
from backend.app.services.agents import conversation_memory
from backend.app.services.agents.context_snapshot import sanitize_context, serialize_messages
from backend.app.services.agents.dataset_quality import inspect_training_candidates
from backend.app.services.agents.training_decision_space import (
    effective_decision_space,
    final_action_schema,
    load_training_decision_space,
    validate_decision,
    validate_recoverable_decision,
)
from backend.app.services.agents.versioning import current_agent_version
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


def _history_for_request(
    request: TrainingAgentRequest,
    dataset: DatasetVersion,
    *,
    exclude_run_id: str | None = None,
) -> dict[str, Any]:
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
        snapshot = history_snapshot(*args)
    else:
        snapshot = history_snapshot(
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
    history = {**snapshot, "campaign_memory": _campaign_exploration_context(request)}
    memory = conversation_memory.conversation_memory_for_request(
        request, exclude_run_id=exclude_run_id
    )
    if memory is not None:
        history["conversation_memory"] = memory
    return history


def _record(
    tool: str,
    arguments: dict[str, Any],
    summary: str,
    result: Any | None = None,
    *,
    origin: str = "system",
    execution_source: str = "internal",
    decision_turn: int | None = None,
    call_id: str | None = None,
    latency_ms: int | None = None,
) -> ToolCallRecord:
    return ToolCallRecord(
        tool=tool,
        arguments=arguments,
        summary=summary,
        result=result,
        origin=origin,
        execution_source=execution_source,
        decision_turn=decision_turn,
        call_id=call_id,
        latency_ms=latency_ms,
    )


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


# 【中文】Ollama 本地模型经常不返回结构化 tool_calls，而是把 JSON 直接写进
# 消息正文（还会带 <think> 段和 ```json 围栏）。这里做"协议降级恢复"：
# 从正文里把工具调用意图抠出来，尽力挽救一轮对话，避免整次规划直接失败。
# 这是三级降级策略里的第一级——能救回来就不算失败。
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


# 【中文】历史实验记录不能原样喂给 LLM。决策空间会随版本变化（例如某个权重
# 被移出白名单、epochs 上限被调低），旧配置放到今天可能是非法的。这里先把
# 历史 item 重放一遍当前校验，过滤掉"当年合法、现在不合法"的配置，
# 避免 LLM 模仿一个今天已经提交不出去的方案。
def _history_item_is_policy_compatible(item: Any, request: TrainingAgentRequest) -> bool:
    if not isinstance(item, dict) or not isinstance(item.get("hyper_params"), dict):
        return False
    dataset_ids = _decision_candidate_ids(request)
    dataset_id = request.dataset_id or (dataset_ids[0] if dataset_ids else "")
    hp = item["hyper_params"]
    payload = {"dataset_id": dataset_id, **{
        name: hp[name]
        for name in (
            "base_weights", "epochs", "imgsz", "batch", "lr0", "patience",
            "optimizer", "weight_decay", "warmup_epochs", "freeze", "augmentation_profile",
        )
        if name in hp
    }}
    try:
        validate_decision(
            payload,
            constraints=_decision_constraints(request),
            dataset_ids=dataset_ids,
        )
    except (TypeError, ValueError):
        return False
    return True


# 【中文】构造喂给 LLM 的 Campaign（多轮自主实验）证据。
# 关键取舍：只保留最近 8 轮（rounds[-8:]）。原因有二——一是控制 prompt 体积，
# 二是小模型在长上下文里会"失焦"，给太多历史反而降低决策质量。
# 注意这里只给"已发生的客观事实"（超参、指标、轮次），不给主观建议，
# 避免 LLM 自我强化上轮的错误判断。
def _campaign_exploration_context(request: TrainingAgentRequest) -> dict[str, Any]:
    """Return bounded, live Campaign evidence for the next LLM decision."""
    if not request.campaign_id:
        return {"campaign_id": None, "rounds": []}
    experiments = sorted(
        (
            item for item in experiment_store.list()
            if item.campaign_id == request.campaign_id
        ),
        key=lambda item: item.round_index,
    )
    metric_name = request.experiment_budget.primary_metric
    rounds: list[dict[str, Any]] = []
    best_experiment_id: str | None = None
    best_metric: float | None = None
    for item in experiments:
        job = training_job_store.get(item.job_id) if item.job_id else None
        metric = item.metrics.get(metric_name)
        if metric is not None and math.isfinite(float(metric)):
            if best_metric is None or float(metric) > best_metric:
                best_metric = float(metric)
                best_experiment_id = item.experiment_id
        progress = job.progress if job and isinstance(job.progress, dict) else {}
        rounds.append({
            "round_index": item.round_index,
            "experiment_id": item.experiment_id,
            "status": item.status,
            "decision": item.decision,
            "hyper_params": item.hyper_params.model_dump(mode="json"),
            "metrics": {
                key: item.metrics.get(key)
                for key in (metric_name, "map50_95", "recall", "precision")
                if item.metrics.get(key) is not None
            },
            "elapsed_ms": int(job.elapsed_ms) if job else 0,
            "actual_epochs": progress.get("current_epoch") or progress.get("epoch"),
            "early_stopped": bool(progress.get("early_stopped")),
        })
    return {
        "campaign_id": request.campaign_id,
        "primary_metric": metric_name,
        "best_experiment_id": best_experiment_id,
        "best_metric": best_metric,
        "tried_rounds": len(rounds),
        "rounds": rounds[-8:],
    }


def _compact_discovery_context(
    discovery_results: dict[str, Any],
    *,
    request: TrainingAgentRequest | None = None,
    exclude_run_id: str | None = None,
) -> dict[str, Any]:
    datasets = discovery_results.get("list_dataset_versions", {}).get("datasets", [])
    runtime = discovery_results.get("inspect_training_runtime", {})
    history = discovery_results.get("list_training_history", {})
    quality = discovery_results.get("inspect_dataset_quality", {})
    experiments = history.get("experiments", []) if isinstance(history, dict) else []
    top_configurations = history.get("top_configurations", []) if isinstance(history, dict) else []
    if request is not None:
        top_configurations = [
            item for item in top_configurations
            if _history_item_is_policy_compatible(item, request)
        ]
        experiments = [
            item for item in experiments
            if _history_item_is_policy_compatible(item, request)
        ]
    compact: dict[str, Any] = {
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
            "top_configurations": top_configurations[:5],
            "parameter_effects": history.get("parameter_effects", []) if isinstance(history, dict) else [],
            "failure_reasons": history.get("failure_reasons", []) if isinstance(history, dict) else [],
            "experiments": [
                {key: item.get(key) for key in ("experiment_id", "status", "decision", "changed_fields", "metrics", "metric_delta", "hyper_params", "stop_reason")}
                for item in experiments[-5:]
                if isinstance(item, dict)
            ],
        },
        "campaign_memory": (
            _campaign_exploration_context(request)
            if request is not None else {"campaign_id": None, "rounds": []}
        ),
    }
    memory = (
        conversation_memory.conversation_memory_for_request(
            request, exclude_run_id=exclude_run_id
        )
        if request is not None
        else None
    )
    if memory is not None:
        compact["conversation_memory"] = memory
    return compact


def _decision_constraints(request: TrainingAgentRequest) -> Any:
    """Apply request-level cost caps before asking the model for a proposal."""
    return request.constraints.model_copy(update={
        "max_epochs": min(
            request.constraints.max_epochs,
            request.experiment_budget.max_total_epochs,
        ),
    })


def _proposal_hyper_params(
    request: TrainingAgentRequest,
    proposal: dict[str, Any],
) -> TrainingHyperParams:
    parsed = _LLMTrainingProposal.model_validate(proposal)
    return TrainingHyperParams(
        base_weights=parsed.base_weights,
        epochs=parsed.epochs,
        imgsz=parsed.imgsz,
        batch=parsed.batch,
        lr0=parsed.lr0,
        patience=min(parsed.patience, parsed.epochs),
        device=request.constraints.device,
        seed=request.constraints.seed,
        extra=_proposal_training_extra(parsed),
    )


def _flat_proposal_from_hyper_params(
    dataset_id: str,
    hyper_params: TrainingHyperParams,
    rationale: str,
) -> dict[str, Any]:
    extra = hyper_params.extra or {}
    if float(extra.get("mixup") or 0) > 0 or "scale" in extra:
        augmentation_profile = "small_object"
    elif float(extra.get("mosaic", 1.0)) <= 0.2:
        augmentation_profile = "conservative"
    else:
        augmentation_profile = "balanced"
    return {
        "dataset_id": dataset_id,
        "base_weights": hyper_params.base_weights,
        "epochs": hyper_params.epochs,
        "imgsz": hyper_params.imgsz,
        "batch": hyper_params.batch,
        "lr0": hyper_params.lr0,
        "patience": hyper_params.patience,
        "optimizer": str(extra.get("optimizer") or "SGD"),
        "weight_decay": float(extra.get("weight_decay") or 0.0005),
        "warmup_epochs": float(extra.get("warmup_epochs") or 0.0),
        "freeze": int(extra.get("freeze") or 0),
        "augmentation_profile": augmentation_profile,
        "rationale": rationale,
    }


def _efficient_batch_floor(base_weights: str, imgsz: int, max_batch: int) -> int:
    """Minimum batch that keeps an 8 GiB GPU productive for cold-start runs."""
    weights = str(base_weights or "").lower()
    if weights.endswith("n.pt"):
        floor = 8 if imgsz <= 320 else 4 if imgsz <= 640 else 2
    elif weights.endswith("s.pt"):
        floor = 4 if imgsz <= 320 else 2
    else:
        floor = 2 if imgsz <= 320 else 1
    return max(1, min(int(max_batch), floor))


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
    if request.benchmark_id:
        # Epochs are a per-round ceiling governed by metric early stopping,
        # not a short fixed trial length or an optimization shortcut.
        selected["epochs"] = request.constraints.max_epochs
        selected["patience"] = min(
            max(20, int(selected.get("patience") or 20)),
            request.constraints.max_epochs,
        )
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
    if request.baseline_experiment_id and request.campaign_id:
        campaign_history = sorted(
            experiment_store.list(lambda item: item.campaign_id == request.campaign_id),
            key=lambda item: item.round_index,
        )
        current = next(
            (
                item for item in reversed(campaign_history)
                if item.status == "succeeded" and item.metrics
            ),
            None,
        )
        if current is not None:
            used_epochs = sum(
                item.hyper_params.epochs
                for item in campaign_history
                if item.status in {"running", "evaluating", "succeeded"}
                or (item.status == "failed" and bool(item.metrics))
            )
            remaining_epochs = request.experiment_budget.max_total_epochs - used_epochs
            if remaining_epochs > 0:
                try:
                    from backend.app.services.experiments.optimization_controller import (
                        select_campaign_candidate,
                    )

                    selection = select_campaign_candidate(
                        current,
                        _decision_constraints(request),
                        remaining_epochs=remaining_epochs,
                        history=campaign_history,
                        llm_proposal=_proposal_hyper_params(request, selected),
                    )
                    selected = _flat_proposal_from_hyper_params(
                        str(proposal.get("dataset_id") or current.dataset_id),
                        selection.candidate,
                        selection.rationale,
                    )
                    audit.update({
                        "policy": "multi_objective_evidence_controller_v2",
                        "applied": True,
                        "mode": selection.mode,
                        "selected_configuration": dict(selected),
                        "reason": selection.rationale,
                        "optimization_selection": selection.model_dump(mode="json"),
                        "evidence_experiment_ids": selection.comparable_experiment_ids,
                        "changed_fields": [selection.ranked_candidates[0].changed_group],
                    })
                    return selected, audit
                except (TypeError, ValueError) as exc:
                    audit["optimizer_fallback"] = f"{exc.__class__.__name__}: {exc}"
        audit["mode"] = "follow_up_exploration"
        audit["reason"] = "insufficient comparable evidence; retained the bounded LLM hypothesis"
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
                "在相同训练轮数预算下选择单位 GPU 小时指标最高的配置"
                if cost_sensitive else
                "在相同训练轮数预算下选择置信度校正后得分最高的配置"
            ),
            "changed_fields": [
                key for key in ("base_weights", "epochs", "imgsz", "batch", "lr0", "patience")
                if proposal.get(key) != selected.get(key)
            ],
        })
        return selected, audit

    # A fair Agent-vs-control benchmark must begin from the exact registered
    # control anchor. Otherwise the short budget measures cold-start variance
    # instead of autonomous optimization quality. The original LLM proposal
    # remains in the audit trace; rounds 2+ may explore one parameter group.
    if request.benchmark_id:
        benchmark_anchor = {
            "base_weights": "yolo11n.pt",
            "epochs": request.constraints.max_epochs,
            "imgsz": 320,
            "batch": min(8, request.constraints.max_batch),
            "lr0": 0.01,
            "patience": min(20, request.constraints.max_epochs),
            "optimizer": "SGD",
            "weight_decay": 0.0005,
            "warmup_epochs": 3.0,
            "freeze": 0,
            "augmentation_profile": "balanced",
        }
        guarded_fields = [
            key for key, value in benchmark_anchor.items()
            if selected.get(key) != value
        ]
        selected.update(benchmark_anchor)
        selected["rationale"] = (
            "公平基准首轮复现统一控制锚点；后续轮次将依据真实的 mAP50-95、"
            "Recall 与 GPU 成本，每次只探索一个参数组。"
        )
        audit.update({
            "policy": "fair_benchmark_anchor_v2",
            "applied": True,
            "mode": "cold_start_control_replication",
            "selected_configuration": dict(selected),
            "reason": "首轮与固定对照使用完全相同的训练配置，隔离优化策略的真实增益",
            "changed_fields": guarded_fields,
        })
        return selected, audit

    # A batch of 1 leaves an 8 GiB GPU idle and turns a 2-epoch run into
    # thousands of optimizer steps. Enforce this hardware floor on every cold
    # start, not only on benchmark anchors (the benchmark branch returns above).
    efficient_batch = _efficient_batch_floor(
        selected.get("base_weights"), int(selected.get("imgsz") or 640), request.constraints.max_batch
    )
    if int(selected.get("batch") or 1) < efficient_batch:
        selected["batch"] = efficient_batch
        selected["rationale"] = "冷启动采用显存利用率合理的 batch 下限，避免 batch=1 造成冗余迭代。"
        audit.update({
            "applied": True,
            "mode": "cold_start_hardware_guard",
            "selected_configuration": dict(selected),
            "reason": "避免明显低效的 GPU 配置",
            "changed_fields": ["batch"],
        })
    return selected, audit


def _candidate_fingerprint(payload: dict[str, Any]) -> tuple[Any, ...]:
    """Build a stable identity for a configuration that can be compared safely."""
    extra = payload.get("extra") if isinstance(payload.get("extra"), dict) else {}
    return (
        payload.get("dataset_id"), payload.get("base_weights"), payload.get("epochs"),
        payload.get("imgsz"), payload.get("batch"), payload.get("lr0"),
        payload.get("patience"), payload.get("optimizer", extra.get("optimizer", "SGD")),
        payload.get("weight_decay", extra.get("weight_decay")),
        payload.get("warmup_epochs", extra.get("warmup_epochs")),
        payload.get("freeze", extra.get("freeze", 0)),
        payload.get("augmentation_profile", extra.get("augmentation_profile", "balanced")),
    )


def _experiment_candidate_payload(item: Any) -> dict[str, Any]:
    hp = item.hyper_params
    return {
        "dataset_id": item.dataset_id,
        "base_weights": hp.base_weights,
        "epochs": hp.epochs,
        "imgsz": hp.imgsz,
        "batch": hp.batch,
        "lr0": hp.lr0,
        "patience": hp.patience,
        "extra": hp.extra,
    }


def _parameter_effect_scores(history: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(history, dict):
        return {}
    scores: dict[str, float] = {}
    for item in history.get("parameter_effects", []):
        if not isinstance(item, dict) or not item.get("parameter"):
            continue
        delta = item.get("average_metric_delta")
        comparable = int(item.get("comparable_trials") or 0)
        confounded = int(item.get("confounded_trials") or 0)
        if delta is None or comparable <= 0:
            continue
        confidence = max(0.2, 1.0 - confounded / max(comparable, 1) * 0.5)
        scores[str(item["parameter"])] = float(delta) * confidence
    return scores


def _novelty_alternatives(
    request: TrainingAgentRequest,
    proposal: dict[str, Any],
    *,
    previous: list[Any] | None = None,
    history: dict[str, Any] | None = None,
) -> list[tuple[str, Any, str]]:
    current_epochs = int(proposal.get("epochs") or 1)
    max_epochs = int(_decision_constraints(request).max_epochs)
    expanded_epochs = min(max_epochs, max(current_epochs + 1, current_epochs * 2))
    current_batch = int(proposal.get("batch") or 1)
    max_batch = int(request.constraints.max_batch)
    current_lr = float(proposal.get("lr0") or 0.01)
    current_imgsz = int(proposal.get("imgsz") or 320)
    current_optimizer = proposal.get("optimizer", "SGD")
    current_weight_decay = float(proposal.get("weight_decay") or 0.0005)
    current_warmup = float(proposal.get("warmup_epochs") or min(3.0, current_epochs))
    current_freeze = int(proposal.get("freeze") or 0)
    current_augmentation = proposal.get("augmentation_profile", "balanced")
    previous = previous or []
    latest = previous[-1] if previous else None
    latest_job = (
        training_job_store.get(latest.job_id)
        if latest is not None and getattr(latest, "job_id", None) else None
    )
    latest_progress = (
        latest_job.progress
        if latest_job is not None and isinstance(latest_job.progress, dict) else {}
    )
    early_stopped = bool(latest_progress.get("early_stopped"))
    latest_metrics = getattr(latest, "metrics", {}) if latest is not None else {}
    precision = latest_metrics.get("precision")
    recall = latest_metrics.get("recall")
    recall_pressure = (
        precision is not None and recall is not None
        and float(precision) - float(recall) >= 0.08
    )
    false_positive_pressure = (
        precision is not None and recall is not None
        and float(recall) - float(precision) >= 0.08
    )
    effects = _parameter_effect_scores(history)
    alternatives: list[tuple[float, str, Any, str]] = []

    def add(field: str, value: Any, base_score: float, reason: str) -> None:
        alternatives.append((base_score + effects.get(field, 0.0), field, value, reason))

    if recall_pressure and current_augmentation != "small_object":
        add("augmentation_profile", "small_object", 1.2, "召回率低于精确率，优先增强小目标和困难正样本")
    if false_positive_pressure and current_augmentation != "conservative":
        add("augmentation_profile", "conservative", 1.2, "精确率低于召回率，优先使用保守增强控制误报")
    if recall_pressure and current_imgsz < 640:
        add("imgsz", 640, 1.0, "召回率偏低，提升输入分辨率以保留目标细节")
    if not early_stopped:
        for value in (expanded_epochs, max_epochs):
            if value != current_epochs:
                add("epochs", value, 0.85, "训练未早停，扩大训练预算验证继续收敛")
    elif int(proposal.get("patience") or 1) < current_epochs:
        add(
            "patience",
            min(current_epochs, int(proposal.get("patience") or 1) + 2),
            0.5,
            "训练发生早停，延长耐心值验证是否过早终止",
        )
    for value in (0.01, 0.005, 0.015, 0.02):
        if value != current_lr:
            add("lr0", value, 0.75, "探索更稳健的初始学习率")
    add(
        "optimizer",
        "AdamW" if current_optimizer == "SGD" else "SGD",
        0.7,
        "切换优化器以验证不同收敛与正则化行为",
    )
    for value in (4, 16, 8, 2, max_batch):
        if value <= max_batch and value != current_batch:
            cost_penalty = 0.35 if value <= 2 else 0.0
            add("batch", value, 0.65 - cost_penalty, "探索吞吐、梯度噪声与泛化之间的平衡")
    for value in (0.001, 0.0001, 0.0005):
        if value != current_weight_decay:
            add("weight_decay", value, 0.6, "调整权重衰减以控制欠拟合或过拟合")
    for value in (2.0, 1.0, 3.0, 0.0):
        if value <= current_epochs and value != current_warmup:
            add("warmup_epochs", value, 0.55, "调整预热长度以改善早期收敛")
    if current_freeze != 0:
        add("freeze", 0, 0.5, "解除冻结以允许完整特征适配")
    else:
        add("freeze", 5, 0.4, "冻结浅层特征以测试小数据场景的稳定性")
    for value in (320, 640, 960):
        if value != current_imgsz:
            add("imgsz", value, 0.45, "探索输入分辨率对定位质量与成本的影响")
    if current_augmentation != "balanced":
        add("augmentation_profile", "balanced", 0.4, "回到均衡增强建立可比较对照")
    if not request.constraints.preferred_model:
        approved_weights = load_training_decision_space().parameters["base_weights"].values
        preferred_order = [
            value for value in ("yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt")
            if value in approved_weights and value != proposal.get("base_weights")
        ]
        for value in preferred_order:
            add("base_weights", value, 0.35, "探索经批准的相邻模型容量与特征表达能力")

    alternatives.sort(key=lambda item: item[0], reverse=True)
    return [(field, value, reason) for _, field, value, reason in alternatives]


def _ensure_campaign_novelty(
    request: TrainingAgentRequest,
    proposal: dict[str, Any],
    history: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prevent a Campaign from spending a round on an identical configuration.

    The mutation is deliberately small and validated by the same decision-space
    contract as the LLM output. This preserves autonomy while making repeated
    fixed-seed proposals useful experiments instead of duplicate measurements.
    """
    if not request.campaign_id or request.planner_strategy != "agent":
        return dict(proposal), {"applied": False, "reason": "novelty guard not applicable"}
    previous = [
        item for item in experiment_store.list()
        if item.campaign_id == request.campaign_id and item.hyper_params
    ]
    if not previous:
        return dict(proposal), {"applied": False, "reason": "first campaign configuration"}
    tried = {_candidate_fingerprint(_experiment_candidate_payload(item)) for item in previous}
    if _candidate_fingerprint(proposal) not in tried:
        return dict(proposal), {"applied": False, "reason": "candidate is novel"}

    selected = dict(proposal)
    # The first valid unseen single-group change wins.
    for field, value, selection_reason in _novelty_alternatives(
        request,
        selected,
        previous=previous,
        history=history,
    ):
        candidate = dict(selected)
        candidate[field] = value
        if field == "epochs":
            candidate["patience"] = min(int(candidate.get("patience") or value), int(value))
        try:
            validate_decision(
                {"dataset_id": candidate.get("dataset_id"), "base_weights": candidate.get("base_weights"),
                 "epochs": candidate.get("epochs"), "imgsz": candidate.get("imgsz"),
                 "batch": candidate.get("batch"), "lr0": candidate.get("lr0"),
                 "patience": candidate.get("patience"),
                 **{key: candidate[key] for key in (
                     "optimizer", "weight_decay", "warmup_epochs", "freeze", "augmentation_profile"
                 ) if key in candidate}},
                constraints=_decision_constraints(request),
                dataset_ids=_decision_candidate_ids(request),
            )
        except (TypeError, ValueError):
            continue
        if _candidate_fingerprint(candidate) in tried:
            continue
        candidate["rationale"] = f"检测到当前 Campaign 已尝试该配置，改动 {field} 以获得新的可比较证据"
        return candidate, {
            "applied": True,
            "reason": "duplicate candidate redirected to an unseen bounded configuration",
            "changed_group": field,
            "selection_reason": selection_reason,
            "parameter_effect_scores": _parameter_effect_scores(history),
            "previous_experiments": [item.experiment_id for item in previous],
            "selected_configuration": dict(candidate),
        }
    raise ValueError(
        "Campaign candidate repeated an existing configuration and no unseen valid parameter group remains"
    )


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


# 【中文】工具执行失败时抛出的终态异常。
# 设计要点：它必须携带"到目前为止已经产生的审计记录"（records）。
# 原因是 Agent 失败时不能丢弃证据——决策过程本身要可追溯，
# 调用方拿到异常后要把这些 ToolCallRecord 一并落库，而不是只记一句 error。
class TrainingToolExecutionError(RuntimeError):
    """A terminal tool failure carrying the audit records collected so far."""

    def __init__(self, message: str, records: list[ToolCallRecord]):
        super().__init__(message)
        self.records = list(records)


# 【中文】原生工具循环的自主纠错预算。
# 每轮模型可以自己决定调哪些工具；若某次调用被参数/时机校验拒绝，
# 把结构化错误回传给模型，让它下一轮自己改参数或换工具，而不是整次 run 直接失败。
# 但安全边界（权重白名单）和环境故障（IO/provider 异常）不在此列，仍然硬失败。
# 纠错机会按整次 run 计数，避免模型在同一个错误上反复烧轮次。
_MAX_NATIVE_TOOL_TURNS = 10
_MAX_RECOVERABLE_TOOL_ERRORS = 3

_RECOVERABLE_TOOL_ERROR_HINTS: tuple[tuple[str, str], ...] = (
    (
        "unknown training tool",
        "Unknown tool name. Call only one of the provided tool names.",
    ),
    (
        "required discovery tools not called",
        "Call the missing read-only discovery tools first, then call the final action again.",
    ),
    (
        "emitted more than one final action",
        "Emit the final action exactly once per run.",
    ),
    (
        "invalid final action for mode",
        "Use the final action tool that matches the requested mode.",
    ),
    (
        "decision violates registered decision space",
        "Adjust every flagged field to the registered enum/bounds/multipleOf rules, then call the final action again.",
    ),
    (
        "selected dataset does not exist or has the wrong task",
        "Choose one dataset_id returned by list_dataset_versions for this task.",
    ),
    (
        "selected dataset is not training-ready",
        "Choose a different training-ready dataset returned by list_dataset_versions.",
    ),
    (
        "no dataset is available for training history lookup",
        "Call list_dataset_versions first so a valid dataset exists for history lookup.",
    ),
    (
        "experiment epoch budget exceeded",
        "Lower epochs so the campaign stays within its remaining epoch budget.",
    ),
)


def _recoverable_tool_error(exc: Exception) -> str | None:
    """Return a correction hint when the model can repair its own tool call.

    ``None`` keeps the failure terminal: security boundaries (approved YOLO
    weight allowlist), environment/IO faults, and nested execution failures
    must never be retried by the model.
    """
    if isinstance(exc, TrainingToolExecutionError):
        return None
    text = f"{exc.__class__.__name__}: {exc}"
    if "approved YOLO allowlist" in text:
        return None
    if isinstance(exc, ValidationError):
        return (
            "The final action arguments failed schema validation. "
            "Fill every required field with valid types and a Chinese rationale, then call the final action again."
        )
    if not isinstance(exc, ValueError):
        return None
    for marker, hint in _RECOVERABLE_TOOL_ERROR_HINTS:
        if marker in text:
            return hint
    return None


# 【中文】数据集"能否用于训练"的硬门槛检查，是防泄漏的第一道实体闸门。
# 注意第一条：purpose == "holdout" 直接判不可用。锁定 Holdout 无论以什么
# 身份出现（显式指定、候选排序命中）都不允许进训练集，这是 separated_v2
# 协议在代码层的落地，不依赖 LLM 自觉。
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


# 【中文】数据集选择的"确定性基线"路径（不经过 LLM）。
# 两条分支：
#   1) 显式指定 dataset_id —— 直接校验可用性，不打分（用户指定优先）
#   2) 未指定 —— 按规则打分排序，样本量取 log 缩放（避免大集一味碾压小集），
#      对"有稳定评估切分 / 外部 YOLO 布局 / 有 data.yaml"的集加权。
# 打分是启发式的，目的是给出一个可解释的默认起点，不是最优解；
# 真正的调优交给 LLM 或 Campaign 多轮搜索。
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


# 【中文】启发式超参基线：按样本量分档给 epochs/batch/patience，
# 再统一被"约束取小"压一遍（constraints + experiment_budget 双重上限）。
# 关键点：所有分档值都必须再过一次 min()，因为用户预算是硬边界——
# 启发式给 100 轮、用户只允许 20 轮时，必须听用户的。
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

    @model_validator(mode="after")
    def require_chinese_rationale(self) -> _LLMTrainingProposal:
        if not _contains_chinese(self.rationale):
            raise ValueError("rationale 必须使用中文")
        return self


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

    @model_validator(mode="after")
    def require_chinese_review(self) -> _LLMTrainingReview:
        fields = [self.headline, *self.strengths, *self.risks, *self.next_actions]
        if any(text.strip() and not _contains_chinese(text) for text in fields):
            raise ValueError("headline、strengths、risks 和 next_actions 必须全部使用中文")
        return self


def _contains_chinese(value: str) -> bool:
    return any("\u4e00" <= character <= "\u9fff" for character in str(value))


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
        "Never invent paths or datasets. The rationale field must be written in concise Chinese; all model decision explanations must use Chinese."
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
    batch_floor = _efficient_batch_floor(
        proposal.base_weights, proposal.imgsz, request.constraints.max_batch
    )
    batch_guard_applied = proposal.batch < batch_floor
    if batch_guard_applied:
        proposal = proposal.model_copy(update={
            "batch": batch_floor,
            "rationale": (
                f"{proposal.rationale}；冷启动 batch 下限 {batch_floor}，避免 batch=1 冗余迭代"
            )[:240],
        })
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
        **({"batch_floor_applied": batch_floor} if batch_guard_applied else {}),
    }
    return dataset, hp, call, invocation.model_name, proposal.rationale, trace


# 【中文】构造训练方案的主入口（plan 模式 / 确定性模式共用）。
# 流程：选数据集 → 生成启发式超参基线 → （可选）用 LLM 精修 → 校验 → 返回。
# 注意 LLM 精修是"在基线上改"，不是从零生成——这样即使 LLM 完全不工作，
# 系统依然有一个合法可用的方案输出。这是"LLM 负责决策、后端负责边界"
# 最直接的体现：LLM 的输出必须落在后端已经铺好的合法区间内。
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
    planner_rationale = "根据数据集规模和当前运行资源采用确定性保守方案。"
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
            f"由 {request.planner_strategy} 提供公平对照候选方案，"
            "并使用与自主决策相同的已注册参数空间完成校验。"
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
            "已确认数据集任务匹配且训练、验证划分非空",
            "所有训练参数均受用户约束和决策空间限制",
            "已记录随机种子以支持结果复现",
            "进入发布流程前必须通过独立评估门禁",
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


# 【中文】指标别名归一化。Ultralytics 的 results.csv 列名在不同版本会变
# （如 metrics/mAP50(B) vs metrics/mAP50-95(B)），这里统一收敛到内部口径。
# 顺带在 precision/recall 都齐全时补算 F1——下游门禁和分析都依赖这个口径。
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


# 【中文】确定性复盘：三级降级里的"第二级兜底"。
# 当 LLM 复盘协议失败（模型不调工具、输出非法 JSON、超时）时，就用这套
# 基于硬阈值的规则分析顶上，保证用户仍能拿到一份可读的复盘结论。
# 设计红线：它只读 job 状态与指标，**绝不回写** job.status。
# 也就是说，复盘降级只能降级"文字质量"，不能把已成功的训练说成失败。
def analyze_training_job(job: TrainingJob) -> TrainingResultAnalysis:
    job = reconcile_job(job)
    metrics = _normalize_metrics(job.result_metrics)
    strengths: list[str] = []
    risks: list[str] = []
    actions: list[str] = []
    if job.status in {"failed", "cancelled"}:
        raw_error = job.error_message or job.error
        risks.append(f"训练错误：{raw_error}" if raw_error else ("训练已取消" if job.status == "cancelled" else "训练失败但没有记录明确错误信息"))
        actions.extend(["检查训练日志和 data.yaml", "核对标注、类别索引和训练设备是否可用", "定位并修复根因后再重新训练"])
        headline = "训练已取消。" if job.status == "cancelled" else "训练失败，需要人工处理。"
        return TrainingResultAnalysis(job_id=job.job_id, status=job.status, headline=headline, normalized_metrics=metrics, risks=risks, next_actions=actions)
    if job.status in {"pending", "running"}:
        return TrainingResultAnalysis(job_id=job.job_id, status=job.status, headline="训练仍在进行中。", normalized_metrics=metrics, next_actions=["等待更多训练轮次完成后再次读取结果"])
    precision, recall = metrics.get("precision"), metrics.get("recall")
    map50 = metrics.get("map50")
    if map50 is not None and map50 >= 0.8:
        strengths.append(f"mAP50 达到 {map50:.3f}，当前检测能力较好")
    elif map50 is not None:
        risks.append(f"mAP50 仅为 {map50:.3f}，整体检测能力仍需提升")
        actions.append("检查各类别 AP，并为薄弱类别补充困难样本")
    if precision is not None and recall is not None:
        if precision - recall > 0.12:
            risks.append("召回率明显低于精确率，存在较高漏检风险")
            actions.append("补充漏检正样本，并复核置信度与数据增强设置")
        elif recall - precision > 0.12:
            risks.append("精确率明显低于召回率，存在较高误报风险")
            actions.append("挖掘困难负样本，并检查容易混淆的背景")
        else:
            strengths.append("精确率与召回率较为均衡")
    if not metrics:
        risks.append("未读取到可识别的 Ultralytics 训练指标")
        actions.append("检查 results.csv 和指标产物采集是否完整")
    actions.extend(["使用锁定的独立验证集评估 best.pt", "进入发布前与当前历史基线进行对比"])
    ready = job.status == "succeeded" and bool(metrics) and not any("未读取到" in risk for risk in risks)
    return TrainingResultAnalysis(
        job_id=job.job_id,
        status=job.status,
        headline="训练已完成，进入发布前需要通过独立验证。" if ready else "训练已完成，但仍有质量风险需要复核。",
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
    batch_floor = _efficient_batch_floor(
        proposal.base_weights, proposal.imgsz, request.constraints.max_batch
    )
    batch_guard_applied = proposal.batch < batch_floor
    if batch_guard_applied:
        proposal = proposal.model_copy(update={
            "batch": batch_floor,
            "rationale": (
                f"{proposal.rationale}；冷启动 batch 下限 {batch_floor}，避免 batch=1 冗余迭代"
            )[:240],
        })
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
        dataset=DatasetDecision(dataset_id=dataset.dataset_id, score=100, reasons=["由大模型通过原生工具调用自主选择"]),
        hyper_params=hp,
        model_name=f"{Path(hp.base_weights).stem}_{request.task}_agent",
        planner="ollama-native-tools",
        planner_rationale=proposal.rationale,
        planner_trace={
            "provider": "ollama",
            "validation": "passed",
            "protocol": "native_tool_calling",
            **validation_evidence,
            **({"batch_floor_applied": batch_floor} if batch_guard_applied else {}),
        },
        safeguards=["仅允许已批准的 YOLO 权重", "已验证数据集与任务匹配", "已执行用户资源上限", "生产发布由独立门禁控制"],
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


# 【中文】工具协议 A：JSON 契约模式（单次推理）。
# 适用于不支持原生 Tool Calling 的小模型（如 qwen3:4b）：不玩多轮工具循环，
# 而是让模型一次性返回完整 JSON 决策。发现阶段仍由**后端受控执行**
# （controlled_discovery=True，四个发现工具由代码跑，不由模型跑），
# 只有最终决策交给模型。这样即使模型能力弱，也不会出现"漏调发现工具
# 就瞎猜参数"的情况——发现是强制的，不是可选的。
def _run_json_contract_training_tools(
    request: TrainingAgentRequest,
    llm: Any,
    on_event: Callable[[str, dict[str, Any]], None] | None,
    discovery_provider: Callable[[str, dict[str, Any]], Any] | None = None,
    context_sink: Callable[[dict[str, Any]], None] | None = None,
    run_id: str | None = None,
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
        origin="system",
        execution_source="internal",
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
            tool_started = time.perf_counter()
            if discovery_provider is not None:
                result = discovery_provider(name, arguments)
            elif name == "list_dataset_versions":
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
                result = _history_for_request(request, requested, exclude_run_id=run_id)
            discovery_results[name] = result
            records.append(_record(
                name,
                arguments,
                _tool_result_summary(name, result),
                result=result,
                origin="runtime_controlled",
                execution_source="harness_cassette" if discovery_provider is not None else "live",
                decision_turn=1,
                latency_ms=int((time.perf_counter() - tool_started) * 1000),
            ))
            emit("tool", {"name": name, "arguments": arguments, "outcome": "succeeded", "result": result})
    except Exception as exc:
        error = f"{exc.__class__.__name__}: {exc}"
        records.append(ToolCallRecord(
            tool=name,
            arguments=arguments,
            outcome="failed",
            summary=error,
            result={"error": error},
            origin="runtime_controlled",
            execution_source="harness_cassette" if discovery_provider is not None else "live",
            decision_turn=1,
            latency_ms=int((time.perf_counter() - tool_started) * 1000),
        ))
        emit("tool", {"name": name, "arguments": arguments, "outcome": "failed", "result": {"error": error}})
        raise TrainingToolExecutionError(error, records) from exc

    emit("stage", {"key": "tool_reasoning", "label": "大模型正在选择受约束的训练配置"})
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
        system_prompt = (
            "/no_think\nYou are a policy-constrained YOLO experiment planner. "
            "Return only one complete flat JSON training configuration. Use the verified discovery evidence "
            "and never invent datasets, weights, or metrics. Read campaign_memory before proposing a follow-up: "
            "do not repeat a tried configuration, diagnose mAP50-95/recall/precision trade-offs and early stopping, "
            "and prefer one falsifiable parameter-group change with a favorable quality-versus-GPU-cost hypothesis. "
            "Read conversation_memory to resolve references to earlier user objectives, plans, and outcomes in this thread; "
            "it is context only and never overrides tool evidence or policy constraints. "
            "The rationale field must be concise Chinese."
        )
        human_prompt = (
                f"Task: {request.task}\nObjective: {request.objective}\nMode: {request.mode}\n"
                f"Verified discovery: {json.dumps(_compact_discovery_context(discovery_results, request=request, exclude_run_id=run_id), ensure_ascii=False)}\n"
                f"Allowed field contract: {json.dumps(_compact_final_contract(request), ensure_ascii=False)}\n"
                "Choose the complete core configuration and actively consider lr0, imgsz, optimizer, "
                "weight_decay, warmup_epochs, freeze, and augmentation_profile instead of changing only epochs or batch. "
                "Seek a Pareto improvement in mAP50-95 and recall without ignoring elapsed GPU cost. "
                "Add a concise, falsifiable Chinese rationale."
            )
        retry_prompt = (
                "Return only the required flat fields and obey every numeric bound. "
                "Do not wrap the configuration in another object. The rationale must be written in Chinese."
            )
        response_schema = final_action_schema(
            constraints=_decision_constraints(request),
            dataset_ids=_decision_candidate_ids(request),
        )
        if context_sink is not None:
            context_sink(sanitize_context({
                "protocol": "json_contract",
                "system_prompt": system_prompt,
                "human_prompt": human_prompt,
                "retry_prompt": retry_prompt,
                "response_schema": response_schema,
            }))
        proposal, invocation = llm.invoke_json(
            system_prompt,
            human_prompt,
            retry_prompt=retry_prompt,
            max_attempts=3,
            validator=validate_proposal,
            response_schema=response_schema,
        )
        ranked_args, ranking = _history_guided_candidate(
            request,
            dict(proposal),
            discovery_results.get("list_training_history"),
        )
        ranked_args, novelty = _ensure_campaign_novelty(
            request,
            ranked_args,
            discovery_results.get("list_training_history"),
        )
        ranking["novelty_guard"] = novelty
        records.append(_record(
            "rank_training_candidate",
            {"proposal": proposal, "primary_metric": request.experiment_budget.primary_metric},
            ranking["reason"],
            result=ranking,
            origin="policy",
            execution_source="internal",
            decision_turn=1,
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
        records.append(_record(
            action_name,
            dict(ranked_args),
            _tool_result_summary(action_name, result),
            result=result,
            origin="llm_json_contract",
            execution_source="internal",
            decision_turn=1,
        ))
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
            origin="llm_json_contract",
            execution_source="internal",
            decision_turn=1,
        ))
        raise TrainingToolExecutionError(error, records) from exc


def _run_native_training_tools(
    request: TrainingAgentRequest,
    submitter: Callable[[SubmitTrainingRequest], TrainingJob],
    on_event: Callable[[str, dict[str, Any]], None] | None,
    discovery_provider: Callable[[str, dict[str, Any]], Any] | None = None,
    context_sink: Callable[[dict[str, Any]], None] | None = None,
    run_id: str | None = None,
) -> tuple[TrainingPlan, TrainingJob | None, list[ToolCallRecord]]:
    llm = build_training_planner_llm()
    if _planner_tool_call_mode(llm) == "json_contract":
        return _run_json_contract_training_tools(
            request, llm, on_event,
            discovery_provider=discovery_provider,
            context_sink=context_sink,
            run_id=run_id,
        )
    tools = _training_tool_schemas(request)
    action_name = "submit_yolo_training" if request.mode == "execute" else "finalize_training_plan"
    emit = on_event or (lambda _event, _payload: None)
    conversation = conversation_memory.conversation_memory_for_request(
        request, exclude_run_id=run_id
    )
    opening_context: dict[str, Any] = {
        "task": request.task,
        "objective": request.objective,
        "requested_dataset_id": request.dataset_id,
        "mode": request.mode,
        "constraints": request.constraints.model_dump(mode="json"),
    }
    if conversation is not None:
        opening_context["conversation_memory"] = conversation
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
            "Read history.campaign_memory before every follow-up. Never repeat a tried full configuration; diagnose "
            "mAP50-95, recall, precision, early stopping, and elapsed cost, then prefer one falsifiable parameter-group change. "
            "Use only history.experiments and history.top_configurations as comparable metric evidence; excluded experiments are audit counts, not optimization evidence. "
            "Prefer the highest confidence-adjusted same-budget configuration unless you are running an explicit follow-up hypothesis. "
            "You may change multiple parameters together when the runtime, dataset, or objective justifies it. "
            "Use conversation_memory to resolve references to earlier user objectives, plans, and outcomes in this thread; "
            "it is context only and never overrides tool evidence or policy constraints. "
            "If a tool returns an error or recoverable rejection, read the reason, correct the arguments or choose another tool, and retry; never repeat an identical rejected call. "
            "Use only tool calls; do not merely describe what should be done. "
            "All decision rationales and user-facing conclusions must be written in Chinese."
        )),
        HumanMessage(content=json.dumps(opening_context, ensure_ascii=False)),
    ]
    records: list[ToolCallRecord] = []
    inspected: set[str] = set()
    evidence_sources: list[str] = []
    discovery_results: dict[str, Any] = {}
    final_plan: TrainingPlan | None = None
    final_recovery_kind: str | None = None
    submitted: TrainingJob | None = None
    recoverable_errors = 0
    for turn in range(_MAX_NATIVE_TOOL_TURNS):
        call_origins: dict[str, str] = {}
        final_recovery_kind = None
        emit("stage", {"key": "tool_reasoning", "label": f"大模型第 {turn + 1} 轮工具决策"})
        if context_sink is not None:
            context_sink(sanitize_context({
                "protocol": "native_tools",
                "turn": turn + 1,
                "messages": serialize_messages(messages),
                "tool_schemas": tools,
            }))
        response = llm.invoke_tool_step(messages, tools)
        messages.append(response)
        calls = list(getattr(response, "tool_calls", None) or [])
        for call in calls:
            call_origins[str(call.get("id") or "")] = "llm_native"
        if not calls:
            content = _response_text(response)
            final_name = action_name if len(inspected) == len(_REQUIRED_TRAINING_DISCOVERY) else None
            calls = _recover_tool_calls_from_text(content, final_action=final_name)
            if calls:
                for call in calls:
                    call_origins[str(call.get("id") or "")] = "llm_content_recovery"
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
                    origin="protocol_recovery",
                    execution_source="internal",
                    decision_turn=turn + 1,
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
                    origin="protocol_recovery",
                    execution_source="internal",
                    decision_turn=turn + 1,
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
                    call_origins.update({str(call["id"]): "protocol_recovery" for call in calls})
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
                        origin="protocol_recovery",
                        execution_source="internal",
                        decision_turn=turn + 1,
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
                        discovery_context = _compact_discovery_context(discovery_results, request=request, exclude_run_id=run_id)
                        recovery_validation: dict[str, Any] = {}

                        def validate_recovery(
                            value: Any, _evidence: dict[str, Any] = recovery_validation
                        ) -> None:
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
                            # Bind the current turn's dict explicitly: this closure must
                            # never observe a later loop iteration's recovery_validation.
                            _evidence.clear()
                            _evidence.update(evidence)

                        system_prompt = "/no_think\nYou are selecting one bounded YOLO experiment. Return only the flat training-configuration object required by the supplied JSON Schema. Never copy the evidence wrapper and never add commentary. The rationale field must be written in Chinese."
                        human_prompt = (
                                f"Task: {request.task}\nObjective: {request.objective}\nMode: {request.mode}\n"
                                f"User limits: {json.dumps(request.constraints.model_dump(mode='json'), ensure_ascii=False)}\n"
                                f"Verified evidence: {json.dumps(discovery_context, ensure_ascii=False)}\n"
                                f"Allowed field contract: {json.dumps(_compact_final_contract(request), ensure_ascii=False)}\n"
                                "Choose one dataset and one complete parameter set. Return the flat object now and write rationale in Chinese."
                            )
                        retry_prompt = (
                                "The previous object did not match the schema. Return only the required flat fields: "
                                "dataset_id, base_weights, epochs, imgsz, batch, lr0, patience, rationale; optional strategy fields must also follow the schema. "
                                "Use the exact numeric bounds from the field contract, write rationale in Chinese, and keep it under 240 characters."
                            )
                        if context_sink is not None:
                            context_sink(sanitize_context({
                                "protocol": "validated_json_recovery",
                                "turn": turn + 1,
                                "system_prompt": system_prompt,
                                "human_prompt": human_prompt,
                                "retry_prompt": retry_prompt,
                                "response_schema": response_schema,
                            }))
                        proposal, invocation = invoke_json(
                            system_prompt,
                            human_prompt,
                            retry_prompt=retry_prompt,
                            max_attempts=3,
                            validator=validate_recovery,
                            response_schema=response_schema,
                        )
                        calls = [{
                            "id": f"json_fallback_{turn}_{action_name}",
                            "name": action_name,
                            "args": dict(proposal),
                        }]
                        call_origins[str(calls[0]["id"])] = "llm_json_recovery"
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
                            origin="protocol_recovery",
                            execution_source="internal",
                            decision_turn=turn + 1,
                        ))
                        emit("tool", {
                            "name": "training_agent_protocol_recovery",
                            "arguments": {"turn": turn + 1, "recovery": "validated_json"},
                            "outcome": "skipped",
                            "result": {"recovery": "validated_json", "action": action_name},
                        })
                    except Exception as exc:
                        error = f"{exc.__class__.__name__}: {exc}"
                        records.append(ToolCallRecord(
                            tool="training_agent_protocol_recovery",
                            arguments={"turn": turn + 1, "recovery": "validated_json"},
                            outcome="failed",
                            summary=error,
                            result={"error": error},
                            origin="protocol_recovery",
                            execution_source="internal",
                            decision_turn=turn + 1,
                        ))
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
            call_origin = call_origins.get(call_id, "llm_native")
            tool_started = time.perf_counter()
            try:
                if name in set(_REQUIRED_TRAINING_DISCOVERY) and discovery_provider is not None:
                    result = discovery_provider(name, args)
                    inspected.add(name)
                elif name == "list_dataset_versions":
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
                    result = _history_for_request(request, dataset, exclude_run_id=run_id)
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
                    ranked_args, novelty = _ensure_campaign_novelty(
                        request,
                        ranked_args,
                        discovery_results.get("list_training_history"),
                    )
                    ranking["novelty_guard"] = novelty
                    # Validate before emitting rank/decision records so a
                    # recoverable rejection never leaves a duplicate audit trail
                    # behind for the model's retry.
                    dataset, candidate_plan = _validated_tool_plan(request, ranked_args)
                    if name == "submit_yolo_training":
                        validate_experiment_policy(request, dataset, candidate_plan.hyper_params)
                    quality_profile = _selected_quality_profile(
                        discovery_results.get("inspect_dataset_quality"),
                        dataset.dataset_id,
                    )
                    records.append(_record(
                        "rank_training_candidate",
                        {"proposal": args, "primary_metric": request.experiment_budget.primary_metric},
                        ranking["reason"],
                        result=ranking,
                        origin="policy",
                        execution_source="internal",
                        decision_turn=turn + 1,
                    ))
                    emit("tool", {
                        "name": "rank_training_candidate",
                        "arguments": {"proposal": args, "primary_metric": request.experiment_budget.primary_metric},
                        "outcome": "succeeded",
                        "result": ranking,
                    })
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
                        result = {"accepted": True, "status": "policy_validated", "submission": "deferred_until_experiment_is_persisted"}
                    else:
                        result = {"accepted": True, "plan": candidate_plan.model_dump(mode="json")}
                    final_plan = candidate_plan
                else:
                    raise ValueError(f"unknown training tool: {name}")
                records.append(_record(
                    name,
                    args,
                    _tool_result_summary(name, result),
                    result=result,
                    origin=call_origin,
                    execution_source=(
                        "harness_cassette"
                        if name in set(_REQUIRED_TRAINING_DISCOVERY) and discovery_provider is not None
                        else "live" if name in set(_REQUIRED_TRAINING_DISCOVERY)
                        else "internal"
                    ),
                    decision_turn=turn + 1,
                    call_id=call_id,
                    latency_ms=int((time.perf_counter() - tool_started) * 1000),
                ))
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
                execution_source = (
                    "harness_cassette"
                    if name in set(_REQUIRED_TRAINING_DISCOVERY) and discovery_provider is not None
                    else "live" if name in set(_REQUIRED_TRAINING_DISCOVERY)
                    else "internal"
                )
                records.append(ToolCallRecord(
                    tool=name,
                    arguments=args,
                    outcome="failed",
                    summary=error["error"],
                    result=error,
                    origin=call_origin,
                    execution_source=execution_source,
                    decision_turn=turn + 1,
                    call_id=call_id,
                    latency_ms=int((time.perf_counter() - tool_started) * 1000),
                ))
                emit("tool", {"name": name, "arguments": args, "outcome": "failed", "result": error, **error})
                hint = (
                    _recoverable_tool_error(exc)
                    if recoverable_errors < _MAX_RECOVERABLE_TOOL_ERRORS
                    else None
                )
                if hint is None:
                    raise TrainingToolExecutionError(error["error"], records) from exc
                recoverable_errors += 1
                recovery_result = {
                    "tool": name,
                    "error": error["error"],
                    "hint": hint,
                    "attempt": recoverable_errors,
                    "budget": _MAX_RECOVERABLE_TOOL_ERRORS,
                }
                records.append(ToolCallRecord(
                    tool="training_agent_tool_recovery",
                    arguments={"turn": turn + 1, "failed_tool": name},
                    outcome="skipped",
                    summary=hint,
                    result=recovery_result,
                    origin="protocol_recovery",
                    execution_source="internal",
                    decision_turn=turn + 1,
                    call_id=call_id,
                ))
                emit("tool", {
                    "name": "training_agent_tool_recovery",
                    "arguments": {"turn": turn + 1, "failed_tool": name},
                    "outcome": "skipped",
                    "result": recovery_result,
                })
                messages.append(ToolMessage(
                    content=json.dumps({
                        "error": error["error"],
                        "recoverable": True,
                        "hint": hint,
                    }, ensure_ascii=False),
                    tool_call_id=call_id,
                ))
        if final_plan is not None:
            return final_plan, submitted, records
    raise TrainingToolExecutionError(
        "training agent exceeded the maximum tool-calling turns",
        records,
    )


# 【中文】只做决策、不落地的执行路径（干跑）。
# 关键手法：注入 no_submission 作为提交函数——一旦代码试图真的提交训练，
# 立刻抛错。用"注入即禁"而不是靠 if 判断分支，保证这条路不可能意外烧 GPU。
# 用途：给前端做方案预览、给 Harness 做回放、给测试做无副作用验证。
def run_training_decision(
    request: TrainingAgentRequest,
    *,
    discovery_provider: Callable[[str, dict[str, Any]], Any] | None = None,
) -> tuple[TrainingPlan, list[ToolCallRecord], dict[str, Any]]:
    """Run the candidate decision policy without creating an experiment or GPU job."""
    if not request.use_llm_planner:
        plan, records = build_training_plan(request)
        return plan, records, {"invocations": []}
    invocations: list[dict[str, Any]] = []

    def no_submission(_request: SubmitTrainingRequest) -> TrainingJob:
        raise RuntimeError("decision-only execution cannot submit a training job")

    plan, _job, records = _run_native_training_tools(
        request,
        no_submission,
        None,
        discovery_provider=discovery_provider,
        context_sink=invocations.append,
    )
    return plan, records, {
        "builder_version": current_agent_version().context_builder_version,
        "invocations": invocations,
    }


# 【中文】LLM 复盘：先调 inspect_training_result 读证据，再调
# finalize_training_analysis 出结论。
# 系统提示里最关键的一条硬约束（中英文原文都写了）：
#   "Never recommend production promotion unless locked-holdout evidence
#    exists and the experiment gate kept it."
# 即：没有锁定 Holdout 证据、或实验门禁没放行，模型就不许建议上线。
# 这是把"门禁权力"留在后端、只让模型做"解释"的典型做法——
# 模型可以分析，但不能推翻门禁结论。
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
            "Never recommend production promotion unless locked-holdout evidence exists and the experiment gate kept it. "
            "The headline, every strength, every risk, and every next action must be written in Chinese."
        )),
        HumanMessage(content=f"请复盘训练任务 {job.job_id}，所有结论使用中文。"),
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
            "/no_think\nYou review one completed YOLO experiment. Return only the required JSON review object. Ground every claim in verified evidence and never approve a rejected experiment. Write headline, strengths, risks, and next_actions entirely in Chinese.",
            f"Verified evidence: {json.dumps(inspection, ensure_ascii=False)}",
            retry_prompt="Return only a valid concise review object matching the schema; do not invent metrics. All user-facing text must be Chinese.",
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
                    "/no_think\nYou review one completed YOLO experiment. Return only the required JSON review object. Ground every claim in the supplied evidence and never approve a rejected experiment. Write headline, strengths, risks, and next_actions entirely in Chinese.",
                    f"Verified evidence: {json.dumps(evidence, ensure_ascii=False)}",
                    retry_prompt="Return only a valid review object matching the schema. Keep every list item concise, use Chinese for all user-facing text, and do not invent metrics.",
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
                review = _LLMTrainingReview.model_validate(args)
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
                records.append(_record(name, args, analysis.headline, result=analysis.model_dump(mode="json")))
                return analysis, records
            else:
                raise RuntimeError(f"unknown review tool: {name}")
    raise RuntimeError("result reviewer exceeded the maximum tool-calling turns")


# 【中文】复盘的"安全网"，三级降级策略的核心实现。
# 不变量（本项目最重要的一条）：**复盘失败绝不能把已成功的训练改成失败**。
# 训练是真金白银跑了几小时 GPU 的事实；复盘只是对事实的文字解释。
# 解释层出问题（模型挂了、协议不合规），只能降级解释，不能篡改事实。
# 因此这里捕获所有异常后走确定性分析，并明确记录 skipped + fallback 原因，
# 让审计日志能看出"这轮复盘是兜底产物"。
def _review_training_result_safely(
    job: TrainingJob,
    *,
    experiment: Any | None = None,
    force_fallback_reason: str | None = None,
    trace_id: str | None = None,
) -> tuple[TrainingResultAnalysis, list[ToolCallRecord]]:
    """Keep a successful training/evaluation flow usable if reviewer protocol degrades."""
    context = lf.trace_context(trace_id) if trace_id else nullcontext()
    try:
        with context:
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
    baseline_id = experiment.baseline_experiment_id or "无历史基线"
    separated = experiment.evaluation_protocol == "separated_v2"
    evaluation_name = "开发验证集评估" if separated else "锁定独立验证集评估"
    evaluation_dataset_id = (
        experiment.development_dataset_id if separated else experiment.holdout_dataset_id
    )
    if value is not None and delta is not None:
        evidence = f"{evaluation_name} {evaluation_dataset_id}：{primary}={value:.4f}，相对基线 {baseline_id} 的变化为 {delta:+.4f}"
    elif value is not None:
        evidence = f"{evaluation_name} {evaluation_dataset_id}：{primary}={value:.4f}，这是本轮实验首个可比基线"
    else:
        evidence = f"{evaluation_name} {evaluation_dataset_id} 未产生可比较的 {primary} 证据"
    strengths = list(analysis.strengths)
    risks = list(analysis.risks)
    actions = [
        item for item in analysis.next_actions
        if "locked holdout" not in item.lower() and "baseline" not in item.lower()
    ]
    if experiment.decision == "keep" and experiment.improved:
        strengths.append(evidence)
        headline = f"{evaluation_name} 已通过，候选模型可以进入独立发布门禁。"
        actions.append("任何生产发布前必须执行模型发布门禁")
    elif experiment.decision == "keep" and experiment.improved is None and value is not None:
        strengths.append(evidence)
        headline = (
            f"{evaluation_name} 已建立首个可比较基线，可以进入独立发布门禁。"
        )
        actions.extend([
            "将本次实验作为下一轮受限实验的对照基线",
            "任何生产发布前必须执行模型发布门禁",
        ])
    elif experiment.decision == "stop":
        risks.extend([evidence, experiment.stop_reason or "实验策略已停止本轮优化"])
        headline = f"{evaluation_name} 未能产生符合条件的候选模型。"
        actions.extend(["不要发布当前候选模型", "解决已记录的停止原因后再重试"])
    else:
        risks.extend([evidence, experiment.stop_reason or "实验提升门禁未接受当前候选模型"])
        headline = f"{evaluation_name} 未通过，当前实验候选模型已被拒绝。"
        actions.extend([
            "不要发布当前候选模型",
            "检查独立验证集中的漏检样本，并据此设计下一轮受限实验",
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


# 【中文】Agent 完整主入口：建实验 → 调 LLM 规划 → 提交 GPU → 复盘 → 决策。
# 值得注意的可靠性设计（见下方注释）：**在调用 LLM 之前先把 Run 落库**。
# LLM 规划可能耗时几十秒甚至更久，若此时 API 进程退出，
# 已经落库的 planning 状态 Run 仍可被运维看到和对账；
# 否则这次请求就彻底消失、无人知晓。
# 另外 run_id 已存在且非 planning 时直接返回原对象——幂等，
# 防止 Celery 重复投递导致重复训练（重跑一次要烧几小时 GPU）。
def _execute_approved_plan(
    run: TrainingAgentRun,
    plan: TrainingPlan,
    *,
    submitter: Callable[[SubmitTrainingRequest], TrainingJob],
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> TrainingAgentRun:
    """Execute phase: persist the experiment, export data, submit training and review."""
    request = run.request
    experiment = None
    try:
        run.phase = "execute"
        dataset_for_experiment = dataset_version_store.get(plan.dataset.dataset_id)
        if dataset_for_experiment is None:
            raise ValueError(f"dataset not found: {plan.dataset.dataset_id}")
        experiment = create_experiment(
            run.run_id,
            request,
            dataset_for_experiment,
            plan.hyper_params,
            plan.planner_rationale or "在锁定的独立验证集上评估当前训练配置。",
        )
        run.experiment_id = experiment.experiment_id
        dataset = dataset_version_store.get(plan.dataset.dataset_id)
        if dataset is None:
            raise ValueError(f"dataset not found: {plan.dataset.dataset_id}")
        if dataset.source_type != "external_yolo" or not dataset.data_yaml_path:
            exported = export_dataset(dataset.dataset_id)
            run.tool_calls.append(_record("export_yolo_dataset", {"dataset_id": dataset.dataset_id}, f"exported train={exported.train_count}, val={exported.val_count}"))
        initial_weights_path: str | None = None
        parent_experiment_id: str | None = None
        if request.baseline_experiment_id:
            parent = experiment_store.get(request.baseline_experiment_id)
            if parent is None or not parent.job_id:
                raise ValueError(
                    "champion experiment is unavailable for next-round initialization: "
                    f"{request.baseline_experiment_id}"
                )
            parent_job = training_job_store.get(parent.job_id)
            if (
                parent_job is None
                or parent_job.status != "succeeded"
                or not parent_job.weights_path
                or not Path(parent_job.weights_path).is_file()
            ):
                raise ValueError(
                    "champion best.pt artifact is unavailable for next-round initialization: "
                    f"{request.baseline_experiment_id}"
                )
            initial_weights_path = parent_job.weights_path
            parent_experiment_id = parent.experiment_id
            run.tool_calls.append(_record(
                "select_champion_checkpoint",
                {
                    "parent_experiment_id": parent.experiment_id,
                    "parent_job_id": parent_job.job_id,
                },
                "已选择当前冠军 best.pt 作为新一轮初始化权重",
                result={
                    "weights_path": initial_weights_path,
                    "baseline_metrics": parent.metrics,
                    "initialization_mode": "champion_warm_start",
                },
            ))
        job = submitter(SubmitTrainingRequest(
            dataset_id=dataset.dataset_id,
            task=request.task,
            model_name=plan.model_name,
            hyper_params=plan.hyper_params,
            initial_weights_path=initial_weights_path,
            parent_experiment_id=parent_experiment_id,
            notes=f"training_agent_run={run.run_id}; objective={request.objective}",
        ))
        if not any(call.tool == "submit_yolo_training" for call in run.tool_calls):
            run.tool_calls.append(_record("submit_yolo_training", {"dataset_id": dataset.dataset_id}, f"submitted job {job.job_id}"))
        run.job_id = job.job_id
        experiment.job_id = job.job_id
        experiment.evidence = {
            **experiment.evidence,
            "initialization_mode": (
                "champion_warm_start" if job.initial_weights_path
                else "registered_base_weights"
            ),
            "parent_experiment_id": job.parent_experiment_id,
            "initial_weights_path": job.initial_weights_path,
            "approval_id": run.approval.approval_id if run.approval else None,
        }
        experiment.status = "running" if job.status in {"pending", "running"} else ("succeeded" if job.status == "succeeded" else "failed")
        experiment_store.upsert(experiment)
        run.status = "submitted"
        if job.status in {"succeeded", "failed", "cancelled"}:
            if job.status in {"failed", "cancelled"}:
                run.analysis = analyze_training_job(job)
            elif request.use_llm_planner:
                run.analysis, review_calls = _review_training_result_safely(
                    job, trace_id=lf.trace_id_for(run.run_id)
                )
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
                experiment.updated_at = now_iso()
                experiment_store.upsert(experiment)
                run.status = "submitted"
            else:
                complete_experiment(experiment, job, run.analysis.normalized_metrics)
                run.status = "completed" if job.status == "succeeded" else "failed"
                run.error = (
                    None
                    if job.status == "succeeded"
                    else (job.error_message or job.error or "training failed")
                )
        run.updated_at = now_iso()
    except Exception as exc:
        if experiment is not None and experiment.job_id is None and experiment.status == "planned":
            experiment.status = "rejected"
            experiment.decision = "stop"
            experiment.stop_reason = f"submission did not start: {exc.__class__.__name__}: {exc}"
            experiment.updated_at = now_iso()
            experiment_store.upsert(experiment)
        run.status = "failed"
        run.error = f"{exc.__class__.__name__}: {exc}"
        run.tool_calls.append(ToolCallRecord(tool="training_agent", outcome="failed", summary=run.error))
        run.updated_at = now_iso()
    training_agent_run_store.upsert(run)
    conversation_memory.record_run_memory(run)
    return run


def _run_training_agent_impl(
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
        phase="plan",
        planning_task_id=existing.planning_task_id if existing else None,
        created_at=existing.created_at if existing else now_iso(),
        runtime_version=current_agent_version(),
        decision_context={"builder_version": current_agent_version().context_builder_version, "invocations": []},
    )
    # Persist intent before the potentially slow LLM call. If the API process
    # exits during planning, operators retain an auditable incomplete run
    # instead of losing the request entirely.
    training_agent_run_store.upsert(run)
    conversation_memory.record_run_memory(run)
    try:
        if request.use_llm_planner:
            try:
                def capture_context(snapshot: dict[str, Any]) -> None:
                    run.decision_context.setdefault("invocations", []).append(snapshot)
                    run.updated_at = now_iso()
                    training_agent_run_store.upsert(run)

                plan, _submitted_job, calls = _run_native_training_tools(
                    request,
                    submitter,
                    on_event,
                    context_sink=capture_context,
                    run_id=run.run_id,
                )
            except TrainingToolExecutionError as exc:
                run.tool_calls.extend(exc.records)
                raise
        else:
            plan, calls = build_training_plan(request, on_event=on_event)
        run.plan = plan
        if on_event is not None and not any(
            call.tool in {"finalize_training_plan", "submit_yolo_training"}
            and call.outcome == "succeeded"
            for call in calls
        ):
            on_event("decision", {"plan": plan.model_dump(mode="json")})
        run.tool_calls.extend(calls)
        run.updated_at = now_iso()
    except Exception as exc:
        run.status = "failed"
        run.error = f"{exc.__class__.__name__}: {exc}"
        run.tool_calls.append(ToolCallRecord(tool="training_agent", outcome="failed", summary=run.error))
        run.updated_at = now_iso()
        training_agent_run_store.upsert(run)
        conversation_memory.record_run_memory(run)
        return run

    if request.mode == "plan":
        run.phase = "plan"
        run.status = "planned"
        training_agent_run_store.upsert(run)
        conversation_memory.record_run_memory(run)
        return run

    if request.approval_policy == "auto":
        decided_at = now_iso()
        run.phase = "execute"
        run.approval = TrainingAgentApproval(
            stage="execute",
            status="approved",
            requested_at=decided_at,
            decided_at=decided_at,
            decided_by="policy:auto",
            note="自动审批策略：自动进入 execute 阶段",
        )
        run.status = "executing"
        run.updated_at = decided_at
        training_agent_run_store.upsert(run)
        conversation_memory.record_run_memory(run)
        if on_event is not None:
            on_event("approval", {
                "run_id": run.run_id,
                "stage": "execute",
                "decision": "approve",
                "decided_by": "policy:auto",
                "approval": run.approval.model_dump(mode="json"),
            })
        return _execute_approved_plan(run, plan, submitter=submitter, on_event=on_event)

    # Manual approval gate: the plan stage is read-only and finishes here.
    # The execute phase (experiment persistence, dataset export, training
    # submission) starts only after `decide_training_agent_approval`.
    decided_at = now_iso()
    run.phase = "plan"
    run.status = "awaiting_approval"
    run.approval = TrainingAgentApproval(
        stage="execute",
        status="pending",
        requested_at=decided_at,
    )
    run.updated_at = decided_at
    training_agent_run_store.upsert(run)
    conversation_memory.record_run_memory(run)
    if on_event is not None:
        on_event("approval_required", {
            "run_id": run.run_id,
            "stage": "execute",
            "plan": plan.model_dump(mode="json"),
            "approval": run.approval.model_dump(mode="json"),
            "message": "方案已生成，等待人工审批后进入 execute 阶段",
        })
    return run


def _publish_run_event(run_id: str, event: str, data: dict[str, Any]) -> None:
    try:
        from backend.app.services.agents.event_stream import AgentEventBroker

        AgentEventBroker().publish(run_id, event, data)
    except Exception:
        return


def _enqueue_training_execution(run_id: str) -> str:
    from backend.app.core.config import settings
    from backend.app.services.distributed import (
        distributed_execution_enabled,
        enqueue_distributed_task,
        stable_task_id,
    )
    from backend.app.tasks.training_tasks import resume_training_agent_task

    task_id = stable_task_id("execute", run_id)
    if distributed_execution_enabled():
        enqueue_distributed_task(
            aggregate_type="training_agent_run",
            aggregate_id=run_id,
            operation="execute",
            task_name="gdsagent.resume_training_agent_task",
            queue=settings.agent_control_task_queue,
            args=[run_id],
            task_id=task_id,
        )
    else:
        resume_training_agent_task.apply_async(args=[run_id], task_id=task_id)
    return task_id


def decide_training_agent_approval(
    run_id: str,
    *,
    decision: str,
    note: str = "",
    decided_by: str | None = None,
) -> TrainingAgentRun:
    """Record the human decision at the plan→execute boundary and enqueue execute phase."""
    if decision not in {"approve", "reject"}:
        raise ValueError(f"unsupported approval decision: {decision}")
    run = training_agent_run_store.get(run_id)
    if run is None:
        raise ValueError(f"training agent run not found: {run_id}")
    decided_at = now_iso()
    approval = run.approval
    if run.status == "awaiting_approval" and approval is not None and approval.status == "pending":
        pass
    elif run.status == "planned" and approval is None and run.plan is not None:
        # A plan-stage run can be promoted into the execute phase later; this
        # keeps plan and execute as two explicitly separated phases.
        approval = TrainingAgentApproval(
            stage="execute",
            status="pending",
            requested_at=decided_at,
        )
        run.approval = approval
    elif (
        decision == "approve"
        and approval is not None
        and approval.status == "approved"
        and run.status in {"executing", "submitted", "completed"}
    ):
        return run
    elif (
        decision == "reject"
        and approval is not None
        and approval.status == "rejected"
        and run.status == "rejected"
    ):
        return run
    else:
        raise ValueError(
            f"run is not awaiting approval: status={run.status}, "
            f"approval={approval.status if approval else 'missing'}"
        )
    actor = (decided_by or "").strip() or "operator"
    approval.decided_at = decided_at
    approval.decided_by = actor
    approval.note = note.strip()
    if decision == "reject":
        approval.status = "rejected"
        run.phase = "plan"
        run.status = "rejected"
        run.error = None
        run.updated_at = decided_at
        run.tool_calls.append(_record(
            "training_agent_approval",
            {"stage": "execute", "decision": "reject", "note": approval.note, "decided_by": actor},
            "人工审批拒绝进入 execute 阶段",
            result={"decision": "reject", "approval": approval.model_dump(mode="json")},
        ))
        training_agent_run_store.upsert(run)
        conversation_memory.record_run_memory(run)
        _publish_run_event(run_id, "approval", {
            "run_id": run_id,
            "stage": "execute",
            "decision": "reject",
            "decided_by": actor,
            "approval": approval.model_dump(mode="json"),
        })
        return run

    approval.status = "approved"
    run.phase = "execute"
    run.status = "executing"
    run.error = None
    run.updated_at = decided_at
    approval_record = _record(
        "training_agent_approval",
        {"stage": "execute", "decision": "approve", "note": approval.note, "decided_by": actor},
        "人工审批通过，进入 execute 阶段",
        result={"decision": "approve", "approval": approval.model_dump(mode="json")},
    )
    run.tool_calls.append(approval_record)
    training_agent_run_store.upsert(run)
    conversation_memory.record_run_memory(run)
    _publish_run_event(run_id, "approval", {
        "run_id": run_id,
        "stage": "execute",
        "decision": "approve",
        "decided_by": actor,
        "approval": approval.model_dump(mode="json"),
    })
    try:
        _enqueue_training_execution(run_id)
    except Exception as exc:
        # Keep the gate retryable if the control queue is unavailable.
        approval.status = "pending"
        approval.decided_at = None
        approval.decided_by = None
        approval.note = ""
        run.phase = "plan"
        run.status = "awaiting_approval"
        run.updated_at = now_iso()
        approval_record.outcome = "failed"
        approval_record.summary = f"failed to enqueue execute phase: {exc.__class__.__name__}: {exc}"
        approval_record.result = {"error": str(exc)}
        training_agent_run_store.upsert(run)
        conversation_memory.record_run_memory(run)
        raise RuntimeError(
            f"failed to enqueue approved execute phase: {exc.__class__.__name__}: {exc}"
        ) from exc
    return run


def resume_training_agent_execution(
    run_id: str,
    *,
    submitter: Callable[[SubmitTrainingRequest], TrainingJob] = submit_job,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> TrainingAgentRun:
    """Execute phase for an approved, frozen plan; idempotent across redelivery."""
    lock_path = experiment_store.root() / f".training-agent-execute-{run_id}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_path), timeout=120):
        run = training_agent_run_store.get(run_id)
        if run is None:
            raise ValueError(f"training agent run not found: {run_id}")
        if run.job_id or run.status in {"submitted", "completed", "failed", "rejected"}:
            return run
        if run.approval is None or run.approval.status != "approved":
            raise ValueError("execute phase requires an approved plan")
        if run.phase != "execute":
            raise ValueError("run is not in execute phase")
        if run.plan is None:
            raise ValueError("approved run has no persisted training plan")
        if run.status not in {"executing", "awaiting_approval", "planned"}:
            raise ValueError(f"run cannot enter execute phase from status={run.status}")
        run.status = "executing"
        run.error = None
        run.updated_at = now_iso()
        training_agent_run_store.upsert(run)
        conversation_memory.record_run_memory(run)
        if on_event is not None:
            on_event("stage", {"key": "execute", "label": "审批已通过，进入 execute 阶段"})
        return _execute_approved_plan(run, run.plan, submitter=submitter, on_event=on_event)


def run_training_agent(
    request: TrainingAgentRequest,
    *,
    submitter: Callable[[SubmitTrainingRequest], TrainingJob] = submit_job,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    run_id: str | None = None,
) -> TrainingAgentRun:
    """Run the agent and report its trace plus objective evaluation scores."""
    resolved_run_id = run_id or f"train_agent_{uuid.uuid4().hex[:12]}"
    # Inside a Langfuse experiment, inherit the active trace; otherwise use a
    # deterministic id so retries and the evaluation script converge on one trace.
    active_trace_id = lf.current_trace_id()
    trace_id = active_trace_id or lf.trace_id_for(resolved_run_id)
    with lf.observation(
        "training_agent_run",
        as_type="agent",
        trace_id=None if active_trace_id else trace_id,
        input={"run_id": resolved_run_id, "request": request.model_dump(mode="json")},
        metadata={
            "run_id": resolved_run_id,
            "thread_id": conversation_memory.resolve_thread_id(request),
            "mode": request.mode,
            "planner_strategy": request.planner_strategy,
            "evaluation_protocol": request.evaluation_protocol,
        },
        version=current_agent_version().context_builder_version,
    ) as span:
        run = _run_training_agent_impl(
            request, submitter=submitter, on_event=on_event, run_id=resolved_run_id
        )
        if span is not None:
            span.update(output={
                "status": run.status,
                "experiment_id": run.experiment_id,
                "job_id": run.job_id,
                "tool_calls": len(run.tool_calls),
                "error": run.error,
            })
            lf.score(trace_id=trace_id, name="agent_run_succeeded", value=run.status != "failed")
            lf.score(
                trace_id=trace_id,
                name="tool_call_failures",
                value=float(sum(1 for call in run.tool_calls if call.outcome == "failed")),
            )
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


# 【中文】Campaign（多轮自主实验）的预算停止判据。
# 三重闸门，任一触达即停：
#   1) 轮次预算：round_index >= max_rounds
#   2) epoch 预算：已消耗 epochs 累计 >= max_total_epochs
#   3) 外部停止信号：CampaignState.status == "stopped"（人工介入）
# 注意 consumed 的口径：running / evaluating / succeeded / 已提交 job 的
# planned / **失败但有指标的 failed** 都算已消耗。
# 最后一条容易漏——失败但已跑出指标的轮次同样烧了 GPU 时间，
# 不计数的话预算会被"失败重试"悄悄突破。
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


# 【中文】Campaign 推进：评估本轮 → 决策 keep/reject → 幂等启动下一轮。
# 两个可靠性设计值得记：
#   1) **文件锁 + 300 秒超时**：真实 Holdout 评估可能跑好几分钟。若 Celery
#      重复投递同一条推进任务，后到者必须等第一个持有者跑完再走幂等快路径，
#      而不是 10 秒后抢锁失败报错——后者会污染任务可靠性指标，
#      也会让运维误以为系统不稳定。
#   2) **幂等**：推进完成后复用同一个 run_id 启动下一轮，重复投递不会产生
#      两条并行实验（否则同一张卡上会同时跑两个训练）。
def advance_training_campaign(
    run_id: str,
    *,
    evaluator: Callable[..., Any] = evaluate_weights_on_holdout,
    launcher: Callable[[TrainingAgentRequest], TrainingAgentRun] | None = None,
) -> TrainingAgentRun:
    """Evaluate one terminal job on locked holdout and idempotently launch the next round."""
    lock_path = experiment_store.root() / f".campaign-{run_id}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # Development evaluation can legitimately take several minutes on a real
    # holdout. Duplicate/redelivered control tasks must wait for the first
    # owner and then take the idempotent fast path, rather than failing after
    # ten seconds and polluting task-reliability evidence.
    with FileLock(str(lock_path), timeout=300):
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
            conversation_memory.record_run_memory(run)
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
            experiment.updated_at = now_iso()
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
                experiment.updated_at = now_iso()
                experiment_store.upsert(experiment)
                run.status = "failed"
                run.error = experiment.stop_reason
                run.tool_calls.append(ToolCallRecord(
                    tool="evaluate_locked_holdout",
                    outcome="failed",
                    summary=experiment.stop_reason,
                ))
                run.updated_at = now_iso()
                training_agent_run_store.upsert(run)
                conversation_memory.record_run_memory(run)
                return run

        has_final_review = any(
            call.tool == "finalize_experiment_analysis" and call.outcome == "succeeded"
            for call in run.tool_calls
        )
        if not has_final_review:
            if run.request.use_llm_planner:
                run.analysis, review_calls = _review_training_result_safely(
                    job, experiment=experiment, trace_id=lf.trace_id_for(run.run_id)
                )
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
        run.updated_at = now_iso()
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
        conversation_memory.record_run_memory(run)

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
        # The next round belongs to the same user turn. Marking it keeps
        # conversation memory from adding the original objective as a fresh
        # user message (which made one prompt look repeated in chat).
        next_request.continued_from_run_id = run.request.continued_from_run_id or run.run_id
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
        # ``hybrid`` now means LLM hypothesis generation followed by the
        # auditable multi-objective evidence controller.  Pure Optuna remains
        # a separate reference arm for fair benchmarks.
        use_optimizer = experiment.budget.search_strategy == "optuna_tpe"
        try:
            if use_optimizer:
                from backend.app.services.experiments.optimization_controller import (
                    suggest_optuna_campaign_candidate,
                )

                next_request.candidate_hyper_params = suggest_optuna_campaign_candidate(
                    experiment,
                    next_request.constraints,
                    remaining_epochs=remaining_epochs,
                )
                next_request.use_llm_planner = False
                next_request.planner_strategy = "optuna_tpe"
            elif run.request.planner_strategy == "fixed":
                next_request.candidate_hyper_params = run.plan.hyper_params.model_copy(deep=True)
                next_request.use_llm_planner = False
                next_request.planner_strategy = "fixed"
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
            experiment.updated_at = now_iso()
            training_agent_run_store.upsert(run)
            experiment_store.upsert(experiment)
            return run
        selected_strategy = (
            "optuna_tpe" if use_optimizer
            else "fixed" if next_request.planner_strategy == "fixed"
            else "llm+evidence_controller"
        )
        run.tool_calls.append(_record(
            "select_next_experiment_strategy",
            {
                "campaign_id": experiment.campaign_id,
                "round_index": next_round_index,
                "search_strategy": experiment.budget.search_strategy,
            },
            f"selected {selected_strategy} for round {next_round_index}",
            result={
                "strategy": selected_strategy,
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
        conversation_memory.record_run_memory(run)
        experiment.updated_at = now_iso()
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
    experiment.updated_at = now_iso()
    run.status = "submitted"
    run.error = None
    run.updated_at = now_iso()
    run.tool_calls.append(_record(
        "retry_development_evaluation",
        {"experiment_id": experiment.experiment_id, "job_id": job.job_id},
        "reusing the existing weights artifact; YOLO training will not be repeated",
        result={"previous_error": previous_error, "retry_count": evidence["holdout_evaluation_retry_count"]},
    ))
    experiment_store.upsert(experiment)
    training_agent_run_store.upsert(run)
    conversation_memory.record_run_memory(run)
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
        conversation_memory.record_run_memory(run)
        raise RuntimeError(message) from exc
    return run


def refresh_training_agent_run(run_id: str) -> TrainingAgentRun:
    run = training_agent_run_store.get(run_id)
    if run is None:
        raise ValueError(f"training agent run not found: {run_id}")
    if run.status in {"planning", "executing"} and not run.job_id:
        stale_status = run.status
        try:
            reference = run.updated_at if stale_status == "executing" else run.created_at
            created_at = datetime.fromisoformat(reference)
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=UTC)
            planning_age = (now_beijing() - created_at).total_seconds()
        except ValueError:
            planning_age = 0
        if planning_age > 15 * 60:
            run.status = "failed"
            run.error = (
                "planning was interrupted before a training plan was persisted"
                if stale_status == "planning"
                else "execute phase was interrupted before a training job was persisted"
            )
            run.updated_at = now_iso()
            run.tool_calls.append(ToolCallRecord(
                tool="training_agent",
                outcome="failed",
                summary=run.error,
                result={"error": run.error, "reconciled": True},
            ))
            training_agent_run_store.upsert(run)
            conversation_memory.record_run_memory(run)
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
                experiment.updated_at = now_iso()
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
                        trace_id=lf.trace_id_for(run.run_id),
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
            run.analysis, review_calls = _review_training_result_safely(
                job, trace_id=lf.trace_id_for(run.run_id)
            )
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
                run.updated_at = now_iso()
                training_agent_run_store.upsert(run)
                conversation_memory.record_run_memory(run)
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
                        experiment.updated_at = now_iso()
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
                        experiment.updated_at = now_iso()
                        experiment_store.upsert(experiment)
                        run.updated_at = now_iso()
                        training_agent_run_store.upsert(run)
                        conversation_memory.record_run_memory(run)
                        return run
                run.status = "submitted"
                run.error = None
                run.analysis = analyze_training_job(job)
                run.analysis.status = "evaluating"
                run.analysis.headline = (
                    "训练已成功，正在等待开发验证集评估。"
                    if experiment.evaluation_protocol == "separated_v2"
                    else "训练已成功，正在等待锁定的独立验证集评估。"
                )
                run.updated_at = now_iso()
                training_agent_run_store.upsert(run)
                conversation_memory.record_run_memory(run)
                return run
        if job.status == "succeeded":
            run.status = "completed"
            run.error = None
        elif job.status in {"failed", "cancelled"}:
            run.status = "failed"
            # A job that failed while running never passed through the
            # execute/campaign failure branches; surface its message on the
            # run instead of showing a failed status without a reason.
            run.error = job.error_message or job.error or run.error or "training job did not complete"
        else:
            # A previously failed run whose training job was resumed is active
            # again; the old failure message must not stay on the run header.
            run.status = "submitted"
            run.error = None
        if run.analysis is None:
            run.analysis = analyze_training_job(job)
        if previous_status != run.analysis.status or previous_headline != run.analysis.headline:
            run.tool_calls.append(_record("analyze_training_result", {"job_id": job.job_id}, run.analysis.headline))
    run.updated_at = now_iso()
    training_agent_run_store.upsert(run)
    conversation_memory.record_run_memory(run)
    return run
