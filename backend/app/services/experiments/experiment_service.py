"""Experiment memory, comparison, and bounded iteration policy."""

# ─────────────────────────────────────────────────────────────────────────────
# 【模块定位】实验记忆、基线对比与"有界迭代"策略。
#
# 【三件事】
#   1) 实验记忆：把每次实验的超参、指标、失败原因沉淀下来，
#      供后续决策参考（失败原因会被归类，同类失败不再重复踩）。
#   2) 基线对比：best_baseline 找出同数据集血统下的历史最优，作为对比锚点。
#   3) 有界迭代策略：validate_experiment_policy 决定"这一轮能不能跑"，
#      是 Campaign 无限循环前的闸门。
#
# 【评估协议：separated_v2】
#   三种角色严格分离：
#     training            —— 只允许训练
#     evaluation_role='development' —— 锁定开发验证集，用于调参期的模型选择
#     evaluation_role='release' + blind=True —— 盲测发布集，只在最后评一次
#   代码层保证：训练数据集与锁定 Holdout 必须是不同 DatasetVersion
#   （唯一例外是 autolabel_snapshot 内部显式冻结且不相交的 holdout split）。
#
# 【并发】_EXPERIMENT_RESERVATION_LOCK 是可重入锁，
#   保护"预算预留"这类读-改-写序列，防止并发下预算被超卖。
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import hashlib
import json
import math
import threading
import uuid
from datetime import datetime

from filelock import FileLock

from backend.app.core.time import now_iso
from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.models.experiment import (
    CampaignState,
    ExperimentMemorySnapshot,
    ExperimentRecord,
    FailureReasonMemory,
    ParameterEffectMemory,
)
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.models.training_agent import TrainingAgentRequest
from backend.app.services.datasets.leakage import check_dataset_leakage
from backend.app.stores import (
    campaign_state_store,
    dataset_version_store,
    experiment_store,
    training_agent_run_store,
    training_job_store,
)

TUNABLE_FIELDS = ("base_weights", "epochs", "imgsz", "batch", "lr0", "patience", "device")
_EXPERIMENT_RESERVATION_LOCK = threading.RLock()


def _at_or_before(value: str, cutoff: str | None) -> bool:
    if cutoff is None:
        return True
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")) <= datetime.fromisoformat(
            cutoff.replace("Z", "+00:00")
        )
    except (TypeError, ValueError):
        # Legacy records may contain non-standard timestamps. Retain a stable
        # fallback without letting one malformed audit record break planning.
        return value <= cutoff


def dataset_lineage_root(dataset: DatasetVersion) -> str:
    current = dataset
    path: list[str] = []
    positions: dict[str, int] = {}
    while True:
        if current.dataset_id in positions:
            # Corrupt legacy lineage cycles must still map every member to one
            # stable bucket; otherwise A->B->A yields a different root
            # depending on which version the planner starts from.
            return min(path[positions[current.dataset_id]:])
        positions[current.dataset_id] = len(path)
        path.append(current.dataset_id)
        if not current.parent_dataset_id:
            return current.dataset_id
        parent = dataset_version_store.get(current.parent_dataset_id)
        if parent is None:
            return current.dataset_id
        current = parent


def changed_hyperparameter_fields(base: TrainingHyperParams, candidate: TrainingHyperParams) -> list[str]:
    changed = [field for field in TUNABLE_FIELDS if getattr(base, field) != getattr(candidate, field)]
    base_extra = base.extra or {}
    candidate_extra = candidate.extra or {}
    changed_extra_keys = {
        key for key in set(base_extra) | set(candidate_extra)
        if base_extra.get(key) != candidate_extra.get(key)
    }
    direct_groups = ("optimizer", "weight_decay", "warmup_epochs", "freeze")
    changed.extend(group for group in direct_groups if group in changed_extra_keys)
    augmentation_keys = {"mosaic", "mixup", "scale", "close_mosaic"}
    if changed_extra_keys & augmentation_keys:
        changed.append("augmentation_profile")
    known_extra_keys = set(direct_groups) | augmentation_keys
    if changed_extra_keys - known_extra_keys:
        changed.append("extra")
    return changed


# 【中文】挑历史最优基线。四个过滤条件都有明确理由：
#   1) status == succeeded           —— 失败实验没有可信指标
#   2) metric 存在且有限             —— 排除 None / NaN / inf
#   3) decision != "reject"          —— 被门禁否掉的不能当基线
#   4) evidence.metric_source 一致   —— **最关键的一条**：
#      锁定 Holdout 上的分数和训练期 val 分数不是一个口径，混着比就是自欺欺人。
#      （训练 val 通常偏乐观，因为 early stopping 就是在它上面选的）
#   created_before 用于冻结历史截止时间——Benchmark 公平性依赖它：
#   Agent 不能看到"比赛开始之后"才产生的实验结果。
def best_baseline(
    task: str,
    lineage_root: str,
    metric: str = "map50_95",
    *,
    metric_source: str = "locked_holdout",
    evaluation_dataset_id: str | None = None,
    created_before: str | None = None,
) -> ExperimentRecord | None:
    eligible = [
        item for item in experiment_store.by_task_and_lineage(task, lineage_root)
        if item.status == "succeeded"
        and metric in item.metrics
        and math.isfinite(float(item.metrics[metric]))
        and item.decision != "reject"
        and item.evidence.get("metric_source") == metric_source
        and (
            evaluation_dataset_id is None
            or (item.development_dataset_id or item.holdout_dataset_id) == evaluation_dataset_id
        )
        and _at_or_before(item.created_at, created_before)
    ]
    return max(eligible, key=lambda item: item.metrics[metric], default=None)


# 【中文】失败原因归类：把 stop_reason 文本归到有限几类
# （infrastructure / evaluation / policy / training_runtime / optimization_no_gain）。
# 为什么值得做：LLM 和历史检索都吃不了几十种自由文本的失败原因。
# 归成类之后，"连续 3 次都是 OOM"这种规律才浮得出来，
# Agent 才能学会"别再加大 batch"，而不是每次都从头试错。
# 注意匹配用的是关键词 token 而非精确匹配——失败信息来自不同层，
# 措辞不统一，硬匹配会导致大量 unknown。
def _failure_category(item: ExperimentRecord) -> str | None:
    reason = (item.stop_reason or "").lower()
    if item.status == "rejected" or item.decision == "reject":
        return "optimization_no_gain"
    if not reason and item.status != "failed":
        return None
    if any(token in reason for token in ("queue", "redis", "celery", "worker", "unavailable", "reconnect", "interrupted")):
        return "infrastructure"
    if any(token in reason for token in ("holdout", "evaluator", "evaluation", "reviewer", "metric")):
        return "evaluation"
    if any(token in reason for token in ("budget", "policy", "invalid", "constraint", "locked")):
        return "policy"
    if any(token in reason for token in ("cuda", "oom", "memory", "epoch", "training", "trainer", "yolo")):
        return "training_runtime"
    return "unknown" if item.status == "failed" or reason else None


# 【中文】构造喂给 LLM 的实验记忆快照。
# 两个"bounded"（有界）设计，都是为了控制 prompt 体积和小模型注意力：
#   1) limit 限制条数（默认 10）
#   2) **只取 exact task + data-lineage 匹配**的历史
# 第 2 条不只是性能考虑，更是正确性考虑：
# 不同数据集血统上的分数没有可比性，拿 A 数据集的经验指导 B 数据集的调参
# 会产生误导。宁可记忆少一点，也不能脏一点。
def experiment_memory_snapshot(
    task: str,
    lineage_root: str,
    metric: str = "map50_95",
    limit: int = 10,
    created_before: str | None = None,
    metric_source: str = "locked_holdout",
    evaluation_dataset_id: str | None = None,
) -> ExperimentMemorySnapshot:
    """Build bounded memory from exact task/data-lineage matches only."""
    history = [
        item for item in experiment_store.by_task_and_lineage(task, lineage_root)
        if _at_or_before(item.created_at, created_before)
    ]
    baseline = best_baseline(
        task,
        lineage_root,
        metric,
        metric_source=metric_source,
        evaluation_dataset_id=evaluation_dataset_id,
        created_before=created_before,
    )
    comparable_history = [
        item for item in history
        if item.status == "succeeded"
        and metric in item.metrics
        and math.isfinite(float(item.metrics[metric]))
        and item.evidence.get("metric_source") == metric_source
        and (
            evaluation_dataset_id is None
            or (item.development_dataset_id or item.holdout_dataset_id) == evaluation_dataset_id
        )
        and item.holdout_locked
    ]
    effects: dict[str, dict] = {}
    for item in history:
        delta = item.metric_deltas.get(metric)
        comparable = bool(
            delta is not None
            and item.evidence.get("metric_source") == metric_source
            and (
                evaluation_dataset_id is None
                or (item.development_dataset_id or item.holdout_dataset_id) == evaluation_dataset_id
            )
            and item.holdout_locked
        )
        for field in item.changed_fields:
            entry = effects.setdefault(field, {
                "trials": 0, "comparable_trials": 0, "improved_trials": 0,
                "confounded_trials": 0, "deltas": [], "last_experiment_id": None,
            })
            entry["trials"] += 1
            entry["confounded_trials"] += int(len(item.changed_fields) > 1)
            entry["last_experiment_id"] = item.experiment_id
            # A delta from a multi-group change cannot identify the effect of
            # any individual parameter.  Keep it in the audit counters but do
            # not feed it back as causal optimization evidence.
            if comparable and len(item.changed_fields) == 1:
                entry["comparable_trials"] += 1
                entry["improved_trials"] += int(item.improved is True)
                entry["deltas"].append(delta)

    failures: dict[str, list[str]] = {}
    for item in history:
        category = _failure_category(item)
        if category:
            failures.setdefault(category, []).append(item.stop_reason or f"experiment status={item.status}")

    configuration_groups: dict[str, dict] = {}
    for item in comparable_history:
        hyper_params = item.hyper_params.model_dump(mode="json")
        # Training seed measures repeatability; it must not split an otherwise
        # identical configuration into separate evidence groups. Device is a
        # runtime placement choice and is treated the same way.
        signature_params = {
            key: value for key, value in hyper_params.items()
            if key not in {"seed", "device"}
        }
        signature = json.dumps(signature_params, ensure_ascii=False, sort_keys=True)
        group = configuration_groups.setdefault(signature, {
            "hyper_params": signature_params,
            "metrics": [],
            "gpu_hours": [],
            "experiment_ids": [],
            "seeds": [],
            "planner_strategies": [],
        })
        group["metrics"].append(float(item.metrics[metric]))
        group["experiment_ids"].append(item.experiment_id)
        group["seeds"].append(item.hyper_params.seed)
        run = training_agent_run_store.get(item.run_id)
        planner_strategy = item.evidence.get("planner_strategy") or (
            run.request.planner_strategy if run is not None else None
        )
        if planner_strategy:
            group["planner_strategies"].append(planner_strategy)
        job = training_job_store.get(item.job_id) if item.job_id else None
        if job is not None and job.elapsed_ms > 0:
            group["gpu_hours"].append(job.elapsed_ms / 3_600_000)

    top_configurations: list[dict] = []
    for group in configuration_groups.values():
        values = group["metrics"]
        observations = len(values)
        mean_metric = sum(values) / observations
        variance = sum((value - mean_metric) ** 2 for value in values) / observations
        std_metric = math.sqrt(variance)
        # A lower-confidence score prevents one noisy run from looking as
        # trustworthy as a replicated configuration while keeping the raw
        # mean and best values visible to the LLM and audit UI.
        confidence_penalty = max(std_metric, 0.02) / math.sqrt(observations)
        confidence_adjusted_metric = mean_metric - confidence_penalty
        mean_gpu_hours = (
            sum(group["gpu_hours"]) / len(group["gpu_hours"])
            if group["gpu_hours"] else None
        )
        top_configurations.append({
            "hyper_params": group["hyper_params"],
            "observations": observations,
            "mean_metric": round(mean_metric, 8),
            "std_metric": round(std_metric, 8),
            "best_metric": round(max(values), 8),
            "worst_metric": round(min(values), 8),
            "confidence_adjusted_metric": round(confidence_adjusted_metric, 8),
            "uncertainty_penalty": round(confidence_penalty, 8),
            "mean_gpu_hours": round(mean_gpu_hours, 8) if mean_gpu_hours is not None else None,
            "metric_per_gpu_hour": (
                round(mean_metric / mean_gpu_hours, 8)
                if mean_gpu_hours is not None and mean_gpu_hours > 0 else None
            ),
            "experiment_ids": group["experiment_ids"],
            "seeds": sorted(set(group["seeds"])),
            "planner_strategies": sorted(set(group["planner_strategies"])),
        })
    top_configurations.sort(
        key=lambda item: (item["confidence_adjusted_metric"], item["mean_metric"], item["observations"]),
        reverse=True,
    )

    def experiment_summary(item: ExperimentRecord) -> dict:
        job = training_job_store.get(item.job_id) if item.job_id else None
        run = training_agent_run_store.get(item.run_id)
        return {
            "experiment_id": item.experiment_id,
            "campaign_id": item.campaign_id,
            "round_index": item.round_index,
            "status": item.status,
            "decision": item.decision,
            "hypothesis": item.hypothesis,
            "changed_fields": item.changed_fields,
            "hyper_params": item.hyper_params.model_dump(mode="json"),
            "metrics": item.metrics,
            "metric_delta": item.metric_deltas.get(metric),
            "metric_source": item.evidence.get("metric_source", "legacy_or_training_validation"),
            "planner_strategy": item.evidence.get("planner_strategy") or (
                run.request.planner_strategy if run is not None else None
            ),
            "benchmark_id": item.evidence.get("benchmark_id") or (
                run.request.benchmark_id if run is not None else None
            ),
            "elapsed_ms": job.elapsed_ms if job is not None else None,
            "stop_reason": item.stop_reason,
        }

    return ExperimentMemorySnapshot(
        task=task,
        dataset_lineage_root=lineage_root,
        primary_metric=metric,
        total_experiments=len(history),
        successful_experiments=sum(item.status == "succeeded" for item in history),
        failed_experiments=sum(item.status == "failed" for item in history),
        comparable_experiments=len(comparable_history),
        excluded_experiments=len(history) - len(comparable_history),
        best_baseline_experiment_id=baseline.experiment_id if baseline else None,
        parameter_effects=[
            ParameterEffectMemory(
                parameter=field,
                trials=value["trials"],
                comparable_trials=value["comparable_trials"],
                improved_trials=value["improved_trials"],
                confounded_trials=value["confounded_trials"],
                average_metric_delta=(round(sum(value["deltas"]) / len(value["deltas"]), 8) if value["deltas"] else None),
                best_metric_delta=max(value["deltas"], default=None),
                worst_metric_delta=min(value["deltas"], default=None),
                last_experiment_id=value["last_experiment_id"],
            )
            for field, value in sorted(effects.items())
        ],
        failure_reasons=[
            FailureReasonMemory(category=category, count=len(reasons), examples=list(dict.fromkeys(reasons))[-3:])
            for category, reasons in sorted(failures.items())
        ],
        top_configurations=top_configurations[:limit],
        # Only evaluation-compatible trials are exposed as planning evidence.
        # Incompatible legacy trials still contribute to aggregate audit counts
        # and failure memory, but can no longer steer a new protocol's planner.
        experiments=[experiment_summary(item) for item in comparable_history[-limit:]],
    )


def history_snapshot(
    task: str,
    lineage_root: str,
    metric: str = "map50_95",
    limit: int = 10,
    created_before: str | None = None,
    metric_source: str = "locked_holdout",
    evaluation_dataset_id: str | None = None,
) -> dict:
    """Compatibility API returning the structured memory as JSON."""
    return experiment_memory_snapshot(
        task,
        lineage_root,
        metric,
        limit,
        created_before=created_before,
        metric_source=metric_source,
        evaluation_dataset_id=evaluation_dataset_id,
    ).model_dump(mode="json")


def _consumes_experiment_budget(item: ExperimentRecord) -> bool:
    """Count active reservations and actual optimization attempts.

    A newly persisted ``planned`` record is a reservation.  Excluding it opens
    a race where two API requests for the same campaign both reserve the same
    round before either one attaches its training job.  Submission failures are
    changed to ``rejected`` by the agent and then release the reservation.
    """
    if item.status in {"running", "evaluating", "succeeded"}:
        return True
    if item.status == "planned":
        return True
    if item.status == "failed":
        if item.metrics:
            return True
        # Queue/broker failures did not start a paid experiment and may be
        # retried. Runtime/evaluation failures with an attached job consumed a
        # real round even when no final metric was produced.
        return bool(item.job_id) and _failure_category(item) != "infrastructure"
    return False


# 【中文】本轮实验的"准入闸门"，也是防泄漏最集中的地方。
# 五道检查（任一不过就不允许跑这一轮）：
#   1) 训练集与锁定 Holdout 必须是不同的 DatasetVersion
#      （例外：autolabel_snapshot 内部显式冻结且不相交的 split）
#   2) Holdout 的 task 必须与请求一致
#   3) Holdout 必须已锁定（is_holdout_locked），否则数据集随时可变，
#      两次评估的分数根本不可比
#   4) separated 模式下对"训练集 vs 发布集、训练集 vs 开发集、开发集 vs 发布集"
#      做内容哈希级泄漏检查，blocking 即拒绝
#   5) 预算校验（由调用方配合 _EXPERIMENT_RESERVATION_LOCK 保证原子）
# 为什么"锁定"这么重要：未锁定的验证集一旦被后续标注更新，
# 历史实验的分数就全部失去可比性，整个实验记忆变成垃圾数据。
def validate_experiment_policy(
    request: TrainingAgentRequest,
    dataset: DatasetVersion,
    candidate: TrainingHyperParams,
) -> tuple[DatasetVersion, ExperimentRecord | None, list[str], int]:
    separated = _uses_separated_evaluation(request)
    holdout = resolve_development_dataset(request, dataset) if separated else resolve_locked_holdout(request, dataset)
    release_holdout = resolve_release_holdout(request, dataset) if separated else holdout
    if not separated and holdout.dataset_id == dataset.dataset_id and not (
        dataset.source_type == "autolabel_snapshot"
        and bool(dataset.split.holdout_sample_ids)
    ):
        raise ValueError(
            "training dataset and locked holdout must be separate, unless an internal snapshot "
            "contains an explicitly frozen and disjoint holdout split"
        )
    if holdout.task != request.task:
        raise ValueError("holdout dataset task does not match the training task")
    if not holdout.is_holdout_locked:
        if not (separated and holdout.dataset_id == dataset.dataset_id):
            raise ValueError("execute mode requires an immutable evaluation dataset")
    if separated:
        leakage_reports = _separated_leakage_reports(dataset, holdout, release_holdout)
        blocked = next((report for report in leakage_reports if report.blocking), None)
        if blocked:
            raise ValueError(
                "separated evaluation leakage check did not pass: "
                f"report={blocked.report_id}, status={blocked.status}, "
                f"id_overlap={len(blocked.overlapping_sample_ids)}, "
                f"content_overlap={len(blocked.overlapping_content_hashes)}"
            )

    lineage = dataset_lineage_root(dataset)
    history = experiment_store.by_task_and_lineage(request.task, lineage)
    baseline = None
    if request.baseline_experiment_id:
        baseline = experiment_store.get(request.baseline_experiment_id)
        if baseline is None:
            raise ValueError(f"baseline experiment not found: {request.baseline_experiment_id}")
        if baseline.task != request.task or baseline.dataset_lineage_root != lineage:
            raise ValueError("baseline experiment does not match the requested task and dataset lineage")
        if baseline.status != "succeeded" or baseline.decision == "reject":
            raise ValueError("baseline experiment must be a succeeded, retained experiment")
        if request.experiment_budget.primary_metric not in baseline.metrics:
            raise ValueError(
                "baseline experiment does not contain the campaign primary metric: "
                f"{request.experiment_budget.primary_metric}"
            )
        expected_source = "development_validation" if separated else "locked_holdout"
        if baseline.evidence.get("metric_source") != expected_source:
            raise ValueError(f"baseline experiment is not based on {expected_source} metrics")
        if (baseline.development_dataset_id or baseline.holdout_dataset_id) != holdout.dataset_id:
            raise ValueError("baseline experiment used a different development evaluation dataset")
    else:
        baseline = best_baseline(
            request.task,
            lineage,
            request.experiment_budget.primary_metric,
            metric_source="development_validation" if separated else "locked_holdout",
            evaluation_dataset_id=holdout.dataset_id if separated else None,
            created_before=request.history_cutoff_at,
        )

    campaign_history = [item for item in history if item.campaign_id == request.campaign_id]
    if campaign_history and request.campaign_id != "legacy":
        canonical_budget = min(campaign_history, key=lambda item: item.round_index).budget
        if request.experiment_budget != canonical_budget:
            raise ValueError(
                "campaign experiment budget is immutable after the first round; "
                "start a new campaign to use different limits"
            )
    persisted_state = campaign_state_store.get(request.campaign_id)
    if persisted_state is not None and persisted_state.status in {"stopped", "completed", "failed"}:
        raise ValueError(
            f"campaign is terminal: status={persisted_state.status}; "
            f"reason={persisted_state.stop_reason or 'controller closed the campaign'}"
        )
    budget_history = [item for item in campaign_history if _consumes_experiment_budget(item)]
    rounds = len(budget_history)
    total_epochs = sum(item.hyper_params.epochs for item in budget_history)
    if rounds >= request.experiment_budget.max_rounds:
        raise ValueError(f"experiment budget exhausted: rounds={rounds}/{request.experiment_budget.max_rounds}")
    if total_epochs + candidate.epochs > request.experiment_budget.max_total_epochs:
        raise ValueError(
            f"experiment epoch budget exceeded: {total_epochs}+{candidate.epochs}>{request.experiment_budget.max_total_epochs}"
        )
    active = next(
        (item for item in campaign_history if item.status in {"planned", "running", "evaluating"}),
        None,
    )
    if active is not None:
        raise ValueError(
            "campaign already has an active experiment; wait for the previous round to finish: "
            f"experiment_id={active.experiment_id}, status={active.status}"
        )
    changed = changed_hyperparameter_fields(baseline.hyper_params, candidate) if baseline else []
    next_round_index = max((item.round_index for item in campaign_history), default=0) + 1
    return holdout, baseline, changed, next_round_index


def _separated_leakage_reports(
    dataset: DatasetVersion,
    holdout: DatasetVersion,
    release_holdout: DatasetVersion,
) -> list:
    """separated_v2 的三对互斥检查，准入校验与实验落库共用同一份结果。"""
    reports = [check_dataset_leakage(dataset, release_holdout, content_hash=True)]
    if holdout.dataset_id != dataset.dataset_id:
        reports.append(check_dataset_leakage(dataset, holdout, content_hash=True))
        reports.append(check_dataset_leakage(holdout, release_holdout, content_hash=True))
    return reports


def _uses_separated_evaluation(request: TrainingAgentRequest) -> bool:
    if request.evaluation_protocol == "separated_v2":
        return True
    if request.evaluation_protocol == "legacy_locked_holdout":
        return False
    return bool(request.development_dataset_id or request.release_holdout_dataset_id)


def resolve_development_dataset(
    request: TrainingAgentRequest, dataset: DatasetVersion
) -> DatasetVersion:
    if request.development_dataset_id:
        development = dataset_version_store.get(request.development_dataset_id)
        if development is None:
            raise ValueError(f"development dataset not found: {request.development_dataset_id}")
        if development.task != request.task:
            raise ValueError("development dataset task does not match the training task")
        if development.dataset_id == dataset.dataset_id and (
            development.data_yaml_path or development.split.val_sample_ids
        ):
            return development
        if development.evaluation_role != "development" or not development.is_holdout_locked:
            raise ValueError("development dataset must be a locked evaluation_role='development' version")
        return development
    # A versioned training dataset's validation split is the default tuning
    # surface. It is never accepted as the blind release holdout.
    if dataset.data_yaml_path or dataset.split.val_sample_ids:
        return dataset
    candidates = [
        item for item in dataset_version_store.list()
        if item.task == request.task
        and item.evaluation_role == "development"
        and item.is_holdout_locked
    ]
    if candidates:
        return max(candidates, key=lambda item: item.created_at)
    raise ValueError("separated evaluation requires a development dataset or a training validation split")


def resolve_release_holdout(
    request: TrainingAgentRequest, dataset: DatasetVersion
) -> DatasetVersion:
    requested_id = request.release_holdout_dataset_id
    if requested_id:
        release = dataset_version_store.get(requested_id)
        if release is None:
            raise ValueError(f"release holdout dataset not found: {requested_id}")
        candidates = [release]
    else:
        candidates = [
            item for item in dataset_version_store.list()
            if item.task == request.task
            and item.evaluation_role == "release"
            and item.is_holdout_locked
            and item.blind
        ]
    if not candidates:
        raise ValueError(
            "separated evaluation requires a blind release holdout; register a locked "
            "DatasetVersion with evaluation_role='release' and blind=true"
        )
    release = max(candidates, key=lambda item: item.created_at)
    if release.task != request.task:
        raise ValueError("release holdout task does not match the training task")
    if release.evaluation_role != "release" or not release.is_holdout_locked or not release.blind:
        raise ValueError("release holdout must be locked, blind, and evaluation_role='release'")
    if release.dataset_id == dataset.dataset_id:
        raise ValueError("release holdout must be separate from training data")
    return release


def resolve_locked_holdout(request: TrainingAgentRequest, dataset: DatasetVersion) -> DatasetVersion:
    """Resolve an immutable holdout without forcing users to memorize an ID."""
    if request.holdout_dataset_id:
        explicit = dataset_version_store.get(request.holdout_dataset_id)
        if explicit is None:
            raise ValueError(f"holdout dataset not found: {request.holdout_dataset_id}")
        if explicit.task != request.task:
            raise ValueError("holdout dataset task does not match the training task")
        if not explicit.is_holdout_locked:
            raise ValueError(
                f"holdout dataset '{explicit.dataset_id}' is not locked; create or select a DatasetVersion "
                "with is_holdout_locked=true before execute mode"
            )
        return explicit
    lineage = dataset_lineage_root(dataset)
    candidates = [
        item for item in dataset_version_store.list()
        if item.task == request.task
        and item.is_holdout_locked
        and item.dataset_id != dataset.dataset_id
    ]
    related = [item for item in candidates if dataset_lineage_root(item) == lineage]
    pool = related or candidates
    if pool:
        return max(pool, key=lambda item: (len(item.split.holdout_sample_ids), len(item.split.val_sample_ids), item.created_at))
    frozen_ids = list(dict.fromkeys(dataset.split.holdout_sample_ids or dataset.split.val_sample_ids))
    if frozen_ids:
        fingerprint = hashlib.sha1("\n".join(sorted(frozen_ids)).encode("utf-8")).hexdigest()[:10]
        snapshot_id = f"holdout_{dataset.dataset_id}_{fingerprint}"
        existing = dataset_version_store.get(snapshot_id)
        if existing is not None:
            return existing
        snapshot = DatasetVersion(
            dataset_id=snapshot_id,
            task=dataset.task,
            source_type=dataset.source_type,
            purpose="holdout",
            source_uri=dataset.source_uri,
            data_yaml_path=dataset.data_yaml_path,
            parent_dataset_id=dataset.dataset_id,
            sample_count=len(frozen_ids),
            manifest_hash=fingerprint,
            classes=list(dataset.classes),
            split=DatasetSplit(holdout_sample_ids=frozen_ids),
            is_holdout_locked=True,
            notes=f"Automatically frozen holdout snapshot from {dataset.dataset_id}",
        )
        return dataset_version_store.upsert(snapshot)
    raise ValueError(
        f"no locked holdout is available for task '{request.task}'. "
        "The selected dataset has no holdout or validation samples to freeze. "
        "Create a DatasetVersion with validation samples, or choose a locked Holdout in the UI."
    )


def create_experiment(
    run_id: str,
    request: TrainingAgentRequest,
    dataset: DatasetVersion,
    hyper_params: TrainingHyperParams,
    hypothesis: str,
) -> ExperimentRecord:
    lock_path = experiment_store.root() / ".experiment-budget.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _EXPERIMENT_RESERVATION_LOCK, FileLock(str(lock_path), timeout=10):
        holdout, baseline, changed, round_index = validate_experiment_policy(request, dataset, hyper_params)
        separated = _uses_separated_evaluation(request)
        release_holdout = resolve_release_holdout(request, dataset) if separated else holdout
        leakage_reports = _separated_leakage_reports(dataset, holdout, release_holdout) if separated else []
        record = ExperimentRecord(
            experiment_id=f"exp_{uuid.uuid4().hex[:12]}",
            run_id=run_id,
            campaign_id=request.campaign_id,
            task=request.task,
            dataset_id=dataset.dataset_id,
            dataset_lineage_root=dataset_lineage_root(dataset),
            holdout_dataset_id=holdout.dataset_id,
            holdout_locked=holdout.is_holdout_locked or holdout.dataset_id == dataset.dataset_id,
            development_dataset_id=holdout.dataset_id if separated else None,
            release_holdout_dataset_id=release_holdout.dataset_id if separated else None,
            evaluation_protocol="separated_v2" if separated else "legacy_locked_holdout",
            round_index=round_index,
            baseline_experiment_id=baseline.experiment_id if baseline else None,
            hypothesis=hypothesis,
            changed_fields=changed,
            hyper_params=hyper_params.model_copy(deep=True),
            budget=request.experiment_budget.model_copy(deep=True),
            evidence={
                "baseline_metrics": baseline.metrics if baseline else {},
                "policy": "full-configuration",
                "planner_strategy": request.planner_strategy,
                "benchmark_id": request.benchmark_id,
                "benchmark_trial_id": request.benchmark_trial_id,
                "history_cutoff_at": request.history_cutoff_at,
                "changed_fields": changed,
                "development_dataset_id": holdout.dataset_id if separated else None,
                "release_holdout_dataset_id": release_holdout.dataset_id if separated else None,
                "release_holdout_blind": release_holdout.blind if separated else False,
                "leakage_reports": [item.model_dump(mode="json") for item in leakage_reports],
            },
        )
        saved = experiment_store.upsert(record)
        sync_campaign_state(record.campaign_id)
        return saved


def complete_experiment(
    record: ExperimentRecord,
    job: TrainingJob,
    metrics: dict[str, float],
    *,
    metric_source: str = "training_validation",
    training_metrics: dict[str, float] | None = None,
) -> ExperimentRecord:
    finite_metrics = {
        key: float(value)
        for key, value in metrics.items()
        if math.isfinite(float(value))
    }
    record.job_id = job.job_id
    record.status = "succeeded" if job.status == "succeeded" else "failed"
    record.metrics = finite_metrics
    record.evidence = {
        **record.evidence,
        "metric_source": metric_source,
        "holdout_dataset_id": record.holdout_dataset_id,
        **({"training_metrics": training_metrics} if training_metrics is not None else {}),
        **({"holdout_metrics": finite_metrics} if metric_source == "locked_holdout" else {}),
        **({"development_metrics": finite_metrics} if metric_source == "development_validation" else {}),
    }
    baseline = experiment_store.get(record.baseline_experiment_id) if record.baseline_experiment_id else None
    baseline_source = baseline.evidence.get("metric_source", "training_validation") if baseline else None
    comparable_baseline = bool(
        baseline
        and baseline_source == metric_source
        and (
            metric_source not in {"locked_holdout", "development_validation"}
            or (baseline.development_dataset_id or baseline.holdout_dataset_id)
            == (record.development_dataset_id or record.holdout_dataset_id)
        )
    )
    if job.status != "succeeded":
        record.improved = False
        record.decision = "stop"
        raw_error = job.error_message or job.error
        record.stop_reason = f"训练任务失败：{raw_error}" if raw_error else "训练任务未成功完成"
    elif record.budget.primary_metric not in finite_metrics:
        record.improved = False
        record.decision = "stop"
        record.stop_reason = (
            f"实验结果缺少主指标：{record.budget.primary_metric}"
        )
    elif baseline and comparable_baseline:
        keys = set(finite_metrics) & set(baseline.metrics)
        record.metric_deltas = {
            key: round(finite_metrics[key] - baseline.metrics[key], 8)
            for key in keys
            if math.isfinite(float(baseline.metrics[key]))
        }
        primary = record.budget.primary_metric
        delta = record.metric_deltas.get(primary)
        record.improved = delta is not None and delta >= record.budget.min_improvement
        record.decision = "keep" if record.improved else "reject"
        if not record.improved:
            record.stop_reason = f"{primary} 的提升低于最小要求 {record.budget.min_improvement:.6f}"
    else:
        record.improved = None
        record.decision = "keep" if job.status == "succeeded" else "stop"
        if job.status != "succeeded":
            record.stop_reason = "历史基线实验失败"
        elif baseline and not comparable_baseline:
            record.stop_reason = None
            record.evidence["baseline_comparison_skipped"] = (
                f"指标来源或独立验证集不可比较：baseline_source={baseline_source}"
            )
    record.updated_at = now_iso()
    saved = experiment_store.upsert(record)
    sync_campaign_state(record.campaign_id)
    return saved


def sync_campaign_state(campaign_id: str) -> CampaignState | None:
    experiments = sorted(
        experiment_store.list(lambda item: item.campaign_id == campaign_id),
        key=lambda item: item.round_index,
    )
    if not experiments:
        return None
    first = experiments[0]
    previous = campaign_state_store.get(campaign_id)
    consumed = [item for item in experiments if _consumes_experiment_budget(item)]
    terminal = [item for item in experiments if item.status in {"succeeded", "failed", "rejected"}]
    used_ms = 0
    used_epochs = 0
    for item in consumed:
        job = training_job_store.get(item.job_id) if item.job_id else None
        used_ms += int(job.elapsed_ms if job else 0)
        completed = int((job.progress.get("epoch") if job else 0) or 0)
        used_epochs += (
            min(item.hyper_params.epochs, completed)
            if job is not None and job.status in {"succeeded", "failed", "cancelled"} and completed > 0
            else item.hyper_params.epochs
        )
    comparable = [
        item for item in experiments
        if item.status == "succeeded"
        and first.budget.primary_metric in item.metrics
        and math.isfinite(float(item.metrics[first.budget.primary_metric]))
    ]
    best = max(comparable, key=lambda item: item.metrics[first.budget.primary_metric], default=None)
    has_release_candidate = any(item.decision == "keep" for item in comparable)
    # Campaign search progress is independent from the release baseline gate.
    # A candidate may improve on earlier Campaign rounds while still being
    # correctly rejected against a stronger production baseline.
    no_improvement = 0
    best_seen: float | None = None
    for item in comparable:
        metric = float(item.metrics[first.budget.primary_metric])
        if best_seen is None or metric >= best_seen + first.budget.min_improvement:
            best_seen = metric
            no_improvement = 0
        else:
            no_improvement += 1
    state = CampaignState(
        campaign_id=campaign_id,
        task=first.task,
        dataset_id=first.dataset_id,
        status=previous.status if previous else "active",
        budget=first.budget,
        used_rounds=len(consumed),
        used_epochs=used_epochs,
        used_gpu_hours=round(used_ms / 3_600_000, 6),
        failed_rounds=sum(item.status == "failed" for item in terminal),
        consecutive_no_improvement=no_improvement,
        best_experiment_id=best.experiment_id if best else None,
        best_metric=best.metrics.get(first.budget.primary_metric) if best else None,
        last_experiment_id=experiments[-1].experiment_id,
        created_at=previous.created_at if previous else first.created_at,
        updated_at=now_iso(),
    )
    has_active = any(
        item.status in {"planned", "running", "evaluating"} for item in experiments
    )
    if has_active:
        # Reserving the final budget slot is not the same as completing it.
        # Keep the Campaign active until the terminal result is persisted so a
        # Benchmark cannot enqueue the next search arm prematurely.
        state.status = "active"
        state.next_action = "wait"
        state.stop_reason = None
        return campaign_state_store.upsert(state)
    reasons: list[str] = []
    if state.used_rounds >= state.budget.max_rounds:
        reasons.append(f"实验次数预算已用完：{state.used_rounds}/{state.budget.max_rounds}")
    if state.used_epochs >= state.budget.max_total_epochs:
        reasons.append(f"累计训练轮数预算已用完：{state.used_epochs}/{state.budget.max_total_epochs}")
    if state.used_gpu_hours >= state.budget.max_gpu_hours:
        reasons.append(f"GPU 小时预算已用完：{state.used_gpu_hours:.3f}/{state.budget.max_gpu_hours:.3f}")
    if state.failed_rounds > 0 and state.failed_rounds >= state.budget.max_failed_rounds:
        reasons.append(f"失败实验次数已达上限：{state.failed_rounds}/{state.budget.max_failed_rounds}")
    if state.consecutive_no_improvement >= state.budget.no_improvement_patience:
        reasons.append(
            "连续无提升次数已达上限："
            f"{state.consecutive_no_improvement}/{state.budget.no_improvement_patience}"
        )
    if reasons:
        state.status = "stopped"
        state.next_action = "release_review" if has_release_candidate else "stop"
        state.stop_reason = "; ".join(reasons)
    else:
        state.status = "active"
        state.next_action = "launch"
    return campaign_state_store.upsert(state)
