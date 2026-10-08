"""Auditable, budget-aware candidate selection for autonomous experiments.

The controller intentionally does not let a search library submit arbitrary
YOLO arguments.  It builds legal one-parameter-group candidates from the
versioned decision space, removes configurations already evaluated in the
campaign, and ranks the rest with a small deterministic surrogate.  The
surrogate balances holdout mAP50-95, recall and observed/estimated GPU cost.

``suggest_campaign_candidate`` is kept as the compatibility entry point used
by the training agent.  ``select_campaign_candidate`` exposes the complete
selection evidence for tests, audit storage and future UI/API consumers.
"""

# ─────────────────────────────────────────────────────────────────────────────
# 【模块定位】自主多轮实验（Campaign）的"下一轮试什么"决策器。
#
# 【为什么不直接用 Optuna / 网格搜索】
#   搜索库只会给出"数学上最值得试"的点，它不知道：
#     - 这个参数组合在决策空间里合不合法
#     - 这轮还剩多少 epoch / GPU 小时预算
#     - 哪些配置这轮 Campaign 已经试过了
#   因此这里**不让搜索库直接产出 YOLO 参数**，而是：
#     1) 从版本化决策空间里生成"单参数组变更"的合法候选
#        （一次只改一组，见 _single_changed_group —— 这样指标变化才可归因）
#     2) 剔除本轮已评估过的配置
#     3) 用一个小型确定性代理模型（surrogate）打分排序，
#        权衡：Holdout mAP50-95、Recall、已观测/预估 GPU 成本
#
# 【可审计性是硬要求】
#   select_campaign_candidate 返回**完整选择证据**（为什么选它、
#   其他候选得多少分、排除了谁及原因），而不是只返回一个配置。
#   因为 autonomous experiment 最怕"说不清为什么这么试"。
#
# 【幂等】同样的历史 + 约束 → 同样的结果，且不修改任何实验状态，
#   所以在被重试的 Celery 控制任务里重复调用是安全的。
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.models.experiment import ExperimentRecord
from backend.app.models.training import TrainingHyperParams
from backend.app.models.training_agent import TrainingAgentConstraints
from backend.app.services.agents.training_decision_space import load_training_decision_space
from backend.app.stores import experiment_store, training_job_store

_AUGMENTATION_PROFILES: dict[str, dict[str, float | int]] = {
    "balanced": {"mosaic": 1.0, "mixup": 0.0, "close_mosaic": 10},
    "conservative": {"mosaic": 0.2, "mixup": 0.0, "close_mosaic": 5},
    "small_object": {"mosaic": 1.0, "mixup": 0.1, "scale": 0.7, "close_mosaic": 10},
}
_AUGMENTATION_KEYS = frozenset({"mosaic", "mixup", "scale", "close_mosaic"})
# 【中文】探索先验：给"还没试过的参数组"一点额外加分。
# 数值大小代表我们认为"试这个参数组"的探索价值：
#   base_weights 最高（换模型骨架收益方差最大）
#   patience / training_duration 为 0 —— 这俩只影响训练时长，
#   几乎不影响模型能力，探索它们纯属浪费 GPU。
# 这是典型的 exploration vs exploitation 权衡：
# 纯贪心会一直围着当前最优点打转，加一点先验才能跳出局部最优。
_EXPLORATION_PRIOR = {
    "base_weights": 0.05,
    "imgsz": 0.04,
    "lr0": 0.035,
    "augmentation_profile": 0.03,
    "optimizer": 0.025,
    "warmup_epochs": 0.02,
    "weight_decay": 0.015,
    "freeze": 0.01,
    "batch": 0.005,
    "training_duration": 0.0,
    "patience": 0.0,
}


class CandidateScore(BaseModel):
    """One ranked proposal and the evidence used to score it."""

    rank: int = Field(ge=1)
    changed_group: str
    hyper_params: TrainingHyperParams
    total_score: float
    expected_quality: float
    expected_map50_95: float
    expected_recall: float
    estimated_gpu_hours: float
    cost_score: float
    uncertainty: float
    exploration_bonus: float
    group_effect: float
    nearest_distance: int
    comparable_neighbors: int


class OptimizationSelection(BaseModel):
    """Serializable decision record suitable for persistence in audit evidence."""

    candidate: TrainingHyperParams
    mode: Literal["explore", "exploit"]
    rationale: str
    primary_metric: str
    objective_weights: dict[str, float]
    anchor_experiment_id: str
    comparable_experiment_ids: list[str]
    excluded_experiment_ids: list[str]
    duplicate_candidates_removed: int
    generated_candidates: int
    ranked_candidates: list[CandidateScore]
    cost_forecast_source: Literal["observed_gpu_hours", "complexity_proxy"]
    llm_proposal_considered: bool = False
    llm_proposal_included: bool = False
    llm_proposal_exclusion_reason: str | None = None


def _configuration_signature(params: TrainingHyperParams) -> str:
    payload = params.model_dump(mode="json")
    # Device is placement and seed is replication, not a search configuration.
    payload.pop("device", None)
    payload.pop("seed", None)
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _evaluation_dataset_id(item: ExperimentRecord) -> str:
    return item.development_dataset_id or item.holdout_dataset_id


def _comparable_history(
    experiment: ExperimentRecord,
    history: Iterable[ExperimentRecord],
) -> tuple[list[ExperimentRecord], list[str]]:
    """Keep only observations produced under the current evaluation contract."""
    source = experiment.evidence.get("metric_source")
    evaluation_dataset = _evaluation_dataset_id(experiment)
    primary = experiment.budget.primary_metric
    included: list[ExperimentRecord] = []
    excluded: list[str] = []
    for item in history:
        metric = item.metrics.get(primary)
        compatible = (
            item.task == experiment.task
            and item.dataset_lineage_root == experiment.dataset_lineage_root
            and item.campaign_id == experiment.campaign_id
            and item.status == "succeeded"
            and item.holdout_locked
            and item.evaluation_protocol == experiment.evaluation_protocol
            and _evaluation_dataset_id(item) == evaluation_dataset
            and item.evidence.get("metric_source") == source
            and metric is not None
            and math.isfinite(float(metric))
        )
        if compatible:
            included.append(item)
        else:
            excluded.append(item.experiment_id)
    return sorted(included, key=lambda item: item.round_index), sorted(set(excluded))


def _minmax(value: float, values: list[float]) -> float:
    if not values:
        return 0.5
    low, high = min(values), max(values)
    if math.isclose(low, high):
        return 0.5
    return (value - low) / (high - low)


def _observed_gpu_hours(item: ExperimentRecord) -> float | None:
    job = training_job_store.get(item.job_id) if item.job_id else None
    if job is None or job.elapsed_ms <= 0:
        return None
    return job.elapsed_ms / 3_600_000


def _model_complexity(weights: str) -> float:
    stem = weights.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].lower()
    if "m.pt" in stem:
        return 2.2
    if "s.pt" in stem:
        return 1.4
    return 1.0


def _complexity_units(params: TrainingHyperParams) -> float:
    # Batch gives a modest throughput benefit; epochs, pixels and model size
    # dominate.  The absolute unit is irrelevant when no wall-clock evidence
    # exists because candidates are normalized against one another.
    throughput = max(1.0, float(params.batch)) ** 0.12
    return (
        float(params.epochs)
        * (float(params.imgsz) / 640.0) ** 2
        * _model_complexity(params.base_weights)
        / throughput
    )


def _augmentation_profile(params: TrainingHyperParams) -> str:
    extra = params.extra or {}
    if float(extra.get("mixup") or 0.0) > 0.0 or "scale" in extra:
        return "small_object"
    if float(extra.get("mosaic", 1.0)) <= 0.2:
        return "conservative"
    return "balanced"


# 【中文】成本预测。两种口径，并在返回值里**显式标注用的是哪一种**：
#   1) observed_gpu_hours —— 有历史：用"GPU 小时 / 复杂度单位"的中位数
#      外推。取中位数而非均值，是因为偶发的长尾（某次 OOM 重试、
#      机器被抢占）会把均值拉偏。
#   2) complexity_proxy  —— 无历史：用固定 0.01 GPU 小时/单位兜底。
# 关键设计：兜底值也要带上"未校准"的标记，让审计报告能看出
# "这个成本是拍的，不是测的"。若把估算值伪装成实测值，
# 后续基于成本做的预算决策就建立在了假数据上。
def _forecast_cost(
    candidate: TrainingHyperParams,
    history: list[ExperimentRecord],
) -> tuple[float, Literal["observed_gpu_hours", "complexity_proxy"]]:
    rates: list[float] = []
    for item in history:
        gpu_hours = _observed_gpu_hours(item)
        units = _complexity_units(item.hyper_params)
        if gpu_hours is not None and units > 0:
            rates.append(gpu_hours / units)
    if rates:
        return statistics.median(rates) * _complexity_units(candidate), "observed_gpu_hours"
    # A conservative 0.01 GPU-hour per complexity unit keeps the fallback in
    # real units while making its uncalibrated nature explicit in the audit.
    return 0.01 * _complexity_units(candidate), "complexity_proxy"


def _policy_compatible(
    item: ExperimentRecord,
    constraints: TrainingAgentConstraints,
) -> bool:
    """Prevent a legacy out-of-policy winner from becoming the new anchor."""
    registry = load_training_decision_space()
    params = item.hyper_params
    allowed_weights = (
        [constraints.preferred_model]
        if constraints.preferred_model
        else registry.parameters["base_weights"].values
    )
    imgsz_rule = registry.parameters["imgsz"]
    lr_rule = registry.parameters["lr0"]
    return bool(
        params.base_weights in allowed_weights
        and params.batch <= constraints.max_batch
        and params.imgsz >= int(imgsz_rule.minimum or 0)
        and params.imgsz <= int(imgsz_rule.maximum or params.imgsz)
        and (not imgsz_rule.multiple_of or params.imgsz % imgsz_rule.multiple_of == 0)
        and params.lr0 > float(lr_rule.exclusive_minimum or 0)
        and params.lr0 <= float(lr_rule.maximum or params.lr0)
    )


def _group_distance(left: TrainingHyperParams, right: TrainingHyperParams) -> int:
    direct_groups = ("base_weights", "epochs", "imgsz", "batch", "lr0", "patience")
    distance = sum(getattr(left, name) != getattr(right, name) for name in direct_groups)
    left_extra, right_extra = left.extra or {}, right.extra or {}
    for name in ("optimizer", "weight_decay", "warmup_epochs", "freeze"):
        distance += left_extra.get(name) != right_extra.get(name)
    left_aug = {key: left_extra.get(key) for key in _AUGMENTATION_KEYS if key in left_extra}
    right_aug = {key: right_extra.get(key) for key in _AUGMENTATION_KEYS if key in right_extra}
    distance += left_aug != right_aug
    return distance


# 【中文】判断两份配置是否**只差一个参数组**。
# 这是"可归因性"的核心：一次只改一组，指标变了好归因、变了坏也好回滚。
# 若同时改 3 个参数，指标掉了根本不知道怪谁——
# 那样的多轮实验跑 10 轮也积累不出任何知识。
# 返回 None 表示"改动了 0 组或多组"，候选会被排除。
# 注意 epochs 被归到 training_duration 组：
# 它影响的是训练时长而非模型容量，探索价值低（见 _EXPLORATION_PRIOR）。
def _single_changed_group(
    left: TrainingHyperParams,
    right: TrainingHyperParams,
) -> str | None:
    groups: list[str] = []
    for name in ("base_weights", "imgsz", "batch", "lr0", "patience"):
        if getattr(left, name) != getattr(right, name):
            groups.append(name)
    if left.epochs != right.epochs:
        groups.append("training_duration")
    left_extra, right_extra = left.extra or {}, right.extra or {}
    for name in ("optimizer", "weight_decay", "warmup_epochs", "freeze"):
        if left_extra.get(name) != right_extra.get(name):
            groups.append(name)
    left_aug = {key: left_extra.get(key) for key in _AUGMENTATION_KEYS if key in left_extra}
    right_aug = {key: right_extra.get(key) for key in _AUGMENTATION_KEYS if key in right_extra}
    if left_aug != right_aug:
        groups.append("augmentation_profile")
    return groups[0] if len(groups) == 1 else None


def _replace_group(
    anchor: TrainingHyperParams,
    group: str,
    value: Any,
    *,
    seed: int,
) -> TrainingHyperParams:
    payload = anchor.model_dump(mode="python")
    payload["seed"] = seed
    extra = dict(payload.get("extra") or {})
    if group == "training_duration":
        payload["epochs"] = int(value)
        payload["patience"] = min(int(payload["patience"]), int(value))
    elif group in {"base_weights", "imgsz", "batch", "lr0", "patience"}:
        payload[group] = value
    elif group in {"optimizer", "weight_decay", "warmup_epochs", "freeze"}:
        extra[group] = value
    elif group == "augmentation_profile":
        for key in _AUGMENTATION_KEYS:
            extra.pop(key, None)
        extra.update(_AUGMENTATION_PROFILES[str(value)])
    else:  # pragma: no cover - internal programming error
        raise ValueError(f"unsupported parameter group: {group}")
    payload["extra"] = extra
    return TrainingHyperParams.model_validate(payload)


def _candidate_values(
    anchor: TrainingHyperParams,
    constraints: TrainingAgentConstraints,
    max_epochs: int,
) -> dict[str, list[Any]]:
    registry = load_training_decision_space()
    approved_weights = list(registry.parameters["base_weights"].values)
    if constraints.preferred_model and constraints.preferred_model not in approved_weights:
        raise ValueError(
            f"preferred_model is outside the approved YOLO allowlist: {constraints.preferred_model}"
        )
    weights = [constraints.preferred_model] if constraints.preferred_model else approved_weights
    imgsz_max = int(registry.parameters["imgsz"].maximum or 1280)
    batch_values = [value for value in (1, 2, 4, 8, 16, 32, 64, 128, 256) if value <= constraints.max_batch]
    lr_values = {0.0001, 0.0003, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02}
    lr_values.update({max(0.0001, anchor.lr0 * 0.7), min(0.02, anchor.lr0 * 1.3)})
    # Training duration is controlled by the maximum epoch ceiling plus YOLO
    # early stopping. Reducing the ceiling while the metric is still improving
    # would confound parameter search with premature termination.
    epoch_values = [max_epochs]
    return {
        "base_weights": weights,
        "training_duration": epoch_values,
        "imgsz": [value for value in (320, 480, 640, 800, 960, 1280) if value <= imgsz_max],
        "batch": batch_values or [1],
        "lr0": sorted(lr_values),
        "patience": sorted({
            min(20, anchor.epochs),
            max(1, anchor.epochs // 2),
            anchor.epochs,
        }),
        "optimizer": list(registry.parameters["optimizer"].values),
        "weight_decay": [0.0, 0.0001, 0.0005, 0.001, 0.005, 0.01],
        "warmup_epochs": [value for value in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0) if value <= anchor.epochs],
        "freeze": [0, 5, 10, 15, 20],
        "augmentation_profile": list(registry.parameters["augmentation_profile"].values),
    }


# 【中文】围绕当前 anchor 配置生成候选集。
# 三重去重，保证每一轮推出来的候选都是"新东西"：
#   1) signature == anchor_signature —— 与当前配置相同，跳过
#   2) signature in seen           —— 本轮已生成过，跳过
#   3) _replace_group 抛 ValueError —— 不合法的组合（越界/不满足倍数约束），跳过
# 第 3 条是决策空间校验在这里的落地：生成阶段就过滤掉不合法候选，
# 而不是等到提交训练时才被拒（那时已经浪费了一轮调度）。
def _generate_candidates(
    anchor: TrainingHyperParams,
    constraints: TrainingAgentConstraints,
    *,
    max_epochs: int,
    seed: int,
) -> list[tuple[str, TrainingHyperParams]]:
    candidates: list[tuple[str, TrainingHyperParams]] = []
    seen: set[str] = set()
    anchor_signature = _configuration_signature(anchor)
    for group, values in _candidate_values(anchor, constraints, max_epochs).items():
        for value in values:
            try:
                candidate = _replace_group(anchor, group, value, seed=seed)
            except ValueError:
                continue
            signature = _configuration_signature(candidate)
            if signature == anchor_signature or signature in seen:
                continue
            seen.add(signature)
            candidates.append((group, candidate))
    return candidates


def _group_effects(history: list[ExperimentRecord], primary: str) -> dict[str, float]:
    evidence: dict[str, list[float]] = defaultdict(list)
    for item in history:
        # Confounded rounds are retained as metric observations, but not used
        # for causal parameter-effect credit.
        if len(item.changed_fields) != 1:
            continue
        primary_delta = item.metric_deltas.get(primary)
        if primary_delta is None or not math.isfinite(float(primary_delta)):
            continue
        recall_delta = item.metric_deltas.get("recall", 0.0)
        group = "training_duration" if item.changed_fields[0] == "epochs" else item.changed_fields[0]
        evidence[group].append(0.7 * float(primary_delta) + 0.3 * float(recall_delta))
    return {group: statistics.fmean(values) for group, values in evidence.items()}


# 【中文】选择下一轮候选，返回完整审计证据。
# 流程：按剩余预算压 epochs 上限 → 校验权重白名单 → 取可比历史 →
#       过滤策略不兼容配置 → 生成候选 → 打分排序 → 返回。
# 三个值得强调的设计：
#   1) **只读不写**：不修改任何实验状态，因此在 Celery 重试场景下
#      重复调用完全安全（不会重复消耗预算、不会改写历史）。
#   2) **确定性**：相同历史 + 相同约束必然给出相同结果，
#      这让 Harness 能对它做回放回归。
#   3) **排除项要记录**：excluded 里既记录"不可比"也记录"策略不兼容"的
#      实验 ID。被排除的历史不是被遗忘——审计时要能回答
#      "为什么这条历史没参与决策"。
def select_campaign_candidate(
    experiment: ExperimentRecord,
    constraints: TrainingAgentConstraints,
    *,
    remaining_epochs: int,
    history: Iterable[ExperimentRecord] | None = None,
    exploration_weight: float | None = None,
    llm_proposal: TrainingHyperParams | None = None,
) -> OptimizationSelection:
    """Select one legal next-round proposal and return full audit evidence.

    The routine is deterministic for the same persisted history and seed.  It
    never mutates experiment state and therefore remains safe to call during a
    retried Celery control task.
    """
    max_epochs = max(1, min(constraints.max_epochs, remaining_epochs))
    approved_weights = load_training_decision_space().parameters["base_weights"].values
    if constraints.preferred_model and constraints.preferred_model not in approved_weights:
        raise ValueError(
            f"preferred_model is outside the approved YOLO allowlist: {constraints.preferred_model}"
        )
    raw_history = list(history) if history is not None else experiment_store.list(
        lambda item: item.campaign_id == experiment.campaign_id
    )
    comparable, excluded = _comparable_history(experiment, raw_history)
    policy_incompatible = [
        item.experiment_id for item in comparable if not _policy_compatible(item, constraints)
    ]
    comparable = [item for item in comparable if _policy_compatible(item, constraints)]
    excluded = sorted(set(excluded) | set(policy_incompatible))
    if not comparable:
        raise ValueError("no comparable succeeded experiment is available for optimization")

    primary = experiment.budget.primary_metric
    map_values = [float(item.metrics.get("map50_95", item.metrics[primary])) for item in comparable]
    recall_present = [float(item.metrics["recall"]) for item in comparable if "recall" in item.metrics]
    recall_default = statistics.median(recall_present) if recall_present else 0.0
    observed_costs = [_observed_gpu_hours(item) for item in comparable]
    finite_costs = [float(value) for value in observed_costs if value is not None]

    observed_rewards: dict[str, float] = {}
    for item, cost in zip(comparable, observed_costs, strict=False):
        map_metric = float(item.metrics.get("map50_95", item.metrics[primary]))
        recall = float(item.metrics.get("recall", recall_default))
        quality = 0.65 * _minmax(map_metric, map_values) + 0.35 * _minmax(recall, recall_present)
        cost_score = 1.0 - _minmax(float(cost), finite_costs) if cost is not None else 0.5
        observed_rewards[item.experiment_id] = quality

    anchor = max(comparable, key=lambda item: (observed_rewards[item.experiment_id], item.round_index))
    anchor_params = anchor.hyper_params.model_copy(deep=True)
    # Budget normalization is applied before one-group mutations.  It cannot
    # be avoided when a previous round used more epochs than remain available.
    anchor_params.epochs = min(anchor_params.epochs, max_epochs)
    anchor_params.patience = min(anchor_params.patience, anchor_params.epochs)
    anchor_params.device = constraints.device
    # Keep the paired-trial seed fixed across a campaign so parameter effects
    # are not confounded by a changing random initialization.
    anchor_params.seed = constraints.seed

    generated = _generate_candidates(
        anchor_params,
        constraints,
        max_epochs=max_epochs,
        seed=anchor_params.seed,
    )
    llm_included = False
    llm_signature: str | None = None
    llm_exclusion: str | None = None
    if llm_proposal is not None:
        normalized_llm = llm_proposal.model_copy(deep=True)
        normalized_llm.device = constraints.device
        normalized_llm.seed = anchor_params.seed
        if normalized_llm.epochs > max_epochs:
            llm_exclusion = "LLM proposal exceeds the remaining epoch budget"
        elif normalized_llm.batch > constraints.max_batch:
            llm_exclusion = "LLM proposal exceeds the batch constraint"
        else:
            changed_group = _single_changed_group(anchor_params, normalized_llm)
            if changed_group is None:
                llm_exclusion = "LLM proposal is not a single parameter-group hypothesis"
            else:
                signature = _configuration_signature(normalized_llm)
                llm_signature = signature
                if signature not in {_configuration_signature(item) for _, item in generated}:
                    generated.append((changed_group, normalized_llm))
    # Failed/rejected trials are still completed tool executions.  Repeating
    # their exact configuration wastes budget even though their metrics are not
    # safe inputs to the quality surrogate.
    evaluated_signatures = {
        _configuration_signature(item.hyper_params)
        for item in raw_history
        if item.campaign_id == experiment.campaign_id
        and item.status in {"succeeded", "failed", "rejected"}
    }
    unique_candidates = [
        (group, candidate)
        for group, candidate in generated
        if _configuration_signature(candidate) not in evaluated_signatures
    ]
    if llm_signature is not None:
        llm_included = any(
            _configuration_signature(candidate) == llm_signature
            for _, candidate in unique_candidates
        )
        if not llm_included and llm_exclusion is None:
            llm_exclusion = "LLM proposal was already evaluated in this campaign"
    duplicates_removed = len(generated) - len(unique_candidates)
    if not unique_candidates:
        raise ValueError("decision space exhausted: every generated candidate was already evaluated")

    # Early rounds emphasize exploration.  Thereafter every third round still
    # explores, preventing the controller from permanently exploiting a noisy
    # early winner.
    mode: Literal["explore", "exploit"] = (
        "explore" if len(comparable) < 3 or (experiment.round_index + 1) % 3 == 0 else "exploit"
    )
    uncertainty_weight = exploration_weight if exploration_weight is not None else (0.22 if mode == "explore" else 0.07)
    group_effects = _group_effects(comparable, primary)
    # Cold-start telemetry is more useful than a static parameter ordering.
    # When both localization quality and recall are very low, increasing input
    # resolution and trying a small-object augmentation policy are higher-value
    # hypotheses than swapping between equivalent nano checkpoints. The bonus
    # is deliberately bounded and disappears once causal campaign evidence is
    # available through ``group_effects``.
    anchor_map = float(anchor.metrics.get("map50_95", anchor.metrics[primary]))
    anchor_recall = float(anchor.metrics.get("recall", recall_default))
    anchor_precision = float(anchor.metrics.get("precision", anchor_recall))
    training_metrics = anchor.evidence.get("training_metrics")
    training_map = (
        float(training_metrics.get("map50_95"))
        if isinstance(training_metrics, dict) and training_metrics.get("map50_95") is not None
        else None
    )
    domain_gap = (
        max(0.0, training_map - anchor_map)
        if training_map is not None
        else 0.0
    )
    adaptive_priors: dict[str, float] = {}
    if len(comparable) == 1 and anchor_recall < 0.10:
        adaptive_priors.update({
            "imgsz": 0.12,
            "augmentation_profile": 0.10,
            "base_weights": 0.03,
        })
    if len(comparable) == 1 and anchor_map < 0.01:
        adaptive_priors["optimizer"] = 0.06

    forecasts = [_forecast_cost(candidate, comparable)[0] for _, candidate in unique_candidates]
    forecast_source = _forecast_cost(unique_candidates[0][1], comparable)[1]
    ranked_payloads: list[dict[str, Any]] = []
    for (group, candidate), estimated_cost in zip(unique_candidates, forecasts, strict=False):
        distances = [_group_distance(candidate, item.hyper_params) for item in comparable]
        neighbor_weights = [1.0 / (1.0 + distance) for distance in distances]
        total_neighbor_weight = sum(neighbor_weights)
        expected_quality = sum(
            weight * observed_rewards[item.experiment_id]
            for weight, item in zip(neighbor_weights, comparable, strict=False)
        ) / total_neighbor_weight
        expected_map = sum(
            weight * float(item.metrics.get("map50_95", item.metrics[primary]))
            for weight, item in zip(neighbor_weights, comparable, strict=False)
        ) / total_neighbor_weight
        expected_recall = sum(
            weight * float(item.metrics.get("recall", recall_default))
            for weight, item in zip(neighbor_weights, comparable, strict=False)
        ) / total_neighbor_weight
        variance = sum(
            weight * (observed_rewards[item.experiment_id] - expected_quality) ** 2
            for weight, item in zip(neighbor_weights, comparable, strict=False)
        ) / total_neighbor_weight
        nearest = min(distances)
        group_trials = sum(
            1
            for item in comparable
            if len(item.changed_fields) == 1
            and ("training_duration" if item.changed_fields[0] == "epochs" else item.changed_fields[0]) == group
        )
        uncertainty = min(
            1.0,
            math.sqrt(max(0.0, variance))
            + 1.0 / math.sqrt(2.0 + group_trials)
            + min(nearest, 4) * 0.04,
        )
        cost_score = 1.0 - _minmax(estimated_cost, forecasts)
        prior = (
            _EXPLORATION_PRIOR.get(group, 0.0)
            + adaptive_priors.get(group, 0.0)
        ) / math.sqrt(1.0 + group_trials)
        contextual_bonus = 0.0
        if group_trials == 0 and group == "augmentation_profile":
            profile = _augmentation_profile(candidate)
            if anchor_recall - anchor_precision >= 0.08:
                contextual_bonus = 0.18 if profile == "conservative" else -0.02
            elif anchor_precision - anchor_recall >= 0.08:
                contextual_bonus = 0.18 if profile == "small_object" else -0.02
            elif anchor_recall < 0.10 and profile == "small_object":
                contextual_bonus = 0.12
        elif group_trials == 0 and group == "imgsz" and candidate.imgsz > anchor_params.imgsz:
            if domain_gap >= 0.10:
                # Large train-to-development degradation often indicates that
                # small/weakly localized targets are lost under the current
                # resolution. Prefer a bounded resolution probe before an
                # unrelated checkpoint swap.
                contextual_bonus = 0.24 * min(
                    1.0,
                    (candidate.imgsz - anchor_params.imgsz) / 320.0,
                )
            elif anchor_recall < 0.10:
                contextual_bonus = 0.10
        elif group_trials == 0 and group == "base_weights" and domain_gap >= 0.10:
            name = candidate.base_weights.lower()
            if name == "yolo11s.pt":
                contextual_bonus = 0.16
            elif name == "yolo11m.pt":
                contextual_bonus = 0.10
        elif (
            group_trials == 0
            and
            group == "optimizer"
            and anchor_map < 0.01
            and str((candidate.extra or {}).get("optimizer")) == "AdamW"
        ):
            contextual_bonus = 0.06
        effect = (
            group_effects.get(group, 0.0)
            + (prior if mode == "explore" else 0.0)
            + contextual_bonus
        )
        exploration_bonus = uncertainty_weight * uncertainty
        total_score = 0.9 * expected_quality + 0.1 * cost_score + exploration_bonus + effect
        ranked_payloads.append({
            "changed_group": group,
            "hyper_params": candidate,
            "total_score": total_score,
            "expected_quality": expected_quality,
            "expected_map50_95": expected_map,
            "expected_recall": expected_recall,
            "estimated_gpu_hours": estimated_cost,
            "cost_score": cost_score,
            "uncertainty": uncertainty,
            "exploration_bonus": exploration_bonus,
            "group_effect": effect,
            "nearest_distance": nearest,
            "comparable_neighbors": len(comparable),
        })
    ranked_payloads.sort(
        key=lambda item: (
            item["total_score"],
            item["expected_map50_95"],
            item["expected_recall"],
            -item["estimated_gpu_hours"],
            item["changed_group"],
            _configuration_signature(item["hyper_params"]),
        ),
        reverse=True,
    )
    ranked = [
        CandidateScore(
            rank=index,
            **{
                **payload,
                **{
                    key: round(float(payload[key]), 8)
                    for key in (
                        "total_score", "expected_quality", "expected_map50_95",
                        "expected_recall", "estimated_gpu_hours", "cost_score",
                        "uncertainty", "exploration_bonus", "group_effect",
                    )
                },
            },
        )
        for index, payload in enumerate(ranked_payloads, start=1)
    ]
    winner = ranked[0]
    rationale = (
        f"{('探索' if mode == 'explore' else '利用')}模式选择参数组 {winner.changed_group}；"
        f"综合评分 {winner.total_score:.4f}，预期 mAP50-95 {winner.expected_map50_95:.4f}，"
        f"预期 Recall {winner.expected_recall:.4f}，预计 GPU {winner.estimated_gpu_hours:.4f} 小时；"
        f"已过滤 {duplicates_removed} 个重复配置。"
    )
    return OptimizationSelection(
        candidate=winner.hyper_params,
        mode=mode,
        rationale=rationale,
        primary_metric=primary,
        objective_weights={"map50_95": 0.585, "recall": 0.315, "gpu_cost": 0.1},
        anchor_experiment_id=anchor.experiment_id,
        comparable_experiment_ids=[item.experiment_id for item in comparable],
        excluded_experiment_ids=excluded,
        duplicate_candidates_removed=duplicates_removed,
        generated_candidates=len(generated),
        ranked_candidates=ranked,
        cost_forecast_source=forecast_source,
        llm_proposal_considered=llm_proposal is not None,
        llm_proposal_included=llm_included,
        llm_proposal_exclusion_reason=llm_exclusion,
    )


def suggest_campaign_candidate(
    experiment: ExperimentRecord,
    constraints: TrainingAgentConstraints,
    *,
    remaining_epochs: int,
) -> TrainingHyperParams:
    """Compatibility wrapper used by the existing campaign controller."""
    return select_campaign_candidate(
        experiment,
        constraints,
        remaining_epochs=remaining_epochs,
    ).candidate


def suggest_optuna_campaign_candidate(
    experiment: ExperimentRecord,
    constraints: TrainingAgentConstraints,
    *,
    remaining_epochs: int,
) -> TrainingHyperParams:
    """Select a legal one-group mutation with an independent Optuna-TPE arm.

    The comparison arm shares the registered candidate generator and budget
    rules with the Agent, but it receives no LLM proposal, campaign memory, or
    multi-objective surrogate.  TPE only observes the configured primary
    metric, which keeps the benchmark attribution honest.
    """
    try:
        import optuna
        from optuna.distributions import CategoricalDistribution, IntDistribution
        from optuna.trial import create_trial
    except ImportError as exc:  # pragma: no cover - deployment dependency boundary
        raise RuntimeError("Optuna is unavailable; install backend requirements") from exc

    history = sorted(
        experiment_store.list(lambda item: item.campaign_id == experiment.campaign_id),
        key=lambda item: item.round_index,
    )
    comparable, _ = _comparable_history(experiment, history)
    comparable = [item for item in comparable if _policy_compatible(item, constraints)]
    if not comparable:
        raise ValueError("no comparable succeeded experiment is available for Optuna")
    metric_name = experiment.budget.primary_metric
    anchor = max(comparable, key=lambda item: float(item.metrics[metric_name]))
    max_epochs = max(1, min(constraints.max_epochs, remaining_epochs))
    anchor_params = anchor.hyper_params.model_copy(deep=True)
    anchor_params.epochs = min(anchor_params.epochs, max_epochs)
    anchor_params.patience = min(anchor_params.patience, anchor_params.epochs)
    anchor_params.device = constraints.device
    anchor_params.seed = constraints.seed
    generated = _generate_candidates(
        anchor_params,
        constraints,
        max_epochs=max_epochs,
        seed=constraints.seed,
    )
    by_group: dict[str, list[TrainingHyperParams]] = defaultdict(list)
    for group, candidate in generated:
        by_group[group].append(candidate)
    groups = sorted(by_group)
    if not groups:
        raise ValueError("Optuna decision space is empty")
    max_slots = max(len(values) for values in by_group.values())
    distributions = {
        "group": CategoricalDistribution(groups),
        "value_slot": IntDistribution(0, max_slots - 1),
    }
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=constraints.seed, n_startup_trials=1),
    )
    signature_locations = {
        _configuration_signature(candidate): (group, index)
        for group, candidates in by_group.items()
        for index, candidate in enumerate(candidates)
    }
    for item in comparable:
        location = signature_locations.get(_configuration_signature(item.hyper_params))
        if location is None:
            continue
        group, slot = location
        try:
            study.add_trial(create_trial(
                params={"group": group, "value_slot": slot},
                distributions=distributions,
                value=float(item.metrics[metric_name]),
            ))
        except ValueError:
            continue

    evaluated = {
        _configuration_signature(item.hyper_params)
        for item in history
        if item.status in {"succeeded", "failed", "rejected"}
    }
    # Ask multiple deterministic TPE suggestions; duplicate suggestions are
    # reported as pruned to the sampler instead of spending another GPU run.
    for _ in range(max(16, len(generated) * 2)):
        trial = study.ask(distributions)
        group = str(trial.params["group"])
        candidates = by_group[group]
        candidate = candidates[int(trial.params["value_slot"]) % len(candidates)]
        if _configuration_signature(candidate) not in evaluated:
            return candidate
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    raise ValueError("Optuna decision space exhausted: every proposed configuration was evaluated")
