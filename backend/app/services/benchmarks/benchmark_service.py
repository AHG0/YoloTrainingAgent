"""Persistent, fair comparison of Agent, fixed and Optuna-TPE strategies."""

# ─────────────────────────────────────────────────────────────────────────────
# 【模块定位】配对多种子 Benchmark —— 回答"Agent 到底比 baseline 强吗"。
#
# 【为什么需要它】
#   单次实验跑出的 mAP 提升说明不了任何问题：换一个随机种子，结论可能翻转。
#   这个模块把所有对比都设计成**配对（paired）**的：
#     agent / fixed / optuna_tpe 三种策略 × 同一批种子 × 同数据 × 同预算，
#   比较的是"同一个种子下 Agent 减 baseline 的差值"，而不是两组独立均值。
#   配对能抵消数据集难度带来的方差，用更少的实验拿到更强的证据。
#
# 【三条公平性不变量（README 承诺，改动前务必确认）】
#   1) 同一时刻最多只有一个真实训练 Trial 在跑（GPU 串行，见 _benchmark_lock）
#   2) 历史实验截止时间在创建时冻结：history_cutoff_at = benchmark.created_at。
#      Agent 读不到"同场其他策略"的结果，否则等于开卷考试。
#   3) 配对种子数不足 minimum_evidence_seeds 时，只报
#      "insufficient_paired_seeds"（证据不足），**不发布、不禁用按钮之外的
#      任何结论输出**——不把偶然提升包装成优势。
#
# 【统计方法选型（为什么不用 z 检验）】
#   Benchmark 臂样本量很小（通常个位数种子），正态近似会严重高估置信度，
#   因此置信区间走 **Student-t**（_T_975 是硬编码的 t 临界值表）；
#   效应量用 **小样本校正的 Hedges g**；
#   稳健性用 **双侧精确符号检验**（不对分布做假设）；
#   多重比较用 **Bonferroni** 校正。
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from statistics import mean, pstdev, stdev

from filelock import FileLock

from backend.app.core.config import PROJECT_ROOT
from backend.app.core.time import now_iso
from backend.app.models.benchmark import BenchmarkRequest, BenchmarkRun, BenchmarkTrial
from backend.app.models.experiment import ExperimentBudget, ExperimentRecord
from backend.app.models.training import TrainingHyperParams
from backend.app.models.training_agent import TrainingAgentConstraints, TrainingAgentRequest, TrainingAgentRun
from backend.app.services.agents.training_agent import run_training_agent
from backend.app.services.agents.training_decision_space import (
    load_training_decision_space,
    validate_decision,
)
from backend.app.services.datasets.leakage import check_dataset_leakage
from backend.app.services.model_eval.eval_runner import evaluate_weights_on_holdout
from backend.app.stores import (
    benchmark_store,
    campaign_state_store,
    dataset_version_store,
    experiment_store,
    training_agent_run_store,
    training_job_store,
)

TERMINAL_TRIAL_STATUSES = {"succeeded", "failed", "pruned", "budget_exhausted"}

# Two-sided 95% Student-t critical values. Benchmark arms are intentionally
# small, so a normal approximation would overstate confidence.
_T_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
    7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
    13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
    19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _confidence_interval(values: list[float], *, bounded_metric: bool = False) -> dict[str, float | int | None]:
    sample_size = len(values)
    if not values:
        return {"sample_size": 0, "lower": None, "upper": None, "margin": None}
    center = mean(values)
    if sample_size < 2:
        return {"sample_size": sample_size, "lower": None, "upper": None, "margin": None}
    critical = _T_975.get(sample_size - 1, 1.96)
    margin = critical * stdev(values) / math.sqrt(sample_size)
    lower = center - margin
    upper = center + margin
    if bounded_metric:
        lower, upper = max(0.0, lower), min(1.0, upper)
    return {
        "sample_size": sample_size,
        "lower": lower,
        "upper": upper,
        "margin": margin,
    }


# 【中文】双侧精确符号检验的 p 值。
# 选它做稳健性检验的原因：符号检验**不对数据分布做任何假设**，
# 只看"赢了几局、输了几局"。种子数本来就少，任何依赖正态性/
# 方差齐性的检验都不可信；符号检验给出的结论最保守，
# 正好用来交叉验证 t 检验的置信区间是否稳健。
def _two_sided_sign_test_p_value(wins: int, losses: int) -> float | None:
    """Exact paired sign-test sensitivity check without a SciPy dependency."""
    sample_size = wins + losses
    if sample_size == 0:
        return None
    tail = sum(math.comb(sample_size, index) for index in range(0, min(wins, losses) + 1))
    return min(1.0, 2.0 * tail / (2**sample_size))


def _benchmark_lock(benchmark_id: str) -> FileLock:
    root = benchmark_store.root()
    root.mkdir(parents=True, exist_ok=True)
    return FileLock(str(root / f".{benchmark_id}.release.lock"), timeout=10)


def _arm_id(strategy: str, seed: int) -> str:
    return f"{strategy}:{seed}"


def _arm_gpu_hour_budget(request: BenchmarkRequest) -> float:
    if request.max_gpu_hours_per_strategy_seed is not None:
        return request.max_gpu_hours_per_strategy_seed
    arm_count = max(1, len(request.strategies) * len(request.seeds))
    return request.max_gpu_hours / arm_count


def _decision_space_manifest() -> dict[str, object]:
    space = load_training_decision_space()
    payload = space.model_dump(mode="json")
    return {
        "version": space.version,
        "sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "parameters": sorted(space.parameters),
    }


def _release_metrics(result: object) -> dict[str, float]:
    values = {
        "map50": getattr(result, "map50", None),
        "map50_95": getattr(result, "map50_95", None),
        "precision": getattr(result, "precision", None),
        "recall": getattr(result, "recall", None),
    }
    metrics = {
        key: float(value)
        for key, value in values.items()
        if value is not None and math.isfinite(float(value))
    }
    precision, recall = metrics.get("precision"), metrics.get("recall")
    if precision is not None and recall is not None and precision + recall > 0:
        metrics["f1"] = 2 * precision * recall / (precision + recall)
    if "map50_95" in metrics:
        metrics["fitness"] = metrics["map50_95"]
    return metrics


# 【中文】创建 Benchmark。入口处四道闸门，全部是"不合规就不让建"：
#   1) 训练/开发验证/发布盲测三个数据集必须齐全且 task 一致
#   2) 开发集必须 evaluation_role='development' 且已锁定
#   3) 发布集必须 evaluation_role='release' + 已锁定 + blind=True
#      （少一个 blind 就不算盲测，Benchmark 结论会失去意义）
#   4) 对训练集/开发集 vs 发布集做内容哈希级泄漏检查，blocking 即拒绝
# 最后在 summary 里固化 fairness_contract：把"公平性契约"写进数据里，
# 让每一份 Benchmark 结果都自带可核对的实验设计说明。
def create_benchmark(request: BenchmarkRequest) -> BenchmarkRun:
    training = dataset_version_store.get(request.dataset_id)
    development = dataset_version_store.get(request.development_dataset_id)
    release = dataset_version_store.get(request.release_holdout_dataset_id)
    if training is None or development is None or release is None:
        raise ValueError("benchmark training/development/release dataset is missing")
    if len({training.task, development.task, release.task, request.task}) != 1:
        raise ValueError("benchmark datasets must match the requested task")
    uses_training_val = development.dataset_id == training.dataset_id and bool(
        development.data_yaml_path or development.split.val_sample_ids
    )
    if not uses_training_val and (
        development.evaluation_role != "development" or not development.is_holdout_locked
    ):
        raise ValueError("benchmark development dataset must be locked and evaluation_role='development'")
    if release.evaluation_role != "release" or not release.is_holdout_locked or not release.blind:
        raise ValueError("benchmark release holdout must be locked, blind and evaluation_role='release'")
    leakage_reports = [check_dataset_leakage(training, release, content_hash=True)]
    if development.dataset_id != training.dataset_id:
        leakage_reports.append(check_dataset_leakage(development, release, content_hash=True))
    blocked = next((report for report in leakage_reports if report.blocking), None)
    if blocked:
        raise ValueError(f"benchmark blocked by release holdout leakage report {blocked.report_id}")
    if request.fixed_hyper_params is not None:
        if request.fixed_hyper_params.extra:
            raise ValueError(
                "benchmark fixed_hyper_params.extra is outside the shared registered decision space"
            )
        fixed = request.fixed_hyper_params.model_copy(update={"epochs": request.epochs_per_trial})
        validate_decision(
            {
                "dataset_id": request.dataset_id,
                **fixed.model_dump(mode="json", exclude={"extra", "device", "seed"}),
                "rationale": "fixed benchmark arm",
            },
            constraints=TrainingAgentConstraints(
                max_epochs=request.epochs_per_trial,
                max_batch=request.max_batch,
            ),
            dataset_ids=[request.dataset_id],
        )
    arm_gpu_budget = _arm_gpu_hour_budget(request)
    trials = [
        BenchmarkTrial(
            strategy=strategy,
            seed=seed,
            arm_id=_arm_id(strategy, seed),
            epoch_budget=request.rounds_per_strategy * request.epochs_per_trial,
            gpu_hour_budget=arm_gpu_budget,
        )
        for seed in request.seeds
        for strategy in request.strategies
    ]
    manifest = _decision_space_manifest()
    run = BenchmarkRun(request=request, trials=trials, summary={
        "design": "paired seeds, round-robin strategy rounds, identical search space and per-arm budgets",
        "leakage_report_ids": list(dict.fromkeys(item.report_id for item in leakage_reports)),
        "release_holdout_used_for_tuning": False,
        "fairness_contract": {
            "rounds_per_strategy_seed": request.rounds_per_strategy,
            "epochs_per_round": request.epochs_per_trial,
            "epoch_policy": "maximum; each run may stop early after its configured patience",
            "epochs_per_strategy_seed": request.rounds_per_strategy * request.epochs_per_trial,
            "gpu_hours_per_strategy_seed": arm_gpu_budget,
            "continuation_policy": "rounds 2+ warm-start from the current champion best.pt",
            "champion_gate_minimum_improvement": request.minimum_round_improvement,
            "strategy_order_rotates_by_round": True,
            "decision_space": manifest,
            "history_cutoff_at": "benchmark.created_at",
        },
    })
    return benchmark_store.upsert(run)


def _default_fixed(request: BenchmarkRequest, seed: int) -> TrainingHyperParams:
    if request.fixed_hyper_params is not None:
        return request.fixed_hyper_params.model_copy(update={
            "seed": seed,
            "epochs": request.epochs_per_trial,
            "device": "auto",
        })
    return TrainingHyperParams(
        base_weights="yolo11n.pt",
        epochs=request.epochs_per_trial,
        imgsz=320,
        batch=min(8, request.max_batch),
        lr0=0.01,
        patience=min(20, request.epochs_per_trial),
        device="auto",
        seed=seed,
        extra={
            "optimizer": "SGD",
            "weight_decay": 0.0005,
            "warmup_epochs": min(3.0, float(request.epochs_per_trial)),
            "mosaic": 1.0,
            "mixup": 0.0,
            "close_mosaic": 10,
        },
    )


def _optuna_candidate(benchmark: BenchmarkRun, seed: int) -> TrainingHyperParams:
    try:
        import optuna
        from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
        from optuna.trial import create_trial
    except ImportError as exc:  # pragma: no cover - deployment dependency boundary
        raise RuntimeError("Optuna is unavailable; install backend requirements before running this arm") from exc

    request = benchmark.request
    batch_values = [value for value in (4, 8, 16, 32) if value <= request.max_batch] or [1]
    weight_values = list(load_training_decision_space().parameters["base_weights"].values)
    distributions = {
        "base_weights": CategoricalDistribution(weight_values),
        "imgsz": CategoricalDistribution([320, 480, 640]),
        "batch": CategoricalDistribution(batch_values),
        "lr0": FloatDistribution(0.0001, 0.02, log=True),
        "patience": IntDistribution(1, request.epochs_per_trial),
    }
    # Optuna defaults to ten random startup trials. A bounded benchmark often
    # has only three to five trials, so that default would label a purely random
    # arm as TPE. One startup observation makes every subsequent suggestion use
    # TPE's good-vs-bad density model while remaining reproducible.
    sampler_seed = int(hashlib.sha256(benchmark.benchmark_id.encode("utf-8")).hexdigest()[:8], 16)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=sampler_seed,
            n_startup_trials=1,
        ),
    )
    for previous in benchmark.trials:
        if (
            previous.strategy != "optuna_tpe"
            or previous.metric is None
            or not math.isfinite(float(previous.metric))
            or previous.hyper_params is None
        ):
            continue
        params = {
            "base_weights": previous.hyper_params.base_weights,
            "imgsz": previous.hyper_params.imgsz,
            "batch": previous.hyper_params.batch,
            "lr0": previous.hyper_params.lr0,
            "patience": max(1, previous.hyper_params.patience),
        }
        try:
            study.add_trial(create_trial(params=params, distributions=distributions, value=previous.metric))
        except ValueError:
            continue
    trial = study.ask()
    return TrainingHyperParams(
        base_weights=trial.suggest_categorical("base_weights", weight_values),
        epochs=request.epochs_per_trial,
        imgsz=trial.suggest_categorical("imgsz", [320, 480, 640]),
        batch=trial.suggest_categorical("batch", batch_values),
        lr0=trial.suggest_float("lr0", 0.0001, 0.02, log=True),
        patience=trial.suggest_int(
            "patience",
            min(20, request.epochs_per_trial),
            request.epochs_per_trial,
        ),
        device="auto",
        seed=seed,
    )


def _campaign_experiment_filter(campaign_id: str) -> Callable[[ExperimentRecord], bool]:
    """Bind the campaign id outside the loop so predicates never see stale values."""

    def _matches(item: ExperimentRecord) -> bool:
        return item.campaign_id == campaign_id

    return _matches


def _refresh_trials(benchmark: BenchmarkRun) -> None:
    primary = benchmark.request.primary_metric
    for trial in benchmark.trials:
        if trial.status == "succeeded":
            # Historical infrastructure errors remain on the underlying Run
            # audit trail, but a recovered Trial must not expose a stale
            # current error beside a succeeded status.
            trial.error = None
        # Failed evaluation infrastructure can be retried from an existing
        # weight artifact. Keep failed trials refreshable so a successful
        # retry replaces the infrastructure failure instead of remaining a
        # permanent false negative in the strategy statistics.
        if not trial.run_id or trial.status in {"succeeded", "pruned"}:
            continue
        run = training_agent_run_store.get(trial.run_id)
        if run is None:
            continue
        campaign_id = run.request.campaign_id
        experiments = sorted(
            experiment_store.list(_campaign_experiment_filter(campaign_id)),
            key=lambda item: item.round_index,
        )
        if not experiments and run.experiment_id:
            legacy_experiment = experiment_store.get(run.experiment_id)
            experiments = [legacy_experiment] if legacy_experiment is not None else []
        runs = [
            item for item in (
                training_agent_run_store.get(experiment.run_id) for experiment in experiments
            ) if item is not None
        ]
        jobs = [
            item for item in (
                training_job_store.get(experiment.job_id) if experiment.job_id else None
                for experiment in experiments
            ) if item is not None
        ]
        trial.run_ids = [item.run_id for item in runs]
        trial.experiment_ids = [item.experiment_id for item in experiments]
        trial.rounds_completed = sum(
            item.status in {"succeeded", "failed", "rejected"} for item in experiments
        )
        jobs_by_id = {item.job_id: item for item in jobs}
        trial.epochs_consumed = sum(
            (
                min(
                    item.hyper_params.epochs,
                    int(jobs_by_id[item.job_id].progress.get("epoch") or 0),
                )
                if item.job_id in jobs_by_id
                and jobs_by_id[item.job_id].status in {"succeeded", "failed", "cancelled"}
                and int(jobs_by_id[item.job_id].progress.get("epoch") or 0) > 0
                else item.hyper_params.epochs
            )
            for item in experiments
            if item.status in {"running", "evaluating", "succeeded", "failed", "rejected"}
        )
        trial.elapsed_ms = sum(item.elapsed_ms for item in jobs)
        observed = [
            (float(item.metrics[primary]), item)
            for item in experiments
            if item.status == "succeeded"
            and item.metrics.get(primary) is not None
            and math.isfinite(float(item.metrics[primary]))
        ]
        if observed:
            best_metric, best_experiment = max(observed, key=lambda row: row[0])
            trial.metric = best_metric
            trial.best_experiment_id = best_experiment.experiment_id
            trial.experiment_id = best_experiment.experiment_id
            trial.job_id = best_experiment.job_id
            trial.hyper_params = best_experiment.hyper_params
        campaign = campaign_state_store.get(campaign_id)
        campaign_terminal = bool(
            (campaign and campaign.status in {"completed", "stopped", "failed"})
            or (campaign is None and run.status in {"completed", "failed"})
        )
        if campaign_terminal:
            if observed:
                trial.status = "succeeded"
                trial.error = None
            else:
                trial.status = "failed"
                failed_run = next((item for item in reversed(runs) if item.status == "failed"), None)
                trial.error = (
                    (failed_run.error if failed_run else None)
                    or (campaign.stop_reason if campaign else None)
                    or f"campaign completed without a finite {primary} metric"
                )
        elif any(item.status == "failed" for item in runs) and not observed:
            failed_run = next(item for item in reversed(runs) if item.status == "failed")
            trial.status = "failed"
            trial.error = failed_run.error
        else:
            trial.status = "running" if any(item.job_id for item in runs) else "submitted"


# 【中文】统计证据状态机 —— 本项目"诚实负结果"纪律的落点。
# 四种状态，宁可承认不足，也不给出站不住的结论：
#   incomplete                —— 还有 Trial 没终态，数据不全
#   agent_only                —— 没有对照策略，无从比较（只能展示，不能宣称优势）
#   insufficient_paired_seeds —— 配对种子数不足阈值，明确报"证据不足"
#   decision_ready            —— 配对充分，可以形成发布级证据
# 关键：release_gate_eligible 与 evidence_status 是两回事。
# 证据不足时发布按钮禁用（除非显式关闭 require_paired_evidence_for_release），
# 但报告里照样如实写出"样本不足"，让用户知道自己看到的是什么。
def _summary(benchmark: BenchmarkRun) -> dict:
    by_strategy: dict[str, dict] = {}
    for strategy in benchmark.request.strategies:
        rows = [trial for trial in benchmark.trials if trial.strategy == strategy]
        terminal_rows = [trial for trial in rows if trial.status in TERMINAL_TRIAL_STATUSES]
        values = [
            float(trial.metric) for trial in rows
            if trial.metric is not None and math.isfinite(float(trial.metric))
        ]
        gpu_hours = sum(trial.elapsed_ms for trial in rows) / 3_600_000
        succeeded = sum(trial.status == "succeeded" for trial in rows)
        pruned = sum(trial.status == "pruned" for trial in rows)
        execution_succeeded = succeeded + pruned
        observed_hours = [
            trial.elapsed_ms / 3_600_000
            for trial in rows
            if trial.metric is not None and math.isfinite(float(trial.metric))
        ]
        mean_gpu_hours = mean(observed_hours) if observed_hours else None
        failure_reasons: dict[str, int] = {}
        for trial in rows:
            if trial.status == "failed":
                reason = (trial.error or "unknown failure").splitlines()[0][:160]
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
        by_strategy[strategy] = {
            "trials": len(rows),
            "completed_trials": len(terminal_rows),
            "pending_trials": len(rows) - len(terminal_rows),
            "succeeded": succeeded,
            "pruned": pruned,
            "failed": sum(trial.status == "failed" for trial in rows),
            "success_rate": execution_succeeded / len(terminal_rows) if terminal_rows else 0,
            "retained_rate": succeeded / execution_succeeded if execution_succeeded else 0,
            "mean": mean(values) if values else None,
            "std": pstdev(values) if len(values) > 1 else 0 if values else None,
            "confidence_interval_95": _confidence_interval(values, bounded_metric=True),
            "best": max(values) if values else None,
            "gpu_hours": round(gpu_hours, 6),
            "mean_gpu_hours_per_observed_trial": round(mean_gpu_hours, 6) if mean_gpu_hours is not None else None,
            "metric_per_gpu_hour": (
                mean(values) / mean_gpu_hours
                if values and mean_gpu_hours and mean_gpu_hours > 0
                else None
            ),
            "failure_reasons": failure_reasons,
        }

    def paired_comparison(other: str) -> dict:
        agent_rows = {
            trial.seed: float(trial.metric)
            for trial in benchmark.trials
            if trial.strategy == "agent"
            and trial.metric is not None
            and math.isfinite(float(trial.metric))
        }
        other_rows = {
            trial.seed: float(trial.metric)
            for trial in benchmark.trials
            if trial.strategy == other
            and trial.metric is not None
            and math.isfinite(float(trial.metric))
        }
        seeds = sorted(set(agent_rows) & set(other_rows))
        deltas = [agent_rows[seed] - other_rows[seed] for seed in seeds]
        agent_costs = {
            trial.seed: trial.elapsed_ms / 3_600_000
            for trial in benchmark.trials
            if trial.strategy == "agent" and trial.seed in seeds
        }
        other_costs = {
            trial.seed: trial.elapsed_ms / 3_600_000
            for trial in benchmark.trials
            if trial.strategy == other and trial.seed in seeds
        }
        cost_deltas = [agent_costs[seed] - other_costs[seed] for seed in seeds]
        interval = _confidence_interval(deltas)
        lower = interval["lower"]
        upper = interval["upper"]
        conclusion = (
            "agent_superior" if isinstance(lower, float) and lower > 0
            else "agent_inferior" if isinstance(upper, float) and upper < 0
            else "inconclusive"
        )
        epsilon = 1e-12
        wins = sum(delta > epsilon for delta in deltas)
        losses = sum(delta < -epsilon for delta in deltas)
        sample_std = stdev(deltas) if len(deltas) > 1 else None
        cohens_dz = (
            mean(deltas) / sample_std
            if deltas and sample_std is not None and sample_std > 0
            else None
        )
        hedges_correction = (
            1 - 3 / (4 * len(deltas) - 5)
            if len(deltas) >= 2
            else None
        )
        return {
            "opponent": other,
            "paired_seeds": seeds,
            "paired_count": len(seeds),
            "paired_trials": len(seeds),
            "mean_delta": mean(deltas) if deltas else None,
            "std_delta": pstdev(deltas) if len(deltas) > 1 else 0 if deltas else None,
            "confidence_interval_95": interval,
            "conclusion": conclusion,
            "wins": wins,
            "ties": sum(abs(delta) <= epsilon for delta in deltas),
            "losses": losses,
            "agent_win_rate": (
                sum(delta > epsilon for delta in deltas) / len(deltas) if deltas else None
            ),
            "cohens_dz": cohens_dz,
            "hedges_gz": (
                cohens_dz * hedges_correction
                if cohens_dz is not None and hedges_correction is not None
                else None
            ),
            "sign_test_p_value": _two_sided_sign_test_p_value(wins, losses),
            "mean_gpu_hour_delta": mean(cost_deltas) if cost_deltas else None,
            "agent_metric_per_gpu_hour": (
                mean(agent_rows[seed] for seed in seeds) / mean(agent_costs.values())
                if agent_costs and mean(agent_costs.values()) > 0
                else None
            ),
            "opponent_metric_per_gpu_hour": (
                mean(other_rows[seed] for seed in seeds) / mean(other_costs.values())
                if other_costs and mean(other_costs.values()) > 0
                else None
            ),
        }

    comparisons = {
        strategy: paired_comparison(strategy)
        for strategy in ("fixed", "optuna_tpe")
        if "agent" in benchmark.request.strategies and strategy in benchmark.request.strategies
    }
    comparison_count = max(1, len(comparisons))
    for comparison in comparisons.values():
        p_value = comparison.get("sign_test_p_value")
        adjusted = min(1.0, float(p_value) * comparison_count) if p_value is not None else None
        comparison["sign_test_p_value_adjusted"] = adjusted
        comparison["robust_sensitivity_conclusion"] = (
            comparison["conclusion"]
            if adjusted is not None and adjusted <= 0.05
            else "inconclusive"
        )
        agent_efficiency = comparison.get("agent_metric_per_gpu_hour")
        opponent_efficiency = comparison.get("opponent_metric_per_gpu_hour")
        comparison["efficiency_lift"] = (
            agent_efficiency - opponent_efficiency
            if agent_efficiency is not None and opponent_efficiency is not None
            else None
        )
    observed_trials = [
        trial for trial in benchmark.trials
        if trial.metric is not None and math.isfinite(float(trial.metric))
    ]
    best_trial = max(
        observed_trials,
        key=lambda trial: float(trial.metric),
        default=None,
    )
    retained_trials = []
    for trial in observed_trials:
        experiment = experiment_store.get(trial.experiment_id) if trial.experiment_id else None
        if experiment is not None and experiment.status == "succeeded" and experiment.decision == "keep":
            retained_trials.append(trial)
    release_candidate = max(
        retained_trials,
        key=lambda trial: float(trial.metric),
        default=None,
    )
    required_pairs = benchmark.request.minimum_evidence_seeds
    comparison_rows = list(comparisons.values())
    paired_evidence_sufficient = bool(comparison_rows) and all(
        int(item["paired_count"]) >= required_pairs for item in comparison_rows
    )
    all_trials_terminal = all(trial.status in TERMINAL_TRIAL_STATUSES for trial in benchmark.trials)
    evidence_status = (
        "incomplete" if not all_trials_terminal
        else "agent_only" if not comparison_rows
        else "decision_ready" if paired_evidence_sufficient
        else "insufficient_paired_seeds"
    )
    release_gate_eligible = bool(
        release_candidate
        and all_trials_terminal
        and (
            paired_evidence_sufficient
            or not benchmark.request.require_paired_evidence_for_release
        )
    )
    return {
        **benchmark.summary,
        "primary_metric": benchmark.request.primary_metric,
        "by_strategy": by_strategy,
        "paired_comparisons": comparisons,
        "agent_lift_vs_fixed": comparisons.get("fixed", {}).get("mean_delta"),
        "agent_lift_vs_optuna": comparisons.get("optuna_tpe", {}).get("mean_delta"),
        "statistical_evidence": {
            "status": evidence_status,
            "confidence_level": benchmark.request.confidence_level,
            "minimum_paired_seeds": required_pairs,
            "paired_evidence_sufficient": paired_evidence_sufficient,
            "all_trials_terminal": all_trials_terminal,
            "release_gate_eligible": release_gate_eligible,
            "effect_size": "paired Hedges g (small-sample corrected)",
            "robust_sensitivity_test": "two-sided exact sign test",
            "multiplicity_correction": "Bonferroni across Agent comparisons",
            "limitations": [
                *([] if all_trials_terminal else ["benchmark still has non-terminal trials"]),
                *([] if comparison_rows else ["no paired reference strategy was executed"]),
                *([] if not comparison_rows or paired_evidence_sufficient else [
                    f"at least {required_pairs} paired seeds are required for release evidence"
                ]),
            ],
        },
        "best_observed_experiment_id": best_trial.experiment_id if best_trial else None,
        "release_candidate_experiment_id": release_candidate.experiment_id if release_candidate else None,
        "release_candidate_basis": "development_evaluation" if release_candidate else None,
        "release_evaluation_status": benchmark.summary.get("release_evaluation_status") or (
            "pending" if release_candidate else "not_started"
        ),
        "release_gate_eligible": release_gate_eligible,
        "release_holdout_used_for_tuning": False,
    }


# 【中文】推进 Benchmark：逐个 Trial 轮转执行。
# 公平性关键：**同一时刻只允许一个 active Trial**（submitted/running）。
# 只有当前 Trial 终态后才启动下一个，保证三种策略在完全相同的硬件条件下
# 跑——若允许并行，先跑的会独占显存、后跑的被挤占，对比立刻失真。
# 另外 GPU 小时预算触顶时，剩余 pending Trial 直接置为 budget_exhausted，
# 而不是硬着头皮跑超预算（账单和实验纪律都要守）。
def advance_benchmark(
    benchmark_id: str,
    *,
    launcher: Callable[[TrainingAgentRequest], TrainingAgentRun] = run_training_agent,
) -> BenchmarkRun:
    benchmark = benchmark_store.get(benchmark_id)
    if benchmark is None:
        raise ValueError(f"benchmark not found: {benchmark_id}")
    _refresh_trials(benchmark)
    used_gpu_hours = sum(trial.elapsed_ms for trial in benchmark.trials) / 3_600_000
    active = [trial for trial in benchmark.trials if trial.status in {"submitted", "running"}]
    pending = [trial for trial in benchmark.trials if trial.status == "pending"]
    if used_gpu_hours >= benchmark.request.max_gpu_hours and pending:
        benchmark.status = "budget_exhausted"
        benchmark.summary = {**_summary(benchmark), "stop_reason": "GPU-hour budget exhausted"}
    elif not active and pending:
        trial = pending[0]
        candidate = None
        use_llm = trial.strategy == "agent"
        if trial.strategy == "fixed":
            candidate = _default_fixed(benchmark.request, trial.seed)
        elif trial.strategy == "optuna_tpe":
            candidate = _optuna_candidate(benchmark, trial.seed)
        per_round_epochs = benchmark.request.epochs_per_trial
        total_epochs = benchmark.request.rounds_per_strategy * per_round_epochs
        request = TrainingAgentRequest(
            task=benchmark.request.task,  # type: ignore[arg-type]
            campaign_id=f"{benchmark.benchmark_id}_{trial.strategy}_{trial.seed}",
            objective=(
                f"Fair benchmark arm={trial.strategy}; maximize {benchmark.request.primary_metric} "
                "without reading the blind release holdout."
            ),
            dataset_id=benchmark.request.dataset_id,
            mode="execute",
            # Benchmarks are an explicitly bounded batch approved by the
            # operator; each trial still records an audited policy approval.
            approval_policy="auto",
            use_llm_planner=use_llm,
            constraints=TrainingAgentConstraints(
                max_epochs=per_round_epochs,
                max_batch=benchmark.request.max_batch,
                device="auto",
                seed=trial.seed,
            ),
            development_dataset_id=benchmark.request.development_dataset_id,
            release_holdout_dataset_id=benchmark.request.release_holdout_dataset_id,
            evaluation_protocol="separated_v2",
            benchmark_id=benchmark.benchmark_id,
            benchmark_trial_id=trial.trial_id,
            history_cutoff_at=benchmark.created_at,
            planner_strategy=trial.strategy,
            candidate_hyper_params=candidate,
            experiment_budget=ExperimentBudget(
                max_rounds=benchmark.request.rounds_per_strategy,
                max_total_epochs=total_epochs,
                max_gpu_hours=max(
                    0.001,
                    min(trial.gpu_hour_budget, benchmark.request.max_gpu_hours - used_gpu_hours),
                ),
                primary_metric=benchmark.request.primary_metric,
                max_failed_rounds=0,
                no_improvement_patience=benchmark.request.rounds_per_strategy,
                min_improvement=benchmark.request.minimum_round_improvement,
                search_strategy="optuna_tpe" if trial.strategy == "optuna_tpe" else "llm_guided",
            ),
        )
        run = launcher(request)
        trial.run_id = run.run_id
        trial.experiment_id = run.experiment_id
        trial.job_id = run.job_id
        trial.hyper_params = run.plan.hyper_params if run.plan else candidate
        trial.status = "failed" if run.status == "failed" else "submitted"
        trial.error = run.error
        benchmark.status = "running"
    elif not active and not pending:
        benchmark.status = "completed" if any(
            trial.status in {"succeeded", "pruned"} for trial in benchmark.trials
        ) else "failed"
        benchmark.summary = _summary(benchmark)
    else:
        benchmark.status = "running"
        benchmark.summary = _summary(benchmark)
    benchmark.updated_at = now_iso()
    return benchmark_store.upsert(benchmark)


def advance_benchmark_for_run(
    run: TrainingAgentRun,
    *,
    launcher: Callable[[TrainingAgentRequest], TrainingAgentRun] = run_training_agent,
) -> BenchmarkRun | None:
    return advance_benchmark(run.request.benchmark_id, launcher=launcher) if run.request.benchmark_id else None


def queue_release_evaluation(benchmark_id: str, *, task_id: str) -> BenchmarkRun:
    """Reserve one blind release evaluation without reading its labels during tuning."""
    with _benchmark_lock(benchmark_id):
        benchmark = benchmark_store.get(benchmark_id)
        if benchmark is None:
            raise ValueError(f"benchmark not found: {benchmark_id}")
        _refresh_trials(benchmark)
        # Recomputing statistical evidence must not rewind a durable release
        # evaluation state. This matters for retries and duplicate API calls.
        release_state = {
            key: value
            for key, value in benchmark.summary.items()
            if key.startswith("release_evaluation")
        }
        benchmark.summary = {**_summary(benchmark), **release_state}
        if benchmark.status != "completed":
            raise ValueError(f"release evaluation requires a completed benchmark; got {benchmark.status}")
        if not benchmark.summary.get("release_candidate_experiment_id"):
            raise ValueError("benchmark has no retained development candidate for release evaluation")
        evidence = benchmark.summary.get("statistical_evidence") or {}
        if not evidence.get("release_gate_eligible"):
            raise ValueError(
                "benchmark evidence is not release-eligible: "
                + "; ".join(evidence.get("limitations") or [str(evidence.get("status") or "unknown")])
            )
        current = str(benchmark.summary.get("release_evaluation_status") or "pending")
        if current in {"queued", "running", "succeeded", "rejected"}:
            return benchmark
        benchmark.summary = {
            **benchmark.summary,
            "release_evaluation_status": "queued",
            "release_evaluation_task_id": task_id,
            "release_evaluation_error": None,
        }
        benchmark.updated_at = now_iso()
        return benchmark_store.upsert(benchmark)


def fail_release_evaluation(
    benchmark_id: str,
    error: str,
    *,
    task_id: str | None = None,
) -> BenchmarkRun:
    with _benchmark_lock(benchmark_id):
        benchmark = benchmark_store.get(benchmark_id)
        if benchmark is None:
            raise ValueError(f"benchmark not found: {benchmark_id}")
        current_task_id = benchmark.summary.get("release_evaluation_task_id")
        if task_id is not None and current_task_id not in {None, task_id}:
            # A late failure from an older worker delivery must not overwrite a
            # newer retry that already owns the release evaluation lease.
            return benchmark
        if benchmark.summary.get("release_evaluation_status") in {"succeeded", "rejected"}:
            return benchmark
        benchmark.summary = {
            **benchmark.summary,
            "release_evaluation_status": "failed",
            "release_evaluation_error": error,
            "release_evaluation_finished_at": now_iso(),
        }
        benchmark.updated_at = now_iso()
        return benchmark_store.upsert(benchmark)


# 【中文】在盲测发布集上评估"冻结出来的冠军"，整个项目**只允许跑一次**。
# 为什么只能一次：发布集一旦被用来反复挑选模型，它就退化成了验证集，
# "盲"就没了，泛化结论也就不成立。
# 三重幂等保护：
#   1) 文件锁 _benchmark_lock 防并发
#   2) task_id 不匹配直接返回（不是自己的任务别动）
#   3) 状态已是 succeeded/rejected 直接返回（已评过就不再评）
def evaluate_benchmark_release(
    benchmark_id: str,
    *,
    evaluator: Callable[..., object] = evaluate_weights_on_holdout,
    task_id: str | None = None,
) -> BenchmarkRun:
    """Evaluate the frozen winner exactly once on the blind release holdout."""
    with _benchmark_lock(benchmark_id):
        benchmark = benchmark_store.get(benchmark_id)
        if benchmark is None:
            raise ValueError(f"benchmark not found: {benchmark_id}")
        current_task_id = benchmark.summary.get("release_evaluation_task_id")
        if task_id is not None and current_task_id not in {None, task_id}:
            return benchmark
        current = str(benchmark.summary.get("release_evaluation_status") or "pending")
        if current in {"succeeded", "rejected"}:
            return benchmark
        if current not in {"queued", "running"}:
            raise ValueError(f"release evaluation is not queued: status={current}")
        benchmark.summary = {
            **benchmark.summary,
            "release_evaluation_status": "running",
            "release_evaluation_started_at": now_iso(),
        }
        benchmark.updated_at = now_iso()
        benchmark_store.upsert(benchmark)

    candidate_id = str(benchmark.summary.get("release_candidate_experiment_id"))
    experiment = experiment_store.get(candidate_id)
    if experiment is None or not experiment.job_id:
        raise ValueError("release candidate experiment or training job is missing")
    job = training_job_store.get(experiment.job_id)
    if job is None or job.status != "succeeded" or not job.weights_path:
        raise ValueError("release evaluation requires a succeeded candidate with weights")
    weights_path = Path(job.weights_path)
    if not weights_path.is_absolute():
        weights_path = PROJECT_ROOT / weights_path
    if not weights_path.is_file():
        raise ValueError(f"release candidate weights do not exist: {job.weights_path}")
    holdout = dataset_version_store.get(benchmark.request.release_holdout_dataset_id)
    if (
        holdout is None
        or holdout.evaluation_role != "release"
        or not holdout.is_holdout_locked
        or not holdout.blind
    ):
        raise ValueError("release holdout must remain locked, blind and evaluation_role='release'")
    result = evaluator(
        weights_path=weights_path,
        model_name=job.model_name,
        task=job.task,
        training_dataset_id=job.dataset_id,
        holdout=holdout,
    )
    metrics = _release_metrics(result)
    primary = benchmark.request.primary_metric
    if primary not in metrics:
        raise RuntimeError(f"release evaluator did not return primary metric: {primary}")
    development_metric = float(experiment.metrics.get(primary, metrics[primary]))
    generalization_gap = development_metric - metrics[primary]
    gates = {
        "primary_metric_available": True,
        "generalization_gap_within_limit": (
            generalization_gap <= benchmark.request.max_release_generalization_gap
        ),
        "minimum_recall_met": (
            metrics.get("recall") is not None
            and metrics["recall"] >= benchmark.request.minimum_release_recall
        ),
    }
    decision = "allow" if all(gates.values()) else "reject"
    with _benchmark_lock(benchmark_id):
        latest = benchmark_store.get(benchmark_id)
        if latest is None:
            raise ValueError(f"benchmark disappeared during release evaluation: {benchmark_id}")
        latest.summary = {
            **latest.summary,
            "release_evaluation_status": "succeeded" if decision == "allow" else "rejected",
            "release_evaluation_finished_at": now_iso(),
            "release_evaluation": {
                "decision": decision,
                "candidate_experiment_id": experiment.experiment_id,
                "job_id": job.job_id,
                "holdout_dataset_id": holdout.dataset_id,
                "development_metric": development_metric,
                "release_metrics": metrics,
                "generalization_gap": generalization_gap,
                "gates": gates,
                "thresholds": {
                    "max_release_generalization_gap": benchmark.request.max_release_generalization_gap,
                    "minimum_release_recall": benchmark.request.minimum_release_recall,
                },
                "raw": getattr(result, "raw", {}),
            },
        }
        latest.updated_at = now_iso()
        return benchmark_store.upsert(latest)
