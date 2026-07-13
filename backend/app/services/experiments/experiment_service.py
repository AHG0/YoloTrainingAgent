"""Experiment memory, comparison, and bounded iteration policy."""
from __future__ import annotations

import uuid
import hashlib
import threading
from datetime import datetime, timezone
from filelock import FileLock

from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.models.experiment import ExperimentRecord
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.models.training_agent import TrainingAgentRequest
from backend.app.stores import dataset_version_store, experiment_store


TUNABLE_FIELDS = ("base_weights", "epochs", "imgsz", "batch", "lr0", "patience", "device", "extra")
_EXPERIMENT_RESERVATION_LOCK = threading.RLock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def dataset_lineage_root(dataset: DatasetVersion) -> str:
    current = dataset
    seen: set[str] = set()
    while current.parent_dataset_id and current.parent_dataset_id not in seen:
        seen.add(current.dataset_id)
        parent = dataset_version_store.get(current.parent_dataset_id)
        if parent is None:
            break
        current = parent
    return current.dataset_id


def changed_hyperparameter_fields(base: TrainingHyperParams, candidate: TrainingHyperParams) -> list[str]:
    return [field for field in TUNABLE_FIELDS if getattr(base, field) != getattr(candidate, field)]


def best_baseline(task: str, lineage_root: str, metric: str = "map50_95") -> ExperimentRecord | None:
    eligible = [
        item for item in experiment_store.by_task_and_lineage(task, lineage_root)
        if item.status == "succeeded"
        and metric in item.metrics
        and item.decision != "reject"
        and item.evidence.get("metric_source") == "locked_holdout"
    ]
    return max(eligible, key=lambda item: item.metrics[metric], default=None)


def history_snapshot(task: str, lineage_root: str, metric: str = "map50_95", limit: int = 10) -> dict:
    history = experiment_store.by_task_and_lineage(task, lineage_root)
    baseline = best_baseline(task, lineage_root, metric)
    return {
        "task": task,
        "dataset_lineage_root": lineage_root,
        "primary_metric": metric,
        "best_baseline_experiment_id": baseline.experiment_id if baseline else None,
        "experiments": [
            {
                "experiment_id": item.experiment_id,
                "campaign_id": item.campaign_id,
                "round_index": item.round_index,
                "status": item.status,
                "decision": item.decision,
                "hypothesis": item.hypothesis,
                "changed_fields": item.changed_fields,
                "hyper_params": item.hyper_params.model_dump(mode="json"),
                "metrics": item.metrics,
                "metric_source": item.evidence.get("metric_source", "legacy_or_training_validation"),
                "stop_reason": item.stop_reason,
            }
            for item in history[-limit:]
        ],
    }


def _consumes_experiment_budget(item: ExperimentRecord) -> bool:
    """Count actual optimization attempts, not abandoned submissions."""
    if item.status in {"running", "evaluating", "succeeded"}:
        return True
    if item.status == "planned":
        return item.job_id is not None
    if item.status == "failed":
        return bool(item.metrics)
    return False


def validate_experiment_policy(
    request: TrainingAgentRequest,
    dataset: DatasetVersion,
    candidate: TrainingHyperParams,
) -> tuple[DatasetVersion, ExperimentRecord | None, list[str], int]:
    holdout = resolve_locked_holdout(request, dataset)
    if holdout.task != request.task:
        raise ValueError("holdout dataset task does not match the training task")
    if not holdout.is_holdout_locked:
        raise ValueError("execute mode requires an immutable holdout dataset (is_holdout_locked=true)")

    lineage = dataset_lineage_root(dataset)
    history = experiment_store.by_task_and_lineage(request.task, lineage)
    baseline = None
    if request.baseline_experiment_id:
        baseline = experiment_store.get(request.baseline_experiment_id)
        if baseline is None:
            raise ValueError(f"baseline experiment not found: {request.baseline_experiment_id}")
        if baseline.evidence.get("metric_source") != "locked_holdout":
            raise ValueError("baseline experiment is not based on locked holdout metrics")
        if baseline.holdout_dataset_id != holdout.dataset_id:
            raise ValueError("baseline experiment used a different locked holdout dataset")
    else:
        baseline = best_baseline(request.task, lineage, request.experiment_budget.primary_metric)

    campaign_history = [item for item in history if item.campaign_id == request.campaign_id]
    budget_history = [item for item in campaign_history if _consumes_experiment_budget(item)]
    rounds = len(budget_history)
    total_epochs = sum(item.hyper_params.epochs for item in budget_history)
    if rounds >= request.experiment_budget.max_rounds:
        raise ValueError(f"experiment budget exhausted: rounds={rounds}/{request.experiment_budget.max_rounds}")
    if total_epochs + candidate.epochs > request.experiment_budget.max_total_epochs:
        raise ValueError(
            f"experiment epoch budget exceeded: {total_epochs}+{candidate.epochs}>{request.experiment_budget.max_total_epochs}"
        )
    changed = changed_hyperparameter_fields(baseline.hyper_params, candidate) if baseline else []
    next_round_index = max((item.round_index for item in campaign_history), default=0) + 1
    return holdout, baseline, changed, next_round_index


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
    if dataset.is_holdout_locked:
        return dataset
    lineage = dataset_lineage_root(dataset)
    candidates = [
        item for item in dataset_version_store.list()
        if item.task == request.task and item.is_holdout_locked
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
        record = ExperimentRecord(
            experiment_id=f"exp_{uuid.uuid4().hex[:12]}",
            run_id=run_id,
            campaign_id=request.campaign_id,
            task=request.task,
            dataset_id=dataset.dataset_id,
            dataset_lineage_root=dataset_lineage_root(dataset),
            holdout_dataset_id=holdout.dataset_id,
            holdout_locked=True,
            round_index=round_index,
            baseline_experiment_id=baseline.experiment_id if baseline else None,
            hypothesis=hypothesis,
            changed_fields=changed,
            hyper_params=hyper_params.model_copy(deep=True),
            budget=request.experiment_budget.model_copy(deep=True),
            evidence={
                "baseline_metrics": baseline.metrics if baseline else {},
                "policy": "full-configuration",
                "changed_fields": changed,
            },
        )
        return experiment_store.upsert(record)


def complete_experiment(
    record: ExperimentRecord,
    job: TrainingJob,
    metrics: dict[str, float],
    *,
    metric_source: str = "training_validation",
    training_metrics: dict[str, float] | None = None,
) -> ExperimentRecord:
    record.job_id = job.job_id
    record.status = "succeeded" if job.status == "succeeded" else "failed"
    record.metrics = metrics
    record.evidence = {
        **record.evidence,
        "metric_source": metric_source,
        "holdout_dataset_id": record.holdout_dataset_id,
        **({"training_metrics": training_metrics} if training_metrics is not None else {}),
        **({"holdout_metrics": metrics} if metric_source == "locked_holdout" else {}),
    }
    baseline = experiment_store.get(record.baseline_experiment_id) if record.baseline_experiment_id else None
    baseline_source = baseline.evidence.get("metric_source", "training_validation") if baseline else None
    comparable_baseline = bool(
        baseline
        and baseline_source == metric_source
        and (
            metric_source != "locked_holdout"
            or baseline.holdout_dataset_id == record.holdout_dataset_id
        )
    )
    if baseline and comparable_baseline:
        keys = set(metrics) & set(baseline.metrics)
        record.metric_deltas = {key: round(metrics[key] - baseline.metrics[key], 8) for key in keys}
        primary = record.budget.primary_metric
        delta = record.metric_deltas.get(primary)
        record.improved = delta is not None and delta >= record.budget.min_improvement
        record.decision = "keep" if record.improved else "reject"
        if not record.improved:
            record.stop_reason = f"{primary} improvement below {record.budget.min_improvement:.6f}"
    else:
        record.improved = None
        record.decision = "keep" if job.status == "succeeded" else "stop"
        if job.status != "succeeded":
            record.stop_reason = "baseline experiment failed"
        elif baseline and not comparable_baseline:
            record.stop_reason = None
            record.evidence["baseline_comparison_skipped"] = (
                f"incomparable metric source or holdout: baseline_source={baseline_source}"
            )
    record.updated_at = _now_iso()
    return experiment_store.upsert(record)
