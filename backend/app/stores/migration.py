"""Inventory JSON stores and import them into the canonical core repositories."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel

from backend.app.db.core_repositories import CoreRepositories, create_core_repositories
from backend.app.models.dataset import DatasetVersion
from backend.app.models.experiment import ExperimentRecord
from backend.app.models.training import TrainingJob
from backend.app.models.training_agent import TrainingAgentRun
from backend.app.stores.dataset_version_store import DatasetVersionStore
from backend.app.stores.experiment_store import ExperimentStore
from backend.app.stores.training_agent_store import TrainingAgentRunStore
from backend.app.stores.training_job_store import TrainingJobStore


@dataclass(frozen=True)
class StoreContract:
    name: str
    id_field: str
    methods: tuple[str, ...]
    relationships: tuple[str, ...] = ()
    mysql_table: str | None = None


STORE_CONTRACTS: tuple[StoreContract, ...] = (
    StoreContract("dataset_versions", "dataset_id", ("get", "list", "root", "upsert", "delete", "by_task", "latest_for_task"), ("parent_dataset_id -> dataset_versions",), "dataset_versions"),
    StoreContract("training_agent_runs", "run_id", ("get", "list", "latest", "upsert", "delete"), ("request.dataset_id -> dataset_versions", "job_id -> training_jobs", "experiment_id -> experiments"), "training_agent_runs"),
    StoreContract("training_jobs", "job_id", ("get", "list", "latest", "upsert", "delete", "by_dataset"), ("dataset_id -> dataset_versions",), "training_jobs"),
    StoreContract("experiments", "experiment_id", ("get", "list", "root", "latest", "upsert", "delete", "by_task_and_lineage"), ("run_id -> training_agent_runs", "job_id -> training_jobs", "dataset/lineage/holdout -> dataset_versions", "baseline_experiment_id -> experiments"), "experiments"),
    StoreContract("agent_runs", "run_id", ("get", "list", "latest", "upsert", "by_trace_id")),
    StoreContract("tool_invocations", "invocation_id", ("by_run", "upsert"), ("run_id -> agent_runs",)),
    StoreContract("artifacts", "artifact_id", ("by_run", "upsert"), ("producer_run_id -> agent_runs",)),
    StoreContract("model_versions", "version_id", ("get", "list", "upsert", "by_task")),
    StoreContract("eval_metrics", "eval_id", ("list", "upsert", "by_version"), ("version_id -> model_versions",)),
    StoreContract("model_eval_reports", "report_id", ("get", "upsert", "by_candidate")),
    StoreContract("error_cases", "case_id", ("list", "upsert", "upsert_many", "by_version", "by_report", "by_cluster")),
    StoreContract("reviews", "review_id", ("get", "list", "upsert", "pending", "by_batch")),
    StoreContract("batch_runs", "batch_id", ("get", "upsert", "list_recent")),
    StoreContract("autolabel_samples", "sample_id", ("get", "list", "upsert", "by_batch")),
    StoreContract("active_sampler_runs", "run_id", ("upsert", "latest")),
)


@dataclass(frozen=True)
class ImportEntity:
    store_name: str
    key: str
    item: BaseModel


@dataclass
class ImportPlan:
    phases: list[list[ImportEntity]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        # Tool calls are persisted atomically as part of each TrainingAgentRun.
        return sum(len(phase) for phase in self.phases)


class ImportSink(Protocol):
    def upsert(self, entity: ImportEntity) -> bool: ...


def build_mysql_import_plan(
    datasets: Iterable[DatasetVersion] | None = None,
    runs: Iterable[TrainingAgentRun] | None = None,
    jobs: Iterable[TrainingJob] | None = None,
    experiments: Iterable[ExperimentRecord] | None = None,
) -> ImportPlan:
    """Build a validated plan; retained name keeps the CLI/API backward compatible."""
    datasets = list(DatasetVersionStore().list() if datasets is None else datasets)
    runs = list(TrainingAgentRunStore().list() if runs is None else runs)
    jobs = list(TrainingJobStore().list() if jobs is None else jobs)
    experiments = list(ExperimentStore().list() if experiments is None else experiments)
    dataset_ids = {item.dataset_id for item in datasets}
    run_ids = {item.run_id for item in runs}
    job_ids = {item.job_id for item in jobs}
    experiment_ids = {item.experiment_id for item in experiments}
    warnings: list[str] = []
    for item in datasets:
        if item.parent_dataset_id and item.parent_dataset_id not in dataset_ids:
            warnings.append(f"dataset_versions/{item.dataset_id}: missing parent {item.parent_dataset_id}")
    for item in jobs:
        if item.dataset_id not in dataset_ids:
            warnings.append(f"training_jobs/{item.job_id}: missing dataset {item.dataset_id}")
    for item in runs:
        dataset_id = item.request.dataset_id or (item.plan.dataset.dataset_id if item.plan else None)
        for kind, reference, pool in (
            ("dataset", dataset_id, dataset_ids), ("holdout", item.request.holdout_dataset_id, dataset_ids),
            ("job", item.job_id, job_ids), ("experiment", item.experiment_id, experiment_ids),
        ):
            if reference and reference not in pool:
                warnings.append(f"training_agent_runs/{item.run_id}: missing {kind} {reference}")
    for item in experiments:
        for kind, reference, pool in (
            ("run", item.run_id, run_ids), ("dataset", item.dataset_id, dataset_ids),
            ("lineage", item.dataset_lineage_root, dataset_ids), ("holdout", item.holdout_dataset_id, dataset_ids),
            ("job", item.job_id, job_ids), ("baseline", item.baseline_experiment_id, experiment_ids),
        ):
            if reference and reference not in pool:
                warnings.append(f"experiments/{item.experiment_id}: missing {kind} {reference}")
    return ImportPlan(phases=[
        [ImportEntity("dataset_versions", item.dataset_id, item) for item in datasets],
        [ImportEntity("training_jobs", item.job_id, item) for item in jobs],
        [ImportEntity("training_agent_runs", item.run_id, item) for item in runs],
        [ImportEntity("experiments", item.experiment_id, item) for item in experiments],
    ], warnings=warnings)


class CoreRepositoryImportSink:
    def __init__(self, repositories: CoreRepositories) -> None:
        self.repositories = repositories

    def upsert(self, entity: ImportEntity) -> bool:
        repository: Any = getattr(self.repositories, entity.store_name)
        existing = repository.get(entity.key)
        if existing == entity.item:
            return False
        repository.upsert(entity.item)
        return True


def execute_import(plan: ImportPlan, sink: ImportSink, *, strict: bool = True) -> int:
    if strict and plan.warnings:
        raise ValueError("referential validation failed: " + "; ".join(plan.warnings))
    written = 0
    for phase in plan.phases:
        for entity in phase:
            written += int(sink.upsert(entity))
    return written


def import_json_stores(database_url: str, *, strict: bool = True) -> ImportPlan:
    plan = build_mysql_import_plan()
    repositories = create_core_repositories(database_url)
    execute_import(plan, CoreRepositoryImportSink(repositories), strict=strict)
    return plan
