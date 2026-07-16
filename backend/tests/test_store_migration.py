from __future__ import annotations

import pytest

from backend.app.db.core_repositories import create_core_repositories
from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.models.experiment import ExperimentRecord
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.models.training_agent import ToolCallRecord, TrainingAgentRequest, TrainingAgentRun
from backend.app.stores import migration as store_migration
from backend.app.stores.factory import contract_check, create_database_core_stores
from backend.app.stores.migration import (
    STORE_CONTRACTS,
    CoreRepositoryImportSink,
    build_mysql_import_plan,
    execute_import,
)


def _fixtures():
    root = DatasetVersion(
        dataset_id="ds_root", task="water_leak", sample_count=10,
        split=DatasetSplit(train_sample_ids=["a"], val_sample_ids=["b"]),
    )
    holdout = DatasetVersion(
        dataset_id="ds_holdout", task="water_leak", purpose="holdout", parent_dataset_id="ds_root",
        sample_count=1, split=DatasetSplit(holdout_sample_ids=["h"]), is_holdout_locked=True,
    )
    job = TrainingJob(job_id="job_1", dataset_id="ds_root", task="water_leak", hyper_params=TrainingHyperParams(epochs=2))
    run = TrainingAgentRun(
        run_id="run_1", status="submitted",
        request=TrainingAgentRequest(task="water_leak", mode="execute", dataset_id="ds_root", holdout_dataset_id="ds_holdout"),
        job_id="job_1", experiment_id="exp_1",
        tool_calls=[ToolCallRecord(tool="submit_yolo_training", arguments={"epochs": 2}, result={"job_id": "job_1"})],
    )
    experiment = ExperimentRecord(
        experiment_id="exp_1", run_id="run_1", campaign_id=run.request.campaign_id,
        job_id="job_1", task="water_leak", dataset_id="ds_root", dataset_lineage_root="ds_root",
        holdout_dataset_id="ds_holdout", holdout_locked=True, hypothesis="baseline",
        hyper_params=job.hyper_params,
    )
    return [root, holdout], [run], [job], [experiment]


def test_store_inventory_exposes_actual_specialized_interfaces():
    contracts = {item.name: item for item in STORE_CONTRACTS}
    assert "by_task_and_lineage" in contracts["experiments"].methods
    assert "latest" in contracts["training_jobs"].methods
    assert contracts["training_agent_runs"].mysql_table == "training_agent_runs"
    assert contracts["autolabel_samples"].mysql_table is None


def test_database_store_factory_checks_complete_runtime_contract():
    assert create_database_core_stores("json", "unused") is None
    repositories = create_database_core_stores("sqlalchemy", "sqlite:///:memory:")
    assert repositories is not None
    checked = contract_check(repositories)
    assert "by_task_and_lineage" in checked["experiments"]
    assert repositories.experiments.root().name == "experiments"
    with pytest.raises(ValueError, match="requires a mysql"):
        create_database_core_stores("mysql", "sqlite:///wrong.db")


def test_import_plan_orders_foreign_keys_and_defers_cycles():
    plan = build_mysql_import_plan(*_fixtures())

    assert plan.warnings == []
    assert [[row.store_name for row in phase] for phase in plan.phases] == [
        ["dataset_versions", "dataset_versions"], ["training_jobs"],
        ["training_agent_runs"], ["experiments"],
    ]
    assert plan.phases[0][1].item.parent_dataset_id == "ds_root"
    assert plan.phases[2][0].item.tool_calls[0].arguments == {"epochs": 2}


def test_import_is_repeatable_through_upsert_sink_and_strict_on_dangling_refs():
    datasets, runs, jobs, experiments = _fixtures()
    plan = build_mysql_import_plan(datasets, runs, jobs, experiments)

    repositories = create_database_core_stores("sqlalchemy", "sqlite:///:memory:")
    assert repositories is not None
    sink = CoreRepositoryImportSink(repositories)
    first = execute_import(plan, sink)
    second = execute_import(plan, sink)
    assert first == plan.row_count
    assert second == 0
    assert repositories.training_agent_runs.get("run_1").tool_calls[0].tool == "submit_yolo_training"

    broken_job = jobs[0].model_copy(update={"dataset_id": "missing"})
    broken = build_mysql_import_plan(datasets, runs, [broken_job], experiments)
    assert any("missing dataset" in warning for warning in broken.warnings)
    with pytest.raises(ValueError, match="referential validation failed"):
        execute_import(broken, sink)


def test_non_dry_import_uses_canonical_repository_factory(tmp_path, monkeypatch):
    plan = build_mysql_import_plan(*_fixtures())
    monkeypatch.setattr(store_migration, "build_mysql_import_plan", lambda: plan)
    url = f"sqlite:///{(tmp_path / 'migration.db').as_posix()}"

    imported = store_migration.import_json_stores(url)

    assert imported.row_count == plan.row_count
    repositories = create_core_repositories(url)
    assert repositories.dataset_versions.get("ds_root") is not None
    assert repositories.training_jobs.get("job_1") is not None
    assert repositories.training_agent_runs.get("run_1").tool_calls[0].result == {"job_id": "job_1"}
    assert repositories.experiments.get("exp_1") is not None
