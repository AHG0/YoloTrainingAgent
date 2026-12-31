from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.models.experiment import ExperimentBudget, ExperimentRecord
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.models.training_agent import TrainingAgentRequest
from backend.app.services.experiments import experiment_service
from backend.app.stores.dataset_version_store import DatasetVersionStore
from backend.app.stores.experiment_store import ExperimentStore


@pytest.fixture
def stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    datasets = DatasetVersionStore(directory=tmp_path / "datasets")
    experiments = ExperimentStore(directory=tmp_path / "experiments")
    monkeypatch.setattr(experiment_service, "dataset_version_store", datasets)
    monkeypatch.setattr(experiment_service, "experiment_store", experiments)
    return datasets, experiments


def dataset(dataset_id: str = "ds", *, locked: bool = True, parent: str | None = None) -> DatasetVersion:
    return DatasetVersion(
        dataset_id=dataset_id,
        task="water_leak",
        sample_count=100,
        classes=["water_leak"],
        split=DatasetSplit(train_sample_ids=["a"], val_sample_ids=["b"], holdout_sample_ids=["h"]),
        is_holdout_locked=locked,
        parent_dataset_id=parent,
    )


def request(**kwargs) -> TrainingAgentRequest:
    return TrainingAgentRequest(
        task="water_leak",
        campaign_id=kwargs.pop("campaign_id", "legacy"),
        mode="execute",
        use_llm_planner=False,
        holdout_dataset_id=kwargs.pop("holdout_dataset_id", "ds"),
        experiment_budget=kwargs.pop("experiment_budget", ExperimentBudget(max_rounds=3, max_total_epochs=100, min_improvement=0.01)),
        **kwargs,
    )


def test_execute_requires_locked_holdout(stores):
    datasets, _ = stores
    datasets.upsert(dataset(locked=False))

    with pytest.raises(ValueError, match="is not locked"):
        experiment_service.validate_experiment_policy(request(), datasets.get("ds"), TrainingHyperParams(epochs=10))


def test_unlocked_training_dataset_automatically_uses_locked_task_holdout(stores):
    datasets, _ = stores
    train = datasets.upsert(dataset("train", locked=False))
    locked = datasets.upsert(dataset("holdout", locked=True))
    req = request(holdout_dataset_id=None)

    resolved, baseline, changed, round_index = experiment_service.validate_experiment_policy(
        req, train, TrainingHyperParams(epochs=10)
    )

    assert resolved.dataset_id == locked.dataset_id
    assert baseline is None
    assert changed == []
    assert round_index == 1


def test_creates_locked_snapshot_from_validation_ids(stores):
    datasets, _ = stores
    train = datasets.upsert(dataset("train", locked=False))
    req = request(holdout_dataset_id=None)

    resolved, _, _, _ = experiment_service.validate_experiment_policy(req, train, TrainingHyperParams(epochs=10))

    assert resolved.dataset_id.startswith("holdout_train_")
    assert resolved.is_holdout_locked is True
    assert resolved.split.holdout_sample_ids == ["h"]
    assert datasets.get(resolved.dataset_id) is not None


def test_followup_accepts_complete_llm_parameter_configuration(stores):
    datasets, experiments = stores
    datasets.upsert(dataset())
    base_hp = TrainingHyperParams(epochs=10, batch=4)
    experiments.upsert(ExperimentRecord(
        experiment_id="base", run_id="run", job_id="job", task="water_leak", dataset_id="ds",
        dataset_lineage_root="ds", holdout_dataset_id="ds", holdout_locked=True,
        hypothesis="baseline", hyper_params=base_hp, status="succeeded", metrics={"map50_95": 0.2}, decision="keep",
        evidence={"metric_source": "locked_holdout"},
    ))

    candidate = base_hp.model_copy(update={"epochs": 20, "batch": 8, "patience": 8, "device": "0"})
    _, baseline, changed, round_index = experiment_service.validate_experiment_policy(
        request(), datasets.get("ds"), candidate
    )
    assert baseline is not None and baseline.experiment_id == "base"
    assert changed == ["epochs", "batch", "patience", "device"]
    assert round_index == 2

    _, baseline, single_changed, round_index = experiment_service.validate_experiment_policy(
        request(), datasets.get("ds"), base_hp.model_copy(update={"epochs": 20})
    )
    assert baseline is not None and baseline.experiment_id == "base"
    assert single_changed == ["epochs"]
    assert round_index == 2


def test_budget_stops_excess_rounds_and_epochs(stores):
    datasets, experiments = stores
    datasets.upsert(dataset())
    hp = TrainingHyperParams(epochs=30)
    experiments.upsert(ExperimentRecord(
        experiment_id="base", run_id="run", task="water_leak", dataset_id="ds", dataset_lineage_root="ds",
        holdout_dataset_id="ds", holdout_locked=True, hypothesis="baseline", hyper_params=hp,
        status="succeeded", metrics={"map50_95": 0.2}, decision="keep",
    ))
    tight = ExperimentBudget(max_rounds=1, max_total_epochs=40)
    with pytest.raises(ValueError, match="rounds"):
        experiment_service.validate_experiment_policy(request(experiment_budget=tight), datasets.get("ds"), hp.model_copy(update={"epochs": 35}))


def test_infrastructure_failure_without_metrics_does_not_exhaust_retry_budget(stores):
    datasets, experiments = stores
    datasets.upsert(dataset())
    hp = TrainingHyperParams(epochs=30)
    experiments.upsert(ExperimentRecord(
        experiment_id="infra_failed", run_id="run", job_id="job_failed", task="water_leak",
        dataset_id="ds", dataset_lineage_root="ds", holdout_dataset_id="ds", holdout_locked=True,
        hypothesis="baseline", hyper_params=hp, status="failed", decision="stop",
        stop_reason="trainer queue unavailable", metrics={},
    ))

    _, baseline, changed, round_index = experiment_service.validate_experiment_policy(
        request(experiment_budget=ExperimentBudget(max_rounds=1, max_total_epochs=30)),
        datasets.get("ds"),
        hp,
    )

    assert baseline is None
    assert changed == []
    assert round_index == 2


def test_training_runtime_failure_consumes_the_reserved_round(stores):
    datasets, experiments = stores
    datasets.upsert(dataset())
    hp = TrainingHyperParams(epochs=30)
    experiments.upsert(ExperimentRecord(
        experiment_id="oom_failed", run_id="run", campaign_id="bounded_runtime_failure",
        job_id="job_failed", task="water_leak", dataset_id="ds", dataset_lineage_root="ds",
        holdout_dataset_id="ds", holdout_locked=True, hypothesis="larger batch",
        hyper_params=hp, status="failed", decision="stop", stop_reason="CUDA out of memory",
        budget=ExperimentBudget(max_rounds=1, max_total_epochs=30),
    ))

    with pytest.raises(ValueError, match="budget exhausted"):
        experiment_service.validate_experiment_policy(
            request(
                campaign_id="bounded_runtime_failure",
                experiment_budget=ExperimentBudget(max_rounds=1, max_total_epochs=30),
            ),
            datasets.get("ds"),
            hp,
        )


def test_campaign_budget_cannot_be_expanded_after_first_round(stores):
    datasets, experiments = stores
    datasets.upsert(dataset())
    original = ExperimentBudget(max_rounds=2, max_total_epochs=20)
    experiments.upsert(ExperimentRecord(
        experiment_id="first", run_id="run", campaign_id="immutable_budget",
        task="water_leak", dataset_id="ds", dataset_lineage_root="ds",
        holdout_dataset_id="ds", holdout_locked=True, hypothesis="baseline",
        hyper_params=TrainingHyperParams(epochs=10), status="succeeded",
        metrics={"map50_95": 0.2}, decision="keep", budget=original,
        evidence={"metric_source": "locked_holdout"},
    ))

    with pytest.raises(ValueError, match="budget is immutable"):
        experiment_service.validate_experiment_policy(
            request(
                campaign_id="immutable_budget",
                experiment_budget=ExperimentBudget(max_rounds=5, max_total_epochs=100),
            ),
            datasets.get("ds"),
            TrainingHyperParams(epochs=10),
        )


def test_new_campaign_has_an_independent_budget(stores):
    datasets, experiments = stores
    datasets.upsert(dataset())
    hp = TrainingHyperParams(epochs=10)
    experiments.upsert(ExperimentRecord(
        experiment_id="old_campaign", run_id="run", campaign_id="campaign_old", job_id="job",
        task="water_leak", dataset_id="ds", dataset_lineage_root="ds", holdout_dataset_id="ds",
        holdout_locked=True, hypothesis="old attempt", hyper_params=hp, status="succeeded",
        metrics={"map50_95": 0.2}, decision="keep", evidence={"metric_source": "locked_holdout"},
    ))

    _, baseline, _, round_index = experiment_service.validate_experiment_policy(
        request(campaign_id="campaign_new", experiment_budget=ExperimentBudget(max_rounds=1, max_total_epochs=20)),
        datasets.get("ds"),
        hp.model_copy(update={"epochs": 20}),
    )

    assert baseline is not None and baseline.experiment_id == "old_campaign"
    assert round_index == 1


def test_completion_compares_primary_metric_and_rejects_small_gain(stores):
    datasets, experiments = stores
    datasets.upsert(dataset())
    hp = TrainingHyperParams(epochs=10)
    base = ExperimentRecord(
        experiment_id="base", run_id="run0", task="water_leak", dataset_id="ds", dataset_lineage_root="ds",
        holdout_dataset_id="ds", holdout_locked=True, hypothesis="baseline", hyper_params=hp,
        status="succeeded", metrics={"map50_95": 0.20, "recall": 0.5}, decision="keep",
    )
    experiments.upsert(base)
    candidate = ExperimentRecord(
        experiment_id="candidate", run_id="run1", task="water_leak", dataset_id="ds", dataset_lineage_root="ds",
        holdout_dataset_id="ds", holdout_locked=True, hypothesis="increase epochs", changed_fields=["epochs"],
        hyper_params=hp.model_copy(update={"epochs": 20}), baseline_experiment_id="base",
        budget=ExperimentBudget(min_improvement=0.01),
    )
    experiments.upsert(candidate)

    result = experiment_service.complete_experiment(
        candidate,
        TrainingJob(job_id="job", dataset_id="ds", status="succeeded"),
        {"map50_95": 0.205, "recall": 0.55},
    )
    assert result.improved is False
    assert result.decision == "reject"
    assert result.metric_deltas["map50_95"] == pytest.approx(0.005)
    assert result.stop_reason is not None


def test_structured_memory_aggregates_parameter_effects_and_failure_reasons(stores):
    _, experiments = stores
    hp = TrainingHyperParams(epochs=10, batch=4)
    experiments.upsert(ExperimentRecord(
        experiment_id="gain", run_id="run_gain", task="water_leak", dataset_id="ds_v2",
        dataset_lineage_root="ds", holdout_dataset_id="holdout", holdout_locked=True,
        hypothesis="more epochs", changed_fields=["epochs"], hyper_params=hp.model_copy(update={"epochs": 20}),
        status="succeeded", metrics={"map50_95": 0.35}, metric_deltas={"map50_95": 0.05},
        improved=True, decision="keep", evidence={"metric_source": "locked_holdout"},
    ))
    experiments.upsert(ExperimentRecord(
        experiment_id="confounded", run_id="run_mix", task="water_leak", dataset_id="ds_v3",
        dataset_lineage_root="ds", holdout_dataset_id="holdout", holdout_locked=True,
        hypothesis="larger batch and model", changed_fields=["batch", "base_weights"],
        hyper_params=hp.model_copy(update={"batch": 8, "base_weights": "yolo11s.pt"}),
        status="succeeded", metrics={"map50_95": 0.32}, metric_deltas={"map50_95": -0.03},
        improved=False, decision="reject", stop_reason="map50_95 improvement below 0.005",
        evidence={"metric_source": "locked_holdout"},
    ))
    experiments.upsert(ExperimentRecord(
        experiment_id="infra", run_id="run_fail", task="water_leak", dataset_id="ds_v4",
        dataset_lineage_root="ds", holdout_dataset_id="holdout", holdout_locked=True,
        hypothesis="retry", hyper_params=hp, status="failed", decision="stop",
        stop_reason="Celery worker queue unavailable",
    ))
    experiments.upsert(ExperimentRecord(
        experiment_id="legacy_delta", run_id="run_legacy", task="water_leak", dataset_id="ds_v1",
        dataset_lineage_root="ds", holdout_dataset_id="holdout", holdout_locked=True,
        hypothesis="legacy validation result", changed_fields=["epochs"], hyper_params=hp,
        status="succeeded", metrics={"map50_95": 0.9}, metric_deltas={"map50_95": 0.6},
        improved=True, decision="keep", evidence={"metric_source": "training_validation"},
    ))
    # Same task but a different lineage must never leak into this decision memory.
    experiments.upsert(ExperimentRecord(
        experiment_id="other_lineage", run_id="run_other", task="water_leak", dataset_id="other",
        dataset_lineage_root="other", holdout_dataset_id="other_holdout", holdout_locked=True,
        hypothesis="unrelated", changed_fields=["epochs"], hyper_params=hp,
        status="succeeded", metrics={"map50_95": 0.99}, metric_deltas={"map50_95": 0.7},
        improved=True, decision="keep", evidence={"metric_source": "locked_holdout"},
    ))

    memory = experiment_service.experiment_memory_snapshot("water_leak", "ds")

    assert memory.match_scope == "exact_task_and_dataset_lineage"
    assert memory.total_experiments == 4
    assert memory.comparable_experiments == 2
    assert memory.excluded_experiments == 2
    effects = {item.parameter: item for item in memory.parameter_effects}
    assert effects["epochs"].average_metric_delta == pytest.approx(0.05)
    assert effects["epochs"].trials == 2
    assert effects["epochs"].comparable_trials == 1
    assert effects["batch"].confounded_trials == 1
    assert effects["batch"].comparable_trials == 0
    assert effects["batch"].average_metric_delta is None
    failures = {item.category: item for item in memory.failure_reasons}
    assert failures["infrastructure"].count == 1
    assert failures["optimization_no_gain"].count == 1
    evidence_ids = {item["experiment_id"] for item in memory.experiments}
    assert evidence_ids == {"gain", "confounded"}
    assert "other_lineage" not in evidence_ids
    assert memory.top_configurations[0]["experiment_ids"] == ["gain"]
    assert memory.top_configurations[0]["mean_metric"] == pytest.approx(0.35)


def test_experiment_history_api(monkeypatch, tmp_path: Path):
    experiments = ExperimentStore(directory=tmp_path / "experiments")
    from backend.app.api.routes import training_agent as route
    monkeypatch.setattr(route, "experiment_store", experiments)
    monkeypatch.setattr(route, "best_baseline", lambda task, lineage, metric: experiments.get("api_exp"))
    experiments.upsert(ExperimentRecord(
        experiment_id="api_exp", run_id="run", task="water_leak", dataset_id="ds", dataset_lineage_root="ds",
        holdout_dataset_id="holdout", holdout_locked=True, hypothesis="baseline", hyper_params=TrainingHyperParams(),
        status="succeeded", metrics={"map50_95": 0.3}, decision="keep",
    ))
    client = TestClient(app)
    listing = client.get("/api/training-agent/experiments?task=water_leak")
    best = client.get("/api/training-agent/experiments/best", params={"task": "water_leak", "dataset_lineage_root": "ds"})
    detail = client.get("/api/training-agent/experiments/api_exp")
    assert listing.status_code == 200 and listing.json()[0]["experiment_id"] == "api_exp"
    assert best.status_code == 200 and best.json()["metrics"]["map50_95"] == 0.3
    assert detail.status_code == 200


def test_separated_v2_blocks_train_development_leakage(tmp_path: Path, stores):
    datasets, _ = stores

    def make_dataset(ds_id: str, seed: int, *, role: str, blind: bool = False) -> DatasetVersion:
        root = tmp_path / ds_id
        images = root / "images" / "train"
        labels = root / "labels" / "train"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for index in range(2):
            (images / f"{index}.jpg").write_bytes(bytes([seed, index]) * 64)
            (labels / f"{index}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        yaml_file = root / "data.yaml"
        yaml_file.write_text(
            "\n".join([
                f"path: {root.as_posix()}",
                "train: images/train",
                "val: images/train",
                "nc: 1",
                "names:",
                "- Standing Water",
                "",
            ]),
            encoding="utf-8",
        )
        return DatasetVersion(
            dataset_id=ds_id,
            task="water_leak",
            source_type="external_yolo",
            purpose="training" if role == "none" else "holdout",
            evaluation_role=role,
            blind=blind,
            source_uri=str(root),
            data_yaml_path=str(yaml_file),
            sample_count=2,
            manifest_hash=f"hash-{ds_id}-{tmp_path.name}",
            classes=["Standing Water"],
            is_holdout_locked=role != "none",
        )

    train = datasets.upsert(make_dataset("train_ds", 1, role="none"))
    # 与训练集字节完全相同的开发集：必须被判为泄漏
    dev = datasets.upsert(make_dataset("dev_ds", 1, role="development"))
    release = datasets.upsert(make_dataset("release_ds", 9, role="release", blind=True))
    req = request(
        holdout_dataset_id=dev.dataset_id,
        evaluation_protocol="separated_v2",
        development_dataset_id=dev.dataset_id,
        release_holdout_dataset_id=release.dataset_id,
    )

    with pytest.raises(ValueError, match="separated evaluation leakage check did not pass"):
        experiment_service.validate_experiment_policy(req, train, TrainingHyperParams(epochs=1))
