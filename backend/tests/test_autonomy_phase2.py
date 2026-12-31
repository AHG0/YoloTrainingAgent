from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from backend.app.api.routes import training_agent as training_agent_routes
from backend.app.models.benchmark import BenchmarkRequest, BenchmarkRun, BenchmarkTrial
from backend.app.models.dataset import DatasetLeakageReport, DatasetVersion
from backend.app.models.experiment import CampaignState, ExperimentBudget, ExperimentRecord
from backend.app.models.training import TrainingHyperParams, TrainingJob
from backend.app.models.training_agent import TrainingAgentRequest, TrainingAgentRun
from backend.app.services.benchmarks import benchmark_service
from backend.app.services.datasets import leakage
from backend.app.services.experiments import experiment_service
from backend.app.services.trainer import trainer_service
from backend.app.stores._base import JsonFileStore
from backend.app.stores.dataset_version_store import DatasetVersionStore
from backend.app.stores.experiment_store import ExperimentStore
from backend.app.stores.training_job_store import TrainingJobStore


def _yolo_dataset(root: Path, dataset_id: str, content: bytes, **kwargs) -> DatasetVersion:
    images = root / dataset_id / "images"
    images.mkdir(parents=True)
    (images / "sample.jpg").write_bytes(content)
    data_yaml = root / dataset_id / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": str((root / dataset_id).resolve()), "train": "images", "val": "images", "names": ["water"]}),
        encoding="utf-8",
    )
    return DatasetVersion(
        dataset_id=dataset_id,
        task="water_leak",
        source_type="external_yolo",
        data_yaml_path=str(data_yaml),
        sample_count=1,
        classes=["water"],
        **kwargs,
    )


def _stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    datasets = DatasetVersionStore(directory=tmp_path / "records" / "datasets")
    experiments = ExperimentStore(directory=tmp_path / "records" / "experiments")
    leakages = JsonFileStore(tmp_path / "records" / "leakage", DatasetLeakageReport, "report_id")
    campaigns = JsonFileStore(tmp_path / "records" / "campaigns", CampaignState, "campaign_id")
    monkeypatch.setattr(leakage, "leakage_report_store", leakages)
    monkeypatch.setattr(experiment_service, "dataset_version_store", datasets)
    monkeypatch.setattr(experiment_service, "experiment_store", experiments)
    monkeypatch.setattr(experiment_service, "campaign_state_store", campaigns)
    return datasets, experiments, leakages, campaigns


def test_changed_hyperparameters_split_advanced_parameter_groups() -> None:
    baseline = TrainingHyperParams(
        epochs=4,
        extra={
            "optimizer": "SGD",
            "weight_decay": 0.0005,
            "warmup_epochs": 2.0,
            "mosaic": 1.0,
            "mixup": 0.0,
            "close_mosaic": 10,
        },
    )
    candidate = baseline.model_copy(deep=True)
    candidate.extra.update({
        "optimizer": "AdamW",
        "weight_decay": 0.001,
        "warmup_epochs": 1.0,
        "mosaic": 0.2,
        "close_mosaic": 5,
        "freeze": 5,
    })

    changed = experiment_service.changed_hyperparameter_fields(baseline, candidate)

    assert changed == [
        "optimizer", "weight_decay", "warmup_epochs", "freeze", "augmentation_profile",
    ]


def test_release_holdout_requires_blind_flag() -> None:
    with pytest.raises(ValueError, match="must be blind"):
        DatasetVersion(
            dataset_id="release",
            task="water_leak",
            purpose="holdout",
            evaluation_role="release",
            is_holdout_locked=True,
        )


def test_content_hash_leakage_detects_copied_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, leakages, _ = _stores(tmp_path, monkeypatch)
    training = _yolo_dataset(tmp_path, "train", b"same-image")
    release = _yolo_dataset(
        tmp_path,
        "release",
        b"same-image",
        purpose="holdout",
        evaluation_role="release",
        is_holdout_locked=True,
        blind=True,
    )

    report = leakage.check_dataset_leakage(training, release, content_hash=True)

    assert report.status == "failed"
    assert report.content_hash_checked is True
    assert len(report.overlapping_content_hashes) == 1
    assert leakages.get(report.report_id) is not None


def test_separated_protocol_uses_development_and_keeps_release_blind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets, _, _, _ = _stores(tmp_path, monkeypatch)
    training = datasets.upsert(_yolo_dataset(tmp_path, "train", b"training"))
    development = datasets.upsert(_yolo_dataset(
        tmp_path, "development", b"development", purpose="holdout",
        evaluation_role="development", is_holdout_locked=True,
    ))
    release = datasets.upsert(_yolo_dataset(
        tmp_path, "release", b"release", purpose="holdout",
        evaluation_role="release", is_holdout_locked=True, blind=True,
    ))
    request = TrainingAgentRequest(
        task="water_leak",
        campaign_id="separated_campaign",
        mode="execute",
        use_llm_planner=False,
        dataset_id=training.dataset_id,
        development_dataset_id=development.dataset_id,
        release_holdout_dataset_id=release.dataset_id,
        evaluation_protocol="separated_v2",
    )

    resolved, baseline, changed, round_index = experiment_service.validate_experiment_policy(
        request, training, TrainingHyperParams(epochs=2, patience=2)
    )
    record = experiment_service.create_experiment(
        "run_separated", request, training, TrainingHyperParams(epochs=2, patience=2), "bounded test"
    )

    assert resolved.dataset_id == development.dataset_id
    assert baseline is None and changed == [] and round_index == 1
    assert record.evaluation_protocol == "separated_v2"
    assert record.development_dataset_id == development.dataset_id
    assert record.release_holdout_dataset_id == release.dataset_id
    assert record.evidence["release_holdout_blind"] is True
    assert [item["status"] for item in record.evidence["leakage_reports"]] == ["passed"] * 3


def test_optuna_arm_stays_inside_registered_bounds() -> None:
    request = BenchmarkRequest(
        task="water_leak",
        dataset_id="train",
        development_dataset_id="development",
        release_holdout_dataset_id="release",
        seeds=[7],
        epochs_per_trial=4,
        max_batch=8,
    )
    benchmark = BenchmarkRun(request=request, trials=[
        BenchmarkTrial(
            strategy="optuna_tpe",
            seed=0,
            status="succeeded",
            metric=0.5,
            hyper_params=TrainingHyperParams(
                base_weights="yolo11n.pt", epochs=4, imgsz=320, batch=8,
                lr0=0.01, patience=4,
            ),
        )
    ])

    candidate = benchmark_service._optuna_candidate(benchmark, seed=7)

    assert candidate.epochs == 4
    assert candidate.batch <= 8
    assert candidate.lr0 <= 0.02
    assert candidate.patience <= candidate.epochs


def test_benchmark_launches_one_trial_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets, _, _, _ = _stores(tmp_path, monkeypatch)
    stores = {
        "benchmark_store": JsonFileStore(tmp_path / "records" / "benchmarks", BenchmarkRun, "benchmark_id"),
        "dataset_version_store": datasets,
    }
    for name, store in stores.items():
        monkeypatch.setattr(benchmark_service, name, store)
    datasets.upsert(_yolo_dataset(tmp_path, "train", b"training"))
    datasets.upsert(_yolo_dataset(
        tmp_path, "development", b"development", purpose="holdout",
        evaluation_role="development", is_holdout_locked=True,
    ))
    datasets.upsert(_yolo_dataset(
        tmp_path, "release", b"release", purpose="holdout",
        evaluation_role="release", is_holdout_locked=True, blind=True,
    ))
    benchmark = benchmark_service.create_benchmark(BenchmarkRequest(
        task="water_leak", dataset_id="train", development_dataset_id="development",
        release_holdout_dataset_id="release", strategies=["fixed", "optuna_tpe"], seeds=[0],
        epochs_per_trial=2, max_batch=8,
    ))
    launched: list[TrainingAgentRequest] = []

    def launcher(request: TrainingAgentRequest) -> TrainingAgentRun:
        launched.append(request)
        return TrainingAgentRun(run_id="run_fixed", status="submitted", request=request)

    advanced = benchmark_service.advance_benchmark(benchmark.benchmark_id, launcher=launcher)

    assert len(launched) == 1
    assert launched[0].planner_strategy == "fixed"
    assert launched[0].evaluation_protocol == "separated_v2"
    assert launched[0].candidate_hyper_params is not None
    assert advanced.trials[0].status == "submitted"
    assert advanced.trials[1].status == "pending"


def test_campaign_state_stops_after_configured_no_improvement_patience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, experiments, _, campaigns = _stores(tmp_path, monkeypatch)
    jobs = TrainingJobStore(directory=tmp_path / "records" / "jobs")
    monkeypatch.setattr(experiment_service, "training_job_store", jobs)
    budget = ExperimentBudget(
        max_rounds=5,
        max_total_epochs=50,
        no_improvement_patience=2,
        max_gpu_hours=10,
    )
    for index in (1, 2, 3):
        job = jobs.upsert(TrainingJob(
            job_id=f"job_{index}", dataset_id="train", status="succeeded", elapsed_ms=3_600_000,
        ))
        experiments.upsert(ExperimentRecord(
            experiment_id=f"exp_{index}", run_id=f"run_{index}", campaign_id="campaign_control",
            job_id=job.job_id, task="water_leak", dataset_id="train", dataset_lineage_root="train",
            holdout_dataset_id="development", holdout_locked=True,
            development_dataset_id="development", release_holdout_dataset_id="release",
            evaluation_protocol="separated_v2", round_index=index, hypothesis="bounded",
            hyper_params=TrainingHyperParams(epochs=2, patience=2), status="succeeded",
            metrics={"map50_95": 0.4 - index * 0.01}, improved=False, decision="reject", budget=budget,
            evidence={"metric_source": "development_validation"},
        ))

    state = experiment_service.sync_campaign_state("campaign_control")

    assert state is not None
    assert state.status == "stopped"
    assert state.next_action == "stop"
    assert state.used_gpu_hours == pytest.approx(3.0)
    assert state.consecutive_no_improvement == 2
    assert state.best_experiment_id == "exp_1"
    assert state.best_metric == pytest.approx(0.39)
    assert "连续无提升次数已达上限" in (state.stop_reason or "")
    assert campaigns.get("campaign_control") is not None


def test_terminal_campaign_cannot_be_reopened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets, _, _, campaigns = _stores(tmp_path, monkeypatch)
    training = datasets.upsert(_yolo_dataset(tmp_path, "train", b"training"))
    release = datasets.upsert(_yolo_dataset(
        tmp_path, "release", b"release", purpose="holdout",
        evaluation_role="release", is_holdout_locked=True, blind=True,
    ))
    campaigns.upsert(CampaignState(
        campaign_id="closed_campaign",
        task="water_leak",
        dataset_id=training.dataset_id,
        status="stopped",
        stop_reason="GPU-hour budget exhausted",
    ))
    request = TrainingAgentRequest(
        task="water_leak",
        campaign_id="closed_campaign",
        mode="execute",
        use_llm_planner=False,
        dataset_id=training.dataset_id,
        development_dataset_id=training.dataset_id,
        release_holdout_dataset_id=release.dataset_id,
        evaluation_protocol="separated_v2",
    )

    with pytest.raises(ValueError, match="campaign is terminal"):
        experiment_service.validate_experiment_policy(
            request, training, TrainingHyperParams(epochs=2, patience=2)
        )


def test_campaign_allows_only_one_active_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets, experiments, _, _ = _stores(tmp_path, monkeypatch)
    training = datasets.upsert(_yolo_dataset(tmp_path, "train", b"training"))
    release = datasets.upsert(_yolo_dataset(
        tmp_path, "release", b"release", purpose="holdout",
        evaluation_role="release", is_holdout_locked=True, blind=True,
    ))
    budget = ExperimentBudget(max_rounds=3, max_total_epochs=10)
    experiments.upsert(ExperimentRecord(
        experiment_id="active_exp",
        run_id="active_run",
        campaign_id="sequential_campaign",
        task="water_leak",
        dataset_id=training.dataset_id,
        dataset_lineage_root=training.dataset_id,
        holdout_dataset_id=training.dataset_id,
        holdout_locked=True,
        development_dataset_id=training.dataset_id,
        release_holdout_dataset_id=release.dataset_id,
        evaluation_protocol="separated_v2",
        hypothesis="active",
        hyper_params=TrainingHyperParams(epochs=2, patience=2),
        status="running",
        budget=budget,
        evidence={"metric_source": "development_validation"},
    ))
    request = TrainingAgentRequest(
        task="water_leak",
        campaign_id="sequential_campaign",
        mode="execute",
        use_llm_planner=False,
        dataset_id=training.dataset_id,
        development_dataset_id=training.dataset_id,
        release_holdout_dataset_id=release.dataset_id,
        evaluation_protocol="separated_v2",
        experiment_budget=budget,
    )

    with pytest.raises(ValueError, match="already has an active experiment"):
        experiment_service.validate_experiment_policy(
            request, training, TrainingHyperParams(epochs=2, patience=2)
        )


def test_benchmark_recovers_a_failed_trial_after_evaluation_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_store = JsonFileStore(tmp_path / "runs", TrainingAgentRun, "run_id")
    experiment_store = ExperimentStore(directory=tmp_path / "experiments")
    job_store = TrainingJobStore(directory=tmp_path / "jobs")
    request = TrainingAgentRequest(
        task="water_leak",
        mode="execute",
        benchmark_id="benchmark_retry",
        benchmark_trial_id="trial_retry",
    )
    run_store.upsert(TrainingAgentRun(
        run_id="run_retry", status="completed", request=request,
        experiment_id="exp_retry", job_id="job_retry",
    ))
    job_store.upsert(TrainingJob(
        job_id="job_retry", dataset_id="train", task="water_leak",
        status="succeeded", elapsed_ms=1234,
    ))
    experiment_store.upsert(ExperimentRecord(
        experiment_id="exp_retry", run_id="run_retry", campaign_id="campaign_retry",
        job_id="job_retry", task="water_leak", dataset_id="train",
        dataset_lineage_root="train", holdout_dataset_id="train", holdout_locked=True,
        development_dataset_id="train", release_holdout_dataset_id="release",
        evaluation_protocol="separated_v2", hypothesis="recovered",
        hyper_params=TrainingHyperParams(epochs=2), status="succeeded",
        metrics={"map50_95": 0.55}, decision="keep",
        evidence={"metric_source": "development_validation"},
    ))
    benchmark = BenchmarkRun(
        benchmark_id="benchmark_retry",
        request=BenchmarkRequest(
            task="water_leak", dataset_id="train", development_dataset_id="train",
            release_holdout_dataset_id="release", strategies=["optuna_tpe"], seeds=[0],
            epochs_per_trial=2,
        ),
        status="running",
        trials=[BenchmarkTrial(
            trial_id="trial_retry", strategy="optuna_tpe", seed=0,
            status="failed", run_id="run_retry", experiment_id="exp_retry", job_id="job_retry",
            error="CUDA out of memory",
        )],
    )
    monkeypatch.setattr(benchmark_service, "training_agent_run_store", run_store)
    monkeypatch.setattr(benchmark_service, "experiment_store", experiment_store)
    monkeypatch.setattr(benchmark_service, "training_job_store", job_store)

    benchmark_service._refresh_trials(benchmark)

    assert benchmark.trials[0].status == "succeeded"
    assert benchmark.trials[0].metric == pytest.approx(0.55)
    assert benchmark.trials[0].elapsed_ms == 1234
    assert benchmark.trials[0].error is None


def test_benchmark_clears_stale_error_from_succeeded_trial() -> None:
    benchmark = BenchmarkRun(
        benchmark_id="benchmark_stale_error",
        request=BenchmarkRequest(
            task="water_leak", dataset_id="train", development_dataset_id="train",
            release_holdout_dataset_id="release", strategies=["fixed"], seeds=[0],
            epochs_per_trial=2,
        ),
        status="completed",
        trials=[BenchmarkTrial(
            strategy="fixed", seed=0, status="succeeded", metric=0.4,
            error="historical infrastructure error",
        )],
    )

    benchmark_service._refresh_trials(benchmark)

    assert benchmark.trials[0].error is None


def test_benchmark_lift_uses_paired_seeds_and_release_candidate_must_be_kept(monkeypatch) -> None:
    request = BenchmarkRequest(
        task="water_leak", dataset_id="train", development_dataset_id="development",
        release_holdout_dataset_id="release", strategies=["agent", "fixed"], seeds=[0, 1],
        epochs_per_trial=2,
    )
    benchmark = BenchmarkRun(request=request, trials=[
        BenchmarkTrial(strategy="agent", seed=0, status="succeeded", metric=0.6, experiment_id="agent_keep"),
        BenchmarkTrial(strategy="fixed", seed=0, status="succeeded", metric=0.5, experiment_id="fixed_reject"),
        # An unpaired high fixed score must not distort the paired Agent lift.
        BenchmarkTrial(strategy="fixed", seed=1, status="succeeded", metric=0.9, experiment_id="fixed_unpaired"),
        BenchmarkTrial(strategy="agent", seed=1, status="failed", error="training failed"),
    ])
    experiments = {
        "agent_keep": ExperimentRecord(
            experiment_id="agent_keep", run_id="a", task="water_leak", dataset_id="train",
            dataset_lineage_root="train", holdout_dataset_id="development", holdout_locked=True,
            hypothesis="agent", hyper_params=TrainingHyperParams(epochs=2), status="succeeded",
            metrics={"map50_95": 0.6}, decision="keep",
        ),
        "fixed_reject": ExperimentRecord(
            experiment_id="fixed_reject", run_id="f0", task="water_leak", dataset_id="train",
            dataset_lineage_root="train", holdout_dataset_id="development", holdout_locked=True,
            hypothesis="fixed", hyper_params=TrainingHyperParams(epochs=2), status="succeeded",
            metrics={"map50_95": 0.5}, decision="reject",
        ),
        "fixed_unpaired": ExperimentRecord(
            experiment_id="fixed_unpaired", run_id="f1", task="water_leak", dataset_id="train",
            dataset_lineage_root="train", holdout_dataset_id="development", holdout_locked=True,
            hypothesis="fixed", hyper_params=TrainingHyperParams(epochs=2), status="succeeded",
            metrics={"map50_95": 0.9}, decision="reject",
        ),
    }
    monkeypatch.setattr(benchmark_service.experiment_store, "get", experiments.get)

    summary = benchmark_service._summary(benchmark)

    assert summary["agent_lift_vs_fixed"] == pytest.approx(0.1)
    assert summary["paired_comparisons"]["fixed"]["paired_seeds"] == [0]
    assert summary["paired_comparisons"]["fixed"]["paired_count"] == 1
    assert summary["paired_comparisons"]["fixed"]["wins"] == 1
    assert summary["paired_comparisons"]["fixed"]["ties"] == 0
    assert summary["paired_comparisons"]["fixed"]["losses"] == 0
    assert summary["best_observed_experiment_id"] == "fixed_unpaired"
    assert summary["release_candidate_experiment_id"] == "agent_keep"
    assert summary["release_candidate_basis"] == "development_evaluation"
    assert summary["release_evaluation_status"] == "pending"
    assert summary["statistical_evidence"]["status"] == "insufficient_paired_seeds"
    assert summary["statistical_evidence"]["release_gate_eligible"] is False
    assert summary["paired_comparisons"]["fixed"]["confidence_interval_95"]["sample_size"] == 1


def test_benchmark_request_rejects_negative_seed_before_trial_construction() -> None:
    with pytest.raises(ValueError, match="seeds must be non-negative"):
        BenchmarkRequest(
            task="water_leak", dataset_id="train", development_dataset_id="development",
            release_holdout_dataset_id="release", seeds=[-1],
        )


def test_benchmark_deduplicates_training_validation_leakage_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets, _, _, _ = _stores(tmp_path, monkeypatch)
    training = datasets.upsert(_yolo_dataset(tmp_path, "train", b"training"))
    release = datasets.upsert(_yolo_dataset(
        tmp_path, "release", b"release", purpose="holdout",
        evaluation_role="release", is_holdout_locked=True, blind=True,
    ))
    benchmarks = JsonFileStore(tmp_path / "benchmarks", BenchmarkRun, "benchmark_id")
    monkeypatch.setattr(benchmark_service, "dataset_version_store", datasets)
    monkeypatch.setattr(benchmark_service, "benchmark_store", benchmarks)

    benchmark = benchmark_service.create_benchmark(BenchmarkRequest(
        task="water_leak", dataset_id=training.dataset_id,
        development_dataset_id=training.dataset_id,
        release_holdout_dataset_id=release.dataset_id,
        strategies=["fixed"], seeds=[0], epochs_per_trial=2,
    ))

    assert len(benchmark.summary["leakage_report_ids"]) == 1


def test_paired_benchmark_requires_decision_ready_evidence_before_blind_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = DatasetVersionStore(directory=tmp_path / "datasets")
    experiments = ExperimentStore(directory=tmp_path / "experiments")
    jobs = TrainingJobStore(directory=tmp_path / "jobs")
    benchmarks = JsonFileStore(tmp_path / "benchmarks", BenchmarkRun, "benchmark_id")
    release = datasets.upsert(_yolo_dataset(
        tmp_path, "release_ready", b"release", purpose="holdout",
        evaluation_role="release", is_holdout_locked=True, blind=True,
    ))
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"test weights")
    trials: list[BenchmarkTrial] = []
    for seed in range(5):
        for strategy, metric in (("agent", 0.62 + seed * 0.01), ("fixed", 0.52 + seed * 0.01)):
            experiment_id = f"exp_{strategy}_{seed}"
            job_id = f"job_{strategy}_{seed}"
            jobs.upsert(TrainingJob(
                job_id=job_id,
                dataset_id="train",
                task="water_leak",
                status="succeeded",
                weights_path=str(weights),
                result_metrics={"map50_95": metric},
            ))
            experiments.upsert(ExperimentRecord(
                experiment_id=experiment_id,
                run_id=f"run_{strategy}_{seed}",
                campaign_id=f"campaign_{strategy}_{seed}",
                job_id=job_id,
                task="water_leak",
                dataset_id="train",
                dataset_lineage_root="train",
                holdout_dataset_id="development",
                holdout_locked=True,
                development_dataset_id="development",
                release_holdout_dataset_id=release.dataset_id,
                evaluation_protocol="separated_v2",
                hypothesis="paired benchmark",
                hyper_params=TrainingHyperParams(epochs=2),
                status="succeeded",
                metrics={"map50_95": metric},
                decision="keep",
                evidence={"metric_source": "development_validation"},
            ))
            trials.append(BenchmarkTrial(
                strategy=strategy,
                seed=seed,
                status="succeeded",
                metric=metric,
                experiment_id=experiment_id,
                job_id=job_id,
            ))
    benchmark = BenchmarkRun(
        benchmark_id="benchmark_release_ready",
        request=BenchmarkRequest(
            task="water_leak",
            dataset_id="train",
            development_dataset_id="development",
            release_holdout_dataset_id=release.dataset_id,
            strategies=["agent", "fixed"],
            seeds=list(range(5)),
            epochs_per_trial=2,
            minimum_evidence_seeds=5,
        ),
        status="completed",
        trials=trials,
    )
    for name, store in {
        "benchmark_store": benchmarks,
        "dataset_version_store": datasets,
        "experiment_store": experiments,
        "training_job_store": jobs,
    }.items():
        monkeypatch.setattr(benchmark_service, name, store)
    benchmark.summary = benchmark_service._summary(benchmark)
    benchmarks.upsert(benchmark)

    comparison = benchmark.summary["paired_comparisons"]["fixed"]
    assert benchmark.summary["statistical_evidence"]["status"] == "decision_ready"
    assert benchmark.summary["release_gate_eligible"] is True
    assert comparison["paired_count"] == 5
    assert comparison["confidence_interval_95"]["lower"] == pytest.approx(0.1)
    assert comparison["conclusion"] == "agent_superior"
    assert comparison["sign_test_p_value"] == pytest.approx(0.0625)
    assert comparison["sign_test_p_value_adjusted"] == pytest.approx(0.0625)
    assert comparison["robust_sensitivity_conclusion"] == "inconclusive"
    assert benchmark.summary["statistical_evidence"]["multiplicity_correction"].startswith("Bonferroni")

    queued = benchmark_service.queue_release_evaluation(
        benchmark.benchmark_id, task_id="release-task-1"
    )
    assert queued.summary["release_evaluation_status"] == "queued"
    # Recomputing summary on a duplicate request must not rewind queued state.
    duplicate = benchmark_service.queue_release_evaluation(
        benchmark.benchmark_id, task_id="release-task-2"
    )
    assert duplicate.summary["release_evaluation_status"] == "queued"
    assert duplicate.summary["release_evaluation_task_id"] == "release-task-1"

    stale_called = False

    def stale_evaluator(**_kwargs):
        nonlocal stale_called
        stale_called = True
        raise AssertionError("stale task must not evaluate the release holdout")

    stale = benchmark_service.evaluate_benchmark_release(
        benchmark.benchmark_id,
        task_id="release-task-2",
        evaluator=stale_evaluator,
    )
    assert stale.summary["release_evaluation_status"] == "queued"
    assert stale_called is False

    evaluated = benchmark_service.evaluate_benchmark_release(
        benchmark.benchmark_id,
        task_id="release-task-1",
        evaluator=lambda **_kwargs: SimpleNamespace(
            map50=0.64,
            map50_95=0.63,
            precision=0.70,
            recall=0.60,
            raw={"source": "blind-test"},
        ),
    )
    assert evaluated.summary["release_evaluation_status"] == "succeeded"
    assert evaluated.summary["release_evaluation"]["decision"] == "allow"
    assert evaluated.summary["release_evaluation"]["holdout_dataset_id"] == release.dataset_id
    assert evaluated.summary["release_holdout_used_for_tuning"] is False
    preserved = benchmark_service.fail_release_evaluation(
        benchmark.benchmark_id,
        "late stale failure",
        task_id="release-task-2",
    )
    assert preserved.summary["release_evaluation_status"] == "succeeded"


def test_release_evaluation_rejects_insufficient_paired_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmarks = JsonFileStore(tmp_path / "benchmarks", BenchmarkRun, "benchmark_id")
    benchmark = BenchmarkRun(
        benchmark_id="benchmark_insufficient",
        request=BenchmarkRequest(
            task="water_leak",
            dataset_id="train",
            development_dataset_id="development",
            release_holdout_dataset_id="release",
            strategies=["agent", "fixed"],
            seeds=[0],
        ),
        status="completed",
        trials=[
            BenchmarkTrial(
                strategy="agent", seed=0, status="succeeded", metric=0.5,
                experiment_id="candidate",
            ),
            BenchmarkTrial(strategy="fixed", seed=0, status="succeeded", metric=0.4),
        ],
        summary={
            "release_candidate_experiment_id": "candidate",
            "release_evaluation_status": "pending",
        },
    )
    benchmarks.upsert(benchmark)
    monkeypatch.setattr(benchmark_service, "benchmark_store", benchmarks)
    candidate = ExperimentRecord(
        experiment_id="candidate", run_id="run", task="water_leak",
        dataset_id="train", dataset_lineage_root="train",
        holdout_dataset_id="development", holdout_locked=True,
        hypothesis="insufficient", hyper_params=TrainingHyperParams(epochs=2),
        status="succeeded", metrics={"map50_95": 0.5}, decision="keep",
    )
    monkeypatch.setattr(
        benchmark_service.experiment_store,
        "get",
        lambda item_id: candidate if item_id == "candidate" else None,
    )

    with pytest.raises(ValueError, match="not release-eligible"):
        benchmark_service.queue_release_evaluation(
            benchmark.benchmark_id, task_id="should-not-queue"
        )


@pytest.mark.parametrize("status", ["queued", "running", "succeeded", "rejected"])
def test_release_evaluation_api_is_idempotent_for_existing_attempt(
    status: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = BenchmarkRun(
        benchmark_id=f"benchmark_{status}",
        request=BenchmarkRequest(
            task="water_leak",
            dataset_id="train",
            development_dataset_id="development",
            release_holdout_dataset_id="release",
            strategies=["agent", "fixed"],
            seeds=list(range(5)),
        ),
        status="completed",
        summary={"release_evaluation_status": status},
    )
    monkeypatch.setattr(
        training_agent_routes.benchmark_store,
        "get",
        lambda benchmark_id: benchmark if benchmark_id == benchmark.benchmark_id else None,
    )

    def must_not_check_queue() -> bool:
        raise AssertionError("an idempotent request must not depend on current queue health")

    monkeypatch.setattr(trainer_service, "training_queue_available", must_not_check_queue)

    returned = training_agent_routes.evaluate_training_benchmark_release(
        benchmark.benchmark_id
    )

    assert returned is benchmark
