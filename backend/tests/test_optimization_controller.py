from __future__ import annotations

import pytest

from backend.app.models.experiment import ExperimentBudget, ExperimentRecord
from backend.app.models.training import TrainingHyperParams
from backend.app.models.training_agent import TrainingAgentConstraints
from backend.app.services.experiments import optimization_controller as controller


def _experiment(
    experiment_id: str,
    round_index: int,
    *,
    lr0: float,
    map50_95: float,
    recall: float,
    precision: float | None = None,
    changed_fields: list[str] | None = None,
    metric_source: str = "locked_holdout",
    campaign_id: str = "campaign-a",
    base_weights: str = "yolo11n.pt",
) -> ExperimentRecord:
    return ExperimentRecord(
        experiment_id=experiment_id,
        run_id=f"run-{experiment_id}",
        campaign_id=campaign_id,
        job_id=f"job-{experiment_id}",
        task="water_leak",
        dataset_id="train-v1",
        dataset_lineage_root="train-root",
        holdout_dataset_id="holdout-v1",
        holdout_locked=True,
        round_index=round_index,
        baseline_experiment_id=None,
        hypothesis="test",
        changed_fields=changed_fields or [],
        hyper_params=TrainingHyperParams(
            base_weights=base_weights,
            epochs=10,
            imgsz=640,
            batch=4,
            lr0=lr0,
            patience=5,
            device="0",
            seed=round_index,
            extra={
                "optimizer": "SGD",
                "weight_decay": 0.0005,
                "warmup_epochs": 2.0,
                "mosaic": 1.0,
                "mixup": 0.0,
                "close_mosaic": 10,
            },
        ),
        status="succeeded",
        metrics={
            "map50_95": map50_95,
            "recall": recall,
            "precision": recall if precision is None else precision,
        },
        metric_deltas={
            "map50_95": map50_95 - 0.4,
            "recall": recall - 0.4,
        },
        improved=map50_95 > 0.4,
        decision="keep",
        budget=ExperimentBudget(
            primary_metric="map50_95",
            max_rounds=10,
            max_total_epochs=100,
        ),
        evidence={"metric_source": metric_source},
    )


def test_selection_is_multi_objective_novel_and_auditable(monkeypatch: pytest.MonkeyPatch):
    baseline = _experiment("baseline", 1, lr0=0.01, map50_95=0.4, recall=0.4)
    improved = _experiment(
        "improved",
        2,
        lr0=0.005,
        map50_95=0.55,
        recall=0.62,
        changed_fields=["lr0"],
    )
    incompatible = _experiment(
        "wrong-holdout-source",
        3,
        lr0=0.002,
        map50_95=0.99,
        recall=0.99,
        metric_source="training_validation",
    )
    costs = {"baseline": 0.25, "improved": 0.20}
    monkeypatch.setattr(controller, "_observed_gpu_hours", lambda item: costs.get(item.experiment_id))

    result = controller.select_campaign_candidate(
        improved,
        TrainingAgentConstraints(
            max_epochs=20,
            max_batch=8,
            preferred_model="yolo11n.pt",
            device="0",
            seed=17,
        ),
        remaining_epochs=20,
        history=[baseline, improved, incompatible],
    )

    assert result.mode == "explore"
    assert result.comparable_experiment_ids == ["baseline", "improved"]
    assert result.excluded_experiment_ids == ["wrong-holdout-source"]
    assert result.objective_weights == {
        "map50_95": pytest.approx(0.585),
        "recall": pytest.approx(0.315),
        "gpu_cost": pytest.approx(0.1),
    }
    assert result.ranked_candidates[0].changed_group == "lr0"
    assert result.candidate.lr0 not in {0.01, 0.005}
    assert result.duplicate_candidates_removed >= 1
    assert result.cost_forecast_source == "observed_gpu_hours"
    assert "mAP50-95" in result.rationale and "Recall" in result.rationale
    assert all(item.comparable_neighbors == 2 for item in result.ranked_candidates)
    assert [item.rank for item in result.ranked_candidates] == list(
        range(1, len(result.ranked_candidates) + 1)
    )


def test_selection_filters_legacy_out_of_policy_history():
    current = _experiment("current", 2, lr0=0.01, map50_95=0.5, recall=0.5)
    legacy = _experiment(
        "legacy",
        1,
        lr0=0.1,
        map50_95=0.95,
        recall=0.95,
    )

    result = controller.select_campaign_candidate(
        current,
        TrainingAgentConstraints(
            max_epochs=10,
            max_batch=8,
            preferred_model="yolo11n.pt",
            device="0",
        ),
        remaining_epochs=10,
        history=[legacy, current],
    )

    assert result.anchor_experiment_id == "current"
    assert result.comparable_experiment_ids == ["current"]
    assert result.excluded_experiment_ids == ["legacy"]
    assert 0 < result.candidate.lr0 <= 0.02
    assert result.candidate.batch <= 8
    assert result.candidate.epochs <= 10
    assert result.candidate.patience <= result.candidate.epochs


def test_precision_recall_imbalance_prioritizes_conservative_augmentation():
    current = _experiment(
        "current",
        1,
        lr0=0.01,
        map50_95=0.04,
        recall=0.37,
        precision=0.21,
    )

    result = controller.select_campaign_candidate(
        current,
        TrainingAgentConstraints(
            max_epochs=10,
            max_batch=8,
            preferred_model="yolo11n.pt",
            device="0",
        ),
        remaining_epochs=10,
        history=[current],
    )

    assert result.ranked_candidates[0].changed_group == "augmentation_profile"
    assert controller._augmentation_profile(result.candidate) == "conservative"


def test_large_domain_gap_prioritizes_resolution_probe_before_model_swap():
    current = _experiment(
        "current",
        1,
        lr0=0.01,
        map50_95=0.04,
        recall=0.37,
        precision=0.21,
    )
    current.hyper_params.imgsz = 320
    current.evidence["training_metrics"] = {"map50_95": 0.42}

    result = controller.select_campaign_candidate(
        current,
        TrainingAgentConstraints(max_epochs=10, max_batch=8, device="0"),
        remaining_epochs=10,
        history=[current],
    )

    assert result.ranked_candidates[0].changed_group == "imgsz"
    assert result.candidate.imgsz > 320


def test_failed_candidate_is_not_proposed_again():
    current = _experiment("current", 1, lr0=0.01, map50_95=0.5, recall=0.5)
    failed = _experiment("failed", 2, lr0=0.0001, map50_95=0.0, recall=0.0)
    failed.status = "failed"
    failed.metrics = {}
    failed.stop_reason = "CUDA out of memory"

    result = controller.select_campaign_candidate(
        current,
        TrainingAgentConstraints(
            max_epochs=10,
            max_batch=8,
            preferred_model="yolo11n.pt",
            device="0",
        ),
        remaining_epochs=10,
        history=[current, failed],
    )

    failed_signature = controller._configuration_signature(failed.hyper_params)
    assert failed.experiment_id in result.excluded_experiment_ids
    assert failed_signature not in {
        controller._configuration_signature(item.hyper_params)
        for item in result.ranked_candidates
    }


def test_selection_prioritizes_one_parameter_group_and_is_deterministic():
    first = _experiment("first", 1, lr0=0.01, map50_95=0.40, recall=0.45)
    second = _experiment("second", 2, lr0=0.005, map50_95=0.44, recall=0.50)
    third = _experiment("third", 3, lr0=0.002, map50_95=0.48, recall=0.54)
    constraints = TrainingAgentConstraints(
        max_epochs=10,
        max_batch=8,
        preferred_model="yolo11n.pt",
        device="0",
        seed=9,
    )

    left = controller.select_campaign_candidate(
        third,
        constraints,
        remaining_epochs=10,
        history=[first, second, third],
    )
    right = controller.select_campaign_candidate(
        third,
        constraints,
        remaining_epochs=10,
        history=[first, second, third],
    )

    assert left.mode == "exploit"
    assert left.model_dump(mode="json") == right.model_dump(mode="json")
    assert all(item.changed_group for item in left.ranked_candidates)
    assert len({controller._configuration_signature(item.hyper_params) for item in left.ranked_candidates}) == len(
        left.ranked_candidates
    )


def test_selection_rejects_unapproved_preferred_model():
    current = _experiment("current", 1, lr0=0.01, map50_95=0.5, recall=0.5)
    with pytest.raises(ValueError, match="approved YOLO allowlist"):
        controller.select_campaign_candidate(
            current,
            TrainingAgentConstraints(preferred_model="arbitrary.pt"),
            remaining_epochs=10,
            history=[current],
        )
