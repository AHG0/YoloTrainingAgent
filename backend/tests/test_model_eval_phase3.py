from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.app.api.routes import model_eval as route_module
from backend.app.main import create_app
from backend.app.models.dataset import DatasetVersion
from backend.app.models.model_eval import ModelVersion, TrainingConfig
from backend.app.services.model_eval.eval_runner import DetectionBox, YoloEvalResult
from backend.app.services.model_eval.eval_service import run_model_evaluation
from backend.app.stores.dataset_version_store import DatasetVersionStore
from backend.app.stores.error_case_store import ErrorCaseStore
from backend.app.stores.model_eval_report_store import ModelEvalReportStore
from backend.app.stores.model_version_store import EvalMetricStore, ModelVersionStore


def _version(version_id: str, dataset_id: str = "ds_train") -> ModelVersion:
    return ModelVersion(
        version_id=version_id,
        model_name="yolo_water_leak",
        task="water_leak",
        stage="staging",
        training_config=TrainingConfig(
            dataset_version=dataset_id,
            dataset_size=10,
            notes=f"weights_path=data/agent_shared/training_jobs/weights/{version_id}.pt",
        ),
    )


def _dataset(dataset_id: str = "ds_holdout") -> DatasetVersion:
    return DatasetVersion(
        dataset_id=dataset_id,
        task="water_leak",
        source_type="external_yolo",
        purpose="holdout",
        data_yaml_path="data/agent_shared/dataset_exports/ds_holdout/data.yaml",
        sample_count=3,
        classes=["leak", "person"],
        is_holdout_locked=True,
    )


class FakeRunner:
    def __init__(self, results: dict[str, YoloEvalResult]) -> None:
        self.results = results
        self.calls: list[str] = []

    def evaluate(self, model: ModelVersion, holdout: DatasetVersion) -> YoloEvalResult:
        self.calls.append(model.version_id)
        return self.results[model.version_id]


def _wire_stores(tmp_path: Path, monkeypatch):
    versions = ModelVersionStore(directory=tmp_path / "versions")
    datasets = DatasetVersionStore(directory=tmp_path / "datasets")
    metrics = EvalMetricStore(directory=tmp_path / "metrics")
    errors = ErrorCaseStore(directory=tmp_path / "errors")
    reports = ModelEvalReportStore(directory=tmp_path / "reports")

    import backend.app.services.model_eval.eval_service as service

    monkeypatch.setattr(service, "model_version_store", versions)
    monkeypatch.setattr(service, "dataset_version_store", datasets)
    monkeypatch.setattr(service, "eval_metric_store", metrics)
    monkeypatch.setattr(service, "error_case_store", errors)
    monkeypatch.setattr(service, "model_eval_report_store", reports)
    monkeypatch.setattr(route_module, "model_eval_report_store", reports)
    monkeypatch.setattr(route_module, "error_case_store", errors)
    return versions, datasets, metrics, errors, reports


def test_model_eval_rejects_same_model_before_inference(tmp_path: Path, monkeypatch) -> None:
    versions, datasets, *_ = _wire_stores(tmp_path, monkeypatch)
    versions.upsert(_version("same"))
    datasets.upsert(_dataset())
    runner = FakeRunner({})

    with pytest.raises(ValueError, match="must be different"):
        run_model_evaluation(
            candidate_model_id="same",
            base_model_id="same",
            holdout_dataset_id="ds_holdout",
            runner=runner,
        )

    assert runner.calls == []


def test_model_eval_allows_candidate_when_metrics_and_errors_improve(tmp_path: Path, monkeypatch) -> None:
    versions, datasets, metrics, errors, reports = _wire_stores(tmp_path, monkeypatch)
    versions.upsert(_version("base"))
    versions.upsert(_version("candidate"))
    datasets.upsert(_dataset())

    base = YoloEvalResult(
        map50=0.80,
        map50_95=0.55,
        precision=0.80,
        recall=0.70,
        per_class={"leak": {"precision": 0.80, "recall": 0.70}},
        predictions=[],
        ground_truths=[
            DetectionBox(sample_id="img1", class_name="leak", bbox=[10, 10, 30, 30]),
            DetectionBox(sample_id="img2", class_name="leak", bbox=[10, 10, 30, 30]),
        ],
    )
    candidate = YoloEvalResult(
        map50=0.86,
        map50_95=0.60,
        precision=0.86,
        recall=0.82,
        per_class={"leak": {"precision": 0.86, "recall": 0.82}},
        predictions=[
            DetectionBox(sample_id="img1", class_name="leak", confidence=0.9, bbox=[10, 10, 30, 30]),
            DetectionBox(sample_id="img2", class_name="leak", confidence=0.8, bbox=[11, 11, 31, 31]),
        ],
        ground_truths=base.ground_truths,
    )

    report = run_model_evaluation(
        candidate_model_id="candidate",
        base_model_id="base",
        holdout_dataset_id="ds_holdout",
        runner=FakeRunner({"base": base, "candidate": candidate}),
        critical_classes=["leak"],
    )

    assert report.deployment_decision == "allow"
    assert report.candidate_metric is not None
    assert report.candidate_metric.map50_95 == 0.60
    assert report.base_metric is not None
    assert report.version_comparison.metric_deltas["map50_95_delta"] == 0.05
    assert report.error_case_ids == []
    assert metrics.by_version("candidate")[0].extra["per_class"]["leak"]["recall"] == 0.82
    assert reports.get(report.report_id) is not None
    assert errors.by_report(report.report_id) == []


def test_model_eval_rejects_candidate_on_gate_risks_and_persists_error_cases(
    tmp_path: Path, monkeypatch
) -> None:
    versions, datasets, _, errors, _ = _wire_stores(tmp_path, monkeypatch)
    versions.upsert(_version("base"))
    versions.upsert(_version("candidate"))
    datasets.upsert(_dataset())

    ground_truths = [
        DetectionBox(sample_id="img1", class_name="leak", bbox=[10, 10, 30, 30]),
        DetectionBox(sample_id="img2", class_name="leak", bbox=[40, 40, 70, 70]),
    ]
    base = YoloEvalResult(
        map50=0.80,
        map50_95=0.60,
        precision=0.80,
        recall=0.80,
        per_class={"leak": {"precision": 0.80, "recall": 0.80}},
        predictions=[
            DetectionBox(sample_id="img1", class_name="leak", confidence=0.9, bbox=[10, 10, 30, 30]),
            DetectionBox(sample_id="img2", class_name="leak", confidence=0.9, bbox=[40, 40, 70, 70]),
        ],
        ground_truths=ground_truths,
    )
    candidate = YoloEvalResult(
        map50=0.70,
        map50_95=0.55,
        precision=0.50,
        recall=0.60,
        per_class={"leak": {"precision": 0.50, "recall": 0.74}},
        predictions=[
            DetectionBox(sample_id="img1", class_name="leak", confidence=0.4, bbox=[80, 80, 100, 100]),
        ],
        ground_truths=ground_truths,
    )

    report = run_model_evaluation(
        candidate_model_id="candidate",
        base_model_id="base",
        holdout_dataset_id="ds_holdout",
        runner=FakeRunner({"base": base, "candidate": candidate}),
        critical_classes=["leak"],
    )

    assert report.deployment_decision == "reject"
    assert any("mAP50-95" in reason for reason in report.gate_reasons)
    assert any("Recall" in reason for reason in report.gate_reasons)
    persisted_errors = errors.by_report(report.report_id)
    assert {case.error_type for case in persisted_errors} == {"false_positive", "false_negative"}
    assert len(report.error_case_ids) == len(persisted_errors)


def test_model_eval_run_api_and_report_error_queries(tmp_path: Path, monkeypatch) -> None:
    _wire_stores(tmp_path, monkeypatch)

    from backend.app.models.model_eval import (
        DeploymentSuggestion,
        EvalMetric,
        ModelEvalReport,
        VersionComparison,
    )

    fake_report = ModelEvalReport(
        report_id="report_api",
        base_version_id="base",
        candidate_version_id="candidate",
        holdout_dataset_id="ds_holdout",
        summary="ok",
        version_comparison=VersionComparison(
            base_version_id="base",
            candidate_version_id="candidate",
            metric_deltas={"map50_95_delta": 0.02},
            candidate_wins=True,
        ),
        deployment_suggestion=DeploymentSuggestion(
            target_version_id="candidate",
            decision="promote",
            rationale="gate passed",
        ),
        deployment_decision="allow",
        candidate_metric=EvalMetric(
            eval_id="report_api_candidate",
            version_id="candidate",
            dataset_id="ds_holdout",
            map50=0.8,
            map50_95=0.6,
        ),
    )

    def fake_run(**kwargs):
        assert kwargs["candidate_model_id"] == "candidate"
        return fake_report

    monkeypatch.setattr(route_module, "run_model_evaluation", fake_run)
    route_module.model_eval_report_store.upsert(fake_report)

    client = TestClient(create_app())
    response = client.post(
        "/api/model-eval/runs",
        json={
            "candidate_model_id": "candidate",
            "base_model_id": "base",
            "holdout_dataset_id": "ds_holdout",
        },
    )

    assert response.status_code == 200
    assert response.json()["deployment_decision"] == "allow"
    assert client.get("/api/model-eval/reports/report_api").status_code == 200
    assert client.get("/api/model-eval/errors?report_id=report_api").status_code == 200
