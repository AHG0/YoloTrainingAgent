from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

from backend.app.api.routes import model_eval as route_module
from backend.app.main import create_app
from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.models.model_eval import ModelVersion, TrainingConfig
from backend.app.services.model_eval.eval_runner import (
    DetectionBox,
    YoloEvalResult,
    evaluate_weights_on_holdout,
    resolve_data_yaml,
)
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
        evaluation_role="release",
        blind=True,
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


def test_evaluate_unregistered_training_weights_on_holdout(tmp_path: Path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    holdout = _dataset()

    class Runner:
        model = None

        def evaluate(self, model, dataset):
            self.model = model
            assert dataset is holdout
            return YoloEvalResult(map50=0.8, recall=0.7)

    runner = Runner()
    result = evaluate_weights_on_holdout(
        weights_path=weights,
        model_name="candidate",
        task="water_leak",
        training_dataset_id="train_v2",
        holdout=holdout,
        runner=runner,
    )

    assert result.map50 == 0.8
    assert runner.model.training_config.dataset_version == "train_v2"
    assert f"weights_path={weights}" in runner.model.training_config.notes


def test_internal_locked_holdout_exports_frozen_ids_as_validation(tmp_path: Path, monkeypatch) -> None:
    import backend.app.services.model_eval.eval_runner as runner_module

    target = tmp_path / "holdout" / "data.yaml"
    target.parent.mkdir(parents=True)
    target.write_text("val: images/val\nnames: [leak]\n", encoding="utf-8")
    captured = []
    result = type("Export", (), {"val_count": 2, "export_root": str(target.parent)})()
    monkeypatch.setattr(runner_module.autolabel_sample_store, "list", lambda: [])
    monkeypatch.setattr(
        runner_module,
        "export_dataset_to_yolo",
        lambda dataset, samples, root: captured.append((dataset, list(samples), root)) or result,
    )
    holdout = DatasetVersion(
        dataset_id="internal_holdout", task="water_leak", purpose="holdout",
        sample_count=2, classes=["leak"], is_holdout_locked=True,
        split=DatasetSplit(holdout_sample_ids=["a", "b"]),
    )

    resolved = resolve_data_yaml(holdout)

    assert resolved == target
    assert captured[0][0].split.val_sample_ids == ["a", "b"]
    assert captured[0][0].split.train_sample_ids == []


def test_external_holdout_combines_all_declared_splits_for_evaluation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    train = tmp_path / "source" / "train" / "images"
    valid = tmp_path / "source" / "valid" / "images"
    train.mkdir(parents=True)
    valid.mkdir(parents=True)
    (train / "a.jpg").write_bytes(b"image")
    (valid / "b.jpg").write_bytes(b"image")
    source = tmp_path / "source" / "data.yaml"
    source.write_text(
        yaml.safe_dump({"train": str(train), "val": str(valid), "names": ["leak"]}),
        encoding="utf-8",
    )
    holdout = DatasetVersion(
        dataset_id="external_holdout", task="water_leak", source_type="external_yolo",
        purpose="holdout", data_yaml_path=str(source), sample_count=2,
        classes=["leak"], is_holdout_locked=True,
    )

    generated = resolve_data_yaml(holdout)
    payload = yaml.safe_load(generated.read_text(encoding="utf-8"))

    assert generated != source
    assert payload["val"] == [str(train.resolve()), str(valid.resolve())]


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
    monkeypatch.setattr(route_module, "model_version_store", versions)
    monkeypatch.setattr(route_module, "dataset_version_store", datasets)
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
    assert report.candidate_metric.f1 == pytest.approx(2 * 0.86 * 0.82 / (0.86 + 0.82))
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


def test_release_report_is_the_only_production_transition(tmp_path: Path, monkeypatch) -> None:
    versions, datasets, _, _, reports = _wire_stores(tmp_path, monkeypatch)
    from backend.app.models.model_eval import DeploymentSuggestion, ModelEvalReport, VersionComparison

    datasets.upsert(_dataset())
    base = _version("base")
    base.stage = "production"
    candidate = _version("candidate")
    versions.upsert(base)
    versions.upsert(candidate)
    report = ModelEvalReport(
        report_id="allowed_report",
        base_version_id=base.version_id,
        candidate_version_id=candidate.version_id,
        holdout_dataset_id="ds_holdout",
        summary="gate passed",
        version_comparison=VersionComparison(
            base_version_id=base.version_id,
            candidate_version_id=candidate.version_id,
            candidate_wins=True,
        ),
        deployment_suggestion=DeploymentSuggestion(
            target_version_id=candidate.version_id,
            decision="promote",
            rationale="all gates passed",
        ),
        deployment_decision="allow",
        audit={"holdout_blind": True},
    )
    reports.upsert(report)
    client = TestClient(create_app())

    direct = candidate.model_copy(update={"stage": "production"})
    assert client.post("/api/model-eval/versions", json=direct.model_dump(mode="json")).status_code == 400
    assert client.post("/api/model-eval/reports/allowed_report/apply").status_code == 200
    assert versions.get("candidate").stage == "production"
    assert versions.get("base").stage == "archived"
    assert reports.get("allowed_report").audit["released_version_id"] == "candidate"
    assert client.post("/api/model-eval/reports/allowed_report/apply").status_code == 400

    rejected = report.model_copy(deep=True)
    rejected.report_id = "rejected_report"
    rejected.deployment_decision = "reject"
    reports.upsert(rejected)
    assert client.post("/api/model-eval/reports/rejected_report/apply").status_code == 400

    dev_only = report.model_copy(deep=True)
    dev_only.report_id = "dev_report"
    dev_only.audit = {}
    reports.upsert(dev_only)
    dev_response = client.post("/api/model-eval/reports/dev_report/apply")
    assert dev_response.status_code == 400
    assert "blind release holdout" in dev_response.json()["detail"]


def test_prediction_batch_preserves_original_sample_ids(tmp_path: Path) -> None:
    from backend.app.services.model_eval.eval_runner import YoloEvaluationRunner

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    images = [image_dir / f"original-{index}.jpg" for index in range(6)]
    for image in images:
        image.write_bytes(b"test")
    predict_calls = []
    def predict(**kwargs):
        predict_calls.append(kwargs)
        return iter([
            SimpleNamespace(path=f"image{index}", boxes=SimpleNamespace(
                xyxy=[[1.0, 2.0, 3.0, 4.0]], cls=[0.0], conf=[0.9]
            ))
            for index, _source in enumerate(kwargs["source"])
        ])
    model = SimpleNamespace(predict=predict)

    boxes = YoloEvaluationRunner()._predict_boxes(model, [image_dir], {0: "leak"}, 0.25)

    assert [box.sample_id for box in boxes] == [f"original-{index}" for index in range(6)]
    # Release evaluation deliberately uses single-image inference. The
    # long-lived Celery worker may still hold allocator state from training;
    # batching here previously caused intermittent CUDA OOM on an 8 GiB GPU.
    assert [len(call["source"]) for call in predict_calls] == [1, 1, 1, 1, 1, 1]
    assert all(call["stream"] is True for call in predict_calls)


def _scored_result(map50_95: float) -> YoloEvalResult:
    return YoloEvalResult(
        map50=map50_95,
        map50_95=map50_95,
        precision=0.5,
        recall=0.5,
        per_class={},
        predictions=[],
        ground_truths=[],
    )


def test_model_eval_requires_blind_release_holdout(tmp_path: Path, monkeypatch) -> None:
    versions, datasets, *_ = _wire_stores(tmp_path, monkeypatch)
    versions.upsert(_version("base"))
    versions.upsert(_version("candidate"))
    dev = _dataset("ds_dev").model_copy(update={"evaluation_role": "development", "blind": False})
    datasets.upsert(dev)
    runner = FakeRunner({"base": _scored_result(0.55), "candidate": _scored_result(0.60)})

    with pytest.raises(ValueError, match="blind release holdout"):
        run_model_evaluation(
            candidate_model_id="candidate",
            base_model_id="base",
            holdout_dataset_id="ds_dev",
            runner=runner,
        )
    assert runner.calls == []


def test_model_eval_release_holdout_is_single_use(tmp_path: Path, monkeypatch) -> None:
    versions, datasets, *_ = _wire_stores(tmp_path, monkeypatch)
    versions.upsert(_version("base"))
    versions.upsert(_version("candidate"))
    versions.upsert(_version("candidate2"))
    datasets.upsert(_dataset())
    runner = FakeRunner({
        "base": _scored_result(0.55),
        "candidate": _scored_result(0.60),
        "candidate2": _scored_result(0.62),
    })

    first = run_model_evaluation(
        candidate_model_id="candidate",
        base_model_id="base",
        holdout_dataset_id="ds_holdout",
        runner=runner,
    )
    assert first.deployment_decision == "allow"
    assert runner.calls == ["base", "candidate"]

    with pytest.raises(ValueError, match="already evaluated"):
        run_model_evaluation(
            candidate_model_id="candidate",
            base_model_id="base",
            holdout_dataset_id="ds_holdout",
            runner=runner,
        )
    with pytest.raises(ValueError, match="sealed"):
        run_model_evaluation(
            candidate_model_id="candidate2",
            base_model_id="base",
            holdout_dataset_id="ds_holdout",
            runner=runner,
        )
    assert runner.calls == ["base", "candidate"]


def test_model_eval_candidate_wins_follows_primary_metric(tmp_path: Path, monkeypatch) -> None:
    versions, datasets, *_ = _wire_stores(tmp_path, monkeypatch)
    versions.upsert(_version("base"))
    versions.upsert(_version("candidate"))
    datasets.upsert(_dataset())
    runner = FakeRunner({
        "base": _scored_result(0.0002828),
        "candidate": _scored_result(0.0000262),
    })

    report = run_model_evaluation(
        candidate_model_id="candidate",
        base_model_id="base",
        holdout_dataset_id="ds_holdout",
        runner=runner,
    )

    assert report.deployment_decision == "reject"
    assert report.version_comparison.candidate_wins is False


def test_model_eval_run_api_rejects_development_holdout(tmp_path: Path, monkeypatch) -> None:
    versions, datasets, *_ = _wire_stores(tmp_path, monkeypatch)
    versions.upsert(_version("base"))
    versions.upsert(_version("candidate"))
    dev = _dataset("ds_dev").model_copy(update={"evaluation_role": "development", "blind": False})
    datasets.upsert(dev)

    response = TestClient(create_app()).post(
        "/api/model-eval/runs",
        json={
            "candidate_model_id": "candidate",
            "base_model_id": "base",
            "holdout_dataset_id": "ds_dev",
        },
    )

    assert response.status_code == 400
    assert "blind release holdout" in response.json()["detail"]
