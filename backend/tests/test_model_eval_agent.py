"""Model eval agent: 在 LLM 不可用时也要能完整跑通并落 report。"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from backend.app.models.model_eval import (
    ErrorCase,
    EvalMetric,
    ModelVersion,
    TrainingConfig,
)
import backend.app.services.agents.model_eval_agent as agent_module
from backend.app.services.agents.model_eval_agent import run_model_eval_agent
from backend.app.stores.error_case_store import ErrorCaseStore
from backend.app.stores.model_version_store import EvalMetricStore, ModelVersionStore


def _make_version(version_id: str, dataset_version: str = "ds_base") -> ModelVersion:
    return ModelVersion(
        version_id=version_id,
        model_name="yolo_person",
        task="person_detect",
        stage="dev",
        training_config=TrainingConfig(
            dataset_version=dataset_version,
            dataset_size=1000,
            augmentation=["mosaic"],
        ),
    )


def _make_metric(eval_id: str, version_id: str, **scores: float) -> EvalMetric:
    return EvalMetric(eval_id=eval_id, version_id=version_id, dataset_id="valset_x", **scores)


def _make_error(case_id: str, version_id: str, alarm_type: str, error_type: str = "false_positive") -> ErrorCase:
    return ErrorCase(
        case_id=case_id,
        version_id=version_id,
        alarm_type=alarm_type,
        camera_area="A1",
        error_type=error_type,  # type: ignore[arg-type]
    )


def _wire_stores(tmp_path: Path) -> tuple[ModelVersionStore, EvalMetricStore, ErrorCaseStore]:
    return (
        ModelVersionStore(directory=tmp_path / "versions"),
        EvalMetricStore(directory=tmp_path / "metrics"),
        ErrorCaseStore(directory=tmp_path / "errors"),
    )


def test_candidate_wins_when_metrics_improve(tmp_path: Path) -> None:
    versions, metrics, errors = _wire_stores(tmp_path)
    versions.upsert(_make_version("v1"))
    versions.upsert(_make_version("v2", dataset_version="ds_v2"))
    metrics.upsert(_make_metric("v1_eval", "v1", map50=0.80, image_level_fp_rate=0.04, precision=0.85, recall=0.78, f1=0.81))
    metrics.upsert(_make_metric("v2_eval", "v2", map50=0.85, image_level_fp_rate=0.03, precision=0.88, recall=0.82, f1=0.85))
    errors.upsert(_make_error("e1", "v2", "person_detect"))
    errors.upsert(_make_error("e2", "v2", "person_detect"))
    errors.upsert(_make_error("e3", "v2", "water_leak"))

    report_dir = tmp_path / "reports"
    with (
        patch.object(agent_module, "model_version_store", versions),
        patch.object(agent_module, "eval_metric_store", metrics),
        patch.object(agent_module, "error_case_store", errors),
        patch.object(agent_module, "_safe_primary_llm", return_value=None),
        patch.object(agent_module, "_POLICY", {
            "cluster_dimensions": ["alarm_type", "error_type"],
            "metric_promote_thresholds": {"map50_delta": 0.01, "image_level_fp_rate_delta": -0.005},
            "report_dir": str(report_dir),
        }),
    ):
        report = run_model_eval_agent("v1", "v2")

    assert report.version_comparison.candidate_wins is True
    assert report.deployment_suggestion.decision == "promote"
    assert len(report.error_clusters) == 2  # person_detect/FP + water_leak/FP
    assert all(suggestion.needed_samples > 0 for suggestion in report.next_data_suggestions)
    report_file = report_dir / f"{report.report_id}.json"
    assert report_file.exists()


def test_candidate_loses_when_fp_rises(tmp_path: Path) -> None:
    versions, metrics, errors = _wire_stores(tmp_path)
    versions.upsert(_make_version("base"))
    versions.upsert(_make_version("cand"))
    metrics.upsert(_make_metric("base_eval", "base", map50=0.80, image_level_fp_rate=0.04))
    metrics.upsert(_make_metric("cand_eval", "cand", map50=0.805, image_level_fp_rate=0.06))

    with (
        patch.object(agent_module, "model_version_store", versions),
        patch.object(agent_module, "eval_metric_store", metrics),
        patch.object(agent_module, "error_case_store", errors),
        patch.object(agent_module, "_safe_primary_llm", return_value=None),
        patch.object(agent_module, "_POLICY", {
            "cluster_dimensions": ["alarm_type", "error_type"],
            "metric_promote_thresholds": {"map50_delta": 0.01, "image_level_fp_rate_delta": -0.005},
            "report_dir": str(tmp_path / "reports"),
        }),
    ):
        report = run_model_eval_agent("base", "cand")

    assert report.version_comparison.candidate_wins is False
    assert report.deployment_suggestion.decision == "hold"
    assert "mAP50" in report.summary or report.summary  # not empty


def test_missing_version_raises_value_error(tmp_path: Path) -> None:
    versions, metrics, errors = _wire_stores(tmp_path)
    with (
        patch.object(agent_module, "model_version_store", versions),
        patch.object(agent_module, "eval_metric_store", metrics),
        patch.object(agent_module, "error_case_store", errors),
        patch.object(agent_module, "_safe_primary_llm", return_value=None),
    ):
        try:
            run_model_eval_agent("missing_base", "missing_cand")
        except ValueError as exc:
            assert "model version not found" in str(exc) or "base" in str(exc)
        else:
            raise AssertionError("expected ValueError for missing version")
