from pathlib import Path

import pytest

from backend.app.models.training_agent import TrainingAgentConstraints
from backend.app.services.agents.training_decision_space import (
    final_action_schema,
    load_training_decision_space,
    validate_decision,
    validate_recoverable_decision,
)


def test_registry_loads_versioned_constrained_space() -> None:
    registry = load_training_decision_space()

    assert registry.version == "1.2.0"
    assert "inspect_dataset_quality" in registry.required_discovery_tools
    assert registry.parameters["optimizer"].values == ["SGD", "AdamW"]
    assert registry.planner == "constrained_generation"
    assert registry.parameters["base_weights"].values
    assert registry.parameters["epochs"].user_cap == "max_epochs"


def test_tool_schema_uses_user_caps_and_dataset_candidates() -> None:
    schema = final_action_schema(
        constraints=TrainingAgentConstraints(max_epochs=24, max_batch=6),
        dataset_ids=["ds_b", "ds_a"],
    )

    properties = schema["properties"]
    assert properties["dataset_id"]["enum"] == ["ds_a", "ds_b"]
    assert properties["epochs"]["maximum"] == 24
    assert properties["batch"]["maximum"] == 6
    assert properties["imgsz"]["multipleOf"] == 32
    assert properties["lr0"]["maximum"] == 0.02


def test_validation_rejects_multiple_policy_violations() -> None:
    with pytest.raises(ValueError) as exc_info:
        validate_decision(
            {
                "dataset_id": "invented",
                "base_weights": "unsafe.pt",
                "epochs": 50,
                "imgsz": 641,
                "batch": 12,
                "lr0": 0.2,
                "patience": 80,
                "rationale": "invalid",
            },
            constraints=TrainingAgentConstraints(max_epochs=20, max_batch=4),
            dataset_ids=["safe_ds"],
        )

    message = str(exc_info.value)
    assert "dataset_id:not_in_candidates" in message
    assert "base_weights:not_in_candidates" in message
    assert "epochs:above_maximum" in message
    assert "imgsz:invalid_multiple" in message
    assert "batch:above_maximum" in message
    assert "lr0:above_maximum" in message
    assert "patience:exceeds_epochs" in message


def test_registry_path_must_exist(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_training_decision_space(tmp_path / "missing.yaml")


def test_recovery_normalizes_patience_and_preserves_audit_evidence() -> None:
    payload = {
        "dataset_id": "safe_ds", "base_weights": "yolo11n.pt",
        "epochs": 3, "imgsz": 640, "batch": 4, "lr0": 0.01,
        "patience": 10, "rationale": "first bounded baseline",
    }

    normalized, evidence = validate_recoverable_decision(
        payload,
        constraints=TrainingAgentConstraints(max_epochs=3, max_batch=4),
        dataset_ids=["safe_ds"],
    )

    assert payload["patience"] == 10
    assert normalized["patience"] == 3
    assert evidence["validation"] == "passed"
    assert evidence["normalization"]["status"] == "applied"
    assert evidence["normalization"]["raw_proposal"]["patience"] == 10
    assert evidence["normalization"]["normalized_proposal"]["patience"] == 3
    assert evidence["normalization"]["corrections"] == [{
            "field": "patience",
            "rule": "patience<=epochs",
            "original": 10,
            "normalized": 3,
            "reason": "early-stopping patience cannot exceed the bounded training duration",
        }]


def test_recovery_does_not_repair_unsafe_candidate_violation() -> None:
    with pytest.raises(ValueError, match="base_weights:not_in_candidates"):
        validate_recoverable_decision(
            {
                "dataset_id": "safe_ds", "base_weights": "unsafe.pt",
                "epochs": 3, "imgsz": 640, "batch": 4, "lr0": 0.01,
                "patience": 10, "rationale": "invalid candidate",
            },
            constraints=TrainingAgentConstraints(max_epochs=3, max_batch=4),
            dataset_ids=["safe_ds"],
        )


def test_recovery_normalizes_warmup_for_tiny_budget() -> None:
    payload = {
        "dataset_id": "safe_ds", "base_weights": "yolo11n.pt",
        "epochs": 2, "imgsz": 640, "batch": 4, "lr0": 0.01,
        "patience": 2, "warmup_epochs": 3.0, "rationale": "tiny smoke run",
    }

    normalized, evidence = validate_recoverable_decision(
        payload,
        constraints=TrainingAgentConstraints(max_epochs=2, max_batch=4),
        dataset_ids=["safe_ds"],
    )

    assert normalized["warmup_epochs"] == 2.0
    assert evidence["validation"] == "passed"
    assert evidence["normalization"]["corrections"][0]["field"] == "warmup_epochs"


def test_recovery_does_not_use_relation_normalization_to_bypass_patience_maximum() -> None:
    with pytest.raises(ValueError, match="patience:above_maximum"):
        validate_recoverable_decision(
            {
                "dataset_id": "safe_ds", "base_weights": "yolo11n.pt",
                "epochs": 3, "imgsz": 640, "batch": 4, "lr0": 0.01,
                "patience": 101, "rationale": "invalid patience",
            },
            constraints=TrainingAgentConstraints(max_epochs=3, max_batch=4),
            dataset_ids=["safe_ds"],
        )


def test_preferred_model_becomes_a_hard_singleton_constraint() -> None:
    constraints = TrainingAgentConstraints(preferred_model="yolo11s.pt")
    schema = final_action_schema(constraints=constraints, dataset_ids=["safe_ds"])

    assert schema["properties"]["base_weights"]["enum"] == ["yolo11s.pt"]
    with pytest.raises(ValueError, match="base_weights:not_in_candidates"):
        validate_decision(
            {
                "dataset_id": "safe_ds", "base_weights": "yolo11n.pt",
                "epochs": 3, "imgsz": 640, "batch": 4, "lr0": 0.01,
                "patience": 3, "rationale": "wrong preferred model",
            },
            constraints=constraints,
            dataset_ids=["safe_ds"],
        )


def test_validation_rejects_non_finite_and_missing_numbers_as_policy_errors() -> None:
    with pytest.raises(ValueError) as exc_info:
        validate_decision(
            {
                "dataset_id": "safe_ds", "base_weights": "yolo11n.pt",
                "epochs": None, "imgsz": 640, "batch": 4, "lr0": float("nan"),
                "patience": 3, "rationale": "invalid numeric payload",
            },
            constraints=TrainingAgentConstraints(),
            dataset_ids=["safe_ds"],
        )

    assert "epochs:invalid_type" in str(exc_info.value)
    assert "lr0:invalid_type" in str(exc_info.value)
