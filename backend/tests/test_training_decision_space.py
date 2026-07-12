from pathlib import Path

import pytest

from backend.app.models.training_agent import TrainingAgentConstraints
from backend.app.services.agents.training_decision_space import (
    final_action_schema,
    load_training_decision_space,
    validate_decision,
)


def test_registry_loads_versioned_constrained_space() -> None:
    registry = load_training_decision_space()

    assert registry.version == "1.0.0"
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
