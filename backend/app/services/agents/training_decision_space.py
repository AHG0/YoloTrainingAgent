"""Versioned decision-space registry for policy-constrained YOLO planning."""
from __future__ import annotations

import math
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ParameterRule(BaseModel):
    type: Literal["string", "integer", "number"]
    strategy: Literal["candidate_selection", "bounded_generation", "user_controlled"]
    source: str | None = None
    values: list[str] = Field(default_factory=list)
    minimum: float | int | None = None
    exclusive_minimum: float | int | None = None
    maximum: float | int | None = None
    multiple_of: int | None = None
    user_cap: str | None = None
    relation: str | None = None
    cost_weight: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_rule(self) -> "ParameterRule":
        if self.strategy == "candidate_selection" and self.source is None and not self.values:
            raise ValueError("candidate_selection requires source or values")
        if self.strategy == "bounded_generation" and self.maximum is None:
            raise ValueError("bounded_generation requires maximum")
        return self


class TrainingDecisionSpace(BaseModel):
    version: str
    planner: Literal["constrained_generation"]
    required_discovery_tools: list[str]
    parameters: dict[str, ParameterRule]
    safeguards: list[str]


def _default_path() -> Path:
    return Path(__file__).resolve().parents[4] / "configs" / "training_decision_space.yaml"


@lru_cache
def load_training_decision_space(path: str | Path | None = None) -> TrainingDecisionSpace:
    config_path = Path(path) if path else _default_path()
    if not config_path.exists():
        raise FileNotFoundError(f"training decision space not found: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return TrainingDecisionSpace.model_validate(payload)


def effective_decision_space(
    *,
    constraints: Any,
    dataset_ids: list[str],
) -> dict[str, Any]:
    registry = load_training_decision_space()
    parameters = {name: rule.model_dump(mode="json") for name, rule in registry.parameters.items()}
    parameters["dataset_id"]["values"] = sorted(set(dataset_ids))
    preferred_model = getattr(constraints, "preferred_model", None)
    if preferred_model:
        approved = parameters["base_weights"]["values"]
        if preferred_model not in approved:
            raise ValueError(
                f"preferred_model is outside the approved YOLO allowlist: {preferred_model}"
            )
        # ``preferred_model`` is a user constraint, not a planner hint.  Keep
        # the schema and the server-side validator on the same singleton set.
        parameters["base_weights"]["values"] = [preferred_model]
    for name, rule in registry.parameters.items():
        if rule.user_cap:
            cap = getattr(constraints, rule.user_cap)
            parameters[name]["effective_maximum"] = min(rule.maximum, cap) if rule.maximum is not None else cap
    parameters["device"]["value"] = constraints.device
    parameters["seed"]["value"] = constraints.seed
    return {
        "version": registry.version,
        "planner": registry.planner,
        "required_discovery_tools": list(registry.required_discovery_tools),
        "parameters": parameters,
        "safeguards": list(registry.safeguards),
    }


def final_action_schema(*, constraints: Any, dataset_ids: list[str]) -> dict[str, Any]:
    snapshot = effective_decision_space(constraints=constraints, dataset_ids=dataset_ids)
    rules = snapshot["parameters"]
    properties: dict[str, Any] = {}
    action_fields = (
        "dataset_id", "base_weights", "epochs", "imgsz", "batch", "lr0", "patience",
        "optimizer", "weight_decay", "warmup_epochs", "freeze", "augmentation_profile",
    )
    for name in action_fields:
        rule = rules[name]
        schema: dict[str, Any] = {"type": rule["type"]}
        if rule.get("values"):
            schema["enum"] = rule["values"]
        if rule.get("minimum") is not None:
            schema["minimum"] = rule["minimum"]
        if rule.get("exclusive_minimum") is not None:
            schema["exclusiveMinimum"] = rule["exclusive_minimum"]
        maximum = rule.get("effective_maximum", rule.get("maximum"))
        if maximum is not None:
            schema["maximum"] = maximum
        if rule.get("multiple_of") is not None:
            schema["multipleOf"] = rule["multiple_of"]
        properties[name] = schema
    # A bounded rationale is enough for auditability and prevents small local
    # models from exhausting their output budget before closing the JSON.
    properties["rationale"] = {"type": "string", "minLength": 1, "maxLength": 240}
    required = [
        "dataset_id", "base_weights", "epochs", "imgsz", "batch", "lr0", "patience", "rationale",
    ]
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def validate_decision(
    payload: dict[str, Any],
    *,
    constraints: Any,
    dataset_ids: list[str],
) -> dict[str, Any]:
    snapshot = effective_decision_space(constraints=constraints, dataset_ids=dataset_ids)
    rules = snapshot["parameters"]
    violations: list[dict[str, str]] = []
    optional_fields = {"optimizer", "augmentation_profile", "weight_decay", "warmup_epochs", "freeze"}
    for name in ("dataset_id", "base_weights", "optimizer", "augmentation_profile"):
        if name in optional_fields and name not in payload:
            continue
        value = payload.get(name)
        if not isinstance(value, str):
            violations.append({"field": name, "code": "invalid_type"})
        elif value not in rules[name]["values"]:
            violations.append({"field": name, "code": "not_in_candidates"})
    for name in ("epochs", "imgsz", "batch", "lr0", "patience", "weight_decay", "warmup_epochs", "freeze"):
        if name in optional_fields and name not in payload:
            continue
        value = payload.get(name)
        rule = rules[name]
        expected_type = rule.get("type")
        valid_number = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
        if not valid_number or (expected_type == "integer" and not isinstance(value, int)):
            violations.append({"field": name, "code": "invalid_type"})
            continue
        minimum = rule.get("minimum")
        exclusive_minimum = rule.get("exclusive_minimum")
        maximum = rule.get("effective_maximum", rule.get("maximum"))
        if minimum is not None and value < minimum:
            violations.append({"field": name, "code": "below_minimum"})
        if exclusive_minimum is not None and value <= exclusive_minimum:
            violations.append({"field": name, "code": "below_exclusive_minimum"})
        if maximum is not None and value > maximum:
            violations.append({"field": name, "code": "above_maximum"})
        if rule.get("multiple_of") and value % rule["multiple_of"]:
            violations.append({"field": name, "code": "invalid_multiple"})
    patience = payload.get("patience")
    epochs = payload.get("epochs")
    if (
        isinstance(patience, int)
        and not isinstance(patience, bool)
        and isinstance(epochs, int)
        and not isinstance(epochs, bool)
        and patience > epochs
    ):
        violations.append({"field": "patience", "code": "exceeds_epochs"})
    warmup = payload.get("warmup_epochs")
    if isinstance(warmup, (int, float)) and isinstance(epochs, int) and warmup > epochs:
        violations.append({"field": "warmup_epochs", "code": "exceeds_epochs"})
    evidence = {
        "decision_space_version": snapshot["version"],
        "validation": "passed" if not violations else "rejected",
        "violations": violations,
        "effective_space": deepcopy(snapshot),
    }
    if violations:
        details = ", ".join(f"{item['field']}:{item['code']}" for item in violations)
        compatibility = " approved YOLO allowlist enforced;" if any(
            item["field"] == "base_weights" for item in violations
        ) else ""
        raise ValueError(f"decision violates registered decision space;{compatibility} {details}")
    return evidence


def validate_recoverable_decision(
    payload: dict[str, Any],
    *,
    constraints: Any,
    dataset_ids: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normalize only unambiguous relation conflicts, then apply the full policy.

    This is intentionally narrower than repairing arbitrary model output.  It is
    used by the bounded JSON protocol recovery path, where ``patience`` or
    ``warmup_epochs`` greater than a deliberately small epoch budget has one
    safe interpretation: neither phase can outlive the run itself.
    """
    raw = deepcopy(payload)
    normalized = deepcopy(payload)
    corrections: list[dict[str, Any]] = []
    epochs = normalized.get("epochs")
    patience = normalized.get("patience")
    patience_rule = effective_decision_space(
        constraints=constraints,
        dataset_ids=dataset_ids,
    )["parameters"]["patience"]
    patience_minimum = patience_rule.get("minimum")
    patience_maximum = patience_rule.get("effective_maximum", patience_rule.get("maximum"))
    patience_has_valid_local_range = (
        isinstance(patience, int)
        and not isinstance(patience, bool)
        and (patience_minimum is None or patience >= patience_minimum)
        and (patience_maximum is None or patience <= patience_maximum)
    )
    if (
        isinstance(epochs, int)
        and not isinstance(epochs, bool)
        and patience_has_valid_local_range
        and patience > epochs
    ):
        normalized["patience"] = epochs
        corrections.append({
            "field": "patience",
            "rule": "patience<=epochs",
            "original": patience,
            "normalized": epochs,
            "reason": "early-stopping patience cannot exceed the bounded training duration",
        })

    warmup = normalized.get("warmup_epochs")
    warmup_rule = effective_decision_space(
        constraints=constraints,
        dataset_ids=dataset_ids,
    )["parameters"]["warmup_epochs"]
    warmup_minimum = warmup_rule.get("minimum")
    warmup_maximum = warmup_rule.get("effective_maximum", warmup_rule.get("maximum"))
    warmup_has_valid_local_range = (
        isinstance(warmup, (int, float))
        and not isinstance(warmup, bool)
        and math.isfinite(float(warmup))
        and (warmup_minimum is None or warmup >= warmup_minimum)
        and (warmup_maximum is None or warmup <= warmup_maximum)
    )
    if (
        isinstance(epochs, int)
        and not isinstance(epochs, bool)
        and warmup_has_valid_local_range
        and warmup > epochs
    ):
        normalized["warmup_epochs"] = float(epochs)
        corrections.append({
            "field": "warmup_epochs",
            "rule": "warmup_epochs<=epochs",
            "original": warmup,
            "normalized": float(epochs),
            "reason": "warmup duration cannot exceed the bounded training duration",
        })

    evidence = validate_decision(
        normalized,
        constraints=constraints,
        dataset_ids=dataset_ids,
    )
    evidence["normalization"] = {
        "status": "applied" if corrections else "not_needed",
        "corrections": corrections,
        "raw_proposal": raw,
        "normalized_proposal": deepcopy(normalized),
    }
    return normalized, evidence
