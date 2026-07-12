"""Versioned decision-space registry for policy-constrained YOLO planning."""
from __future__ import annotations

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
    for name in ("dataset_id", "base_weights", "epochs", "imgsz", "batch", "lr0", "patience"):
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
    properties["rationale"] = {"type": "string", "minLength": 1}
    return {
        "type": "object",
        "properties": properties,
        "required": [*properties],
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
    for name in ("dataset_id", "base_weights"):
        if payload.get(name) not in rules[name]["values"]:
            violations.append({"field": name, "code": "not_in_candidates"})
    for name in ("epochs", "imgsz", "batch", "lr0", "patience"):
        value = payload.get(name)
        rule = rules[name]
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
    if payload.get("patience", 0) > payload.get("epochs", 0):
        violations.append({"field": "patience", "code": "exceeds_epochs"})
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
