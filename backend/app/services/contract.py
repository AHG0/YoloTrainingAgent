"""Two-stage contract: normalize + validate.

直接借用 auto-label-project/autolabel/contract_normalizer.py + validators.py 的两段式：
- normalize_analysis：补默认字段，宽进
- validate_analysis_contract：强校验关键字段，作为最后一道闸
节点 generate_analysis 内部还会再用 validator 喂给 LLMAdapter.invoke_json，让模型重试。
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

ALLOWED_RISK_LEVELS = {"low", "medium", "high", "unknown"}

DEFAULT_ANALYSIS = {
    "risk_level": "unknown",
    "summary": "",
    "false_positive_possibility": "",
    "next_actions": [],
    "missing_information": [],
}


class AnalysisContractError(ValueError):
    """Raised when the structured analysis cannot satisfy the contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AnalysisContractError(message)


def normalize_analysis(payload: Any) -> dict[str, Any]:
    """Fill defaults and coerce types so downstream code can rely on the shape."""
    if not isinstance(payload, dict):
        raise AnalysisContractError("structured_analysis must be an object")
    normalized = deepcopy(DEFAULT_ANALYSIS)
    normalized.update({k: v for k, v in payload.items() if v is not None})

    risk = str(normalized.get("risk_level") or "unknown").lower().strip()
    if risk not in ALLOWED_RISK_LEVELS:
        risk = "unknown"
    normalized["risk_level"] = risk
    normalized["summary"] = str(normalized.get("summary") or "").strip()
    normalized["false_positive_possibility"] = str(
        normalized.get("false_positive_possibility") or ""
    ).strip()

    actions = normalized.get("next_actions") or []
    if isinstance(actions, str):
        actions = [actions]
    normalized["next_actions"] = [str(item).strip() for item in actions if str(item).strip()]

    missing = normalized.get("missing_information") or []
    if isinstance(missing, str):
        missing = [missing]
    normalized["missing_information"] = [str(item).strip() for item in missing if str(item).strip()]

    return normalized


def validate_analysis_contract(payload: dict[str, Any]) -> None:
    _require(isinstance(payload, dict), "structured_analysis must be an object")
    _require(payload.get("risk_level") in ALLOWED_RISK_LEVELS, "risk_level invalid")
    _require(isinstance(payload.get("summary"), str) and payload["summary"], "summary required")
    _require(
        isinstance(payload.get("next_actions"), list) and len(payload["next_actions"]) >= 1,
        "next_actions must be a non-empty list",
    )
    _require(
        isinstance(payload.get("false_positive_possibility"), str)
        and len(payload["false_positive_possibility"]) >= 1,
        "false_positive_possibility required",
    )


def normalize_critic_report(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise AnalysisContractError("critic_report must be an object")
    return {
        "pass_check": bool(payload.get("pass_check", False)),
        "evidence_aligned": bool(payload.get("evidence_aligned", False)),
        "rule_aligned": bool(payload.get("rule_aligned", False)),
        "issues": [str(item).strip() for item in (payload.get("issues") or []) if str(item).strip()],
        "suggested_fix": str(payload.get("suggested_fix") or "").strip(),
    }
