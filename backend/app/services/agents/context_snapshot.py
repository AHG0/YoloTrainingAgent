"""Stable, redacted snapshots of the exact inputs presented to an LLM."""
from __future__ import annotations

import re
from typing import Any

from backend.app.core.config import PROJECT_ROOT


def sanitize_context(value: Any) -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            normalized = str(key).lower()
            if any(marker in normalized for marker in ("password", "secret", "api_key", "token")):
                result[str(key)] = "[REDACTED]"
            else:
                result[str(key)] = sanitize_context(item)
        return result
    if isinstance(value, (list, tuple)):
        return [sanitize_context(item) for item in value]
    if isinstance(value, str):
        root = str(PROJECT_ROOT.resolve())
        return re.sub(re.escape(root), "${PROJECT_ROOT}", value, flags=re.IGNORECASE)
    return value


def serialize_messages(messages: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for message in messages:
        item: dict[str, Any] = {
            "role": getattr(message, "type", message.__class__.__name__),
            "content": getattr(message, "content", ""),
        }
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            item["tool_calls"] = tool_calls
        tool_call_id = getattr(message, "tool_call_id", None)
        if tool_call_id:
            item["tool_call_id"] = tool_call_id
        serialized.append(sanitize_context(item))
    return serialized
