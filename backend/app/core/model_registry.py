"""YAML-driven model registry.

设计参考 auto-label-project/autolabel/config_loader.py + model_config.py：
- 配置即代码外配置，env 变量 ${X} / ${X:-default} 在加载时解析。
- 业务代码只通过 active key 访问模型；切模型只改 YAML，不改 Python。
"""
from __future__ import annotations

import os
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def _interpolate_env(value: Any) -> Any:
    if isinstance(value, str):

        def repl(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            return os.environ.get(name, default if default is not None else "")

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {key: _interpolate_env(sub) for key, sub in value.items()}
    if isinstance(value, list):
        return [_interpolate_env(item) for item in value]
    return value


def _default_config_path() -> Path:
    override = os.environ.get("GDS_AGENT_CONFIG")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[3] / "configs" / "agent.yaml"


def load_agent_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else _default_config_path()
    if not config_path.exists():
        return {}
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return _interpolate_env(raw)


class ModelRegistry:
    """Resolve an active LLM/VLM key into a flat, ready-to-use config dict."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config or {}
        self.credentials: dict[str, Any] = self.config.get("credentials", {}) or {}
        self.llms: dict[str, Any] = self.config.get("llms", {}) or {}
        self.vlms: dict[str, Any] = self.config.get("vlms", {}) or {}
        self.policies: dict[str, Any] = self.config.get("policies", {}) or {}

    def _resolve(
        self,
        section: dict[str, Any],
        section_name: str,
        role: str,
    ) -> dict[str, Any]:
        active_key = section.get(f"active_{role}")
        if not active_key:
            raise KeyError(f"{section_name}.active_{role} is not configured in agent.yaml")
        candidates = section.get("candidates") or {}
        if active_key not in candidates:
            raise KeyError(f"{section_name}.candidates['{active_key}'] missing for role={role}")
        candidate = deepcopy(candidates[active_key])
        credential_ref = candidate.pop("credential_ref", None)
        if credential_ref:
            credential = self.credentials.get(credential_ref) or {}
            candidate.setdefault("api_key", credential.get("api_key"))
            candidate.setdefault("base_url", credential.get("base_url"))
        candidate["_active_key"] = active_key
        candidate["_role"] = role
        return candidate

    def resolve_llm(self, role: str = "primary") -> dict[str, Any]:
        return self._resolve(self.llms, "llms", role)

    def resolve_vlm(self, role: str = "visual_inspector") -> dict[str, Any]:
        return self._resolve(self.vlms, "vlms", role)

    def policy(self, name: str, default: dict[str, Any] | None = None) -> dict[str, Any]:
        return deepcopy(self.policies.get(name) or default or {})


@lru_cache
def get_model_registry() -> ModelRegistry:
    return ModelRegistry(load_agent_config())
