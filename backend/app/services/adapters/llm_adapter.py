"""LLM adapter with JSON-output guardrails.

参考 auto-label-project/autolabel/adapters/vlm_labelstudio_detector.py：
- 把 "模型 JSON 输出抖动" 提到一个明确的异常 LLMJsonParseError
- 解析时对常见污染做容错：``` 包裹、thinking process 前缀、整段 markdown
- 调用方既可以 invoke_text（纯文本），也可以 invoke_json（带重试、解析）
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from backend.app import observability_langfuse as lf
from backend.app.core.model_registry import ModelRegistry, get_model_registry


class LLMJsonParseError(ValueError):
    """Raised when the LLM does not return parseable JSON after all retries."""


_FENCE_RE = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)
_FENCE_TAIL_RE = re.compile(r"\s*```$")
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def _preview(text: str, limit: int = 240) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if len(cleaned) > limit:
        return cleaned[: limit - 3].rstrip() + "..."
    return cleaned


def extract_json_block(text: str) -> Any:
    """Strip common pollution and return the first parseable JSON object/array.

    对常见模型输出做兼容：
    - Qwen3 系列的 <think>...</think> 推理段
    - 包裹的 ```json ... ``` 围栏
    - 前缀的自然语言/"以下是 JSON：" 等
    """
    if text is None:
        raise LLMJsonParseError("LLM returned empty content.")
    value = _THINK_RE.sub("", text).strip()
    value = _FENCE_RE.sub("", value)
    value = _FENCE_TAIL_RE.sub("", value)

    decoder = json.JSONDecoder()
    for idx, char in enumerate(value):
        if char not in "[{":
            continue
        try:
            payload, end = decoder.raw_decode(value[idx:])
        except json.JSONDecodeError:
            continue
        return payload
    raise LLMJsonParseError(
        f"LLM output does not contain valid JSON. preview={_preview(value)}"
    )


@dataclass
class LLMInvocation:
    raw_text: str
    attempts: int
    elapsed_ms: int
    model_name: str
    active_key: str
    role: str


class LLMAdapter:
    """Thin wrapper over a langchain ChatModel with JSON retry semantics."""

    def __init__(self, model_config: dict[str, Any], policy: dict[str, Any] | None = None) -> None:
        self.model_config = model_config
        self.policy = policy or {}
        self._chat = self._build_chat(model_config)

    @staticmethod
    def _build_chat(model_config: dict[str, Any]) -> Any:
        provider = (model_config.get("provider") or "ollama").lower()
        if provider == "ollama":
            return ChatOllama(
                model=model_config["model_name"],
                base_url=model_config.get("base_url"),
                temperature=float(model_config.get("temperature", 0.2)),
                num_predict=int(model_config.get("max_tokens", 1500)),
                keep_alive=model_config.get("keep_alive"),
                reasoning=model_config.get("reasoning"),
                num_gpu=model_config.get("num_gpu"),
                num_ctx=model_config.get("num_ctx"),
                client_kwargs={
                    "timeout": float(model_config.get("request_timeout_seconds", 60)),
                },
            )
        raise NotImplementedError(
            f"LLM provider '{provider}' not yet supported in LLMAdapter; "
            "extend backend/app/services/adapters/llm_adapter.py to add it."
        )

    @property
    def active_key(self) -> str:
        return str(self.model_config.get("_active_key", "unknown"))

    @property
    def role(self) -> str:
        return str(self.model_config.get("_role", "unknown"))

    @property
    def model_name(self) -> str:
        return str(self.model_config.get("model_name", "unknown"))

    @contextmanager
    def _generation(self, name: str, input: Any) -> Iterator[Any | None]:
        with lf.observation(
            name,
            as_type="generation",
            input=input,
            model=self.model_name,
            metadata={"role": self.role, "active_key": self.active_key[:100]},
        ) as gen:
            try:
                yield gen
            except Exception as exc:
                if gen is not None:
                    gen.update(level="ERROR", status_message=_preview(str(exc), 180))
                raise

    def invoke_text(self, system_prompt: str, human_prompt: str) -> LLMInvocation:
        import time

        started = time.perf_counter()
        with self._generation(
            "llm.invoke_text",
            {"system": _preview(system_prompt, 2000), "human": _preview(human_prompt, 2000)},
        ) as gen:
            response = self._chat.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ])
            if gen is not None:
                gen.update(output=_preview(response.content or "", 2000))
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return LLMInvocation(
            raw_text=(response.content or "").strip(),
            attempts=1,
            elapsed_ms=elapsed_ms,
            model_name=self.model_name,
            active_key=self.active_key,
            role=self.role,
        )

    def invoke_tool_step(
        self,
        messages: list[BaseMessage],
        tools: list[dict[str, Any]],
    ) -> Any:
        """Run one native tool-calling turn and return the provider message.

        Keeping execution outside the adapter makes the caller responsible for
        authorization, validation, idempotency, and audit logging.
        """
        with self._generation("llm.invoke_tool_step", {"tools": [tool.get("name") for tool in tools]}) as gen:
            response = self._chat.bind_tools(tools).invoke(messages)
            if gen is not None:
                gen.update(output=_preview(str(response.content or ""), 2000))
        return response

    def stream_text(
        self,
        system_prompt: str,
        human_prompt: str,
        on_token: Callable[[str], None],
    ) -> LLMInvocation:
        """Stream visible model output while retaining a complete audit record."""
        import time

        started = time.perf_counter()
        chunks: list[str] = []
        with self._generation(
            "llm.stream_text",
            {"system": _preview(system_prompt, 2000), "human": _preview(human_prompt, 2000)},
        ) as gen:
            for chunk in self._chat.stream([
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ]):
                content = chunk.content or ""
                if not isinstance(content, str):
                    content = str(content)
                if content:
                    chunks.append(content)
                    on_token(content)
            if gen is not None:
                gen.update(output=_preview("".join(chunks), 2000))
        return LLMInvocation(
            raw_text="".join(chunks).strip(),
            attempts=1,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            model_name=self.model_name,
            active_key=self.active_key,
            role=self.role,
        )

    def invoke_json(
        self,
        system_prompt: str,
        human_prompt: str,
        *,
        retry_prompt: str | None = None,
        max_attempts: int | None = None,
        validator: Callable[[Any], None] | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> tuple[Any, LLMInvocation]:
        """Call the LLM and parse JSON, retrying on parse / validation failure.

        与 auto-label-project 的检测重试一致：
        - 第一次失败：换一个更严格的 retry_prompt 再试
        - 中途任何一次成功就直接返回
        - 全部失败抛 LLMJsonParseError，由上游 LangGraph 节点决定是否进入更长的 repair_loop
        """
        import time

        retry_prompt = retry_prompt or (
            "上一次输出不是合法 JSON。请只输出指定的 JSON 对象，不要 markdown、不要解释、不要 thinking process。"
        )
        attempts = max(1, int(max_attempts if max_attempts is not None else self.policy.get("json_retry_attempts", 3)))

        last_error: Exception | None = None
        last_text: str = ""
        started = time.perf_counter()
        for attempt in range(1, attempts + 1):
            if attempt == 1:
                prompt = human_prompt
            else:
                # Tell the model what actually failed. Repeating only a generic
                # "return JSON" instruction made small local models reproduce
                # the same out-of-range value or truncated rationale verbatim.
                prompt = (
                    f"{human_prompt}\n\n{retry_prompt}\n"
                    f"Previous failure: {_preview(str(last_error), 320)}\n"
                    f"Previous output preview: {_preview(last_text, 320)}\n"
                    "Keep every string concise and ensure the JSON object is closed."
                )
            with self._generation(
                "llm.invoke_json",
                {"system": _preview(system_prompt, 2000), "human": _preview(prompt, 2000), "attempt": attempt},
            ) as gen:
                response = self._chat.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=prompt),
                ], format=response_schema or "json")
                if gen is not None:
                    gen.update(output=_preview(response.content or "", 2000))
            last_text = (response.content or "").strip()
            try:
                payload = extract_json_block(last_text)
                if validator is not None:
                    validator(payload)
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                return payload, LLMInvocation(
                    raw_text=last_text,
                    attempts=attempt,
                    elapsed_ms=elapsed_ms,
                    model_name=self.model_name,
                    active_key=self.active_key,
                    role=self.role,
                )
            except (LLMJsonParseError, ValueError) as exc:
                last_error = exc

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        raise LLMJsonParseError(
            f"LLM JSON output invalid after {attempts} attempts "
            f"(model={self.model_name}, elapsed_ms={elapsed_ms}). "
            f"last_error={last_error}. preview={_preview(last_text)}"
        )


def build_primary_llm(registry: ModelRegistry | None = None) -> LLMAdapter:
    registry = registry or get_model_registry()
    return LLMAdapter(registry.resolve_llm("primary"), policy=registry.policy("generate"))


def build_critic_llm(registry: ModelRegistry | None = None) -> LLMAdapter:
    registry = registry or get_model_registry()
    return LLMAdapter(registry.resolve_llm("critic"), policy=registry.policy("generate"))


def build_training_planner_llm(registry: ModelRegistry | None = None) -> LLMAdapter:
    registry = registry or get_model_registry()
    return LLMAdapter(
        registry.resolve_llm("training_planner"),
        policy=registry.policy("training_planner", {"json_retry_attempts": 3}),
    )
