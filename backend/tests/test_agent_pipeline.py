"""Tests for the enterprise-grade agent pipeline.

覆盖：
- LLM JSON 容错（extract_json_block）
- 契约规范化 + 强校验
- LLMAdapter.invoke_json 在 mock 下的重试与最终成功
- agent_graph 在 LLM 全程抖动时也能走完整链路并落到 degraded 状态
"""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from backend.app.models.alarm import Alarm, Detection
from backend.app.services.adapters.llm_adapter import (
    LLMAdapter,
    LLMJsonParseError,
    extract_json_block,
)
from backend.app.services.contract import (
    AnalysisContractError,
    normalize_analysis,
    normalize_critic_report,
    validate_analysis_contract,
)


def test_llm_adapter_applies_configured_request_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeChat:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("backend.app.services.adapters.llm_adapter.ChatOllama", FakeChat)
    LLMAdapter({"provider": "ollama", "model_name": "qwen", "request_timeout_seconds": 17})

    assert captured["client_kwargs"]["timeout"] == 17.0


def _build_alarm() -> Alarm:
    return Alarm(
        id="alarm_test_001",
        alarm_type="person_detect",
        camera_area="A1-机柜区",
        timestamp="2026-05-13T13:00:00+08:00",
        image_url="data/uploads/test.jpg",
        detections=[Detection(label="person", confidence=0.42, bbox=[10, 20, 60, 220])],
    )


class TestExtractJsonBlock:
    def test_returns_parsed_object_when_wrapped_in_markdown_fence(self) -> None:
        text = "```json\n{\"risk_level\": \"low\"}\n```"
        assert extract_json_block(text) == {"risk_level": "low"}

    def test_strips_qwen_think_blocks(self) -> None:
        text = "<think>let me reason</think>\n{\"risk_level\": \"high\"}"
        assert extract_json_block(text) == {"risk_level": "high"}

    def test_finds_first_object_when_prefixed_by_natural_language(self) -> None:
        text = "以下是 JSON：\n{\"risk_level\": \"medium\", \"summary\": \"x\"}"
        assert extract_json_block(text) == {"risk_level": "medium", "summary": "x"}

    def test_raises_when_no_json_block_found(self) -> None:
        with pytest.raises(LLMJsonParseError):
            extract_json_block("not a json at all")


class TestContract:
    def test_normalize_fills_defaults(self) -> None:
        payload = {"summary": "ok"}
        normalized = normalize_analysis(payload)
        assert normalized["risk_level"] == "unknown"
        assert normalized["next_actions"] == []
        assert normalized["missing_information"] == []

    def test_normalize_coerces_string_next_actions_into_list(self) -> None:
        payload = {"next_actions": "step-1", "summary": "ok"}
        normalized = normalize_analysis(payload)
        assert normalized["next_actions"] == ["step-1"]

    def test_validate_rejects_empty_next_actions(self) -> None:
        payload = normalize_analysis({"summary": "ok"})
        with pytest.raises(AnalysisContractError):
            validate_analysis_contract(payload)

    def test_validate_accepts_complete_payload(self) -> None:
        payload = normalize_analysis({
            "risk_level": "high",
            "summary": "确认有人员闯入",
            "false_positive_possibility": "误报概率低",
            "next_actions": ["现场复核"],
        })
        validate_analysis_contract(payload)

    def test_normalize_critic_report_defaults_to_failed_check(self) -> None:
        report = normalize_critic_report({})
        assert report == {
            "pass_check": False,
            "evidence_aligned": False,
            "rule_aligned": False,
            "issues": [],
            "suggested_fix": "",
        }


class _FakeChat:
    def __init__(self, scripted_responses: list[str]) -> None:
        self.scripted_responses = list(scripted_responses)
        self.calls = 0
        self.invocation_kwargs: list[dict[str, Any]] = []

    def invoke(self, _messages: Any, **kwargs: Any) -> Any:
        if not self.scripted_responses:
            raise RuntimeError("FakeChat exhausted")
        content = self.scripted_responses.pop(0)
        self.calls += 1
        self.invocation_kwargs.append(kwargs)
        return type("Resp", (), {"content": content})()


class TestLLMAdapter:
    def _make_adapter(self, scripted_responses: list[str]) -> tuple[LLMAdapter, _FakeChat]:
        model_config = {
            "provider": "ollama",
            "model_name": "qwen3:8b-fake",
            "_active_key": "fake_primary",
            "_role": "primary",
        }
        with patch.object(LLMAdapter, "_build_chat", return_value=_FakeChat(scripted_responses)):
            adapter = LLMAdapter(model_config, policy={"json_retry_attempts": 3})
        return adapter, adapter._chat  # type: ignore[return-value]

    def test_invoke_json_returns_first_success(self) -> None:
        adapter, fake = self._make_adapter(['{"risk_level": "low", "summary": "ok"}'])
        payload, invocation = adapter.invoke_json("sys", "human")
        assert payload["risk_level"] == "low"
        assert invocation.attempts == 1
        assert fake.calls == 1
        assert fake.invocation_kwargs == [{"format": "json"}]

    def test_invoke_json_retries_on_bad_output_then_succeeds(self) -> None:
        adapter, fake = self._make_adapter([
            "not json at all",
            '<think>thinking</think>{"risk_level": "high", "summary": "ok"}',
        ])
        payload, invocation = adapter.invoke_json("sys", "human")
        assert payload["risk_level"] == "high"
        assert invocation.attempts == 2
        assert fake.calls == 2

    def test_invoke_json_raises_when_all_attempts_fail(self) -> None:
        adapter, _ = self._make_adapter(["nope-1", "nope-2", "nope-3"])
        with pytest.raises(LLMJsonParseError):
            adapter.invoke_json("sys", "human", max_attempts=3)

    def test_invoke_json_runs_validator_and_retries_on_validation_failure(self) -> None:
        adapter, fake = self._make_adapter([
            '{"summary": ""}',
            '{"risk_level": "medium", "summary": "ok", "false_positive_possibility": "low", "next_actions": ["a"]}',
        ])

        def validator(payload: Any) -> None:
            normalized = normalize_analysis(payload)
            validate_analysis_contract(normalized)

        payload, invocation = adapter.invoke_json("sys", "human", validator=validator)
        assert payload["risk_level"] == "medium"
        assert invocation.attempts == 2
        assert fake.calls == 2


class TestAgentGraphDegradedPath:
    """LLM 全程抖动时，链路应该走完并落到 degraded，而不是 500。"""

    def test_graph_handles_all_attempts_failing(self) -> None:
        # 延迟导入：避免 model_registry / langgraph 在最上面被 stub 影响
        from backend.app.services import agent_graph as graph_module

        alarm = _build_alarm()

        class _AllJunkChat:
            def invoke(self, _messages: Any, **_kwargs: Any) -> Any:
                return type("Resp", (), {"content": "totally not json"})()

        with patch.object(graph_module._primary_llm, "_chat", _AllJunkChat()):
            if graph_module._critic_llm is not None:
                with patch.object(graph_module._critic_llm, "_chat", _AllJunkChat()):
                    result = graph_module.agent_graph.invoke(
                        {
                            "alarm": alarm,
                            "question": "请分析该告警是否可能为误报",
                            "node_audits": [],
                            "repair_rounds": 0,
                        }
                    )
            else:
                result = graph_module.agent_graph.invoke(
                    {
                        "alarm": alarm,
                        "question": "请分析该告警是否可能为误报",
                        "node_audits": [],
                        "repair_rounds": 0,
                    }
                )

        analysis = result["structured_analysis"]
        assert analysis["risk_level"] in {"low", "medium", "high", "unknown"}
        assert analysis["next_actions"], "fallback must still provide next_actions"
        assert result.get("final_status") in {"ok", "degraded"}
