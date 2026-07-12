"""Tests for the local multimodal VLM adapter and visual_inspect graph node."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from backend.app.models.alarm import Alarm, Detection
from backend.app.services.adapters.llm_adapter import LLMJsonParseError
from backend.app.services.adapters.vlm_adapter import (
    VLMAdapter,
    resolve_alarm_image_path,
)


def _make_image_bytes() -> bytes:
    try:
        from PIL import Image
    except ImportError:
        pytest.skip("Pillow not installed")
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color=(123, 45, 67)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _build_alarm(image_url: str) -> Alarm:
    return Alarm(
        id="alarm_vlm_001",
        alarm_type="water_leak",
        camera_area="A1",
        timestamp="2026-05-13T13:00:00+08:00",
        image_url=image_url,
        detections=[Detection(label="water_leak", confidence=0.8, bbox=[10, 20, 60, 220])],
    )


class TestResolveAlarmImagePath:
    def test_uploads_prefix_maps_to_data_uploads(self) -> None:
        path = resolve_alarm_image_path("/uploads/abc.jpg", image_root="data")
        assert path == Path("data") / "uploads" / "abc.jpg"

    def test_data_prefix_strips_and_rejoins_under_root(self) -> None:
        path = resolve_alarm_image_path(
            "/data/real_person_detection/visualizations/a/b.jpg",
            image_root="data",
        )
        assert path == Path("data") / "real_person_detection" / "visualizations" / "a" / "b.jpg"

    def test_relative_path_is_resolved_under_root(self) -> None:
        path = resolve_alarm_image_path("processed/foo.jpg", image_root="data")
        assert path == Path("data") / "processed" / "foo.jpg"

    def test_http_url_returns_none(self) -> None:
        assert resolve_alarm_image_path("https://example.com/x.jpg") is None

    def test_empty_string_returns_none(self) -> None:
        assert resolve_alarm_image_path("") is None


class TestVLMAdapterEncodeImage:
    def test_encode_image_returns_base64(self, tmp_path: Path) -> None:
        image_path = tmp_path / "probe.jpg"
        image_path.write_bytes(_make_image_bytes())
        adapter = VLMAdapter(
            {
                "provider": "ollama",
                "model_name": "moondream",
                "base_url": "http://127.0.0.1:11434",
                "max_image_side": 64,
                "_active_key": "ollama_moondream",
                "_role": "visual_inspector",
            }
        )
        encoded = adapter.encode_image(image_path)
        assert isinstance(encoded, str)
        assert len(encoded) > 0
        assert not encoded.startswith("data:")

    def test_encode_image_raises_when_missing(self, tmp_path: Path) -> None:
        adapter = VLMAdapter(
            {
                "provider": "ollama",
                "model_name": "moondream",
                "_active_key": "ollama_moondream",
                "_role": "visual_inspector",
            }
        )
        with pytest.raises(FileNotFoundError):
            adapter.encode_image(tmp_path / "missing.jpg")


class TestVLMAdapterInvokeJson:
    def _make_adapter(self) -> VLMAdapter:
        return VLMAdapter(
            {
                "provider": "ollama",
                "model_name": "moondream-fake",
                "base_url": "http://127.0.0.1:11434",
                "max_image_side": 64,
                "_active_key": "ollama_moondream",
                "_role": "visual_inspector",
            },
            policy={"json_retry_attempts": 2},
        )

    def test_invoke_json_retries_then_succeeds(self, tmp_path: Path) -> None:
        image_path = tmp_path / "probe.jpg"
        image_path.write_bytes(_make_image_bytes())
        adapter = self._make_adapter()
        responses = iter([
            "garbage output",
            '{"observation": "ok", "risk_signals": [], "contradicting_signals": [], '
            '"image_quality_issues": [], "confidence": 0.7}',
        ])

        def fake_post(image_b64: str, system: str, user: str) -> str:  # noqa: ARG001
            return next(responses)

        with patch.object(VLMAdapter, "_post_chat", side_effect=fake_post):
            payload, invocation = adapter.invoke_json(
                image_path,
                system_prompt="sys",
                user_prompt="user",
            )

        assert payload["observation"] == "ok"
        assert invocation.attempts == 2

    def test_invoke_json_raises_when_all_attempts_fail(self, tmp_path: Path) -> None:
        image_path = tmp_path / "probe.jpg"
        image_path.write_bytes(_make_image_bytes())
        adapter = self._make_adapter()
        with patch.object(VLMAdapter, "_post_chat", return_value="still not json"):
            with pytest.raises(LLMJsonParseError):
                adapter.invoke_json(
                    image_path,
                    system_prompt="sys",
                    user_prompt="user",
                    max_attempts=2,
                )


class TestVisualInspectNode:
    """visual_inspect 节点对四种状态都要兜底，不能把链路打挂。"""

    def _state(self, alarm: Alarm) -> dict[str, Any]:
        return {"alarm": alarm, "node_audits": []}

    def test_returns_disabled_when_inspector_is_none(self) -> None:
        from backend.app.services import agent_graph as graph_module

        with patch.object(graph_module, "_visual_inspector", None):
            result = graph_module.visual_inspect(self._state(_build_alarm("/uploads/missing.jpg")))

        assert result["visual_inspection"]["enabled"] is False
        assert result["visual_inspection_text"].startswith("（未启用本地视觉模型复核")

    def test_returns_image_unavailable_when_path_missing(self, tmp_path: Path) -> None:
        from backend.app.services import agent_graph as graph_module

        fake_inspector = VLMAdapter(
            {
                "provider": "ollama",
                "model_name": "moondream-fake",
                "_active_key": "ollama_moondream",
                "_role": "visual_inspector",
            }
        )
        with (
            patch.object(graph_module, "_visual_inspector", fake_inspector),
            patch.object(
                graph_module,
                "_VISUAL_INSPECT_POLICY",
                {"enabled": True, "json_retry_attempts": 2, "image_root": str(tmp_path), "skip_on_failure": True},
            ),
        ):
            result = graph_module.visual_inspect(self._state(_build_alarm("/uploads/missing.jpg")))

        report = result["visual_inspection"]
        assert report["enabled"] is True
        assert report["error"].startswith("image_unavailable")

    def test_returns_normalized_report_on_success(self, tmp_path: Path) -> None:
        from backend.app.services import agent_graph as graph_module

        image_dir = tmp_path / "uploads"
        image_dir.mkdir()
        image_path = image_dir / "probe.jpg"
        image_path.write_bytes(_make_image_bytes())

        fake_inspector = VLMAdapter(
            {
                "provider": "ollama",
                "model_name": "moondream-fake",
                "_active_key": "ollama_moondream",
                "_role": "visual_inspector",
            },
            policy={"json_retry_attempts": 2},
        )
        payload = {
            "observation": "wet stain near rack",
            "risk_signals": ["puddle on the floor"],
            "contradicting_signals": [],
            "image_quality_issues": [],
            "confidence": 0.65,
        }

        with (
            patch.object(graph_module, "_visual_inspector", fake_inspector),
            patch.object(
                graph_module,
                "_VISUAL_INSPECT_POLICY",
                {"enabled": True, "json_retry_attempts": 2, "image_root": str(tmp_path), "skip_on_failure": True},
            ),
            patch.object(
                VLMAdapter,
                "_post_chat",
                return_value=(
                    '{"observation": "wet stain near rack", "risk_signals": ["puddle on the floor"], '
                    '"contradicting_signals": [], "image_quality_issues": [], "confidence": 0.65}'
                ),
            ),
        ):
            result = graph_module.visual_inspect(self._state(_build_alarm("/uploads/probe.jpg")))

        report = result["visual_inspection"]
        assert report["enabled"] is True
        assert report["error"] is None
        assert report["observation"] == payload["observation"]
        assert report["risk_signals"] == payload["risk_signals"]
        assert 0 < report["confidence"] <= 1
        assert "wet stain" in result["visual_inspection_text"]
