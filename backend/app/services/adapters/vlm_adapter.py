"""Local multimodal VLM adapter (Ollama).

设计参考 auto-label-project/autolabel/adapters/vlm_labelstudio_detector.py：
- 接口跟 LLMAdapter 对齐（invoke_json），异常统一抛 LLMJsonParseError
- 通过 Ollama 原生 /api/chat 走 base64 图像传入，避免依赖具体 langchain 版本
- 提供 max_image_side 压缩 + 路径自动定位 (data/uploads/xxx.jpg)，对 alarm 给的相对/绝对路径都能用
"""
from __future__ import annotations

import base64
import io
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from backend.app.core.model_registry import ModelRegistry, get_model_registry
from backend.app.services.adapters.llm_adapter import (
    LLMJsonParseError,
    extract_json_block,
)


@dataclass
class VLMInvocation:
    raw_text: str
    attempts: int
    elapsed_ms: int
    model_name: str
    active_key: str
    role: str
    image_path: str


class VLMAdapter:
    """Thin wrapper over Ollama's /api/chat multimodal endpoint."""

    def __init__(
        self,
        model_config: dict[str, Any],
        policy: dict[str, Any] | None = None,
    ) -> None:
        self.model_config = model_config
        self.policy = policy or {}
        provider = (model_config.get("provider") or "ollama").lower()
        if provider != "ollama":
            raise NotImplementedError(
                f"VLMAdapter currently only supports provider=ollama, got {provider}"
            )
        self.base_url = (model_config.get("base_url") or "http://127.0.0.1:11434").rstrip("/")
        self.model_name = str(model_config["model_name"])
        self.temperature = float(model_config.get("temperature", 0.0))
        self.max_tokens = int(model_config.get("max_tokens", 500))
        self.timeout = float(model_config.get("request_timeout_seconds", 90))
        self.max_image_side = int(model_config.get("max_image_side", 1280))
        self.active_key = str(model_config.get("_active_key", "unknown"))
        self.role = str(model_config.get("_role", "visual_inspector"))

    def encode_image(self, image_path: str | Path) -> str:
        """Read + optionally downscale the image, return base64 (no data URL prefix).

        Ollama /api/chat 期望 messages[].images 是裸 base64 数组。
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        try:
            from PIL import Image
        except ImportError:
            return base64.b64encode(path.read_bytes()).decode("ascii")

        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            longest = max(width, height)
            if self.max_image_side > 0 and longest > self.max_image_side:
                scale = self.max_image_side / float(longest)
                image = image.resize(
                    (max(1, int(width * scale)), max(1, int(height * scale))),
                    Image.LANCZOS,
                )
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=88)
            return base64.b64encode(buffer.getvalue()).decode("ascii")

    def _post_chat(self, image_b64: str, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": user_prompt,
                    "images": [image_b64],
                },
            ],
        }
        url = f"{self.base_url}/api/chat"
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
        message = data.get("message") or {}
        return str(message.get("content") or "").strip()

    def invoke_json(
        self,
        image_path: str | Path,
        *,
        system_prompt: str,
        user_prompt: str,
        retry_prompt: str | None = None,
        max_attempts: int | None = None,
        validator: Callable[[Any], None] | None = None,
    ) -> tuple[Any, VLMInvocation]:
        retry_prompt = retry_prompt or (
            "上一次输出不是合法 JSON。请只输出指定的 JSON 对象，不要 markdown、不要解释。"
        )
        attempts = max(1, int(max_attempts if max_attempts is not None else self.policy.get("json_retry_attempts", 2)))
        image_b64 = self.encode_image(image_path)
        started = time.perf_counter()
        last_error: Exception | None = None
        last_text = ""
        for attempt in range(1, attempts + 1):
            prompt = user_prompt if attempt == 1 else f"{user_prompt}\n\n{retry_prompt}"
            try:
                last_text = self._post_chat(image_b64, system_prompt, prompt)
                payload = extract_json_block(last_text)
                if validator is not None:
                    validator(payload)
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                return payload, VLMInvocation(
                    raw_text=last_text,
                    attempts=attempt,
                    elapsed_ms=elapsed_ms,
                    model_name=self.model_name,
                    active_key=self.active_key,
                    role=self.role,
                    image_path=str(image_path),
                )
            except (LLMJsonParseError, ValueError, httpx.HTTPError) as exc:
                last_error = exc

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        raise LLMJsonParseError(
            f"VLM JSON output invalid after {attempts} attempts "
            f"(model={self.model_name}, elapsed_ms={elapsed_ms}). "
            f"last_error={last_error}. preview={last_text[:160]!r}"
        )


def resolve_alarm_image_path(image_url: str, image_root: str | Path = "data") -> Path | None:
    """Map an Alarm.image_url back to a local file on disk.

    支持以下写法（与 backend/app/main.py 的 StaticFiles 挂载 + upload-image 输出对齐）：
    - "/uploads/xxx.jpg"           -> data/uploads/xxx.jpg
    - "/data/real/.../x.jpg"       -> ./data/real/.../x.jpg  (前端可见的静态资源路径)
    - "data/real/.../x.jpg"        -> 原路径（已经是仓库内相对路径）
    - "C:/abs/path.jpg"            -> 原路径（绝对路径）
    - "http(s)://..." / "data:..." -> 不支持本地 VLM 推理，返回 None
    """
    if not image_url:
        return None
    if image_url.startswith(("http://", "https://", "data:")):
        return None
    root = Path(image_root)
    if image_url.startswith("/uploads/"):
        return root / "uploads" / Path(image_url).name
    if image_url.startswith("/data/"):
        # /data/xxx 是 StaticFiles 挂载点，剥掉前缀再拼回 image_root
        return root / image_url[len("/data/"):]
    candidate = Path(image_url)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return root / image_url.lstrip("/\\")


def build_visual_inspector(registry: ModelRegistry | None = None) -> VLMAdapter:
    registry = registry or get_model_registry()
    return VLMAdapter(
        registry.resolve_vlm("visual_inspector"),
        policy=registry.policy("visual_inspect"),
    )
