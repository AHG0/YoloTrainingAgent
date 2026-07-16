"""LLM/VLM 适配层。

对外只暴露统一接口（invoke_json / invoke_text）+ 可识别的解析异常，
让上游的 LangGraph 节点能区分 "模型输出格式抖动" 与 "真业务异常"，
对前者走重试队列，对后者直接失败。
"""
from .llm_adapter import (  # noqa: F401
    LLMAdapter,
    LLMJsonParseError,
    build_critic_llm,
    build_primary_llm,
    extract_json_block,
)
from .vlm_adapter import (  # noqa: F401
    VLMAdapter,
    build_visual_inspector,
    resolve_alarm_image_path,
)
