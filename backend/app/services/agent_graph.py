"""Enterprise-grade LangGraph for visual-alarm analysis.

设计映射自 auto-label-project/autolabel/pipeline.py：
- run_direct_pipeline 的 pending 重试队列 -> LLMAdapter.invoke_json + repair_loop 节点
- crop_reviewer.review_sample -> self_critic 节点（LLM 自审）
- normalize_autolabel_sample + validate_sample_contract -> contract.normalize_analysis + validate_analysis_contract
- workflow 字段 / metadata 落盘 -> AgentAudit + audit_store.write
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from backend.app.core.config import settings
from backend.app.core.model_registry import get_model_registry
from backend.app.models.alarm import Alarm, Evidence, NodeAudit, StructuredAnalysis
from backend.app.services.adapters import (
    LLMAdapter,
    LLMJsonParseError,
    VLMAdapter,
    build_critic_llm,
    build_primary_llm,
    build_visual_inspector,
    resolve_alarm_image_path,
)
from backend.app.services.case_service import SimilarCase, case_service
from backend.app.services.contract import (
    AnalysisContractError,
    normalize_analysis,
    normalize_critic_report,
    validate_analysis_contract,
)
from backend.app.services.rag_service import rag_service
from backend.app.services.rule_service import RuleCheckResult, check_alarm_rules

_LOGGER = logging.getLogger("gdsagent.agent_graph")

_REGISTRY = get_model_registry()
_GENERATE_POLICY = _REGISTRY.policy("generate", {"json_retry_attempts": 3})
_CRITIC_POLICY = _REGISTRY.policy(
    "critic",
    {"enabled": True, "max_repair_rounds": 1},
)
_VISUAL_INSPECT_POLICY = _REGISTRY.policy(
    "visual_inspect",
    {"enabled": True, "json_retry_attempts": 2, "image_root": "data", "skip_on_failure": True},
)


def _build_primary() -> LLMAdapter:
    return build_primary_llm(_REGISTRY)


def _build_critic() -> LLMAdapter:
    return build_critic_llm(_REGISTRY)


def _build_visual_inspector() -> VLMAdapter | None:
    if not _VISUAL_INSPECT_POLICY.get("enabled", True):
        return None
    try:
        return build_visual_inspector(_REGISTRY)
    except (KeyError, NotImplementedError) as exc:
        _LOGGER.warning("visual_inspect disabled (vlm not configured): %s", exc)
        return None


_primary_llm = _build_primary()
_critic_llm = _build_critic() if _CRITIC_POLICY.get("enabled", True) else None
_visual_inspector = _build_visual_inspector()


class AgentState(TypedDict, total=False):
    analysis_id: str
    alarm: Alarm
    question: str
    detections_text: str
    rule_hits: list[str]
    retrieval_query: str
    evidence: list[Evidence]
    rule_results: list[RuleCheckResult]
    evidence_text: str
    summary: str
    structured_analysis: dict[str, Any] | None
    similar_cases: list[SimilarCase]
    similar_cases_text: str
    critic_report: dict[str, Any] | None
    repair_rounds: int
    visual_inspection: dict[str, Any] | None
    visual_inspection_text: str
    node_audits: list[NodeAudit]
    final_status: str


def _evidence_to_prompt(evidence: list[Evidence]) -> str:
    if not evidence:
        return "当前没有检索到可用知识库依据。请只基于告警事实分析，并明确说明缺少知识库依据。"
    return "\n\n".join(
        f"{i}. 标题：{e.title}\n来源：{e.source}\n片段：{e.snippet}"
        for i, e in enumerate(evidence, start=1)
    )


def _similar_cases_to_prompt(similar_cases: list[SimilarCase]) -> str:
    if not similar_cases:
        return "当前没有检索到相似历史案例。"
    return "\n\n".join(
        f"{i}. 案例ID：{c.case.case_id}\n"
        f"匹配分数：{c.score:.2f}\n"
        f"匹配原因：{c.match_reason}\n"
        f"最终结果：{c.case.final_result}\n"
        f"根因：{c.case.root_cause}\n"
        f"处置：{c.case.resolution}"
        for i, c in enumerate(similar_cases, start=1)
    )


def _record_audit(state: AgentState, audit: NodeAudit) -> list[NodeAudit]:
    audits = list(state.get("node_audits") or [])
    audits.append(audit)
    return audits


def _timed(node_name: str, started: float, **kwargs: Any) -> NodeAudit:
    return NodeAudit(
        node=node_name,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
        **kwargs,
    )


def prepare_context(state: AgentState) -> AgentState:
    started = time.perf_counter()
    alarm = state["alarm"]
    question = state["question"]
    primary_detection = alarm.detections[0] if alarm.detections else None
    confidence = primary_detection.confidence if primary_detection else 0

    detections_text = "\n".join(
        f"- 类别：{d.label}，置信度：{d.confidence:.2f}，检测框：{d.bbox}"
        for d in alarm.detections
    ) or "无检测结果"

    retrieval_query = (
        f"告警类型：{alarm.alarm_type}\n"
        f"摄像头区域：{alarm.camera_area}\n"
        f"视觉检测结果：\n{detections_text}\n\n"
        f"用户问题：\n{question}"
    )

    return {
        **state,
        "analysis_id": state.get("analysis_id") or f"analysis_{uuid.uuid4().hex[:12]}",
        "detections_text": detections_text,
        "rule_hits": [
            f"告警区域：{alarm.camera_area}",
            f"模型置信度：{confidence:.2f}",
        ],
        "retrieval_query": retrieval_query,
        "node_audits": _record_audit(state, _timed("prepare_context", started)),
    }


def check_rules(state: AgentState) -> AgentState:
    started = time.perf_counter()
    rule_results = check_alarm_rules(state["alarm"])
    return {
        **state,
        "rule_results": rule_results,
        "rule_hits": [f"{r.name}：{r.message}" for r in rule_results],
        "node_audits": _record_audit(state, _timed("check_rules", started)),
    }


VISUAL_INSPECT_SYSTEM_PROMPT = """\
You are a strict visual inspector for data-center surveillance images.
Output JSON only. No prose, no markdown, no thinking process.
Do not invent objects you cannot actually see in the image.
"""


def _build_visual_inspect_user_prompt(alarm: Alarm) -> str:
    detection_summary = ", ".join(
        f"{d.label}(conf={d.confidence:.2f})" for d in alarm.detections
    ) or "(none)"
    return f"""\
Alarm metadata:
- alarm_type: {alarm.alarm_type}
- camera_area: {alarm.camera_area}
- detector predictions: {detection_summary}

请检查这张机房监控图片，回答下面 JSON 字段。所有字段都必填，未观察到则用空数组 []：

{{
  "observation": "一句话描述图中场景",
  "risk_signals": ["支持该告警类型成立的视觉线索"],
  "contradicting_signals": ["反对该告警成立、可能是误报的视觉线索"],
  "image_quality_issues": ["模糊/逆光/严重遮挡/角度极端等图像质量问题，没有就空数组"],
  "confidence": 0.0
}}

confidence 是 0-1 之间的浮点数，表示你对 "告警类型确实成立" 的视觉判断置信度。
只输出 JSON。"""


def _normalize_visual_inspection(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("visual_inspection payload must be a JSON object")
    confidence = payload.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    def _to_str_list(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        return [str(item).strip() for item in value if str(item).strip()]

    return {
        "observation": str(payload.get("observation") or "").strip(),
        "risk_signals": _to_str_list(payload.get("risk_signals")),
        "contradicting_signals": _to_str_list(payload.get("contradicting_signals")),
        "image_quality_issues": _to_str_list(payload.get("image_quality_issues")),
        "confidence": confidence,
    }


def _visual_inspection_to_prompt(report: dict[str, Any] | None) -> str:
    if not report or not report.get("enabled"):
        return "（未启用本地视觉模型复核，或图片不可用）"
    if report.get("error"):
        return f"（视觉模型复核失败：{report['error']}）"
    parts = [
        f"模型：{report.get('model_name') or 'unknown'}",
        f"观察：{report.get('observation') or '(空)'}",
    ]
    risk = report.get("risk_signals") or []
    if risk:
        parts.append("支持告警的视觉线索：" + "; ".join(risk))
    contra = report.get("contradicting_signals") or []
    if contra:
        parts.append("反对告警的视觉线索：" + "; ".join(contra))
    quality = report.get("image_quality_issues") or []
    if quality:
        parts.append("图像质量问题：" + "; ".join(quality))
    parts.append(f"VLM 置信度：{float(report.get('confidence') or 0):.2f}")
    return "\n".join(parts)


def _empty_visual_inspection(enabled: bool, model_name: str = "", error: str | None = None) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "model_name": model_name,
        "observation": "",
        "risk_signals": [],
        "contradicting_signals": [],
        "image_quality_issues": [],
        "confidence": 0.0,
        "elapsed_ms": 0,
        "error": error,
    }


def visual_inspect(state: AgentState) -> AgentState:
    started = time.perf_counter()
    notes: list[str] = []

    if _visual_inspector is None:
        report = _empty_visual_inspection(enabled=False)
        notes.append("disabled")
        return {
            **state,
            "visual_inspection": report,
            "visual_inspection_text": _visual_inspection_to_prompt(report),
            "node_audits": _record_audit(
                state,
                NodeAudit(
                    node="visual_inspect",
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                    model_role="visual_inspector",
                    notes=notes,
                ),
            ),
        }

    alarm = state["alarm"]
    image_root = _VISUAL_INSPECT_POLICY.get("image_root", "data")
    image_path = resolve_alarm_image_path(alarm.image_url, image_root=image_root)
    if image_path is None or not image_path.exists():
        report = _empty_visual_inspection(
            enabled=True,
            model_name=_visual_inspector.model_name,
            error=f"image_unavailable:{alarm.image_url}",
        )
        notes.append("image_unavailable")
        return {
            **state,
            "visual_inspection": report,
            "visual_inspection_text": _visual_inspection_to_prompt(report),
            "node_audits": _record_audit(
                state,
                NodeAudit(
                    node="visual_inspect",
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                    model_name=_visual_inspector.model_name,
                    model_role="visual_inspector",
                    notes=notes,
                ),
            ),
        }

    skip_on_failure = bool(_VISUAL_INSPECT_POLICY.get("skip_on_failure", True))
    max_attempts = int(_VISUAL_INSPECT_POLICY.get("json_retry_attempts", 2))
    try:
        payload, invocation = _visual_inspector.invoke_json(
            image_path,
            system_prompt=VISUAL_INSPECT_SYSTEM_PROMPT,
            user_prompt=_build_visual_inspect_user_prompt(alarm),
            max_attempts=max_attempts,
        )
        normalized = _normalize_visual_inspection(payload)
        report = {
            "enabled": True,
            "model_name": invocation.model_name,
            **normalized,
            "elapsed_ms": invocation.elapsed_ms,
            "error": None,
        }
        notes.append(f"attempts={invocation.attempts}")
        audit = NodeAudit(
            node="visual_inspect",
            elapsed_ms=invocation.elapsed_ms,
            attempts=invocation.attempts,
            model_name=invocation.model_name,
            model_role="visual_inspector",
            notes=notes,
        )
    except Exception as exc:  # noqa: BLE001
        if not skip_on_failure:
            raise
        report = _empty_visual_inspection(
            enabled=True,
            model_name=_visual_inspector.model_name,
            error=f"{exc.__class__.__name__}:{str(exc)[:160]}",
        )
        notes.append(f"failed:{exc.__class__.__name__}")
        audit = NodeAudit(
            node="visual_inspect",
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            attempts=max_attempts,
            model_name=_visual_inspector.model_name,
            model_role="visual_inspector",
            json_parse_failed=isinstance(exc, LLMJsonParseError),
            notes=notes,
        )

    return {
        **state,
        "visual_inspection": report,
        "visual_inspection_text": _visual_inspection_to_prompt(report),
        "node_audits": _record_audit(state, audit),
    }


def retrieve_evidence(state: AgentState) -> AgentState:
    started = time.perf_counter()
    evidence = rag_service.retrieve(state["retrieval_query"], settings.rag_top_k)
    return {
        **state,
        "evidence": evidence,
        "evidence_text": _evidence_to_prompt(evidence),
        "node_audits": _record_audit(state, _timed("retrieve_evidence", started)),
    }


def retrieve_cases(state: AgentState) -> AgentState:
    started = time.perf_counter()
    similar_cases = case_service.retrieve_similar_cases(state["alarm"], top_k=3)
    return {
        **state,
        "similar_cases": similar_cases,
        "similar_cases_text": _similar_cases_to_prompt(similar_cases),
        "node_audits": _record_audit(state, _timed("retrieve_cases", started)),
    }


GENERATE_SYSTEM_PROMPT = """\
你是一个机房视觉告警分析助手。
你必须严格基于输入事实回答，不允许编造知识库、历史案例或传感器信息。
如果提供了【知识库依据】，必须优先基于知识库依据回答；不足时必须明确说"当前知识库依据不足"。
risk_level 只能是 low、medium、high、unknown 之一。
当知识库包含 mAP50/Precision/Recall/F1/图像级误报率/RPS 等真实指标，summary 必须保留最关键的指标名称和数值。
next_actions 必须是可执行复核动作；对人员检测可靠性问题，至少有一条动作包含"误报率"，并覆盖漏检/连续帧/ROI 中至少一项。
只输出 JSON，不要 markdown、不要解释、不要 thinking process。
"""


def _build_generate_user_prompt(state: AgentState, repair_hint: str = "") -> str:
    alarm = state["alarm"]
    rule_hits = "\n".join(f"- {r}" for r in state["rule_hits"])
    prompt = f"""\
【告警信息】
- 告警 ID：{alarm.id}
- 告警类型：{alarm.alarm_type}
- 摄像头区域：{alarm.camera_area}
- 告警时间：{alarm.timestamp}
- 图片路径：{alarm.image_url}

【视觉检测结果】
{state['detections_text']}

【本地多模态模型复核（VLM 第二意见）】
{state.get('visual_inspection_text') or '（未启用）'}

【规则命中】
{rule_hits}

【知识库依据】
{state['evidence_text']}

【相似历史案例】
{state['similar_cases_text']}

【用户问题】
{state['question']}

只输出 JSON：
{{
  "risk_level": "low | medium | high | unknown",
  "summary": "一句话总结",
  "false_positive_possibility": "误报可能性分析",
  "next_actions": ["步骤1", "步骤2", "步骤3"],
  "missing_information": ["需要人工确认的信息1"]
}}
"""
    if repair_hint:
        prompt += f"\n【上一轮自审反馈，请整改】\n{repair_hint}\n"
    return prompt


def _generate_validator(payload: Any) -> None:
    normalized = normalize_analysis(payload)
    validate_analysis_contract(normalized)


def generate_analysis(state: AgentState) -> AgentState:
    """调用 primary LLM，内置 JSON 重试 + contract validator。"""
    started = time.perf_counter()
    notes: list[str] = []
    json_parse_failed = False
    repair_hint = ""
    critic = state.get("critic_report")
    if critic and not critic.get("pass_check"):
        repair_hint = critic.get("suggested_fix") or "\n".join(critic.get("issues") or [])

    try:
        payload, invocation = _primary_llm.invoke_json(
            system_prompt=GENERATE_SYSTEM_PROMPT,
            human_prompt=_build_generate_user_prompt(state, repair_hint=repair_hint),
            retry_prompt=_GENERATE_POLICY.get("json_retry_prompt"),
            max_attempts=int(_GENERATE_POLICY.get("json_retry_attempts", 3)),
            validator=_generate_validator,
        )
        structured = normalize_analysis(payload)
        validate_analysis_contract(structured)
        notes.append(f"attempts={invocation.attempts}")
    except (LLMJsonParseError, AnalysisContractError) as exc:
        json_parse_failed = True
        notes.append(f"fallback_reason={exc.__class__.__name__}")
        structured = _fallback_analysis(exc)
        invocation = None

    audit = NodeAudit(
        node="generate_analysis",
        elapsed_ms=int((time.perf_counter() - started) * 1000),
        attempts=invocation.attempts if invocation else int(_GENERATE_POLICY.get("json_retry_attempts", 3)),
        model_name=invocation.model_name if invocation else _primary_llm.model_name,
        model_role="primary",
        json_parse_failed=json_parse_failed,
        notes=notes,
    )
    return {
        **state,
        "structured_analysis": structured,
        "summary": json.dumps(structured, ensure_ascii=False),
        "node_audits": _record_audit(state, audit),
    }


def _fallback_analysis(exc: Exception) -> dict[str, Any]:
    return normalize_analysis(
        {
            "risk_level": "unknown",
            "summary": "模型未返回合法结构化结果，需人工复核。",
            "false_positive_possibility": "模型 JSON 解析失败，无法给出可靠的误报判断。",
            "next_actions": ["人工查看告警图片、规则命中结果和知识库依据"],
            "missing_information": [f"结构化解析失败：{exc.__class__.__name__}"],
        }
    )


def parse_analysis(state: AgentState) -> AgentState:
    """兼容旧接口：把 summary（原始字符串或已结构化 JSON）转成 structured_analysis。

    新链路下 generate_analysis 已经写入合法 structured_analysis，
    这里负责"模型只返回了一段文本时"的兜底，对应老测试 test_parse_analysis_falls_back_when_llm_returns_invalid_json。
    """
    started = time.perf_counter()
    if state.get("structured_analysis"):
        return {
            **state,
            "node_audits": _record_audit(state, _timed("parse_analysis", started)),
        }

    raw_summary = state.get("summary", "") or ""
    notes: list[str] = []
    try:
        payload = json.loads(raw_summary)
        structured = normalize_analysis(payload)
        validate_analysis_contract(structured)
    except (json.JSONDecodeError, AnalysisContractError, ValueError) as exc:
        notes.append(f"fallback_reason={exc.__class__.__name__}")
        structured = StructuredAnalysis(
            risk_level="unknown",
            summary=raw_summary[:300] if raw_summary else "缺少模型输出",
            false_positive_possibility="模型未返回合法结构化结果，需人工复核。",
            next_actions=["人工查看告警图片、规则命中结果和知识库依据"],
            missing_information=["结构化解析失败，缺少稳定 JSON 输出"],
        ).model_dump()

    return {
        **state,
        "structured_analysis": structured,
        "node_audits": _record_audit(
            state,
            NodeAudit(
                node="parse_analysis",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                json_parse_failed=bool(notes),
                notes=notes,
            ),
        ),
    }


CRITIC_SYSTEM_PROMPT = """\
你是一个严格的"分析质检员"，负责审核机房告警 agent 给出的结论。
你只输出 JSON，不要 markdown、不要 thinking process。
"""


def _build_critic_user_prompt(state: AgentState) -> str:
    structured = state.get("structured_analysis") or {}
    return f"""\
【告警类型】{state['alarm'].alarm_type}
【摄像头区域】{state['alarm'].camera_area}
【规则命中】
{chr(10).join(f"- {r}" for r in state['rule_hits'])}
【知识库依据】
{state['evidence_text']}
【待审核分析结论】
{json.dumps(structured, ensure_ascii=False, indent=2)}

请审核结论是否：
1. 落到了知识库依据，没编造没出现的指标/规范
2. 充分照顾到规则命中（尤其是低置信度/小目标这类警告）
3. next_actions 至少有一条覆盖"误报率/漏检/连续帧/ROI"中的维度

只输出 JSON：
{{
  "pass_check": true,
  "evidence_aligned": true,
  "rule_aligned": true,
  "issues": ["问题1", "问题2"],
  "suggested_fix": "如不通过，给出整改方向"
}}
"""


def self_critic(state: AgentState) -> AgentState:
    if _critic_llm is None:
        return {
            **state,
            "critic_report": None,
            "node_audits": _record_audit(
                state,
                NodeAudit(node="self_critic", elapsed_ms=0, notes=["disabled"]),
            ),
        }
    started = time.perf_counter()
    notes: list[str] = []
    critic_pass: bool | None = None
    json_parse_failed = False
    try:
        payload, invocation = _critic_llm.invoke_json(
            system_prompt=CRITIC_SYSTEM_PROMPT,
            human_prompt=_build_critic_user_prompt(state),
            max_attempts=int(_GENERATE_POLICY.get("json_retry_attempts", 3)),
        )
        report = normalize_critic_report(payload)
        critic_pass = report["pass_check"]
        notes.append(f"attempts={invocation.attempts}")
    except (LLMJsonParseError, AnalysisContractError) as exc:
        json_parse_failed = True
        notes.append(f"fallback_reason={exc.__class__.__name__}")
        report = {
            "pass_check": True,
            "evidence_aligned": True,
            "rule_aligned": True,
            "issues": [f"critic_failed:{exc.__class__.__name__}"],
            "suggested_fix": "",
        }
        critic_pass = True

    return {
        **state,
        "critic_report": report,
        "node_audits": _record_audit(
            state,
            NodeAudit(
                node="self_critic",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                attempts=invocation.attempts if not json_parse_failed else int(_GENERATE_POLICY.get("json_retry_attempts", 3)),
                model_name=_critic_llm.model_name,
                model_role="critic",
                json_parse_failed=json_parse_failed,
                critic_pass=critic_pass,
                notes=notes,
            ),
        ),
    }


def _needs_repair(state: AgentState) -> str:
    report = state.get("critic_report")
    if not report or report.get("pass_check"):
        return "ok"
    max_rounds = int(_CRITIC_POLICY.get("max_repair_rounds", 1))
    rounds = int(state.get("repair_rounds") or 0)
    if rounds >= max_rounds:
        return "ok"
    return "repair"


def repair_loop(state: AgentState) -> AgentState:
    started = time.perf_counter()
    rounds = int(state.get("repair_rounds") or 0) + 1
    return {
        **state,
        "repair_rounds": rounds,
        "node_audits": _record_audit(
            state,
            NodeAudit(
                node="repair_loop",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                notes=[f"round={rounds}"],
            ),
        ),
    }


def finalize(state: AgentState) -> AgentState:
    started = time.perf_counter()
    structured = state.get("structured_analysis") or _fallback_analysis(
        AnalysisContractError("missing structured_analysis")
    )
    return {
        **state,
        "structured_analysis": structured,
        "final_status": _final_status(state),
        "node_audits": _record_audit(state, _timed("finalize", started)),
    }


def _final_status(state: AgentState) -> str:
    for audit in state.get("node_audits") or []:
        if audit.json_parse_failed and audit.node == "generate_analysis":
            return "degraded"
    report = state.get("critic_report") or {}
    if report and not report.get("pass_check"):
        return "degraded"
    return "ok"


def build_agent_graph():
    graph = StateGraph(AgentState)

    graph.add_node("prepare_context", prepare_context)
    graph.add_node("visual_inspect", visual_inspect)
    graph.add_node("check_rules", check_rules)
    graph.add_node("retrieve_evidence", retrieve_evidence)
    graph.add_node("retrieve_cases", retrieve_cases)
    graph.add_node("generate_analysis", generate_analysis)
    graph.add_node("parse_analysis", parse_analysis)
    graph.add_node("self_critic", self_critic)
    graph.add_node("repair_loop", repair_loop)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("prepare_context")
    graph.add_edge("prepare_context", "visual_inspect")
    graph.add_edge("visual_inspect", "check_rules")
    graph.add_edge("check_rules", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "retrieve_cases")
    graph.add_edge("retrieve_cases", "generate_analysis")
    graph.add_edge("generate_analysis", "parse_analysis")
    graph.add_edge("parse_analysis", "self_critic")
    graph.add_conditional_edges(
        "self_critic",
        _needs_repair,
        {
            "repair": "repair_loop",
            "ok": "finalize",
        },
    )
    graph.add_edge("repair_loop", "generate_analysis")
    graph.add_edge("finalize", END)

    return graph.compile()


agent_graph = build_agent_graph()
