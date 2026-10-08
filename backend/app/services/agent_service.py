"""AgentService: 把 LangGraph 状态机包成 API/SSE/批处理三种交互形态。

参考 auto-label-project/scripts/run_pipeline.py 的 batch + workers 思路，
在 analyze_batch 里复用 ThreadPoolExecutor 把多条告警的 LangGraph 调用并发起来。
每次分析都会写一份完整 audit JSON 到 data/agent_audit/<analysis_id>.json。
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from backend.app.core.model_registry import get_model_registry
from backend.app.models.alarm import (
    AgentAnalysisResponse,
    AgentAudit,
    Alarm,
    NodeAudit,
    SimilarCaseEvidence,
    VisualInspection,
)
from backend.app.services.agent_graph import AgentState, agent_graph
from backend.app.services.audit_store import AuditStore

_LOGGER = logging.getLogger("gdsagent.agent_service")

_REGISTRY = get_model_registry()
_AGENT_ID = _REGISTRY.config.get("agent_id", "gds_alarm_agent")
_AGENT_VERSION = _REGISTRY.config.get("agent_version", "0.2.0")
_AUDIT_POLICY = _REGISTRY.policy("audit", {"enabled": True, "directory": "data/agent_audit"})
_CONCURRENCY_POLICY = _REGISTRY.policy("concurrency", {"batch_workers": 4, "batch_size": 8})
_audit_store = AuditStore(_AUDIT_POLICY.get("directory", "data/agent_audit"))


class AgentService:
    NODE_MESSAGES = {
        "prepare_context": "已读取视觉告警上下文",
        "visual_inspect": "已完成本地多模态视觉复核",
        "check_rules": "已完成规则检查",
        "retrieve_evidence": "已完成知识库检索",
        "retrieve_cases": "已完成相似历史案例检索",
        "generate_analysis": "已完成大模型分析",
        "parse_analysis": "已完成结构化输出解析",
        "self_critic": "已完成结论自审",
        "repair_loop": "进入整改循环",
        "finalize": "已完成最终归一",
    }

    def _initial_state(self, alarm: Alarm, question: str) -> AgentState:
        return AgentState(
            analysis_id=f"analysis_{uuid.uuid4().hex[:12]}",
            alarm=alarm,
            question=question,
            detections_text="",
            rule_hits=[],
            retrieval_query="",
            evidence=[],
            rule_results=[],
            evidence_text="",
            summary="",
            structured_analysis=None,
            similar_cases=[],
            similar_cases_text="",
            critic_report=None,
            repair_rounds=0,
            visual_inspection=None,
            visual_inspection_text="",
            node_audits=[],
            final_status="ok",
        )

    def _build_audit(self, result: dict[str, Any], total_elapsed_ms: int) -> AgentAudit:
        node_audits_raw = result.get("node_audits") or []
        node_audits = [
            item if isinstance(item, NodeAudit) else NodeAudit.model_validate(item)
            for item in node_audits_raw
        ]
        return AgentAudit(
            analysis_id=result.get("analysis_id") or f"analysis_{uuid.uuid4().hex[:12]}",
            agent_id=_AGENT_ID,
            agent_version=_AGENT_VERSION,
            total_elapsed_ms=total_elapsed_ms,
            repair_rounds=int(result.get("repair_rounds") or 0),
            final_status=result.get("final_status") or "ok",
            node_audits=node_audits,
        )

    def _response_from_graph_result(
        self,
        alarm: Alarm,
        result: dict[str, Any],
        audit: AgentAudit,
    ) -> AgentAnalysisResponse:
        analysis = result["structured_analysis"]
        critic = result.get("critic_report") or {}
        visual_payload = result.get("visual_inspection")
        visual_inspection = (
            VisualInspection.model_validate(visual_payload) if visual_payload else None
        )
        return AgentAnalysisResponse(
            alarm_id=alarm.id,
            risk_level=analysis["risk_level"],
            summary=analysis["summary"],
            rule_hits=result["rule_hits"],
            evidence=result["evidence"],
            similar_cases=self._format_similar_cases(result.get("similar_cases") or []),
            next_actions=analysis["next_actions"],
            false_positive_possibility=analysis.get("false_positive_possibility", ""),
            missing_information=analysis.get("missing_information") or [],
            critic_feedback=(critic.get("suggested_fix") or None) if critic else None,
            visual_inspection=visual_inspection,
            audit=audit,
        )

    def _format_similar_cases(self, similar_cases: list) -> list[SimilarCaseEvidence]:
        formatted: list[SimilarCaseEvidence] = []
        for item in similar_cases:
            case = item.case
            formatted.append(
                SimilarCaseEvidence(
                    case_id=case.case_id,
                    alarm_type=case.alarm_type,
                    camera_area=case.camera_area,
                    final_result=case.final_result,
                    root_cause=case.root_cause,
                    resolution=case.resolution,
                    score=item.score,
                    match_reason=item.match_reason,
                    created_at=case.created_at,
                )
            )
        return formatted

    def _persist_audit(self, alarm: Alarm, response: AgentAnalysisResponse) -> None:
        if not _AUDIT_POLICY.get("enabled", True):
            return
        try:
            _audit_store.write(
                response.audit.analysis_id if response.audit else f"analysis_{uuid.uuid4().hex[:12]}",
                {
                    "alarm_id": alarm.id,
                    "alarm_type": alarm.alarm_type,
                    "camera_area": alarm.camera_area,
                    "response": response.model_dump(),
                },
            )
        except Exception as exc:  # noqa: BLE001
            # 审计落盘失败不应阻塞主流程，但必须留下可检索的日志供运维发现。
            _LOGGER.warning("audit persistence failed: %s", exc)

    def analyze(self, alarm: Alarm, question: str) -> AgentAnalysisResponse:
        started = time.perf_counter()
        state = self._initial_state(alarm, question)
        result = agent_graph.invoke(state)
        total_elapsed_ms = int((time.perf_counter() - started) * 1000)
        audit = self._build_audit(result, total_elapsed_ms)
        response = self._response_from_graph_result(alarm, result, audit)
        self._persist_audit(alarm, response)
        return response

    def analyze_batch(
        self,
        items: list[tuple[Alarm, str]],
        *,
        workers: int | None = None,
    ) -> list[AgentAnalysisResponse]:
        if not items:
            return []
        max_workers = max(1, int(workers or _CONCURRENCY_POLICY.get("batch_workers", 4)))
        if max_workers == 1:
            return [self.analyze(alarm, question) for alarm, question in items]
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(self.analyze, alarm, question) for alarm, question in items]
            return [future.result() for future in futures]

    def _sse_event(self, payload: dict) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def stream_analyze(self, alarm: Alarm, question: str) -> Iterator[str]:
        started_at = time.perf_counter()
        last_step_at = started_at

        yield self._sse_event({"event": "step", "message": "开始分析视觉告警"})

        final_state: dict[str, Any] = dict(self._initial_state(alarm, question))

        try:
            for chunk in agent_graph.stream(final_state, stream_mode="updates"):
                now = time.perf_counter()
                elapsed = int((now - last_step_at) * 1000)
                last_step_at = now
                for node_name, node_update in chunk.items():
                    if isinstance(node_update, dict):
                        final_state.update(node_update)
                    yield self._sse_event({
                        "event": "step",
                        "message": self.NODE_MESSAGES.get(node_name, f"{node_name} 已完成"),
                        "node": node_name,
                        "elapsed_ms": elapsed,
                    })

            total_elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            audit = self._build_audit(final_state, total_elapsed_ms)
            response = self._response_from_graph_result(alarm, final_state, audit)
            self._persist_audit(alarm, response)

            yield self._sse_event({
                "event": "final",
                "elapsed_ms": total_elapsed_ms,
                "data": response.model_dump(),
            })

        except Exception as exc:  # noqa: BLE001
            yield self._sse_event({
                "event": "error",
                "message": f"Agent 分析失败：{exc}",
                "elapsed_ms": int((time.perf_counter() - started_at) * 1000),
            })


agent_service = AgentService()
