"""模型版本 & 错误分析 Agent (LangGraph)。

链路：
  load_versions    → 读取 base + candidate
  load_eval_metrics→ 读取两版的指标
  load_error_cases → 读取 candidate 的 FP/FN
  cluster_errors   → 按 alarm_type+error_type 聚类（确定性、可重放）
  llm_compare      → 让 LLM 写一段对比 narrative + JSON
  llm_suggest      → 让 LLM 给上线建议 + 下一轮数据补充建议
  write_report     → 落盘 ModelEvalReport 到 model_eval_reports/

LLM 不可用 / JSON 抖动时，全部走规则兜底（与 auto-label-project skip_on_failure 一致），
保证这套链路在没有任何 LLM 服务的情况下也能产出可用 report。
"""
from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from backend.app.core.config import PROJECT_ROOT
from backend.app.core.model_registry import get_model_registry
from backend.app.models.model_eval import (
    DeploymentSuggestion,
    ErrorCase,
    ErrorCluster,
    EvalMetric,
    ModelEvalReport,
    ModelVersion,
    NextDataSuggestion,
    VersionComparison,
)
from backend.app.services.adapters import LLMJsonParseError
from backend.app.stores import (
    error_case_store,
    eval_metric_store,
    model_version_store,
)

_REGISTRY = get_model_registry()
_POLICY = _REGISTRY.policy(
    "model_eval",
    {
        "cluster_dimensions": ["alarm_type", "error_type"],
        "metric_promote_thresholds": {
            "map50_delta": 0.01,
            "image_level_fp_rate_delta": -0.005,
        },
        "report_dir": "data/agent_shared/model_eval_reports",
    },
)


class ModelEvalState(TypedDict, total=False):
    report_id: str
    base_version_id: str
    candidate_version_id: str
    base_version: ModelVersion
    candidate_version: ModelVersion
    base_metrics: list[EvalMetric]
    candidate_metrics: list[EvalMetric]
    error_cases: list[ErrorCase]
    clusters: list[ErrorCluster]
    comparison: VersionComparison
    deployment_suggestion: DeploymentSuggestion
    next_data_suggestions: list[NextDataSuggestion]
    llm_narrative: str
    audit: dict[str, Any]


# ---------- helpers ----------


def _new_report_id() -> str:
    return f"meval_{uuid.uuid4().hex[:12]}"


def _latest(metrics: list[EvalMetric]) -> EvalMetric | None:
    if not metrics:
        return None
    return sorted(metrics, key=lambda m: m.evaluated_at, reverse=True)[0]


def _delta(candidate: float | None, base: float | None) -> float:
    if candidate is None or base is None:
        return 0.0
    return float(candidate) - float(base)


def _safe_primary_llm():
    """Avoid hard-importing ChatOllama at module import time so tests without LLM still pass."""
    try:
        from backend.app.services.adapters import build_primary_llm

        return build_primary_llm()
    except Exception:
        return None


# ---------- nodes ----------


def load_versions(state: ModelEvalState) -> ModelEvalState:
    base = model_version_store.get(state["base_version_id"])
    candidate = model_version_store.get(state["candidate_version_id"])
    if base is None:
        raise ValueError(f"base model version not found: {state['base_version_id']}")
    if candidate is None:
        raise ValueError(f"candidate model version not found: {state['candidate_version_id']}")
    return {
        **state,
        "report_id": state.get("report_id") or _new_report_id(),
        "base_version": base,
        "candidate_version": candidate,
        "audit": state.get("audit") or {"started_at": time.perf_counter(), "llm_calls": []},
    }


def load_eval_metrics(state: ModelEvalState) -> ModelEvalState:
    return {
        **state,
        "base_metrics": eval_metric_store.by_version(state["base_version_id"]),
        "candidate_metrics": eval_metric_store.by_version(state["candidate_version_id"]),
    }


def load_error_cases(state: ModelEvalState) -> ModelEvalState:
    return {
        **state,
        "error_cases": error_case_store.by_version(state["candidate_version_id"]),
    }


def cluster_errors(state: ModelEvalState) -> ModelEvalState:
    """按配置的维度做确定性聚类，给 LLM 一个稳定的输入。"""
    dimensions = list(_POLICY.get("cluster_dimensions") or ["alarm_type", "error_type"])
    buckets: dict[tuple[str, ...], list[ErrorCase]] = {}
    for case in state.get("error_cases") or []:
        key = tuple(str(getattr(case, dim, "") or "unknown") for dim in dimensions)
        buckets.setdefault(key, []).append(case)

    clusters: list[ErrorCluster] = []
    for idx, (key, items) in enumerate(sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True), start=1):
        alarm_types = Counter(item.alarm_type for item in items)
        error_types = Counter(item.error_type for item in items)
        label = " / ".join(key)
        cluster = ErrorCluster(
            cluster_id=f"cluster_{idx:03d}",
            label=label,
            size=len(items),
            representative_case_ids=[item.case_id for item in items[:5]],
            dominant_alarm_type=alarm_types.most_common(1)[0][0] if alarm_types else None,
            dominant_error_type=error_types.most_common(1)[0][0] if error_types else None,
            description=(
                f"{len(items)} cases, dominant alarm_type={alarm_types.most_common(1)[0][0] if alarm_types else 'n/a'}, "
                f"error_type={error_types.most_common(1)[0][0] if error_types else 'n/a'}"
            ),
        )
        clusters.append(cluster)
        for case in items:
            case.cluster_id = cluster.cluster_id
            case.cluster_label = label
            error_case_store.upsert(case)
    return {**state, "clusters": clusters}


def compare_versions(state: ModelEvalState) -> ModelEvalState:
    base_metric = _latest(state.get("base_metrics") or [])
    candidate_metric = _latest(state.get("candidate_metrics") or [])
    deltas: dict[str, float] = {}
    if base_metric and candidate_metric:
        for key in ("map50", "precision", "recall", "f1", "image_level_fp_rate", "rps"):
            deltas[f"{key}_delta"] = _delta(getattr(candidate_metric, key), getattr(base_metric, key))

    thresholds = _POLICY.get("metric_promote_thresholds") or {}
    map_delta = deltas.get("map50_delta", 0.0)
    fp_delta = deltas.get("image_level_fp_rate_delta", 0.0)
    promote_map_th = float(thresholds.get("map50_delta", 0.01))
    promote_fp_th = float(thresholds.get("image_level_fp_rate_delta", -0.005))

    candidate_wins = map_delta >= promote_map_th and (fp_delta <= promote_fp_th or fp_delta == 0.0)
    rationale_bits = []
    if map_delta:
        rationale_bits.append(f"mAP50 Δ={map_delta:+.3f} (阈值 {promote_map_th:+.3f})")
    if fp_delta:
        rationale_bits.append(f"image-level FP Δ={fp_delta:+.4f} (阈值 {promote_fp_th:+.4f})")
    if not rationale_bits:
        rationale_bits.append("缺少可比指标，无法做定量判断。")

    comparison = VersionComparison(
        base_version_id=state["base_version_id"],
        candidate_version_id=state["candidate_version_id"],
        metric_deltas=deltas,
        candidate_wins=candidate_wins,
        rationale="；".join(rationale_bits),
    )
    return {**state, "comparison": comparison}


COMPARE_NARRATIVE_SYSTEM = """\
你是一个负责机房视觉模型上线评审的资深工程师。
你只输出 JSON，不要 markdown / thinking process。
所有结论必须基于给定的指标差异和聚类信息，禁止编造数据集。
"""


def _build_compare_user_prompt(state: ModelEvalState) -> str:
    cmp_ = state["comparison"]
    clusters = state.get("clusters") or []
    cluster_lines = "\n".join(
        f"- {c.cluster_id} | {c.label} | size={c.size} | rep_cases={','.join(c.representative_case_ids[:3])}"
        for c in clusters[:8]
    ) or "(no clusters)"
    return f"""\
【基线版本】{state['base_version'].version_id}
【候选版本】{state['candidate_version'].version_id}
【指标差异】
{json.dumps(cmp_.metric_deltas, ensure_ascii=False, indent=2)}
【规则判定】candidate_wins={cmp_.candidate_wins}，原因：{cmp_.rationale}
【候选版本误差聚类 Top8】
{cluster_lines}

请只输出 JSON：
{{
  "narrative": "面向评审同学的一段对比说明（80~160字）",
  "deployment_decision": "promote | hold | rollback",
  "deployment_rationale": "为什么这么决定",
  "next_actions": ["最关键的复核或上线动作1", "动作2", "动作3"]
}}
"""


def llm_compare_versions(state: ModelEvalState) -> ModelEvalState:
    audit = dict(state.get("audit") or {})
    llm = _safe_primary_llm()
    fallback_narrative = (
        f"{'建议上线' if state['comparison'].candidate_wins else '建议保持当前线上版本'}："
        f"{state['comparison'].rationale}"
    )
    fallback_decision = "promote" if state["comparison"].candidate_wins else "hold"
    fallback_actions = [
        "对 Top1 聚类样本人工抽检",
        "对线上灰度环境观察 24h 误报率",
        "保留 base 版本作为快速回滚目标",
    ]

    if llm is None:
        audit.setdefault("llm_calls", []).append({"node": "llm_compare_versions", "fallback": "no_llm"})
        suggestion = DeploymentSuggestion(
            target_version_id=state["candidate_version_id"],
            decision=fallback_decision,  # type: ignore[arg-type]
            rationale=fallback_narrative,
            next_actions=fallback_actions,
        )
        return {**state, "llm_narrative": fallback_narrative, "deployment_suggestion": suggestion, "audit": audit}

    try:
        payload, invocation = llm.invoke_json(
            COMPARE_NARRATIVE_SYSTEM,
            _build_compare_user_prompt(state),
            max_attempts=int(_REGISTRY.policy("generate", {}).get("json_retry_attempts", 3)),
        )
        audit.setdefault("llm_calls", []).append({
            "node": "llm_compare_versions",
            "attempts": invocation.attempts,
            "elapsed_ms": invocation.elapsed_ms,
            "model_name": invocation.model_name,
        })
        decision_raw = str(payload.get("deployment_decision") or "hold").strip().lower()
        if decision_raw not in {"promote", "hold", "rollback"}:
            decision_raw = "hold"
        actions = [str(a).strip() for a in (payload.get("next_actions") or []) if str(a).strip()]
        narrative = str(payload.get("narrative") or "").strip() or fallback_narrative
        rationale = str(payload.get("deployment_rationale") or "").strip() or fallback_narrative
        chinese_outputs = [narrative, rationale, *(actions or fallback_actions)]
        if any(not any("\u4e00" <= char <= "\u9fff" for char in text) for text in chinese_outputs):
            raise ValueError("模型评估结论必须全部使用中文")
        suggestion = DeploymentSuggestion(
            target_version_id=state["candidate_version_id"],
            decision=decision_raw,  # type: ignore[arg-type]
            rationale=rationale,
            next_actions=actions or fallback_actions,
        )
        return {**state, "llm_narrative": narrative, "deployment_suggestion": suggestion, "audit": audit}
    except (LLMJsonParseError, Exception) as exc:  # noqa: BLE001
        audit.setdefault("llm_calls", []).append({
            "node": "llm_compare_versions",
            "fallback": exc.__class__.__name__,
        })
        suggestion = DeploymentSuggestion(
            target_version_id=state["candidate_version_id"],
            decision=fallback_decision,  # type: ignore[arg-type]
            rationale=fallback_narrative,
            next_actions=fallback_actions,
        )
        return {**state, "llm_narrative": fallback_narrative, "deployment_suggestion": suggestion, "audit": audit}


def suggest_next_data(state: ModelEvalState) -> ModelEvalState:
    """对每个聚类按规则推一个补数据建议；LLM 可用则覆盖 rationale。

    保持规则在外，LLM 在里：即便 LLM 故障，建议列表仍然有结构。
    """
    suggestions: list[NextDataSuggestion] = []
    for cluster in state.get("clusters") or []:
        needed = max(20, cluster.size * 2)
        suggestions.append(
            NextDataSuggestion(
                cluster_id=cluster.cluster_id,
                needed_samples=needed,
                rationale=(
                    f"针对 {cluster.label} 聚类（{cluster.size} 例），按 2x 补充以拉平召回；"
                    f"优先收集 {cluster.dominant_alarm_type or '同类型'} 区域真实告警。"
                ),
                suggested_sources=[
                    "线上历史告警同区域回放",
                    "标注人员从相邻摄像头补采",
                    "灰度环境 7 天内 review_queue=approved 的样本",
                ],
            )
        )
    return {**state, "next_data_suggestions": suggestions}


def write_report(state: ModelEvalState) -> ModelEvalState:
    audit = dict(state.get("audit") or {})
    started_at = float(audit.get("started_at") or time.perf_counter())
    audit["total_elapsed_ms"] = int((time.perf_counter() - started_at) * 1000)

    report = ModelEvalReport(
        report_id=state["report_id"],
        base_version_id=state["base_version_id"],
        candidate_version_id=state["candidate_version_id"],
        summary=state.get("llm_narrative") or state["comparison"].rationale,
        version_comparison=state["comparison"],
        error_clusters=state.get("clusters") or [],
        deployment_suggestion=state["deployment_suggestion"],
        next_data_suggestions=state.get("next_data_suggestions") or [],
        audit=audit,
    )
    report_dir = Path(_POLICY.get("report_dir", "data/agent_shared/model_eval_reports"))
    if not report_dir.is_absolute():
        report_dir = PROJECT_ROOT / report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    target = report_dir / f"{report.report_id}.json"
    target.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {**state, "audit": audit}


def build_model_eval_graph():
    graph = StateGraph(ModelEvalState)
    graph.add_node("load_versions", load_versions)
    graph.add_node("load_eval_metrics", load_eval_metrics)
    graph.add_node("load_error_cases", load_error_cases)
    graph.add_node("cluster_errors", cluster_errors)
    graph.add_node("compare_versions", compare_versions)
    graph.add_node("llm_compare_versions", llm_compare_versions)
    graph.add_node("suggest_next_data", suggest_next_data)
    graph.add_node("write_report", write_report)

    graph.set_entry_point("load_versions")
    graph.add_edge("load_versions", "load_eval_metrics")
    graph.add_edge("load_eval_metrics", "load_error_cases")
    graph.add_edge("load_error_cases", "cluster_errors")
    graph.add_edge("cluster_errors", "compare_versions")
    graph.add_edge("compare_versions", "llm_compare_versions")
    graph.add_edge("llm_compare_versions", "suggest_next_data")
    graph.add_edge("suggest_next_data", "write_report")
    graph.add_edge("write_report", END)
    return graph.compile()


model_eval_agent = build_model_eval_graph()


def run_model_eval_agent(
    base_version_id: str,
    candidate_version_id: str,
    *,
    report_id: str | None = None,
) -> ModelEvalReport:
    initial: ModelEvalState = {
        "base_version_id": base_version_id,
        "candidate_version_id": candidate_version_id,
        "report_id": report_id or _new_report_id(),
    }
    result = model_eval_agent.invoke(initial)
    return ModelEvalReport(
        report_id=result["report_id"],
        base_version_id=base_version_id,
        candidate_version_id=candidate_version_id,
        summary=result.get("llm_narrative") or result["comparison"].rationale,
        version_comparison=result["comparison"],
        error_clusters=result.get("clusters") or [],
        deployment_suggestion=result["deployment_suggestion"],
        next_data_suggestions=result.get("next_data_suggestions") or [],
        audit=result.get("audit") or {},
    )
