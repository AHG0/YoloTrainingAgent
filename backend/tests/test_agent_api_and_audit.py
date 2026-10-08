"""补充测试：Agent 服务与审计链路、Agent/Trace/Alarms 路由。

覆盖基线中覆盖率最低的模块：
- backend/app/services/agent_service.py (29%)
- backend/app/api/routes/agent.py (43%)
- backend/app/api/routes/trace.py (43%)
- backend/app/services/audit_store.py (46%)
- backend/app/api/routes/alarms.py (63%)
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

import backend.app.api.routes.agent as agent_routes
import backend.app.api.routes.alarms as alarms_routes
import backend.app.api.routes.trace as trace_routes
import backend.app.services.agent_service as agent_service_module
from backend.app.main import app
from backend.app.models.alarm import Alarm, Detection, NodeAudit
from backend.app.models.trace import AgentRun, Artifact, ToolInvocation
from backend.app.services.audit_store import AuditStore

client = TestClient(app)


def _alarm(alarm_id: str = "alarm_001") -> Alarm:
    return Alarm(
        id=alarm_id,
        alarm_type="water_leak",
        camera_area="A1",
        timestamp="2026-09-05T10:00:00",
        image_url="/uploads/a.jpg",
        detections=[
            Detection(label="water_leak", confidence=0.91, bbox=[10, 20, 30, 40]),
        ],
    )


class _FakeGraph:
    """替代 LangGraph 的最小桩：记录调用并返回预设结果。"""

    def __init__(self, invoke_result: dict | None = None, stream_chunks: list | None = None,
                 stream_error: Exception | None = None) -> None:
        self.invoke_result = invoke_result or {}
        self.stream_chunks = stream_chunks or []
        self.stream_error = stream_error
        self.invoke_calls: list[dict] = []
        self.stream_calls: list[dict] = []

    def invoke(self, state: dict) -> dict:
        self.invoke_calls.append(state)
        return dict(self.invoke_result)

    def stream(self, state: dict, *, stream_mode: str = "updates"):
        self.stream_calls.append({"state": state, "stream_mode": stream_mode})
        if self.stream_error is not None:
            raise self.stream_error
        yield from self.stream_chunks


def _graph_result() -> dict:
    return {
        "analysis_id": "analysis_test001",
        "structured_analysis": {
            "risk_level": "high",
            "summary": "疑似真实漏水",
            "next_actions": ["派单维修"],
            "false_positive_possibility": "低",
        },
        "rule_hits": ["night_flow"],
        "evidence": [],
        "repair_rounds": 0,
        "final_status": "ok",
        "node_audits": [
            {"node": "prepare_context", "elapsed_ms": 3},
            NodeAudit(node="finalize", elapsed_ms=5),
        ],
    }


# ---------------------------------------------------------------------------
# AuditStore
# ---------------------------------------------------------------------------

def test_audit_store_write_creates_json_record(tmp_path) -> None:
    store = AuditStore(tmp_path / "audit")
    target = store.write("analysis_ok1", {"alarm_id": "a1"})

    assert target.exists()
    record = json.loads(target.read_text(encoding="utf-8"))
    assert record["analysis_id"] == "analysis_ok1"
    assert record["alarm_id"] == "a1"
    assert "written_at" in record
    # 原子写入的临时文件不应残留
    assert list(tmp_path.glob(".*.tmp")) == []


def test_audit_store_write_overwrites_same_analysis_id(tmp_path) -> None:
    store = AuditStore(tmp_path)
    store.write("analysis_dup", {"round": 1})
    store.write("analysis_dup", {"round": 2})

    record = json.loads((tmp_path / "analysis_dup.json").read_text(encoding="utf-8"))
    assert record["round"] == 2


def test_audit_store_rejects_path_traversal(tmp_path) -> None:
    store = AuditStore(tmp_path)
    for unsafe in ("../evil", "a/b", "", ".hidden", "x" * 201):
        try:
            store.write(unsafe, {})
        except ValueError as exc:
            assert "unsafe analysis_id" in str(exc)
        else:
            raise AssertionError(f"expected ValueError for {unsafe!r}")


# ---------------------------------------------------------------------------
# AgentService
# ---------------------------------------------------------------------------

def test_agent_service_analyze_invokes_graph_and_persists_audit(tmp_path, monkeypatch) -> None:
    fake = _FakeGraph(invoke_result=_graph_result())
    monkeypatch.setattr(agent_service_module, "agent_graph", fake)
    monkeypatch.setattr(
        agent_service_module, "_AUDIT_POLICY", {"enabled": True, "directory": str(tmp_path)}
    )
    monkeypatch.setattr(agent_service_module, "_audit_store", AuditStore(tmp_path))

    service = agent_service_module.AgentService()
    response = service.analyze(_alarm(), "是否误报？")

    assert len(fake.invoke_calls) == 1
    assert fake.invoke_calls[0]["alarm"].id == "alarm_001"
    assert response.alarm_id == "alarm_001"
    assert response.risk_level == "high"
    assert response.summary == "疑似真实漏水"
    assert response.next_actions == ["派单维修"]
    assert response.audit is not None
    assert response.audit.analysis_id == "analysis_test001"
    assert response.audit.final_status == "ok"
    assert [n.node for n in response.audit.node_audits] == ["prepare_context", "finalize"]
    # 审计已落盘
    assert (tmp_path / "analysis_test001.json").exists()


def test_agent_service_analyze_batch_empty_returns_empty_list() -> None:
    service = agent_service_module.AgentService()
    assert service.analyze_batch([]) == []


def test_agent_service_analyze_batch_single_worker_sequential(tmp_path, monkeypatch) -> None:
    fake = _FakeGraph(invoke_result=_graph_result())
    monkeypatch.setattr(agent_service_module, "agent_graph", fake)
    monkeypatch.setattr(agent_service_module, "_AUDIT_POLICY", {"enabled": False})
    monkeypatch.setattr(agent_service_module, "_audit_store", AuditStore(tmp_path))

    service = agent_service_module.AgentService()
    items = [(_alarm(f"alarm_{i:03d}"), "q") for i in range(3)]
    results = service.analyze_batch(items, workers=1)

    assert len(results) == 3
    assert [r.alarm_id for r in results] == ["alarm_000", "alarm_001", "alarm_002"]
    assert len(fake.invoke_calls) == 3


def test_agent_service_analyze_batch_parallel_workers(tmp_path, monkeypatch) -> None:
    fake = _FakeGraph(invoke_result=_graph_result())
    monkeypatch.setattr(agent_service_module, "agent_graph", fake)
    monkeypatch.setattr(agent_service_module, "_AUDIT_POLICY", {"enabled": False})
    monkeypatch.setattr(agent_service_module, "_audit_store", AuditStore(tmp_path))

    service = agent_service_module.AgentService()
    items = [(_alarm(f"alarm_{i:03d}"), "q") for i in range(4)]
    results = service.analyze_batch(items, workers=2)

    assert sorted(r.alarm_id for r in results) == [
        "alarm_000", "alarm_001", "alarm_002", "alarm_003",
    ]


def test_agent_service_persist_audit_swallows_failure(caplog, monkeypatch, tmp_path) -> None:
    class _BrokenStore:
        def write(self, *_args, **_kwargs):
            raise OSError("disk full")

    monkeypatch.setattr(
        agent_service_module, "_AUDIT_POLICY", {"enabled": True, "directory": "unused"}
    )
    monkeypatch.setattr(agent_service_module, "_audit_store", _BrokenStore())
    monkeypatch.setattr(agent_service_module, "agent_graph", _FakeGraph(_graph_result()))

    service = agent_service_module.AgentService()
    response = service.analyze(_alarm(), "q")  # 不应抛出异常

    assert response.alarm_id == "alarm_001"
    assert "audit persistence failed" in caplog.text


def test_agent_service_stream_analyze_emits_steps_and_final(tmp_path, monkeypatch) -> None:
    fake = _FakeGraph(
        stream_chunks=[
            {"prepare_context": {"evidence_text": "ctx"}},
            {
                "finalize": {
                    "final_status": "ok",
                    "structured_analysis": {
                        "risk_level": "high",
                        "summary": "疑似真实漏水",
                        "next_actions": ["派单维修"],
                    },
                    "rule_hits": [],
                    "evidence": [],
                }
            },
        ]
    )
    monkeypatch.setattr(agent_service_module, "agent_graph", fake)
    monkeypatch.setattr(agent_service_module, "_AUDIT_POLICY", {"enabled": False})
    monkeypatch.setattr(agent_service_module, "_audit_store", AuditStore(tmp_path))

    service = agent_service_module.AgentService()
    events = [
        json.loads(line.removeprefix("data: "))
        for line in service.stream_analyze(_alarm(), "q")
        if line.startswith("data: ")
    ]

    assert events[0]["event"] == "step"
    assert events[0]["message"] == "开始分析视觉告警"
    step_events = [e for e in events[1:] if e["event"] == "step"]
    assert [e["node"] for e in step_events] == ["prepare_context", "finalize"]
    assert "已读取视觉告警上下文" == step_events[0]["message"]
    final = events[-1]
    assert final["event"] == "final", final
    assert final["data"]["alarm_id"] == "alarm_001"
    assert final["data"]["risk_level"] == "high"
    assert fake.stream_calls[0]["stream_mode"] == "updates"


def test_agent_service_stream_analyze_reports_error_event(tmp_path, monkeypatch) -> None:
    fake = _FakeGraph(stream_error=RuntimeError("llm offline"))
    monkeypatch.setattr(agent_service_module, "agent_graph", fake)
    monkeypatch.setattr(agent_service_module, "_AUDIT_POLICY", {"enabled": False})
    monkeypatch.setattr(agent_service_module, "_audit_store", AuditStore(tmp_path))

    service = agent_service_module.AgentService()
    events = [
        json.loads(line.removeprefix("data: "))
        for line in service.stream_analyze(_alarm(), "q")
        if line.startswith("data: ")
    ]

    assert events[0]["event"] == "step"
    error_event = events[-1]
    assert error_event["event"] == "error"
    assert "llm offline" in error_event["message"]


def test_agent_service_format_similar_cases_maps_fields() -> None:
    service = agent_service_module.AgentService()
    case = SimpleNamespace(
        case_id="c1",
        alarm_type="water_leak",
        camera_area="B2",
        final_result="confirmed",
        root_cause="pipe aging",
        resolution="replaced",
        created_at="2026-09-01T00:00:00",
    )
    formatted = service._format_similar_cases(
        [SimpleNamespace(case=case, score=0.87, match_reason="same area")]
    )

    assert len(formatted) == 1
    assert formatted[0].case_id == "c1"
    assert formatted[0].score == 0.87
    assert formatted[0].match_reason == "same area"


def test_agent_service_response_includes_critic_and_visual() -> None:
    service = agent_service_module.AgentService()
    result = _graph_result()
    result["critic_report"] = {"suggested_fix": "补充夜间流量数据"}
    result["visual_inspection"] = {
        "enabled": True,
        "model_name": "llava-phi3",
        "confidence": 0.8,
    }
    result["structured_analysis"]["missing_information"] = ["夜间流量"]

    response = service._response_from_graph_result(
        _alarm(), result, service._build_audit(result, 42)
    )

    assert response.critic_feedback == "补充夜间流量数据"
    assert response.visual_inspection is not None
    assert response.visual_inspection.model_name == "llava-phi3"
    assert response.missing_information == ["夜间流量"]
    assert response.audit.total_elapsed_ms == 42


# ---------------------------------------------------------------------------
# /api/agent 路由
# ---------------------------------------------------------------------------

class _FakeAlarmStore:
    def __init__(self, alarms: dict[str, Alarm]) -> None:
        self._alarms = alarms

    def get_alarm(self, alarm_id: str):
        return self._alarms.get(alarm_id)


def _patch_alarm_store(monkeypatch, alarms: dict[str, Alarm]) -> None:
    monkeypatch.setattr(agent_routes, "alarm_store", _FakeAlarmStore(alarms))


def test_agent_analyze_returns_404_for_unknown_alarm(monkeypatch) -> None:
    _patch_alarm_store(monkeypatch, {})
    response = client.post("/api/agent/analyze", json={"alarm_id": "missing"})

    assert response.status_code == 404
    assert response.json()["detail"] == "Alarm not found"


def test_agent_analyze_success(monkeypatch) -> None:
    _patch_alarm_store(monkeypatch, {"alarm_001": _alarm()})

    captured: dict = {}

    def _fake_analyze(*, alarm: Alarm, question: str):
        captured["alarm_id"] = alarm.id
        captured["question"] = question
        result = _graph_result()
        audit = agent_service_module.AgentService()._build_audit(result, 1)
        return agent_service_module.AgentService()._response_from_graph_result(
            alarm, result, audit
        )

    monkeypatch.setattr(agent_routes.agent_service, "analyze", _fake_analyze)
    response = client.post(
        "/api/agent/analyze", json={"alarm_id": "alarm_001", "question": "误报吗？"}
    )

    assert response.status_code == 200
    assert captured == {"alarm_id": "alarm_001", "question": "误报吗？"}
    assert response.json()["risk_level"] == "high"


def test_agent_stream_returns_404_and_sse_content_type(monkeypatch) -> None:
    _patch_alarm_store(monkeypatch, {})

    missing = client.post("/api/agent/analyze/stream", json={"alarm_id": "missing"})
    assert missing.status_code == 404

    _patch_alarm_store(monkeypatch, {"alarm_001": _alarm()})
    monkeypatch.setattr(
        agent_routes.agent_service,
        "stream_analyze",
        lambda *, alarm, question: iter(["data: {}\n\n"]),
    )
    found = client.post("/api/agent/analyze/stream", json={"alarm_id": "alarm_001"})

    assert found.status_code == 200
    assert found.headers["content-type"].startswith("text/event-stream")


def test_agent_batch_rejects_empty_items_and_invalid_workers(monkeypatch) -> None:
    _patch_alarm_store(monkeypatch, {"alarm_001": _alarm()})

    empty = client.post("/api/agent/analyze/batch", json={"items": []})
    assert empty.status_code == 422

    zero_workers = client.post(
        "/api/agent/analyze/batch",
        json={"items": [{"alarm_id": "alarm_001"}], "workers": 0},
    )
    assert zero_workers.status_code == 422

    too_many_workers = client.post(
        "/api/agent/analyze/batch",
        json={"items": [{"alarm_id": "alarm_001"}], "workers": 33},
    )
    assert too_many_workers.status_code == 422


def test_agent_batch_reports_missing_alarm_id(monkeypatch) -> None:
    _patch_alarm_store(monkeypatch, {"alarm_001": _alarm()})
    response = client.post(
        "/api/agent/analyze/batch",
        json={"items": [{"alarm_id": "alarm_001"}, {"alarm_id": "alarm_missing"}]},
    )

    assert response.status_code == 404
    assert "alarm_missing" in response.json()["detail"]


def test_agent_batch_success(monkeypatch) -> None:
    _patch_alarm_store(monkeypatch, {f"alarm_{i}": _alarm(f"alarm_{i}") for i in ("a", "b")})
    def _fake_batch_analyze(*, alarm: Alarm, question: str):
        result = _graph_result()
        audit = agent_service_module.AgentService()._build_audit(result, 1)
        return agent_service_module.AgentService()._response_from_graph_result(
            alarm, result, audit
        )

    monkeypatch.setattr(
        agent_routes.agent_service,
        "analyze_batch",
        lambda pairs, workers=None: [
            _fake_batch_analyze(alarm=a, question=q) for a, q in pairs
        ],
    )
    response = client.post(
        "/api/agent/analyze/batch",
        json={"items": [{"alarm_id": "alarm_a"}, {"alarm_id": "alarm_b"}], "workers": 2},
    )

    assert response.status_code == 200
    assert [r["alarm_id"] for r in response.json()["results"]] == ["alarm_a", "alarm_b"]


# ---------------------------------------------------------------------------
# /api/trace 路由
# ---------------------------------------------------------------------------

def _run(run_id: str = "run_1") -> AgentRun:
    return AgentRun(run_id=run_id, agent_name="alarm_agent", trace_id=f"trace_{run_id}")


class _FakeRunStore:
    def __init__(self, runs: dict[str, AgentRun]) -> None:
        self._runs = runs

    def get(self, run_id: str):
        return self._runs.get(run_id)

    def latest(self, limit: int = 20):
        return list(self._runs.values())[:limit]


class _FakeInvocationStore:
    def __init__(self, items: dict[str, list[ToolInvocation]]) -> None:
        self._items = items

    def by_run(self, run_id: str):
        return self._items.get(run_id, [])


class _FakeArtifactStore:
    def __init__(self, items: dict[str, list[Artifact]]) -> None:
        self._items = items

    def by_run(self, run_id: str):
        return self._items.get(run_id, [])


def _patch_trace_stores(monkeypatch, runs: dict[str, AgentRun]) -> None:
    monkeypatch.setattr(trace_routes, "agent_run_store", _FakeRunStore(runs))
    monkeypatch.setattr(trace_routes, "tool_invocation_store", _FakeInvocationStore({}))
    monkeypatch.setattr(trace_routes, "artifact_store", _FakeArtifactStore({}))


def test_trace_list_runs_respects_limit(monkeypatch) -> None:
    runs = {f"run_{i}": _run(f"run_{i}") for i in range(5)}
    _patch_trace_stores(monkeypatch, runs)

    response = client.get("/api/trace/runs", params={"limit": 3})

    assert response.status_code == 200
    assert len(response.json()) == 3

    invalid = client.get("/api/trace/runs", params={"limit": 0})
    assert invalid.status_code == 422


def test_trace_run_detail_404_and_success(monkeypatch) -> None:
    _patch_trace_stores(monkeypatch, {"run_1": _run("run_1")})

    missing = client.get("/api/trace/runs/run_missing")
    assert missing.status_code == 404
    assert "run_missing" in missing.json()["detail"]

    found = client.get("/api/trace/runs/run_1")
    assert found.status_code == 200
    payload = found.json()
    assert payload["agent_run"]["run_id"] == "run_1"
    assert payload["tool_invocations"] == []
    assert payload["artifacts"] == []


def test_trace_tools_and_artifacts_404_for_unknown_run(monkeypatch) -> None:
    _patch_trace_stores(monkeypatch, {})

    assert client.get("/api/trace/runs/none/tools").status_code == 404
    assert client.get("/api/trace/runs/none/artifacts").status_code == 404


def test_trace_tools_and_artifacts_return_records(monkeypatch) -> None:
    invocation = ToolInvocation(
        invocation_id="inv_1", run_id="run_1", tool_name="fetch_context",
        status="succeeded", latency_ms=12,
    )
    artifact = Artifact(
        artifact_id="art_1", artifact_type="eval_report", uri="/data/report.json",
        producer_run_id="run_1",
    )
    monkeypatch.setattr(trace_routes, "agent_run_store", _FakeRunStore({"run_1": _run()}))
    monkeypatch.setattr(
        trace_routes, "tool_invocation_store", _FakeInvocationStore({"run_1": [invocation]})
    )
    monkeypatch.setattr(
        trace_routes, "artifact_store", _FakeArtifactStore({"run_1": [artifact]})
    )

    tools = client.get("/api/trace/runs/run_1/tools")
    assert tools.status_code == 200
    assert tools.json()[0]["tool_name"] == "fetch_context"

    arts = client.get("/api/trace/runs/run_1/artifacts")
    assert arts.status_code == 200
    assert arts.json()[0]["artifact_type"] == "eval_report"


# ---------------------------------------------------------------------------
# /api/alarms 路由（列表/详情/导入）
# ---------------------------------------------------------------------------

class _ListableAlarmStore:
    def __init__(self) -> None:
        self.alarms: dict[str, Alarm] = {"alarm_001": _alarm()}

    def list_alarms(self):
        return list(self.alarms.values())

    def get_alarm(self, alarm_id: str):
        return self.alarms.get(alarm_id)

    def import_alarm(self, alarm: Alarm):
        self.alarms[alarm.id] = alarm
        return alarm


def test_alarms_list_get_and_import(monkeypatch) -> None:
    store = _ListableAlarmStore()
    monkeypatch.setattr(alarms_routes, "alarm_store", store)

    listed = client.get("/api/alarms")
    assert listed.status_code == 200
    assert [a["id"] for a in listed.json()] == ["alarm_001"]

    found = client.get("/api/alarms/alarm_001")
    assert found.status_code == 200
    assert found.json()["alarm_type"] == "water_leak"

    missing = client.get("/api/alarms/alarm_none")
    assert missing.status_code == 404

    imported = client.post("/api/alarms/import", json=_alarm("alarm_002").model_dump())
    assert imported.status_code == 200
    assert store.alarms["alarm_002"].camera_area == "A1"
