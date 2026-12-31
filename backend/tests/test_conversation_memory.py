from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.main import app
from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.models.training import TrainingHyperParams
from backend.app.models.training_agent import (
    DatasetDecision,
    ToolCallRecord,
    TrainingAgentApproval,
    TrainingAgentRequest,
    TrainingAgentRun,
    TrainingPlan,
    TrainingResultAnalysis,
)
from backend.app.services.agents import conversation_memory, training_agent
from backend.app.services.agents.training_agent import run_training_agent


class _MemoryRunStore:
    """Minimal in-memory stand-in for the global run store."""

    def __init__(self) -> None:
        self._items: dict[str, TrainingAgentRun] = {}

    def get(self, run_id: str) -> TrainingAgentRun | None:
        return self._items.get(run_id)

    def upsert(self, run: TrainingAgentRun) -> TrainingAgentRun:
        self._items[run.run_id] = run
        return run

    def list(self) -> list[TrainingAgentRun]:
        return list(self._items.values())


def _dataset(dataset_id: str = "mem_ds", *, count: int = 1200) -> DatasetVersion:
    return DatasetVersion(
        dataset_id=dataset_id,
        task="water_leak",
        sample_count=count,
        classes=["water_leak"],
        split=DatasetSplit(
            train_sample_ids=[f"train_{i}" for i in range(max(1, count - 20))],
            val_sample_ids=[f"val_{i}" for i in range(20)],
        ),
        is_holdout_locked=False,
    )


def _plan(dataset_id: str = "mem_ds") -> TrainingPlan:
    return TrainingPlan(
        task="water_leak",
        objective="持续优化漏水检测",
        model_name="yolov8n_water_leak_agent",
        dataset=DatasetDecision(
            dataset_id=dataset_id,
            score=1.0,
            reasons=["only candidate"],
            rejected_candidates=[],
        ),
        hyper_params=TrainingHyperParams(
            base_weights="yolov8n.pt",
            epochs=2,
            imgsz=640,
            batch=8,
            lr0=0.01,
            patience=2,
        ),
        planner="ollama-native-tools",
        planner_rationale="沿用上一轮的低成本验证配置。",
    )


def _run(
    run_id: str,
    thread_id: str,
    objective: str,
    *,
    status: str = "planned",
    mode: str = "plan",
    plan: TrainingPlan | None = None,
    approval: TrainingAgentApproval | None = None,
    analysis: TrainingResultAnalysis | None = None,
    continued_from_run_id: str | None = None,
) -> TrainingAgentRun:
    request = TrainingAgentRequest(
        task="water_leak",
        campaign_id=f"campaign_{run_id}",
        thread_id=thread_id,
        objective=objective,
        mode=mode,
        use_llm_planner=False,
        continued_from_run_id=continued_from_run_id,
    )
    return TrainingAgentRun(
        run_id=run_id,
        status=status,
        request=request,
        plan=plan if plan is not None else _plan(),
        approval=approval,
        analysis=analysis,
    )


def test_thread_memory_persists_turns_and_rolls_up(monkeypatch):
    runs = _MemoryRunStore()
    monkeypatch.setattr(conversation_memory, "training_agent_run_store", runs)
    last_run: TrainingAgentRun | None = None
    for index in range(8):
        run = _run(
            f"train_agent_mem_{index}",
            "thread_mem_rollup",
            f"第 {index} 轮：训练 2 轮漏水检测",
        )
        if index == 7:
            run.status = "completed"
            run.analysis = TrainingResultAnalysis(
                job_id="job_mem",
                status="succeeded",
                headline="开发集评估通过，相对基线提升",
                normalized_metrics={"map50_95": 0.4213, "recall": 0.63},
            )
        runs.upsert(run)
        thread = conversation_memory.sync_run_memory(run)
        last_run = run

    assert thread.thread_id == "thread_mem_rollup"
    assert thread.title == "第 0 轮：训练 2 轮漏水检测"
    assert thread.run_count == 8
    assert thread.message_count == 16
    assert thread.summarized_message_count == 4
    assert thread.summary.startswith("较早对话摘要")
    assert "第 0 轮" in thread.summary

    detail = conversation_memory.get_thread_detail("thread_mem_rollup")
    assert detail is not None
    assert len(detail.messages) == 16
    assert len(detail.runs) == 8
    assert detail.thread.last_status == "completed"
    assistant = detail.messages[-1]
    assert assistant.role == "assistant"
    assert "开发集评估通过" in assistant.content
    assert "map50_95=0.4213" in assistant.content

    assert last_run is not None
    memory = conversation_memory.conversation_memory_for_request(
        last_run.request, exclude_run_id=last_run.run_id
    )
    assert memory is not None
    assert memory["rolling_summary"].startswith("较早对话摘要")
    assert memory["messages"]
    assert len(memory["messages"]) <= conversation_memory.THREAD_RECENT_MESSAGES
    assert all(item["run_id"] != last_run.run_id for item in memory["messages"])
    assert "训练证据必须来自工具结果" in memory["note"]


def test_thread_memory_reflects_approval_rejection():
    run = _run(
        "train_agent_reject_mem",
        "thread_reject_mem",
        "执行 2 轮漏水检测训练",
        status="awaiting_approval",
        mode="execute",
        approval=TrainingAgentApproval(stage="execute", status="pending"),
    )
    conversation_memory.sync_run_memory(run)
    assistant = conversation_memory.training_agent_message_store.get(
        "train_agent_reject_mem_assistant"
    )
    assert assistant is not None
    assert "等待人工审批" in assistant.content
    assert "尚未创建实验或提交训练" in assistant.content

    run.status = "rejected"
    run.approval = TrainingAgentApproval(
        stage="execute",
        status="rejected",
        decided_by="qa",
        note="暂不消耗 GPU",
    )
    conversation_memory.sync_run_memory(run)
    assistant = conversation_memory.training_agent_message_store.get(
        "train_agent_reject_mem_assistant"
    )
    assert assistant is not None
    assert "人工审批拒绝" in assistant.content
    assert "审批人：qa" in assistant.content
    assert "暂不消耗 GPU" in assistant.content


def test_native_planner_receives_thread_conversation_memory(monkeypatch):
    runs = _MemoryRunStore()
    monkeypatch.setattr(conversation_memory, "training_agent_run_store", runs)
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", runs.get)
    monkeypatch.setattr(training_agent.training_agent_run_store, "upsert", runs.upsert)

    prior = _run(
        "train_agent_prior_mem",
        "thread_planner_mem",
        "上一轮先用 yolov8n 规划 2 轮漏水检测",
    )
    runs.upsert(prior)
    conversation_memory.sync_run_memory(prior)

    dataset = _dataset("mem_ds", count=1800)
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(
        training_agent,
        "runtime_snapshot",
        lambda: {"cuda_available": True, "cuda_device_count": 1},
    )
    monkeypatch.setattr(
        training_agent,
        "history_snapshot",
        lambda *_args: {"experiments": [], "best_baseline_experiment_id": None},
    )

    class Message:
        def __init__(self, calls):
            self.content = ""
            self.tool_calls = calls

    captured: list[list] = []

    class NativePlanner:
        def __init__(self) -> None:
            self.turn = 0

        def invoke_tool_step(self, messages, _tools):
            captured.append(list(messages))
            self.turn += 1
            if self.turn == 1:
                return Message([
                    {"id": "d1", "name": "list_dataset_versions", "args": {}},
                    {"id": "q1", "name": "inspect_dataset_quality", "args": {}},
                    {"id": "r1", "name": "inspect_training_runtime", "args": {}},
                    {"id": "h1", "name": "list_training_history", "args": {}},
                ])
            return Message([{
                "id": "f1",
                "name": "finalize_training_plan",
                "args": {
                    "dataset_id": "mem_ds",
                    "base_weights": "yolov8n.pt",
                    "epochs": 2,
                    "imgsz": 640,
                    "batch": 8,
                    "lr0": 0.01,
                    "patience": 2,
                    "rationale": "延续上一轮的 2 轮低成本验证配置。",
                },
            }])

    monkeypatch.setattr(training_agent, "build_training_planner_llm", lambda: NativePlanner())
    run = run_training_agent(TrainingAgentRequest(
        task="water_leak",
        mode="plan",
        campaign_id="campaign_planner_mem",
        thread_id="thread_planner_mem",
        objective="把上一轮的 batch 设计再规划一次，看看要不要改小",
    ))

    assert run.status == "planned"
    assert len(captured) == 2
    opening = json.loads(captured[0][1].content)
    memory = opening["conversation_memory"]
    assert memory["thread_id"] == "thread_planner_mem"
    assert memory["messages"][0]["content"] == "上一轮先用 yolov8n 规划 2 轮漏水检测"
    assert "把上一轮的 batch" not in json.dumps(memory, ensure_ascii=False)
    tool_contents = [
        message.content
        for message in captured[1]
        if type(message).__name__ == "ToolMessage"
    ]
    assert any(
        "conversation_memory" in content and "上一轮先用 yolov8n" in content
        for content in tool_contents
    )

    detail = conversation_memory.get_thread_detail("thread_planner_mem")
    assert detail is not None
    assert len(detail.runs) == 2
    assert detail.thread.message_count == 4
    assert detail.messages[-1].content.startswith("训练方案：")


def test_thread_api_lists_threads_and_returns_detail(monkeypatch):
    runs = _MemoryRunStore()
    monkeypatch.setattr(conversation_memory, "training_agent_run_store", runs)
    run = _run("train_agent_api_mem", "thread_api_mem", "规划一个 2 轮漏水检测方案")
    runs.upsert(run)
    conversation_memory.sync_run_memory(run)

    client = TestClient(app)
    listing = client.get("/api/training-agent/threads?limit=10")
    assert listing.status_code == 200
    items = listing.json()
    assert [item["thread_id"] for item in items] == ["thread_api_mem"]
    assert items[0]["message_count"] == 2
    assert items[0]["last_status"] == "planned"

    detail = client.get("/api/training-agent/threads/thread_api_mem")
    assert detail.status_code == 200
    body = detail.json()
    assert body["thread"]["title"] == "规划一个 2 轮漏水检测方案"
    assert [message["role"] for message in body["messages"]] == ["user", "assistant"]
    assert body["runs"][0]["run_id"] == "train_agent_api_mem"

    missing = client.get("/api/training-agent/threads/thread_missing_mem")
    assert missing.status_code == 404


def test_thread_id_pattern_rejects_unsafe_values():
    with pytest.raises(ValidationError):
        TrainingAgentRequest(task="water_leak", thread_id="../escape")


def test_run_training_agent_records_thread_memory(monkeypatch):
    runs = _MemoryRunStore()
    monkeypatch.setattr(training_agent.training_agent_run_store, "get", runs.get)
    monkeypatch.setattr(training_agent.training_agent_run_store, "upsert", runs.upsert)
    dataset = _dataset("mem_ds")
    monkeypatch.setattr(training_agent.dataset_version_store, "list", lambda: [dataset])
    monkeypatch.setattr(training_agent.dataset_version_store, "get", lambda _: dataset)
    monkeypatch.setattr(training_agent, "runtime_snapshot", lambda: {"cuda_available": False})
    monkeypatch.setattr(
        training_agent,
        "history_snapshot",
        lambda *_args: {"experiments": [], "best_baseline_experiment_id": None},
    )

    run = run_training_agent(TrainingAgentRequest(
        task="water_leak",
        mode="plan",
        campaign_id="campaign_auto_mem",
        thread_id="thread_auto_mem",
        objective="用确定性规划验证会话记忆落库",
        use_llm_planner=False,
    ))

    assert run.status == "planned"
    detail = conversation_memory.get_thread_detail("thread_auto_mem")
    assert detail is not None
    assert detail.thread.thread_id == "thread_auto_mem"
    assert detail.thread.title == "用确定性规划验证会话记忆落库"
    assert detail.thread.message_count == 2
    assert detail.messages[0].role == "user"
    assert detail.messages[0].content == "用确定性规划验证会话记忆落库"
    assert "当前为仅规划（plan）阶段" in detail.messages[1].content


def test_thread_pointer_tracks_latest_run_when_older_run_writes_late(monkeypatch):
    runs = _MemoryRunStore()
    monkeypatch.setattr(conversation_memory, "training_agent_run_store", runs)
    older = _run("train_agent_ptr_old", "thread_pointer", "第一轮规划", status="awaiting_approval")
    older.created_at = "2026-12-31T10:00:00+08:00"
    newer = _run("train_agent_ptr_new", "thread_pointer", "第二轮规划", status="planned")
    newer.created_at = "2026-12-31T11:00:00+08:00"
    runs.upsert(older)
    runs.upsert(newer)

    conversation_memory.sync_run_memory(newer)
    conversation_memory.sync_run_memory(older)

    thread = conversation_memory.training_agent_thread_store.get("thread_pointer")
    assert thread is not None
    assert thread.last_run_id == "train_agent_ptr_new"
    assert thread.last_status == "planned"

    # Simulate a stale pointer left by an older build: detail refresh must heal it.
    thread.last_run_id = "train_agent_ptr_old"
    thread.last_status = "awaiting_approval"
    conversation_memory.training_agent_thread_store.upsert(thread)

    detail = conversation_memory.get_thread_detail("thread_pointer")
    assert detail is not None
    assert detail.thread.last_run_id == "train_agent_ptr_new"
    assert detail.thread.last_status == "planned"


def test_delete_thread_clears_memory_and_blocks_reconciliation(monkeypatch):
    runs = _MemoryRunStore()
    monkeypatch.setattr(conversation_memory, "training_agent_run_store", runs)
    run = _run("train_agent_del_mem", "thread_delete_mem", "删除这段对话")
    runs.upsert(run)
    conversation_memory.sync_run_memory(run)
    assert conversation_memory.get_thread_detail("thread_delete_mem") is not None

    deleted = conversation_memory.delete_thread("thread_delete_mem")
    assert deleted is not None
    assert deleted.deleted_at is not None
    assert conversation_memory.training_agent_message_store.for_thread("thread_delete_mem") == []
    assert [item.thread_id for item in conversation_memory.list_threads()] == []
    assert conversation_memory.get_thread_detail("thread_delete_mem") is None
    assert conversation_memory.conversation_memory_for_request(run.request) is None

    # Historical runs remain for the run center, but neither reconciliation nor
    # a late memory write may revive the deleted thread.
    conversation_memory.reconcile_threads()
    conversation_memory.sync_run_memory(run)
    assert runs.get("train_agent_del_mem") is not None
    assert conversation_memory.get_thread_detail("thread_delete_mem") is None
    assert conversation_memory.training_agent_message_store.for_thread("thread_delete_mem") == []


def test_delete_thread_rejects_active_runs(monkeypatch):
    runs = _MemoryRunStore()
    monkeypatch.setattr(conversation_memory, "training_agent_run_store", runs)
    run = _run(
        "train_agent_active_del",
        "thread_active_del",
        "正在执行的对话",
        status="executing",
        mode="execute",
    )
    runs.upsert(run)
    conversation_memory.sync_run_memory(run)

    with pytest.raises(ValueError, match="active runs"):
        conversation_memory.delete_thread("thread_active_del")
    assert conversation_memory.get_thread_detail("thread_active_del") is not None
    assert len(conversation_memory.training_agent_message_store.for_thread("thread_active_del")) == 2


def test_thread_delete_api_removes_or_rejects(monkeypatch):
    runs = _MemoryRunStore()
    monkeypatch.setattr(conversation_memory, "training_agent_run_store", runs)
    planned = _run("train_agent_api_del", "thread_api_del", "待删除的规划对话")
    runs.upsert(planned)
    conversation_memory.sync_run_memory(planned)
    active = _run(
        "train_agent_api_busy",
        "thread_api_busy",
        "正在执行的对话",
        status="executing",
        mode="execute",
    )
    runs.upsert(active)
    conversation_memory.sync_run_memory(active)

    client = TestClient(app)
    deleted = client.delete("/api/training-agent/threads/thread_api_del")
    assert deleted.status_code == 204
    assert deleted.content == b""
    assert client.get("/api/training-agent/threads/thread_api_del").status_code == 404
    listing = client.get("/api/training-agent/threads?limit=10")
    assert all(item["thread_id"] != "thread_api_del" for item in listing.json())

    conflict = client.delete("/api/training-agent/threads/thread_api_busy")
    assert conflict.status_code == 409
    assert "进行中" in conflict.json()["detail"]
    assert client.get("/api/training-agent/threads/thread_api_busy").status_code == 200

    missing = client.delete("/api/training-agent/threads/thread_missing_del")
    assert missing.status_code == 404


def test_campaign_continuation_run_does_not_repeat_user_message(monkeypatch):
    runs = _MemoryRunStore()
    monkeypatch.setattr(conversation_memory, "training_agent_run_store", runs)
    objective = "第二轮：沿用上一轮的数据集和权重，再规划 2 轮"
    first = _run("train_agent_turn_first", "thread_continue_mem", objective, status="completed")
    first.created_at = "2026-12-31T10:00:00+08:00"
    first.updated_at = "2026-12-31T10:04:00+08:00"
    child = _run(
        "train_agent_turn_auto", "thread_continue_mem", objective,
        status="planned", continued_from_run_id=first.run_id,
    )
    child.created_at = "2026-12-31T10:05:00+08:00"
    child.updated_at = "2026-12-31T10:06:00+08:00"
    runs.upsert(first)
    runs.upsert(child)

    conversation_memory.sync_run_memory(first)
    conversation_memory.sync_run_memory(child)

    detail = conversation_memory.get_thread_detail("thread_continue_mem")
    assert detail is not None
    assert [message.role for message in detail.messages] == ["user", "assistant", "assistant"]
    assert detail.messages[0].run_id == first.run_id
    assert detail.messages[0].content == objective
    assert detail.thread.run_count == 2
    assert detail.thread.message_count == 3
    assert conversation_memory.training_agent_message_store.get("train_agent_turn_auto_user") is None
    # The planner still sees the continuation's assistant summary as context.
    memory = conversation_memory.conversation_memory_for_request(child.request, exclude_run_id=child.run_id)
    assert memory is not None
    assert [item["role"] for item in memory["messages"]] == ["user", "assistant"]


def test_reconciliation_removes_duplicate_user_message_from_legacy_continuation(monkeypatch):
    runs = _MemoryRunStore()
    monkeypatch.setattr(conversation_memory, "training_agent_run_store", runs)
    objective = "第二轮：沿用上一轮的数据集和权重，再规划 2 轮"
    parent = _run("train_agent_legacy_parent", "thread_legacy_continue", objective, status="completed")
    parent.created_at = "2026-12-31T10:00:00+08:00"
    parent.updated_at = "2026-12-31T10:04:00+08:00"
    parent.tool_calls.append(ToolCallRecord(
        tool="launch_next_experiment_round",
        outcome="succeeded",
        result={"run_id": "train_agent_legacy_child"},
    ))
    child = _run("train_agent_legacy_child", "thread_legacy_continue", objective, status="completed")
    child.created_at = "2026-12-31T10:05:00+08:00"
    child.updated_at = "2026-12-31T10:09:00+08:00"
    runs.upsert(parent)
    runs.upsert(child)

    # Simulate a pre-fix transcript where every auto-launched round also wrote
    # a user message with the same objective.
    conversation_memory.sync_run_memory(parent)
    conversation_memory.sync_run_memory(child)
    assert conversation_memory.training_agent_message_store.get("train_agent_legacy_child_user") is not None

    detail = conversation_memory.get_thread_detail("thread_legacy_continue")
    assert detail is not None
    assert [message.role for message in detail.messages] == ["user", "assistant", "assistant"]
    assert [message.run_id for message in detail.messages].count(parent.run_id) == 2
    assert all(message.run_id != child.run_id or message.role == "assistant" for message in detail.messages)
    assert conversation_memory.training_agent_message_store.get("train_agent_legacy_child_user") is None
    assert detail.thread.message_count == 3
    assert detail.thread.run_count == 2
