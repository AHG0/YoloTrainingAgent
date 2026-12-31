"""Thread-level conversation memory for the autonomous training agent.

Each chat thread owns a small, append-mostly log of user objectives and
deterministic assistant outcome summaries. The planner receives a bounded view
(rolling summary of older turns + the latest turns) so follow-up messages can
refer to earlier plans and results without re-reading the entire run history.

Conversation memory is context only: tool evidence, the versioned decision
space and policy validation remain the only source of truth for training
decisions. Assistant summaries intentionally use development metrics already
safe for planning context and never read the blind release holdout.
"""
from __future__ import annotations

import logging
from typing import Any

from backend.app.core.time import now_iso
from backend.app.models.training_agent import (
    TrainingAgentMessage,
    TrainingAgentRequest,
    TrainingAgentRun,
    TrainingAgentThread,
    TrainingAgentThreadDetail,
)
from backend.app.stores import training_agent_run_store
from backend.app.stores.training_agent_store import (
    training_agent_message_store,
    training_agent_thread_store,
)

_LOGGER = logging.getLogger("gdsagent.conversation_memory")

THREAD_TITLE_CHARS = 48
THREAD_RECENT_MESSAGES = 12
THREAD_MESSAGE_PROMPT_CHARS = 420
THREAD_SUMMARY_LINE_CHARS = 180
THREAD_SUMMARY_MAX_LINES = 24
THREAD_SUMMARY_PROMPT_CHARS = 2000
_PLANNING_METRIC_KEYS = ("map50_95", "map50", "precision", "recall")
# Runs that are still owned by a worker or training job cannot be detached from
# their conversation until they reach a terminal/held state.
ACTIVE_THREAD_RUN_STATUSES = {"planning", "executing", "submitted"}


def resolve_thread_id(request: TrainingAgentRequest) -> str:
    """Thread id resolution: explicit thread id, otherwise the campaign id."""
    return str(request.thread_id or request.campaign_id)


def _title_for(objective: str) -> str:
    text = " ".join((objective or "").split())
    if not text:
        return "新对话"
    if len(text) <= THREAD_TITLE_CHARS:
        return text
    return text[:THREAD_TITLE_CHARS].rstrip() + "…"


def _truncate_prompt(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def build_assistant_message(run: TrainingAgentRun) -> str:
    """Deterministic, holdout-safe summary of one run for later turns."""
    plan = run.plan
    lines: list[str] = []
    if plan is not None:
        hyper_params = plan.hyper_params
        dataset_id = plan.dataset.dataset_id if plan.dataset else "unknown"
        lines.append(
            f"训练方案：数据集 {dataset_id}，权重 {hyper_params.base_weights}，"
            f"epochs={hyper_params.epochs}，imgsz={hyper_params.imgsz}，"
            f"batch={hyper_params.batch}，lr0={float(hyper_params.lr0):g}，"
            f"patience={hyper_params.patience}。"
        )
        if plan.planner_rationale:
            lines.append(f"规划依据：{plan.planner_rationale}")
    if run.status == "awaiting_approval":
        lines.append("方案已冻结，等待人工审批后才会进入 execute 阶段；尚未创建实验或提交训练。")
    elif run.status == "planned":
        lines.append("当前为仅规划（plan）阶段，未创建实验、未提交训练。")
    elif run.status == "executing":
        lines.append("审批已通过，正在进入 execute 阶段。")
    elif run.status == "rejected":
        lines.append("人工审批拒绝进入 execute 阶段，未创建实验、未提交训练。")
    elif run.status == "submitted":
        job = f" {run.job_id}" if run.job_id else ""
        lines.append(f"已进入 execute 阶段并提交训练任务{job}，等待训练与开发集评估完成。")
    elif run.status == "completed":
        if run.analysis is not None:
            lines.append(f"复盘结论：{run.analysis.headline}")
            metrics = {
                key: run.analysis.normalized_metrics[key]
                for key in _PLANNING_METRIC_KEYS
                if run.analysis.normalized_metrics.get(key) is not None
            }
            if metrics:
                lines.append(
                    "开发集指标：" + "，".join(f"{key}={float(value):.4f}" for key, value in metrics.items())
                )
        else:
            lines.append("运行已完成。")
    elif run.status == "failed":
        lines.append(f"运行失败：{run.error or 'unknown error'}")
    elif run.status == "planning":
        lines.append("正在规划中。")
    if run.approval is not None and run.approval.status == "rejected":
        note = f"审批人：{run.approval.decided_by or 'operator'}"
        if run.approval.note:
            note += f"，备注：{run.approval.note}"
        lines.append(note)
    if not lines:
        lines.append(f"运行状态：{run.status}")
    return "\n".join(lines)


def _refresh_rollup(thread: TrainingAgentThread) -> TrainingAgentThread:
    """Recompute the bounded rolling summary of turns outside the recent window."""
    messages = training_agent_message_store.for_thread(thread.thread_id)
    thread.message_count = len(messages)
    older = messages[:-THREAD_RECENT_MESSAGES] if len(messages) > THREAD_RECENT_MESSAGES else []
    thread.summarized_message_count = len(older)
    if older:
        lines = []
        for message in older[-THREAD_SUMMARY_MAX_LINES:]:
            speaker = "用户" if message.role == "user" else "Agent"
            text = _truncate_prompt(message.content, THREAD_SUMMARY_LINE_CHARS)
            lines.append(f"- {speaker}：{text}")
        summary = "较早对话摘要：\n" + "\n".join(lines)
        if len(summary) > THREAD_SUMMARY_PROMPT_CHARS:
            summary = summary[: THREAD_SUMMARY_PROMPT_CHARS - 1] + "…"
        thread.summary = summary
    else:
        thread.summary = ""
    training_agent_thread_store.upsert(thread)
    return thread


def _is_latest_run(thread: TrainingAgentThread, run: TrainingAgentRun) -> bool:
    """Whether ``run`` is at least as new as the thread's recorded last run."""
    if not thread.last_run_id or thread.last_run_id == run.run_id:
        return True
    previous = training_agent_run_store.get(thread.last_run_id)
    if previous is None:
        return True
    return (run.created_at or "", run.run_id) >= (previous.created_at or "", previous.run_id)


def _continuation_run_ids(runs: list[TrainingAgentRun]) -> set[str]:
    """Runs auto-launched by the campaign controller as a continuation round.

    New runs carry ``request.continued_from_run_id``. Historical runs launched
    before that marker existed are recognised from the parent's successful
    ``launch_next_experiment_round`` tool record so reconciliation can repair
    already persisted threads as well.
    """
    ids = {
        run.run_id
        for run in runs
        if getattr(run.request, "continued_from_run_id", None)
    }
    for run in runs:
        for call in run.tool_calls:
            if call.tool != "launch_next_experiment_round" or call.outcome != "succeeded":
                continue
            if isinstance(call.result, dict) and call.result.get("run_id"):
                ids.add(str(call.result["run_id"]))
    return ids


def sync_run_memory(run: TrainingAgentRun, *, continuation: bool | None = None) -> TrainingAgentThread:
    """Persist the run's user turn, assistant summary and thread metadata."""
    thread_id = resolve_thread_id(run.request)
    now = run.updated_at or now_iso()
    is_continuation = (
        bool(getattr(run.request, "continued_from_run_id", None))
        if continuation is None
        else continuation
    )
    thread = training_agent_thread_store.get(thread_id)
    if thread is not None and thread.deleted_at is not None:
        # The user deleted this conversation; late updates from its historical
        # runs must not bring either the thread or its messages back.
        return thread
    if thread is None:
        thread = TrainingAgentThread(
            thread_id=thread_id,
            title=_title_for(run.request.objective),
            task=run.request.task,
            created_at=run.created_at or now,
            updated_at=now,
        )
    elif (not thread.title or thread.title == "新对话") and run.request.objective:
        thread.title = _title_for(run.request.objective)
    if run.request.task:
        thread.task = run.request.task
    if run.created_at and (not thread.created_at or run.created_at < thread.created_at):
        thread.created_at = run.created_at
    if run.run_id not in thread.run_ids:
        thread.run_ids.append(run.run_id)
    thread.run_count = len(thread.run_ids)
    if _is_latest_run(thread, run):
        thread.last_run_id = run.run_id
        thread.last_status = run.status
    thread.updated_at = max(thread.updated_at or "", now) or now
    training_agent_thread_store.upsert(thread)

    user_id = f"{run.run_id}_user"
    if is_continuation:
        # A single user turn may span several campaign rounds. Only the turn's
        # first run owns the user message; adding one per auto-launched round
        # made the same prompt look repeated in chat. Remove a duplicate left
        # behind by pre-marker runs during reconciliation.
        if training_agent_message_store.get(user_id) is not None:
            training_agent_message_store.delete(user_id)
    else:
        user_message = training_agent_message_store.get(user_id)
        if user_message is None:
            user_message = TrainingAgentMessage(
                message_id=user_id,
                thread_id=thread_id,
                role="user",
                content=run.request.objective,
                run_id=run.run_id,
                created_at=run.created_at or now,
            )
        user_message.content = run.request.objective
        user_message.metadata = {
            **user_message.metadata,
            "task": run.request.task,
            "mode": run.request.mode,
            "campaign_id": run.request.campaign_id,
            "dataset_id": run.request.dataset_id,
        }
        training_agent_message_store.upsert(user_message)

    if run.plan is not None or run.status != "planning":
        assistant_id = f"{run.run_id}_assistant"
        assistant = training_agent_message_store.get(assistant_id)
        if assistant is None:
            assistant = TrainingAgentMessage(
                message_id=assistant_id,
                thread_id=thread_id,
                role="assistant",
                content="",
                run_id=run.run_id,
                created_at=now,
            )
        assistant.content = build_assistant_message(run)
        assistant.metadata = {
            "status": run.status,
            "phase": run.phase,
            "job_id": run.job_id,
            "experiment_id": run.experiment_id,
        }
        training_agent_message_store.upsert(assistant)

    return _refresh_rollup(thread)


def record_run_memory(run: TrainingAgentRun) -> None:
    """Best-effort persistence used by orchestration; never fails a run."""
    try:
        sync_run_memory(run)
    except Exception:  # noqa: BLE001 - memory is non-critical audit context
        _LOGGER.warning("failed to persist conversation memory for run %s", run.run_id, exc_info=True)


def conversation_memory_for_request(
    request: TrainingAgentRequest,
    *,
    exclude_run_id: str | None = None,
) -> dict[str, Any] | None:
    """Return the bounded planner-facing view of previous turns in this thread."""
    try:
        thread_id = resolve_thread_id(request)
        thread = training_agent_thread_store.get(thread_id)
        if thread is not None and thread.deleted_at is not None:
            return None
        messages = [
            item
            for item in training_agent_message_store.for_thread(thread_id)
            if not (exclude_run_id and item.run_id == exclude_run_id)
        ]
        summary = thread.summary if thread is not None else ""
        if not messages and not summary:
            return None
        recent = messages[-THREAD_RECENT_MESSAGES:]
        return {
            "thread_id": thread_id,
            "rolling_summary": summary,
            "messages": [
                {
                    "role": item.role,
                    "run_id": item.run_id,
                    "created_at": item.created_at,
                    "content": _truncate_prompt(item.content, THREAD_MESSAGE_PROMPT_CHARS),
                }
                for item in recent
            ],
            "note": (
                "本线程的历史对话仅用于理解用户的追问、指代与约束；"
                "训练证据必须来自工具结果，不得用对话记忆覆盖策略校验。"
            ),
        }
    except Exception:  # noqa: BLE001 - memory must never block planning
        _LOGGER.warning("failed to load conversation memory", exc_info=True)
        return None


def _run_needs_sync(
    thread: TrainingAgentThread | None,
    run: TrainingAgentRun,
    *,
    continuation: bool = False,
) -> bool:
    if thread is None or run.run_id not in thread.run_ids:
        return True
    if thread.last_run_id == run.run_id and thread.last_status != run.status:
        return True
    if thread.last_run_id != run.run_id and _is_latest_run(thread, run):
        return True
    user_message = training_agent_message_store.get(f"{run.run_id}_user")
    if continuation:
        if user_message is not None:
            return True
    elif user_message is None:
        return True
    if run.plan is not None or run.status != "planning":
        assistant = training_agent_message_store.get(f"{run.run_id}_assistant")
        if assistant is None:
            return True
        if str(assistant.metadata.get("status") or "") != run.status:
            return True
        if str(assistant.metadata.get("phase") or "") != run.phase:
            return True
    return False


def _runs_for_thread(thread_id: str) -> list[TrainingAgentRun]:
    runs = [
        item
        for item in training_agent_run_store.list()
        if resolve_thread_id(item.request) == thread_id
    ]
    return sorted(runs, key=lambda item: (item.created_at, item.run_id))


def reconcile_threads() -> None:
    """Lazily materialize threads for historical runs and refresh stale summaries."""
    try:
        runs = sorted(
            training_agent_run_store.list(),
            key=lambda item: (item.created_at, item.run_id),
        )
    except Exception:  # noqa: BLE001 - a read error must not break thread listing
        _LOGGER.warning("failed to list runs while reconciling conversation threads", exc_info=True)
        return
    continuation_ids = _continuation_run_ids(runs)
    for run in runs:
        try:
            thread = training_agent_thread_store.get(resolve_thread_id(run.request))
            if thread is not None and thread.deleted_at is not None:
                continue
            continuation = run.run_id in continuation_ids
            if _run_needs_sync(thread, run, continuation=continuation):
                sync_run_memory(run, continuation=continuation)
        except Exception:  # noqa: BLE001
            _LOGGER.warning("failed to reconcile conversation thread for run %s", run.run_id, exc_info=True)


def list_threads(limit: int = 50) -> list[TrainingAgentThread]:
    reconcile_threads()
    items = [item for item in training_agent_thread_store.list() if item.deleted_at is None]
    items.sort(key=lambda item: item.updated_at or "", reverse=True)
    return items[:limit]


def delete_thread(thread_id: str) -> TrainingAgentThread | None:
    """Delete one conversation: hard-delete messages, keep a hidden tombstone.

    Historical runs stay in the run center for audit and experiment linkage, so
    the tombstone is required to stop lazy reconciliation from rebuilding the
    thread from those runs. Threads with active runs are rejected.
    """
    thread = training_agent_thread_store.get(thread_id)
    runs = _runs_for_thread(thread_id)
    if thread is None and not runs:
        return None
    active = [run for run in runs if run.status in ACTIVE_THREAD_RUN_STATUSES]
    if active:
        raise ValueError(
            "conversation still has active runs: " + ", ".join(run.run_id for run in active)
        )
    if thread is None:
        latest = runs[-1]
        thread = TrainingAgentThread(
            thread_id=thread_id,
            title=_title_for(latest.request.objective),
            task=latest.request.task,
            created_at=latest.created_at,
        )
    for message in training_agent_message_store.for_thread(thread_id):
        training_agent_message_store.delete(message.message_id)
    now = now_iso()
    thread.deleted_at = now
    thread.updated_at = now
    thread.summary = ""
    thread.run_ids = []
    thread.run_count = 0
    thread.message_count = 0
    thread.summarized_message_count = 0
    thread.last_run_id = None
    thread.last_status = None
    training_agent_thread_store.upsert(thread)
    return thread


def get_thread_detail(thread_id: str) -> TrainingAgentThreadDetail | None:
    thread = training_agent_thread_store.get(thread_id)
    if thread is not None and thread.deleted_at is not None:
        return None
    runs = _runs_for_thread(thread_id)
    if thread is None and not runs:
        return None
    continuation_ids = _continuation_run_ids(runs)
    for run in runs:
        try:
            current = training_agent_thread_store.get(thread_id)
            continuation = run.run_id in continuation_ids
            if _run_needs_sync(current, run, continuation=continuation):
                sync_run_memory(run, continuation=continuation)
        except Exception:  # noqa: BLE001
            _LOGGER.warning("failed to sync thread %s for run %s", thread_id, run.run_id, exc_info=True)
    thread = training_agent_thread_store.get(thread_id)
    if thread is None:
        return None
    return TrainingAgentThreadDetail(
        thread=thread,
        messages=training_agent_message_store.for_thread(thread_id),
        runs=runs,
    )
