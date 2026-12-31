"""Keep unit tests isolated from the configured development MySQL database."""
from __future__ import annotations

import os

import pytest

os.environ["STORAGE_BACKEND"] = "json"
os.environ["DATABASE_URL"] = "sqlite:///:memory:"


@pytest.fixture(autouse=True)
def isolate_local_traces(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep default keyless evaluation traces out of the working data dir."""
    from backend.app.core.config import settings

    monkeypatch.setattr(settings, "local_trace_dir", str(tmp_path / "local_traces"))


@pytest.fixture(autouse=True)
def isolate_conversation_memory(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep thread/message memory files out of the working data dir."""
    from backend.app.services.agents import conversation_memory
    from backend.app.stores import training_agent_run_store
    from backend.app.stores.training_agent_store import (
        TrainingAgentMessageStore,
        TrainingAgentThreadStore,
    )

    monkeypatch.setattr(training_agent_run_store, "directory", tmp_path / "runs")
    monkeypatch.setattr(conversation_memory, "training_agent_run_store", training_agent_run_store)
    monkeypatch.setattr(
        conversation_memory,
        "training_agent_thread_store",
        TrainingAgentThreadStore(tmp_path / "threads"),
    )
    monkeypatch.setattr(
        conversation_memory,
        "training_agent_message_store",
        TrainingAgentMessageStore(tmp_path / "messages"),
    )
