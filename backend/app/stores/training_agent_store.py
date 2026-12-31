from pathlib import Path

from backend.app.models.training_agent import (
    TrainingAgentMessage,
    TrainingAgentRun,
    TrainingAgentThread,
)
from backend.app.stores._base import JsonFileStore, shared_storage_root


class TrainingAgentRunStore(JsonFileStore[TrainingAgentRun]):
    def __init__(self) -> None:
        super().__init__(shared_storage_root() / "training_agent_runs", TrainingAgentRun, "run_id")

    def latest(self, limit: int = 20) -> list[TrainingAgentRun]:
        return sorted(self.list(), key=lambda item: item.created_at, reverse=True)[:limit]


class TrainingAgentThreadStore(JsonFileStore[TrainingAgentThread]):
    def __init__(self, root: Path | None = None) -> None:
        super().__init__(
            root or (shared_storage_root() / "training_agent_threads"),
            TrainingAgentThread,
            "thread_id",
        )

    def latest(self, limit: int = 20) -> list[TrainingAgentThread]:
        return sorted(self.list(), key=lambda item: item.updated_at, reverse=True)[:limit]


class TrainingAgentMessageStore(JsonFileStore[TrainingAgentMessage]):
    def __init__(self, root: Path | None = None) -> None:
        super().__init__(
            root or (shared_storage_root() / "training_agent_messages"),
            TrainingAgentMessage,
            "message_id",
        )

    def for_thread(self, thread_id: str) -> list[TrainingAgentMessage]:
        messages = [item for item in self.list() if item.thread_id == thread_id]
        return sorted(
            messages,
            key=lambda item: (item.created_at, 0 if item.role == "user" else 1, item.message_id),
        )


training_agent_run_store = TrainingAgentRunStore()
training_agent_thread_store = TrainingAgentThreadStore()
training_agent_message_store = TrainingAgentMessageStore()
