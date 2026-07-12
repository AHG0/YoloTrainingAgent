from backend.app.models.training_agent import TrainingAgentRun
from backend.app.stores._base import JsonFileStore, shared_storage_root


class TrainingAgentRunStore(JsonFileStore[TrainingAgentRun]):
    def __init__(self) -> None:
        super().__init__(shared_storage_root() / "training_agent_runs", TrainingAgentRun, "run_id")

    def latest(self, limit: int = 20) -> list[TrainingAgentRun]:
        return sorted(self.list(), key=lambda item: item.created_at, reverse=True)[:limit]


training_agent_run_store = TrainingAgentRunStore()
