from __future__ import annotations

from pathlib import Path

from backend.app.models.trace import AgentRun, Artifact, ToolInvocation
from backend.app.stores._base import JsonFileStore, shared_storage_root


class AgentRunStore(JsonFileStore[AgentRun]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "agent_runs",
            AgentRun,
            id_attr="run_id",
        )

    def latest(self, limit: int = 20) -> list[AgentRun]:
        return sorted(self.list(), key=lambda r: r.started_at, reverse=True)[:limit]

    def by_trace_id(self, trace_id: str) -> list[AgentRun]:
        return sorted(
            self.list(lambda r: r.trace_id == trace_id),
            key=lambda r: r.started_at,
        )


class ToolInvocationStore(JsonFileStore[ToolInvocation]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "tool_invocations",
            ToolInvocation,
            id_attr="invocation_id",
        )

    def by_run(self, run_id: str) -> list[ToolInvocation]:
        return sorted(
            self.list(lambda item: item.run_id == run_id),
            key=lambda item: item.started_at,
        )


class ArtifactStore(JsonFileStore[Artifact]):
    def __init__(self, directory: str | Path | None = None) -> None:
        super().__init__(
            directory or shared_storage_root() / "artifacts",
            Artifact,
            id_attr="artifact_id",
        )

    def by_run(self, run_id: str) -> list[Artifact]:
        return sorted(
            self.list(lambda item: item.producer_run_id == run_id),
            key=lambda item: item.created_at,
        )


agent_run_store = AgentRunStore()
tool_invocation_store = ToolInvocationStore()
artifact_store = ArtifactStore()
