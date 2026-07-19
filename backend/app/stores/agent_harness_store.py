from backend.app.models.agent_harness import HarnessCase, HarnessExecution
from backend.app.stores._base import JsonFileStore, shared_storage_root

harness_case_store = JsonFileStore(
    shared_storage_root() / "agent_harness" / "cases",
    HarnessCase,
    "case_id",
)
harness_execution_store = JsonFileStore(
    shared_storage_root() / "agent_harness" / "executions",
    HarnessExecution,
    "execution_id",
)

