"""Runtime factory for the four autonomous-training source-of-truth stores."""
from __future__ import annotations

from typing import Any

from backend.app.db.core_repositories import CoreRepositories, create_core_repositories


def create_database_core_stores(
    backend: str,
    database_url: str,
    *,
    auto_create_schema: bool = True,
    engine_kwargs: dict[str, Any] | None = None,
) -> CoreRepositories | None:
    normalized = backend.strip().lower()
    if normalized == "json":
        return None
    if normalized not in {"sqlalchemy", "mysql"}:
        raise ValueError(f"unsupported storage_backend: {backend!r}")
    if normalized == "mysql" and not database_url.startswith("mysql+"):
        raise ValueError("storage_backend=mysql requires a mysql+driver database_url")
    return create_core_repositories(
        database_url,
        initialize_schema=auto_create_schema,
        **(engine_kwargs or {}),
    )


def contract_check(repositories: CoreRepositories) -> dict[str, tuple[str, ...]]:
    """Fail fast if a selected backend cannot satisfy live service calls."""
    required: dict[str, tuple[str, ...]] = {
        "dataset_versions": ("get", "list", "root", "upsert", "by_task", "latest_for_task", "delete"),
        "training_agent_runs": ("get", "list", "latest", "upsert", "delete"),
        "training_jobs": ("get", "list", "latest", "upsert", "by_dataset", "delete"),
        "experiments": ("get", "list", "root", "latest", "upsert", "by_task_and_lineage", "delete"),
        "benchmarks": ("get", "list", "root", "latest", "upsert", "delete"),
        "campaign_states": ("get", "list", "root", "latest", "upsert", "delete"),
        "leakage_reports": ("get", "list", "root", "latest", "upsert", "delete"),
        "harness_cases": ("get", "list", "root", "latest", "upsert", "delete"),
        "harness_executions": ("get", "list", "root", "latest", "upsert", "delete"),
    }
    missing: dict[str, tuple[str, ...]] = {}
    for name, methods in required.items():
        repository: Any = getattr(repositories, name)
        absent = tuple(method for method in methods if not callable(getattr(repository, method, None)))
        if absent:
            missing[name] = absent
    if missing:
        raise RuntimeError(f"database store contract is incomplete: {missing}")
    return required
