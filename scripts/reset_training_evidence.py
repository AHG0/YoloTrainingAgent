"""Reset autonomous-training evidence while preserving registered datasets.

This is an intentionally explicit maintenance command.  It refuses to run
when a Run or Job is active, prints a dry-run by default, and requires a
literal confirmation token before deleting database facts or local artifacts.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from sqlalchemy import delete, func, select

PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
if str(PROJECT_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIRECTORY))

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.db.core_repositories import (
    AuditEventRow,
    BenchmarkRunRow,
    CampaignStateRow,
    ExperimentRow,
    HarnessCaseRow,
    HarnessExecutionRow,
    ToolCallRow,
    TrainingAgentRunRow,
    TrainingJobCoreRow,
    create_engine,
)
from backend.app.db.distributed_repositories import (
    DistributedLeaseRow,
    ExecutionClaimRow,
    OutboxEventRow,
)

CONFIRM_TOKEN = "RESET-TRAINING-EVIDENCE"
ACTIVE_RUN_STATUSES = {"planning", "submitted"}
ACTIVE_JOB_STATUSES = {"pending", "running"}
TRAINING_AUDIT_AGGREGATES = {
    "training_agent_runs",
    "experiments",
    "training_jobs",
    "benchmark_runs",
    "campaign_states",
    "agent_harness_cases",
    "agent_harness_executions",
}
TABLES_IN_DELETE_ORDER = (
    OutboxEventRow,
    ExecutionClaimRow,
    DistributedLeaseRow,
    ToolCallRow,
    HarnessExecutionRow,
    HarnessCaseRow,
    BenchmarkRunRow,
    CampaignStateRow,
    ExperimentRow,
    TrainingAgentRunRow,
    TrainingJobCoreRow,
)
RECORD_DIRECTORIES = (
    "campaign_states",
    "experiments",
    "training_agent_runs",
)
TRAINING_JOB_CHILDREN = ("artifacts", "logs", "runs", "weights")
OPTIONAL_MODEL_DIRECTORIES = ("eval_metrics", "model_eval_reports", "model_versions")


def _safe_child(root: Path, relative: str) -> Path:
    root = root.resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise RuntimeError(f"reset target escaped data root: {target}")
    return target


def _database_counts() -> tuple[dict[str, int], list[str], list[str]]:
    engine = create_engine(settings.database_url, pool_pre_ping=True)
    with engine.connect() as connection:
        counts = {
            row.__tablename__: int(connection.scalar(select(func.count()).select_from(row)) or 0)
            for row in TABLES_IN_DELETE_ORDER
        }
        active_runs = list(connection.scalars(
            select(TrainingAgentRunRow.run_id).where(
                TrainingAgentRunRow.status.in_(ACTIVE_RUN_STATUSES)
            )
        ))
        active_jobs = list(connection.scalars(
            select(TrainingJobCoreRow.job_id).where(
                TrainingJobCoreRow.status.in_(ACTIVE_JOB_STATUSES)
            )
        ))
    engine.dispose()
    return counts, active_runs, active_jobs


def _delete_database_facts() -> dict[str, int]:
    engine = create_engine(settings.database_url, pool_pre_ping=True)
    deleted: dict[str, int] = {}
    with engine.begin() as connection:
        for row in TABLES_IN_DELETE_ORDER:
            result = connection.execute(delete(row))
            deleted[row.__tablename__] = int(result.rowcount or 0)
        audit_result = connection.execute(
            delete(AuditEventRow).where(
                AuditEventRow.aggregate_type.in_(TRAINING_AUDIT_AGGREGATES)
            )
        )
        deleted[AuditEventRow.__tablename__] = int(audit_result.rowcount or 0)
    engine.dispose()
    return deleted


def _clear_directory_contents(directory: Path) -> int:
    if not directory.exists():
        return 0
    removed = 0
    for child in directory.iterdir():
        resolved = child.resolve()
        if not resolved.is_relative_to(directory.resolve()):
            raise RuntimeError(f"refusing to delete path outside reset directory: {resolved}")
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
        removed += 1
    return removed


def _artifact_targets(include_model_assets: bool) -> list[Path]:
    root = _safe_child(PROJECT_ROOT, "data/agent_shared")
    targets = [_safe_child(root, name) for name in RECORD_DIRECTORIES]
    jobs = _safe_child(root, "training_jobs")
    targets.extend(_safe_child(jobs, name) for name in TRAINING_JOB_CHILDREN)
    if include_model_assets:
        targets.extend(_safe_child(root, name) for name in OPTIONAL_MODEL_DIRECTORIES)
    return targets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", default="", help=f"required token: {CONFIRM_TOKEN}")
    parser.add_argument(
        "--include-model-assets",
        action="store_true",
        help="also clear derived model versions and evaluation reports",
    )
    args = parser.parse_args()

    if settings.storage_backend.strip().lower() not in {"mysql", "sqlalchemy"}:
        raise RuntimeError("this reset command requires the SQL/MySQL core store")
    counts, active_runs, active_jobs = _database_counts()
    targets = _artifact_targets(args.include_model_assets)
    print("Database facts:")
    for name, count in counts.items():
        print(f"  {name}: {count}")
    print("Artifact targets:")
    for target in targets:
        print(f"  {target}")
    if active_runs or active_jobs:
        raise RuntimeError(
            "refusing to reset active training state; "
            f"runs={active_runs or []}, jobs={active_jobs or []}"
        )
    if args.confirm != CONFIRM_TOKEN:
        print(f"Dry run only. Re-run with --confirm {CONFIRM_TOKEN} to delete these records.")
        return 0

    deleted = _delete_database_facts()
    removed = {str(target): _clear_directory_contents(target) for target in targets}
    print("Deleted database rows:")
    for name, count in deleted.items():
        print(f"  {name}: {count}")
    print("Removed artifact entries:")
    for name, count in removed.items():
        print(f"  {name}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
