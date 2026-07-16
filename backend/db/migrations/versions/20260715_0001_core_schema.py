"""Create autonomous training core schema.

Revision ID: 20260715_0001
Revises:
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20260715_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "training_agent_runs",
        sa.Column("run_id", sa.String(128), primary_key=True),
        sa.Column("campaign_id", sa.String(128), nullable=False),
        sa.Column("task", sa.String(64), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("job_id", sa.String(128), nullable=True),
        sa.Column("experiment_id", sa.String(128), nullable=True),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.Column("updated_at", sa.String(64), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
    )
    for name, column in (
        ("ix_training_agent_runs_campaign_id", "campaign_id"),
        ("ix_training_agent_runs_task", "task"),
        ("ix_training_agent_runs_status", "status"),
        ("ix_training_agent_runs_job_id", "job_id"),
        ("ix_training_agent_runs_experiment_id", "experiment_id"),
        ("ix_training_agent_runs_created_at", "created_at"),
        ("ix_training_agent_runs_updated_at", "updated_at"),
    ):
        op.create_index(name, "training_agent_runs", [column])
    op.create_index("ix_training_run_status_updated", "training_agent_runs", ["status", "updated_at"])

    op.create_table(
        "experiments",
        sa.Column("experiment_id", sa.String(128), primary_key=True),
        sa.Column("run_id", sa.String(128), nullable=False),
        sa.Column("campaign_id", sa.String(128), nullable=False),
        sa.Column("job_id", sa.String(128), nullable=True),
        sa.Column("task", sa.String(64), nullable=False),
        sa.Column("dataset_id", sa.String(128), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("decision", sa.String(32), nullable=False),
        sa.Column("round_index", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.Column("updated_at", sa.String(64), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.UniqueConstraint("campaign_id", "round_index", name="uq_experiment_campaign_round"),
    )
    for column in ("run_id", "campaign_id", "job_id", "task", "dataset_id", "status", "decision", "created_at", "updated_at"):
        op.create_index(f"ix_experiments_{column}", "experiments", [column])
    op.create_index("ix_experiment_task_status", "experiments", ["task", "status"])

    op.create_table(
        "training_jobs",
        sa.Column("job_id", sa.String(128), primary_key=True),
        sa.Column("dataset_id", sa.String(128), nullable=False),
        sa.Column("task", sa.String(64), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("celery_task_id", sa.String(255), nullable=True, unique=True),
        sa.Column("execution_backend", sa.String(32), nullable=True),
        sa.Column("elapsed_ms", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
    )
    for column in ("dataset_id", "task", "status", "created_at"):
        op.create_index(f"ix_training_jobs_{column}", "training_jobs", [column])
    op.create_index("ix_training_job_task_status", "training_jobs", ["task", "status"])

    op.create_table(
        "dataset_versions",
        sa.Column("dataset_id", sa.String(128), primary_key=True),
        sa.Column("task", sa.String(64), nullable=False),
        sa.Column("source_type", sa.String(32), nullable=False),
        sa.Column("purpose", sa.String(32), nullable=False),
        sa.Column("parent_dataset_id", sa.String(128), nullable=True),
        sa.Column("sample_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("is_holdout_locked", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
    )
    for column in ("task", "purpose", "parent_dataset_id", "created_at"):
        op.create_index(f"ix_dataset_versions_{column}", "dataset_versions", [column])
    op.create_index("ix_dataset_task_purpose", "dataset_versions", ["task", "purpose"])

    op.create_table(
        "tool_calls",
        sa.Column("tool_call_id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String(128), nullable=False),
        sa.Column("sequence_no", sa.Integer(), nullable=False),
        sa.Column("tool_name", sa.String(128), nullable=False),
        sa.Column("outcome", sa.String(32), nullable=False),
        sa.Column("arguments_json", sa.JSON(), nullable=False),
        sa.Column("result_json", sa.JSON(), nullable=True),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.UniqueConstraint("run_id", "sequence_no", name="uq_tool_call_run_sequence"),
    )
    for column in ("run_id", "tool_name", "outcome", "created_at"):
        op.create_index(f"ix_tool_calls_{column}", "tool_calls", [column])
    op.create_index("ix_tool_name_outcome", "tool_calls", ["tool_name", "outcome"])

    op.create_table(
        "audit_events",
        sa.Column("event_id", sa.String(36), primary_key=True),
        sa.Column("aggregate_type", sa.String(64), nullable=False),
        sa.Column("aggregate_id", sa.String(128), nullable=False),
        sa.Column("event_type", sa.String(128), nullable=False),
        sa.Column("actor_type", sa.String(32), nullable=False),
        sa.Column("actor_id", sa.String(128), nullable=True),
        sa.Column("correlation_id", sa.String(128), nullable=True),
        sa.Column("idempotency_key", sa.String(191), nullable=False, unique=True),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("occurred_at", sa.String(64), nullable=False),
    )
    for column in ("aggregate_type", "aggregate_id", "event_type", "correlation_id", "occurred_at"):
        op.create_index(f"ix_audit_events_{column}", "audit_events", [column])
    op.create_index("ix_audit_aggregate_time", "audit_events", ["aggregate_type", "aggregate_id", "occurred_at"])

    for table, identifier in (
        ("benchmark_runs", "benchmark_id"),
        ("campaign_states", "campaign_id"),
    ):
        op.create_table(
            table,
            sa.Column(identifier, sa.String(128), primary_key=True),
            sa.Column("task", sa.String(64), nullable=False),
            sa.Column("status", sa.String(32), nullable=False),
            sa.Column("created_at", sa.String(64), nullable=False),
            sa.Column("updated_at", sa.String(64), nullable=False),
            sa.Column("payload", sa.JSON(), nullable=False),
        )
        for column in ("task", "status", "created_at", "updated_at"):
            op.create_index(f"ix_{table}_{column}", table, [column])

    op.create_table(
        "dataset_leakage_reports",
        sa.Column("report_id", sa.String(128), primary_key=True),
        sa.Column("training_dataset_id", sa.String(128), nullable=False),
        sa.Column("evaluation_dataset_id", sa.String(128), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
    )
    for column in ("training_dataset_id", "evaluation_dataset_id", "status", "created_at"):
        op.create_index(f"ix_dataset_leakage_reports_{column}", "dataset_leakage_reports", [column])


def downgrade() -> None:
    for table in (
        "dataset_leakage_reports",
        "campaign_states",
        "benchmark_runs",
        "audit_events",
        "tool_calls",
        "dataset_versions",
        "training_jobs",
        "experiments",
        "training_agent_runs",
    ):
        op.drop_table(table)
