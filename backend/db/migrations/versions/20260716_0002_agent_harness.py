"""Add Agent Harness cases and execution evidence.

Revision ID: 20260716_0002
Revises: 20260715_0001
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20260716_0002"
down_revision = "20260715_0001"
branch_labels = None
depends_on = None


def _validate_existing_table(
    table_name: str,
    *,
    required_columns: set[str],
    primary_key: tuple[str, ...],
    unique_columns: tuple[str, ...] | None = None,
) -> None:
    """Accept a create_all brownfield table only when its contract is exact enough.

    MySQL DDL is non-transactional. A development-time ``create_all`` may have
    created these tables without advancing ``alembic_version``. Silently
    stamping an arbitrary table would be unsafe, so verify its structural
    contract before treating it as this migration's table.
    """
    inspector = sa.inspect(op.get_bind())
    actual_columns = {column["name"] for column in inspector.get_columns(table_name)}
    missing = sorted(required_columns - actual_columns)
    if missing:
        raise RuntimeError(
            f"existing {table_name} is incompatible with {revision}; missing columns={missing}"
        )
    actual_primary_key = tuple(inspector.get_pk_constraint(table_name).get("constrained_columns") or ())
    if actual_primary_key != primary_key:
        raise RuntimeError(
            f"existing {table_name} has primary key {actual_primary_key}, expected {primary_key}"
        )
    if unique_columns:
        unique_sets = {
            tuple(item.get("column_names") or [])
            for item in inspector.get_unique_constraints(table_name)
        }
        unique_sets.update({
            tuple(item.get("column_names") or [])
            for item in inspector.get_indexes(table_name)
            if item.get("unique")
        })
        if unique_columns not in unique_sets:
            raise RuntimeError(
                f"existing {table_name} is missing unique constraint on {unique_columns}"
            )


def _ensure_index(table_name: str, index_name: str, columns: list[str]) -> None:
    inspector = sa.inspect(op.get_bind())
    indexes = inspector.get_indexes(table_name)
    if any(
        item.get("name") == index_name or tuple(item.get("column_names") or []) == tuple(columns)
        for item in indexes
    ):
        return
    op.create_index(index_name, table_name, columns)


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("agent_harness_cases"):
        op.create_table(
            "agent_harness_cases",
            sa.Column("case_id", sa.String(128), primary_key=True),
            sa.Column("task", sa.String(64), nullable=False),
            sa.Column("case_type", sa.String(32), nullable=False),
            sa.Column("source_run_id", sa.String(128), nullable=True),
            sa.Column("revision", sa.Integer(), nullable=False, server_default="1"),
            sa.Column("content_hash", sa.String(64), nullable=False, server_default=""),
            sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.true()),
            sa.Column("created_at", sa.String(64), nullable=False),
            sa.Column("updated_at", sa.String(64), nullable=False),
            sa.Column("payload", sa.JSON(), nullable=False),
            sa.UniqueConstraint(
                "source_run_id", "revision",
                name="uq_harness_case_source_revision",
            ),
        )
    else:
        existing_columns = {
            column["name"]
            for column in sa.inspect(op.get_bind()).get_columns("agent_harness_cases")
        }
        _validate_existing_table(
            "agent_harness_cases",
            required_columns={
                "case_id", "task", "case_type", "source_run_id", "active",
                "created_at", "updated_at", "payload",
            },
            primary_key=("case_id",),
            unique_columns=(
                ("source_run_id", "revision")
                if "revision" in existing_columns
                else ("source_run_id",)
            ),
        )
    for column in ("task", "case_type", "active", "created_at", "updated_at"):
        _ensure_index("agent_harness_cases", f"ix_agent_harness_cases_{column}", [column])
    _ensure_index("agent_harness_cases", "ix_harness_case_task_active", ["task", "active"])

    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("agent_harness_executions"):
        op.create_table(
            "agent_harness_executions",
            sa.Column("execution_id", sa.String(128), primary_key=True),
            sa.Column("case_id", sa.String(128), nullable=False),
            sa.Column("mode", sa.String(32), nullable=False),
            sa.Column("status", sa.String(32), nullable=False),
            sa.Column("candidate_run_id", sa.String(128), nullable=True),
            sa.Column("hard_gate_passed", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("started_at", sa.String(64), nullable=False),
            sa.Column("finished_at", sa.String(64), nullable=True),
            sa.Column("payload", sa.JSON(), nullable=False),
        )
    else:
        _validate_existing_table(
            "agent_harness_executions",
            required_columns={
                "execution_id", "case_id", "mode", "status", "candidate_run_id",
                "hard_gate_passed", "started_at", "finished_at", "payload",
            },
            primary_key=("execution_id",),
        )
    for column in ("case_id", "mode", "status", "candidate_run_id", "hard_gate_passed", "started_at"):
        _ensure_index("agent_harness_executions", f"ix_agent_harness_executions_{column}", [column])
    _ensure_index(
        "agent_harness_executions",
        "ix_harness_execution_case_started",
        ["case_id", "started_at"],
    )


def downgrade() -> None:
    op.drop_table("agent_harness_executions")
    op.drop_table("agent_harness_cases")
