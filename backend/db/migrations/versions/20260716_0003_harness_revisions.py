"""Make Harness captures immutable, source-scoped revisions.

Revision ID: 20260716_0003
Revises: 20260716_0002
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20260716_0003"
down_revision = "20260716_0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    columns = {item["name"] for item in inspector.get_columns("agent_harness_cases")}
    if "revision" not in columns:
        op.add_column(
            "agent_harness_cases",
            sa.Column("revision", sa.Integer(), nullable=False, server_default="1"),
        )
    if "content_hash" not in columns:
        op.add_column(
            "agent_harness_cases",
            sa.Column("content_hash", sa.String(64), nullable=False, server_default=""),
        )

    inspector = sa.inspect(bind)
    dropped_names: set[str] = set()
    for constraint in inspector.get_unique_constraints("agent_harness_cases"):
        if tuple(constraint.get("column_names") or ()) == ("source_run_id",):
            name = constraint.get("name")
            if name:
                op.drop_constraint(name, "agent_harness_cases", type_="unique")
                dropped_names.add(name)
    for index in inspector.get_indexes("agent_harness_cases"):
        if index.get("unique") and tuple(index.get("column_names") or ()) == ("source_run_id",):
            name = index.get("name")
            if name and name not in dropped_names:
                op.drop_index(name, table_name="agent_harness_cases")

    inspector = sa.inspect(bind)
    unique_sets = {
        tuple(item.get("column_names") or ())
        for item in inspector.get_unique_constraints("agent_harness_cases")
    }
    if ("source_run_id", "revision") not in unique_sets:
        op.create_unique_constraint(
            "uq_harness_case_source_revision",
            "agent_harness_cases",
            ["source_run_id", "revision"],
        )


def downgrade() -> None:
    op.drop_constraint(
        "uq_harness_case_source_revision",
        "agent_harness_cases",
        type_="unique",
    )
    op.drop_column("agent_harness_cases", "content_hash")
    op.drop_column("agent_harness_cases", "revision")
    op.create_unique_constraint(
        "uq_agent_harness_cases_source_run_id",
        "agent_harness_cases",
        ["source_run_id"],
    )
