"""Add queryable decision-tool attribution and latency evidence.

Revision ID: 20260716_0004
Revises: 20260716_0003
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20260716_0004"
down_revision = "20260716_0003"
branch_labels = None
depends_on = None


def _ensure_index(name: str, column: str) -> None:
    indexes = sa.inspect(op.get_bind()).get_indexes("tool_calls")
    if any(item.get("name") == name for item in indexes):
        return
    op.create_index(name, "tool_calls", [column])


def upgrade() -> None:
    columns = {item["name"] for item in sa.inspect(op.get_bind()).get_columns("tool_calls")}
    additions = {
        "origin": sa.Column("origin", sa.String(48), nullable=False, server_default="legacy"),
        "execution_source": sa.Column(
            "execution_source", sa.String(48), nullable=False, server_default="legacy"
        ),
        "decision_turn": sa.Column("decision_turn", sa.Integer(), nullable=True),
        "call_id": sa.Column("call_id", sa.String(160), nullable=True),
        "latency_ms": sa.Column("latency_ms", sa.Integer(), nullable=True),
    }
    for name, column in additions.items():
        if name not in columns:
            op.add_column("tool_calls", column)
    _ensure_index("ix_tool_calls_origin", "origin")
    _ensure_index("ix_tool_calls_execution_source", "execution_source")


def downgrade() -> None:
    op.drop_index("ix_tool_calls_execution_source", table_name="tool_calls")
    op.drop_index("ix_tool_calls_origin", table_name="tool_calls")
    for column in ("latency_ms", "call_id", "decision_turn", "execution_source", "origin"):
        op.drop_column("tool_calls", column)
