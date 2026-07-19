"""Add transactional outbox, database leases and execution claims.

Revision ID: 20260719_0005
Revises: 20260716_0004
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20260719_0005"
down_revision = "20260716_0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "outbox_events",
        sa.Column("outbox_id", sa.String(36), primary_key=True),
        sa.Column("event_id", sa.String(128), nullable=False),
        sa.Column("topic", sa.String(128), nullable=False),
        sa.Column("partition_key", sa.String(128), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="pending"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("available_at_ms", sa.BigInteger(), nullable=False),
        sa.Column("published_at_ms", sa.BigInteger(), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("locked_by", sa.String(128), nullable=True),
        sa.Column("locked_until_ms", sa.BigInteger(), nullable=True),
        sa.Column("fencing_token", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("created_at_ms", sa.BigInteger(), nullable=False),
        sa.Column("updated_at_ms", sa.BigInteger(), nullable=False),
        sa.UniqueConstraint("event_id", name="uq_outbox_events_event_id"),
    )
    op.create_index("ix_outbox_events_topic", "outbox_events", ["topic"])
    op.create_index(
        "ix_outbox_dispatch",
        "outbox_events",
        ["status", "available_at_ms", "outbox_id"],
    )
    op.create_index(
        "ix_outbox_expired_claim",
        "outbox_events",
        ["status", "locked_until_ms"],
    )

    op.create_table(
        "distributed_leases",
        sa.Column("lease_key", sa.String(191), primary_key=True),
        sa.Column("owner_id", sa.String(128), nullable=False),
        sa.Column("fencing_token", sa.BigInteger(), nullable=False),
        sa.Column("acquired_at_ms", sa.BigInteger(), nullable=False),
        sa.Column("expires_at_ms", sa.BigInteger(), nullable=False),
        sa.Column("heartbeat_at_ms", sa.BigInteger(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
    )
    op.create_index("ix_distributed_leases_owner_id", "distributed_leases", ["owner_id"])
    op.create_index("ix_distributed_leases_expires_at_ms", "distributed_leases", ["expires_at_ms"])

    op.create_table(
        "execution_claims",
        sa.Column("claim_id", sa.String(36), primary_key=True),
        sa.Column("aggregate_type", sa.String(64), nullable=False),
        sa.Column("aggregate_id", sa.String(128), nullable=False),
        sa.Column("operation", sa.String(64), nullable=False),
        sa.Column("idempotency_key", sa.String(191), nullable=False),
        sa.Column("state", sa.String(24), nullable=False),
        sa.Column("attempt", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("queue_task_id", sa.String(191), nullable=True),
        sa.Column("owner_id", sa.String(128), nullable=True),
        sa.Column("lease_key", sa.String(191), nullable=True),
        sa.Column("fencing_token", sa.BigInteger(), nullable=True),
        sa.Column("heartbeat_at_ms", sa.BigInteger(), nullable=True),
        sa.Column("started_at_ms", sa.BigInteger(), nullable=True),
        sa.Column("finished_at_ms", sa.BigInteger(), nullable=True),
        sa.Column("request_payload", sa.JSON(), nullable=False),
        sa.Column("result_payload", sa.JSON(), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("created_at_ms", sa.BigInteger(), nullable=False),
        sa.Column("updated_at_ms", sa.BigInteger(), nullable=False),
        sa.UniqueConstraint("idempotency_key", name="uq_execution_claims_idempotency_key"),
        sa.UniqueConstraint("queue_task_id", name="uq_execution_claims_queue_task_id"),
        sa.UniqueConstraint(
            "aggregate_type",
            "aggregate_id",
            "operation",
            name="uq_execution_claim_logical_operation",
        ),
    )
    op.create_index("ix_execution_claims_state", "execution_claims", ["state"])
    op.create_index(
        "ix_execution_claim_recovery",
        "execution_claims",
        ["state", "heartbeat_at_ms"],
    )


def downgrade() -> None:
    op.drop_table("execution_claims")
    op.drop_table("distributed_leases")
    op.drop_table("outbox_events")

