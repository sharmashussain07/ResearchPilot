"""Persistent authentication rate limit counters.

Revision ID: 20261219_02
Revises: 20261219_01
"""
from alembic import op
import sqlalchemy as sa


revision = "20261219_02"
down_revision = "20261219_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if "rate_limit_counters" not in set(sa.inspect(bind).get_table_names()):
        op.create_table(
            "rate_limit_counters",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("scope", sa.String(80), nullable=False),
            sa.Column("key", sa.String(255), nullable=False),
            sa.Column("count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_rate_limit_counters_scope", "rate_limit_counters", ["scope"])
        op.create_index("ix_rate_limit_counters_key", "rate_limit_counters", ["key"])
        op.create_index("ix_rate_limit_counters_expires_at", "rate_limit_counters", ["expires_at"])
        op.create_index(
            "uq_rate_limit_scope_key",
            "rate_limit_counters",
            ["scope", "key"],
            unique=True,
        )


def downgrade() -> None:
    bind = op.get_bind()
    if "rate_limit_counters" in set(sa.inspect(bind).get_table_names()):
        op.drop_table("rate_limit_counters")
