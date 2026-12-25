"""Persistent access-token revocation records.

Revision ID: 20261219_03
Revises: 20261219_02
"""
from alembic import op
import sqlalchemy as sa


revision = "20261219_03"
down_revision = "20261219_02"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if "revoked_access_tokens" not in set(sa.inspect(bind).get_table_names()):
        op.create_table(
            "revoked_access_tokens",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("jti", sa.String(64), nullable=False),
            sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_revoked_access_tokens_jti", "revoked_access_tokens", ["jti"], unique=True)
        op.create_index("ix_revoked_access_tokens_user_id", "revoked_access_tokens", ["user_id"])
        op.create_index("ix_revoked_access_tokens_expires_at", "revoked_access_tokens", ["expires_at"])


def downgrade() -> None:
    bind = op.get_bind()
    if "revoked_access_tokens" in set(sa.inspect(bind).get_table_names()):
        op.drop_table("revoked_access_tokens")
