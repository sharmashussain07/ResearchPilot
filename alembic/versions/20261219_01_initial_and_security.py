"""Initial migration and security tables

Revision ID: 20261219_01
Revises:
"""
from alembic import op
import sqlalchemy as sa

revision = "20261219_01"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing = set(inspector.get_table_names())
    metadata = sa.MetaData()
    sa.Table("users", metadata, sa.Column("id", sa.Integer(), primary_key=True))
    sa.Table("papers", metadata, sa.Column("id", sa.Integer(), primary_key=True))
    sa.Table("paper_versions", metadata, sa.Column("id", sa.Integer(), primary_key=True))

    def ensure_table(name, table):
        if name not in existing:
            table.create(bind)

    ensure_table("refresh_tokens", sa.Table(
        "refresh_tokens", metadata,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("replaced_by_hash", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    ))
    ensure_table("password_reset_tokens", sa.Table(
        "password_reset_tokens", metadata,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    ))
    ensure_table("scope_evaluations", sa.Table(
        "scope_evaluations", metadata,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("paper_id", sa.Integer(), sa.ForeignKey("papers.id"), nullable=False),
        sa.Column("version_id", sa.Integer(), sa.ForeignKey("paper_versions.id"), nullable=False),
        sa.Column("venue_id", sa.String(300), nullable=False),
        sa.Column("venue_name", sa.String(300), nullable=False),
        sa.Column("official_url", sa.String(1000), nullable=False),
        sa.Column("verification_status", sa.String(30), nullable=False),
        sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("score", sa.Integer(), nullable=True),
        sa.Column("coverage", sa.Integer(), nullable=False),
        sa.Column("report", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    ))


def downgrade() -> None:
    op.drop_table("scope_evaluations")
    op.drop_table("password_reset_tokens")
    op.drop_table("refresh_tokens")
