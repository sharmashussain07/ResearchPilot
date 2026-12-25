"""Shared AI infrastructure tables (paper_chunks, ai_usage_logs).

Revision ID: 20261221_04
Revises: 20261219_03
"""
from alembic import op
import sqlalchemy as sa


revision = "20261221_04"
down_revision = "20261219_03"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    existing = set(sa.inspect(bind).get_table_names())

    if "paper_chunks" not in existing:
        op.create_table(
            "paper_chunks",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("chunk_id", sa.String(160), nullable=False),
            sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("paper_id", sa.Integer(), sa.ForeignKey("papers.id", ondelete="CASCADE"), nullable=False),
            sa.Column("version_id", sa.Integer(), sa.ForeignKey("paper_versions.id", ondelete="CASCADE"), nullable=False),
            sa.Column("chunk_index", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("section_name", sa.String(80), nullable=False, server_default="body"),
            sa.Column("page_number", sa.Integer(), nullable=True),
            sa.Column("start_offset", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("end_offset", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("token_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("content_hash", sa.String(64), nullable=False),
            sa.Column("embedding_model", sa.String(120), nullable=False, server_default=""),
            sa.Column("vector", sa.JSON(), nullable=False),
            sa.Column("text", sa.Text(), nullable=False, server_default=""),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_paper_chunks_chunk_id", "paper_chunks", ["chunk_id"], unique=True)
        op.create_index("ix_paper_chunks_user_id", "paper_chunks", ["user_id"])
        op.create_index("ix_paper_chunks_paper_id", "paper_chunks", ["paper_id"])
        op.create_index("ix_paper_chunks_version_id", "paper_chunks", ["version_id"])
        op.create_index("ix_paper_chunks_section_name", "paper_chunks", ["section_name"])
        op.create_index("ix_paper_chunks_content_hash", "paper_chunks", ["content_hash"])
        op.create_index("ix_paper_chunks_embedding_model", "paper_chunks", ["embedding_model"])

    if "ai_usage_logs" not in existing:
        op.create_table(
            "ai_usage_logs",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
            sa.Column("provider", sa.String(40), nullable=False),
            sa.Column("model", sa.String(120), nullable=False),
            sa.Column("feature", sa.String(80), nullable=False, server_default="general"),
            sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("total_tokens", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("latency_ms", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("status", sa.String(30), nullable=False, server_default="ok"),
            sa.Column("error_type", sa.String(120), nullable=False, server_default=""),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_ai_usage_logs_user_id", "ai_usage_logs", ["user_id"])
        op.create_index("ix_ai_usage_logs_provider", "ai_usage_logs", ["provider"])
        op.create_index("ix_ai_usage_logs_feature", "ai_usage_logs", ["feature"])


def downgrade() -> None:
    bind = op.get_bind()
    existing = set(sa.inspect(bind).get_table_names())
    if "ai_usage_logs" in existing:
        op.drop_table("ai_usage_logs")
    if "paper_chunks" in existing:
        op.drop_table("paper_chunks")
