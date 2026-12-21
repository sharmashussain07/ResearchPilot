"""Novelty detection analysis runs table.

Revision ID: 20261221_05
Revises: 20261221_04
"""
from alembic import op
import sqlalchemy as sa


revision = "20261221_05"
down_revision = "20261221_04"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    existing = set(sa.inspect(bind).get_table_names())
    if "novelty_runs" not in existing:
        op.create_table(
            "novelty_runs",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("paper_id", sa.Integer(), sa.ForeignKey("papers.id", ondelete="CASCADE"), nullable=False),
            sa.Column("version_id", sa.Integer(), sa.ForeignKey("paper_versions.id", ondelete="CASCADE"), nullable=False),
            sa.Column("version_no", sa.Integer(), nullable=False, server_default="1"),
            sa.Column("engine", sa.String(80), nullable=False, server_default="rules-novelty-1.0"),
            sa.Column("embedding_engine", sa.String(120), nullable=False, server_default=""),
            sa.Column("overall_assessment", sa.String(60), nullable=False, server_default="insufficient_evidence"),
            sa.Column("overall_score", sa.Integer(), nullable=True),
            sa.Column("confidence", sa.String(20), nullable=False, server_default="low"),
            sa.Column("report", sa.JSON(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_novelty_runs_user_id", "novelty_runs", ["user_id"])
        op.create_index("ix_novelty_runs_paper_id", "novelty_runs", ["paper_id"])
        op.create_index("ix_novelty_runs_version_id", "novelty_runs", ["version_id"])


def downgrade() -> None:
    bind = op.get_bind()
    if "novelty_runs" in set(sa.inspect(bind).get_table_names()):
        op.drop_table("novelty_runs")
