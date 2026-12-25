"""Complete initial ResearchPilot schema.

Revision ID: 20261219_01
Revises:
"""
from alembic import op
import sqlalchemy as sa


revision = "20261219_01"
down_revision = None
branch_labels = None
depends_on = None


def _ensure(name: str, *columns, indexes=()):
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if name not in set(inspector.get_table_names()):
        table = op.create_table(name, *columns)
        for column_name in indexes:
            op.create_index(f"ix_{name}_{column_name}", name, [column_name])
        return table
    return None


def upgrade() -> None:
    _ensure("users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("email", sa.String(255), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("name", sa.String(120), nullable=False, server_default=""),
        sa.Column("affiliation", sa.String(200), nullable=False, server_default=""),
        sa.Column("interests", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("venue_type", sa.String(20), nullable=False, server_default="any"),
        sa.Column("region", sa.String(80), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        indexes=("email",),
    )
    _ensure("papers",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("title", sa.String(500), nullable=False, server_default=""),
        sa.Column("abstract", sa.Text(), nullable=False, server_default=""),
        sa.Column("keywords", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        indexes=("user_id",),
    )
    _ensure("paper_versions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("paper_id", sa.Integer(), sa.ForeignKey("papers.id"), nullable=False),
        sa.Column("version_no", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("path", sa.String(500), nullable=False),
        sa.Column("status", sa.String(20), nullable=False, server_default="Uploaded"),
        sa.Column("error", sa.Text(), nullable=False, server_default=""),
        sa.Column("text", sa.Text(), nullable=False, server_default=""),
        sa.Column("sections", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("references", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("meta", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("report", sa.JSON(), nullable=True),
        sa.Column("related", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        indexes=("paper_id",),
    )
    _ensure("refresh_tokens",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("replaced_by_hash", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        indexes=("user_id", "token_hash"),
    )
    _ensure("password_reset_tokens",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        indexes=("user_id", "token_hash"),
    )
    _ensure("analysis_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("paper_id", sa.Integer(), sa.ForeignKey("papers.id", ondelete="CASCADE"), nullable=False),
        sa.Column("version_id", sa.Integer(), sa.ForeignKey("paper_versions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("version_no", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("engine", sa.String(80), nullable=False, server_default="rules-2.0"),
        sa.Column("analysis_version", sa.String(40), nullable=False, server_default="ai-2.0"),
        sa.Column("overall", sa.Integer(), nullable=True),
        sa.Column("coverage", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("band", sa.String(30), nullable=True),
        sa.Column("weights", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("report", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        indexes=("paper_id", "version_id"),
    )
    _ensure("embedding_cache",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("model", sa.String(120), nullable=False),
        sa.Column("dim", sa.Integer(), nullable=False),
        sa.Column("vector", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        indexes=("content_hash", "model"),
    )
    _ensure("availability_checks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("venue_key", sa.String(300), nullable=False),
        sa.Column("status", sa.String(30), nullable=False),
        sa.Column("source_url", sa.String(1000), nullable=False),
        sa.Column("observed_deadline", sa.String(40), nullable=False, server_default=""),
        sa.Column("evidence", sa.Text(), nullable=False, server_default=""),
        sa.Column("note", sa.Text(), nullable=False, server_default=""),
        sa.Column("checked_at", sa.DateTime(timezone=True), nullable=False),
        indexes=("venue_key",),
    )
    _ensure("scope_evaluations",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("paper_id", sa.Integer(), sa.ForeignKey("papers.id", ondelete="CASCADE"), nullable=False),
        sa.Column("version_id", sa.Integer(), sa.ForeignKey("paper_versions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("venue_id", sa.String(300), nullable=False),
        sa.Column("venue_name", sa.String(300), nullable=False, server_default=""),
        sa.Column("official_url", sa.String(1000), nullable=False, server_default=""),
        sa.Column("verification_status", sa.String(30), nullable=False, server_default="unverified"),
        sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("score", sa.Integer(), nullable=True),
        sa.Column("coverage", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("report", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        indexes=("paper_id", "version_id", "venue_id"),
    )
    _ensure("submissions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("paper_id", sa.Integer(), sa.ForeignKey("papers.id"), nullable=True),
        sa.Column("version_no", sa.Integer(), nullable=True),
        sa.Column("venue_name", sa.String(300), nullable=False),
        sa.Column("venue_key", sa.String(300), nullable=False, server_default=""),
        sa.Column("portal_url", sa.String(1000), nullable=False, server_default=""),
        sa.Column("status", sa.String(30), nullable=False, server_default="Planned"),
        sa.Column("submitted_on", sa.String(10), nullable=False, server_default=""),
        sa.Column("deadline", sa.String(10), nullable=False, server_default=""),
        sa.Column("reminder_on", sa.String(10), nullable=False, server_default=""),
        sa.Column("notes", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        indexes=("user_id", "paper_id"),
    )
    _ensure("submission_history",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("submission_id", sa.Integer(), sa.ForeignKey("submissions.id"), nullable=False),
        sa.Column("status", sa.String(30), nullable=False),
        sa.Column("note", sa.Text(), nullable=False, server_default=""),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        indexes=("submission_id",),
    )


def downgrade() -> None:
    for name in ("submission_history", "submissions", "scope_evaluations",
                 "availability_checks", "embedding_cache", "analysis_runs",
                 "password_reset_tokens", "refresh_tokens", "paper_versions",
                 "papers", "users"):
        bind = op.get_bind()
        if name in set(sa.inspect(bind).get_table_names()):
            op.drop_table(name)
