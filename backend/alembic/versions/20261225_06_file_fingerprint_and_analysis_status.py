"""Add file_hash, user_id, analysis_status, and analysis_error to paper_versions.

Revision ID: 20261225_06
Revises: 20261221_05
Create Date: 2026-12-25
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from alembic import op
import sqlalchemy as sa

revision = "20261225_06"
down_revision = "20261221_05"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    cols = {c["name"] for c in inspector.get_columns("paper_versions")}

    if "user_id" not in cols:
        op.add_column("paper_versions", sa.Column("user_id", sa.Integer(), nullable=True))
    if "file_hash" not in cols:
        op.add_column("paper_versions", sa.Column("file_hash", sa.String(64), nullable=True))
    if "analysis_status" not in cols:
        op.add_column("paper_versions", sa.Column("analysis_status", sa.String(32), nullable=False, server_default="idle"))
    if "analysis_error" not in cols:
        op.add_column("paper_versions", sa.Column("analysis_error", sa.Text(), nullable=False, server_default=""))

    op.create_index("ix_paper_versions_user_id", "paper_versions", ["user_id"], unique=False)
    op.create_index("ix_paper_versions_file_hash", "paper_versions", ["file_hash"], unique=False)

    # Backfill user_id, analysis_status, and SHA-256 file_hash for existing records safely
    paper_cols = {c["name"] for c in inspector.get_columns("papers")}
    if {"user_id"} <= paper_cols and {"path", "report"} <= cols:
        rows = bind.execute(
            sa.text(
                "SELECT pv.id, p.user_id, pv.path, pv.report IS NOT NULL "
                "FROM paper_versions pv JOIN papers p ON p.id = pv.paper_id"
            )
        ).fetchall()
        for vid, uid, fpath, has_rep in rows:
            fhash = None
            if fpath:
                p = Path(fpath)
                if p.is_file():
                    h = hashlib.sha256()
                    with p.open("rb") as fh:
                        for chunk in iter(lambda: fh.read(65536), b""):
                            h.update(chunk)
                    fhash = h.hexdigest()
            a_status = "completed" if has_rep else "idle"
            bind.execute(
                sa.text(
                    "UPDATE paper_versions SET user_id = :uid, file_hash = :fh, analysis_status = :ast WHERE id = :vid"
                ),
                {"uid": uid, "fh": fhash, "ast": a_status, "vid": vid},
            )


def downgrade() -> None:
    op.drop_index("ix_paper_versions_file_hash", table_name="paper_versions")
    op.drop_index("ix_paper_versions_user_id", table_name="paper_versions")
    op.drop_column("paper_versions", "analysis_error")
    op.drop_column("paper_versions", "analysis_status")
    op.drop_column("paper_versions", "file_hash")
    op.drop_column("paper_versions", "user_id")
