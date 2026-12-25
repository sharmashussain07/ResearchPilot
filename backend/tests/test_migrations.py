import os
import subprocess
import sys
import tempfile
from pathlib import Path

from sqlalchemy import Column, Integer, MetaData, Table, create_engine, inspect


def test_security_migration_adds_tables_to_existing_database(tmp_path):
    database = tmp_path / "legacy.db"
    url = f"sqlite:///{database.as_posix()}"
    engine = create_engine(url)
    legacy_metadata = MetaData()
    for name in ("users", "papers", "paper_versions"):
        Table(name, legacy_metadata, Column("id", Integer, primary_key=True))
    legacy_metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(legacy_metadata.tables["users"].insert().values(id=17))
    engine.dispose()

    project_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["DATABASE_URL"] = url
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    engine = create_engine(url)
    inspector = inspect(engine)
    assert {
        "users",
        "papers",
        "paper_versions",
        "refresh_tokens",
        "password_reset_tokens",
        "scope_evaluations",
        "rate_limit_counters",
        "revoked_access_tokens",
        "paper_chunks",
        "ai_usage_logs",
        "novelty_runs",
    }.issubset(inspector.get_table_names())
    with engine.connect() as connection:
        assert connection.exec_driver_sql(
            "select id from users where id = 17"
        ).scalar_one() == 17
        assert connection.exec_driver_sql(
            "select version_num from alembic_version"
        ).scalar_one() == "20261225_06"
    engine.dispose()
