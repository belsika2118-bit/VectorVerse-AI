from sqlalchemy import inspect

import app.models  # noqa: F401  (registers all tables on Base.metadata)
from app.database.base import Base
from app.database.session import check_database_connection, engine


def test_database_connection():
    """Requires PostgreSQL to be running with the credentials in .env."""
    assert check_database_connection() is True


def test_all_expected_tables_exist():
    expected = set(Base.metadata.tables.keys())
    assert len(expected) == 17

    existing = set(inspect(engine).get_table_names())
    missing = expected - existing
    assert not missing, f"Missing tables (run 'alembic upgrade head'): {missing}"