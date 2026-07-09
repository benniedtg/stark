"""DB fixture: apply schema once per session to STARK_TEST_DB_URL; each test runs in a
transaction that is rolled back, so tests never see each other's writes."""
import pytest

from stark.config import test_db_url
from stark.db import apply_sql_file, connect


@pytest.fixture(scope="session")
def _schema_db():
    conn = connect(test_db_url())
    # Reset any prior schema so a stale run can't poison the session.
    with conn.cursor() as cur:
        cur.execute(
            "DROP TABLE IF EXISTS interactions, users, books, dataset_split, "
            "cf_core_interactions, cf_core_users, cf_core_items CASCADE"
        )
    conn.commit()
    apply_sql_file(conn, "sql/001_schema.sql")
    yield conn
    conn.close()


@pytest.fixture
def db(_schema_db):
    """Per-test connection state: seed happens inside, rolled back at teardown."""
    conn = _schema_db
    conn.rollback()  # clean slate
    yield conn
    conn.rollback()