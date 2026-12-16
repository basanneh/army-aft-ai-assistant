"""Integration checks for the local PostgreSQL + pgvector database (AFT-012).

Skipped unless ``AFT_DB_TESTS=1``. They need the Compose database running and
the application's PG* variables, and only those, in the environment. From
``backend/``::

    docker compose up -d --wait
    set -a; . <(grep '^PG' ../.env); set +a
    AFT_DB_TESTS=1 uv run pytest -m integration tests/test_database_integration.py

Everything runs as the runtime role in TEMP tables or rolled-back
transactions, so the tests leave nothing in the database. They complement the
health check, which proves only TCP readiness: these prove authentication,
pgvector and the role's privileges.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import errors

from backend.database import DatabaseConnectionError, check_database, connect

pytestmark = pytest.mark.integration

DIMENSIONS = 384


def _literal(values: list[float]) -> str:
    return "[" + ",".join(str(v) for v in values) + "]"


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    if os.environ.get("AFT_DB_TESTS") != "1":
        pytest.skip("set AFT_DB_TESTS=1 (and the PG* variables) to run")
    with connect() as connection:
        yield connection
        connection.rollback()


def test_authenticated_runtime_role_and_failed_authentication(conn):
    status = check_database(conn)

    assert status.current_user == os.environ["PGUSER"]
    assert status.is_superuser is False
    assert status.server_version.startswith("17.")
    assert status.search_path == "aft, extensions"

    wrong = "not-the-password-7f3a"
    with pytest.raises(DatabaseConnectionError) as info:
        connect(password=wrong)
    message = str(info.value)
    assert message.startswith("authentication failed")
    assert wrong not in message
    assert os.environ["PGPASSWORD"] not in message


def test_pgvector_is_installed_in_the_administrator_schema(conn):
    status = check_database(conn)

    assert (status.vector_version, status.vector_schema) == ("1.0.0", "extensions")
    with conn.cursor() as cur:
        # The type and operators resolve through the role's search_path.
        cur.execute("SELECT '[3,4]'::vector <-> '[0,0]'::vector")
        assert cur.fetchone()[0] == pytest.approx(5.0)


def test_384_dimensional_vector_round_trip_and_cosine_distance(conn):
    unit = [0.0] * DIMENSIONS
    unit[0] = 1.0
    opposite = [-v for v in unit]
    with conn.cursor() as cur:
        cur.execute(f"CREATE TEMP TABLE practice (id int, v vector({DIMENSIONS}))")
        cur.execute(
            "INSERT INTO practice VALUES (1, %s), (2, %s)",
            (_literal(unit), _literal(opposite)),
        )
        cur.execute(
            "SELECT id, vector_dims(v), v <=> %s::vector FROM practice ORDER BY id",
            (_literal(unit),),
        )
        rows = cur.fetchall()

    assert [(r[0], r[1]) for r in rows] == [(1, DIMENSIONS), (2, DIMENSIONS)]
    assert rows[0][2] == pytest.approx(0.0)
    assert rows[1][2] == pytest.approx(2.0)


@pytest.mark.parametrize("dims", [DIMENSIONS - 1, DIMENSIONS + 1])
def test_wrong_dimensions_are_rejected_and_the_transaction_recovers(conn, dims):
    with conn.cursor() as cur:
        cur.execute(f"CREATE TEMP TABLE practice (v vector({DIMENSIONS}))")
        cur.execute("INSERT INTO practice VALUES (%s)", (_literal([0.5] * DIMENSIONS),))
        # conn.transaction() is a savepoint: only the bad insert is undone.
        with (
            pytest.raises(errors.DataException, match=f"expected {DIMENSIONS}"),
            conn.transaction(),
        ):
            cur.execute("INSERT INTO practice VALUES (%s)", (_literal([0.5] * dims),))
        cur.execute("SELECT count(*) FROM practice")
        assert cur.fetchone()[0] == 1


@pytest.mark.parametrize(
    "statement",
    [
        "CREATE TABLE public.not_allowed (id int)",
        "CREATE TABLE extensions.not_allowed (id int)",
        "CREATE SCHEMA not_allowed",
        "CREATE EXTENSION IF NOT EXISTS pg_trgm",
        "CREATE ROLE not_allowed",
        "DROP EXTENSION vector",
    ],
)
def test_runtime_role_privileges_are_limited_to_its_schema(conn, statement):
    with conn.cursor() as cur:
        with pytest.raises(errors.InsufficientPrivilege), conn.transaction():
            cur.execute(statement)
        # Its own schema is writable (rolled back by the fixture).
        cur.execute(f"CREATE TABLE aft.allowed (id int, v vector({DIMENSIONS}))")
        cur.execute("SELECT to_regclass('aft.allowed') IS NOT NULL")
        assert cur.fetchone()[0] is True
