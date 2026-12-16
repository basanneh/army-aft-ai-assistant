"""Minimal PostgreSQL connectivity for the local development database (AFT-012).

Connection settings come from libpq's standard environment variables
(``PGHOST``, ``PGPORT``, ``PGDATABASE``, ``PGUSER``, ``PGPASSWORD`` or a
``~/.pgpass`` file), which psycopg passes straight to libpq. No connection
string is built, parsed or logged, so no credential-bearing string exists in
this module. The application uses the runtime role only and never needs the
administrator password.

Connection failures are reported as :class:`DatabaseConnectionError` with a
sanitized, actionable message: the failure category, host, port, database and
user, never the password or libpq's raw message. The original exception is
not chained (``from None``).

Verify the database from ``backend/``::

    set -a; . <(grep '^PG' ../.env); set +a   # application variables only
    uv run python -m backend.database

This is infrastructure only: there is no pool, schema or repository yet
(AFT-013 and AFT-014).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any

import psycopg

REQUIRED_ENV = ("PGHOST", "PGPORT", "PGDATABASE", "PGUSER")
CONNECT_TIMEOUT_SECONDS = 5

# Substrings of libpq connection errors, mapped to a category and the action
# to take. libpq does not give connection failures an SQLSTATE, so the
# message is inspected here and then discarded.
_FAILURES = (
    (
        "password authentication failed",
        "authentication failed",
        "check PGUSER and PGPASSWORD (changing .env does not change a password"
        " the database already has; see README 'Database')",
    ),
    (
        "no password supplied",
        "no password supplied",
        "set PGPASSWORD or add the password to ~/.pgpass",
    ),
    (
        "does not exist",
        "database or role does not exist",
        "check PGDATABASE and PGUSER, or initialize the volume (README 'Database')",
    ),
    (
        "permission denied",
        "permission denied",
        "the role may not connect to this database; re-run the init script",
    ),
    (
        "connection refused",
        "server not reachable",
        "start it with `docker compose up -d --wait` and check PGHOST and PGPORT",
    ),
    (
        "timeout expired",
        "connection timed out",
        "check that the container is healthy (`docker compose ps`)",
    ),
)


class DatabaseConfigError(RuntimeError):
    """A required connection setting is missing from the environment."""


class DatabaseConnectionError(RuntimeError):
    """The database could not be reached or refused the connection."""


@dataclass(frozen=True)
class DatabaseStatus:
    """What an authenticated connection reports about the database."""

    server_version: str
    current_user: str
    is_superuser: bool
    search_path: str
    vector_version: str | None
    vector_schema: str | None


def _target() -> str:
    """Describe the connection target without the password."""
    env = os.environ
    return (
        f"{env.get('PGUSER')}@{env.get('PGHOST')}:{env.get('PGPORT')}"
        f"/{env.get('PGDATABASE')}"
    )


def _sanitize(error: psycopg.OperationalError) -> str:
    message = str(error).lower()
    for marker, category, action in _FAILURES:
        if marker in message:
            return f"{category} for {_target()}: {action}"
    return (
        f"connection to {_target()} failed ({type(error).__name__}); check that"
        " the container is healthy (`docker compose ps`) and the PG* variables"
    )


def connect(**overrides: Any) -> psycopg.Connection:
    """Open a connection configured by the PG* environment variables.

    Keyword arguments override individual libpq settings (tests use this).
    """
    missing = [name for name in REQUIRED_ENV if not os.environ.get(name)]
    if missing:
        raise DatabaseConfigError(
            f"missing environment variables: {', '.join(missing)} (see .env.example)"
        )
    try:
        return psycopg.connect("", connect_timeout=CONNECT_TIMEOUT_SECONDS, **overrides)
    except psycopg.OperationalError as error:
        raise DatabaseConnectionError(_sanitize(error)) from None


def check_database(conn: psycopg.Connection) -> DatabaseStatus:
    """Read the server version, the session's role and the pgvector install."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT current_setting('server_version'), current_user,"
            " (SELECT rolsuper FROM pg_roles WHERE rolname = current_user),"
            " current_setting('search_path')"
        )
        server_version, user, superuser, search_path = cur.fetchone()
        cur.execute(
            "SELECT e.extversion, n.nspname FROM pg_extension e"
            " JOIN pg_namespace n ON n.oid = e.extnamespace"
            " WHERE e.extname = 'vector'"
        )
        row = cur.fetchone()
    return DatabaseStatus(
        server_version=server_version,
        current_user=user,
        is_superuser=bool(superuser),
        search_path=search_path,
        vector_version=row[0] if row else None,
        vector_schema=row[1] if row else None,
    )


def main() -> int:
    """Check authentication, pgvector and the runtime role; 0 when all pass."""
    try:
        with connect() as conn:
            status = check_database(conn)
    except (DatabaseConfigError, DatabaseConnectionError) as error:
        print(f"database check failed: {error}", file=sys.stderr)
        return 1
    print(f"connected:  {status.current_user} (PostgreSQL {status.server_version})")
    print(f"search_path: {status.search_path}")
    problems = []
    if status.vector_version is None:
        problems.append("the vector extension is not installed")
    else:
        print(f"pgvector:   {status.vector_version} (schema {status.vector_schema})")
    if status.is_superuser:
        problems.append("connected as a superuser; use the runtime role (PGUSER)")
    for problem in problems:
        print(f"database check failed: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
