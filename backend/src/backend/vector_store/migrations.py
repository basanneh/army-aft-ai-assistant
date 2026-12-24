"""Versioned schema for chunk and vector storage (AFT-013).

Migrations are SQL held as constants and applied, in order, by
:func:`migrate`, in one transaction under an advisory lock. Each applied
migration is recorded in ``aft.schema_migrations`` with the SHA-256 of its
SQL; changing the SQL of an applied migration is refused, so a migration is
never silently re-interpreted. New schema changes are new migrations.

They run as the runtime role ``aft_app``, which owns schema ``aft`` (AFT-012).
No role, grant or extension is created here: ``vector`` already lives in the
administrator-owned ``extensions`` schema. ``aft_app`` is therefore still the
schema *owner*, not a runtime-only role; separating migration and runtime
roles is deferred.

Every name is schema-qualified, so the SQL never depends on ``search_path``.
"""

from __future__ import annotations

import hashlib

import psycopg

SCHEMA = "aft"
EMBEDDING_DIMENSIONS = 384
"""The width of ``aft.chunk_embeddings.embedding``. Another width needs a new
migration (and a new column or table): it is checked before any inference."""

_LOCK_KEY = 7_013_001  # pg_advisory_xact_lock key for migrations

_BOOKKEEPING = """
CREATE TABLE IF NOT EXISTS aft.schema_migrations (
    version    integer PRIMARY KEY,
    name       text NOT NULL,
    sha256     char(64) NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""

_V1_VECTOR_STORAGE = """
CREATE TABLE aft.embedding_spaces (
    fingerprint     char(64) PRIMARY KEY CHECK (fingerprint ~ '^[0-9a-f]{64}$'),
    schema_version  text NOT NULL,
    model_id        text NOT NULL,
    revision        text NOT NULL,
    dimensions      integer NOT NULL CHECK (dimensions = 384),
    document_input  text NOT NULL,
    normalization_version text NOT NULL,
    space           jsonb NOT NULL,
    inserted_at     timestamptz NOT NULL DEFAULT now()
);

-- One row per document edition. The PDF fingerprint columns describe the
-- *original PDF* as recorded by AFT-004; they are never set from a
-- contextual-against-chunked check.
CREATE TABLE aft.document_editions (
    edition_id              text PRIMARY KEY,
    document_id             text NOT NULL,
    source_pdf_sha256       char(64) NOT NULL UNIQUE
                            CHECK (source_pdf_sha256 ~ '^[0-9a-f]{64}$'),
    pdf_fingerprint_verified boolean NOT NULL,
    pdf_fingerprint_basis   text NOT NULL,
    filename                text NOT NULL,
    title                   text,
    publication_number      text,
    publication_date        text,
    total_pages             integer NOT NULL CHECK (total_pages > 0),
    metadata                jsonb NOT NULL,
    inserted_at             timestamptz NOT NULL DEFAULT now(),
    CHECK (edition_id LIKE document_id || '@%'
           AND edition_id <> document_id || '@unknown')
);

-- One chunking + contextual configuration of an edition, bound to exactly
-- one contextual checkpoint (by the SHA-256 of its bytes).
CREATE TABLE aft.chunk_sets (
    chunk_set_id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    edition_id                text NOT NULL REFERENCES aft.document_editions,
    chunking_config_id        text NOT NULL,
    chunking_rules_version    text NOT NULL,
    chunking_config           jsonb NOT NULL,
    contextual_rules_version  text NOT NULL,
    embedding_text_template   text NOT NULL,
    checkpoint_sha256         char(64) NOT NULL UNIQUE
                              CHECK (checkpoint_sha256 ~ '^[0-9a-f]{64}$'),
    chunked_source_sha256     char(64) NOT NULL
                              CHECK (chunked_source_sha256 ~ '^[0-9a-f]{64}$'),
    chunk_count               integer NOT NULL CHECK (chunk_count > 0),
    -- 'standalone': the checkpoint was validated on its own.
    -- 'chunked-source': it was also re-derived from the chunked checkpoint
    -- whose SHA-256 is verified_chunked_sha256 (one level up, not the PDF).
    verification              text NOT NULL
                              CHECK (verification IN ('standalone', 'chunked-source')),
    verified_chunked_sha256   char(64),
    inserted_at               timestamptz NOT NULL DEFAULT now(),
    CHECK ((verification = 'chunked-source') = (verified_chunked_sha256 IS NOT NULL)),
    CHECK (verified_chunked_sha256 IS NULL
           OR verified_chunked_sha256 = chunked_source_sha256),
    UNIQUE (edition_id, chunking_config_id, chunking_rules_version,
            contextual_rules_version, embedding_text_template)
);

CREATE TABLE aft.chunks (
    chunk_set_id            bigint NOT NULL REFERENCES aft.chunk_sets,
    chunk_id                text NOT NULL,
    ordinal                 integer NOT NULL CHECK (ordinal >= 0),
    section_id              text NOT NULL,
    chunk_index             integer NOT NULL,
    start_offset            integer NOT NULL,
    end_offset              integer NOT NULL,
    text                    text NOT NULL,
    text_sha256             char(64) NOT NULL,
    embedding_text_sha256   char(64) NOT NULL,
    prepared_input_sha256   char(64) NOT NULL,
    document_input          text NOT NULL,
    normalization_version   text NOT NULL,
    pages                   integer[] NOT NULL,
    page_labels             jsonb NOT NULL,
    source_spans            jsonb NOT NULL,
    chapter_number          integer,
    chapter_title           text,
    heading_path            text[] NOT NULL,
    contextual_heading_path text[] NOT NULL,
    parent_section_id       text,
    depth                   integer NOT NULL,
    kind                    text NOT NULL,
    drill_group_id          text,
    region                  text NOT NULL,
    region_kind             text NOT NULL,
    content_class           text NOT NULL,
    heading_only            boolean NOT NULL,
    whitespace_only         boolean NOT NULL,
    damaged                 boolean NOT NULL,
    eligible                boolean NOT NULL,
    exclusion_reason        text,
    inserted_at             timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (chunk_set_id, chunk_id),
    UNIQUE (chunk_set_id, ordinal),
    -- Target of the embeddings foreign key: a vector must name the exact
    -- prepared input and an eligible chunk.
    UNIQUE (chunk_set_id, chunk_id, prepared_input_sha256, eligible),
    CHECK (eligible = (exclusion_reason IS NULL)),
    CHECK (start_offset >= 0 AND end_offset > start_offset)
);

CREATE TABLE aft.chunk_embeddings (
    chunk_set_id          bigint NOT NULL,
    chunk_id              text NOT NULL,
    space_fingerprint     char(64) NOT NULL REFERENCES aft.embedding_spaces,
    prepared_input_sha256 char(64) NOT NULL,
    eligible              boolean NOT NULL DEFAULT true CHECK (eligible),
    embedding             extensions.vector(384) NOT NULL
                          CHECK (abs(extensions.vector_norm(embedding) - 1) < 1e-4),
    inserted_at           timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (chunk_set_id, chunk_id, space_fingerprint),
    FOREIGN KEY (chunk_set_id, chunk_id, prepared_input_sha256, eligible)
        REFERENCES aft.chunks (chunk_set_id, chunk_id, prepared_input_sha256, eligible)
)
"""

_V2_LEXICAL_SEARCH = """
-- AFT-016: PostgreSQL full-text search over the original chunk text. The
-- column is derived from ``text`` with the explicit English configuration
-- (the two-argument form is immutable); ``text``, the embedding input and the
-- vectors are unchanged. Stored, so ranking never re-parses the text.
ALTER TABLE aft.chunks
    ADD COLUMN search_vector tsvector
    GENERATED ALWAYS AS (to_tsvector('english'::regconfig, text)) STORED;

CREATE INDEX chunks_search_vector_gin ON aft.chunks USING gin (search_vector)
"""

MIGRATIONS: tuple[tuple[int, str, str], ...] = (
    (1, "vector storage", _V1_VECTOR_STORAGE),
    (2, "lexical search", _V2_LEXICAL_SEARCH),
)
CURRENT_VERSION = MIGRATIONS[-1][0]


class MigrationError(RuntimeError):
    """The database schema is missing, outdated or does not match the code."""


def _sha256(sql: str) -> str:
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()


def _applied(conn: psycopg.Connection) -> dict[int, str]:
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('aft.schema_migrations') IS NOT NULL")
        if not cur.fetchone()[0]:
            return {}
        cur.execute("SELECT version, sha256 FROM aft.schema_migrations")
        return dict(cur.fetchall())


def _check_recorded(applied: dict[int, str]) -> None:
    known = {version: _sha256(sql) for version, _, sql in MIGRATIONS}
    for version, digest in sorted(applied.items()):
        if version not in known:
            raise MigrationError(
                f"the database has migration {version}, which this code does not "
                "know; use a newer version of the application"
            )
        if known[version] != digest.strip():
            raise MigrationError(
                f"migration {version} was applied from different SQL; applied "
                "migrations must never change (add a new migration instead)"
            )


def migrate(conn: psycopg.Connection) -> list[int]:
    """Apply pending migrations in one transaction; returns the versions applied."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK_KEY,))
        cur.execute(_BOOKKEEPING)
        applied = _applied(conn)
        _check_recorded(applied)
        done = []
        for version, name, sql in MIGRATIONS:
            if version in applied:
                continue
            cur.execute(sql)
            cur.execute(
                "INSERT INTO aft.schema_migrations (version, name, sha256)"
                " VALUES (%s, %s, %s)",
                (version, name, _sha256(sql)),
            )
            done.append(version)
    return done


def check_schema(conn: psycopg.Connection) -> None:
    """Refuse to ingest unless every known migration is applied, unchanged."""
    applied = _applied(conn)
    _check_recorded(applied)
    missing = [v for v, _, _ in MIGRATIONS if v not in applied]
    if missing:
        raise MigrationError(
            f"the database schema is not current (missing migrations {missing}); "
            "run `python -m backend.vector_store migrate`"
        )
