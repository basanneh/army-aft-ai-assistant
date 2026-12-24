"""Exact semantic retrieval over stored pgvector embeddings (AFT-014).

A :class:`SemanticRetriever` holds one :class:`EmbeddingService` (the model
is loaded once by the caller and reused) and searches one explicitly selected
collection per request: a chunk set *and* a complete embedding-space
fingerprint. Nothing is ever selected implicitly.

Order of work for :meth:`SemanticRetriever.search`:

1. The request validated itself on construction (no model, no database).
2. The requested fingerprint must equal the service's: otherwise the query
   vector would live in another space (same dimension or not).
3. ``embed_query`` encodes the bare query (instruction added once; type,
   blank and token budget checked; never truncated).
4. One ``REPEATABLE READ, READ ONLY`` transaction (one snapshot): the schema
   is current; the chunk set exists; the stored embedding space hashes to
   its fingerprint and to the service's; its vectors cover every eligible
   chunk; then the exact cosine-distance search.

Stored document vectors are only read, never recomputed. SQL text is
constant and every value is bound as a parameter. Rows are read through
cursors with an explicit row factory; a caller's connection is never
reconfigured (transaction settings are transaction-scoped) and is left idle.

Read-only transactions prevent accidental writes by this code. They are not
authorization: the database role (``aft_app`` still owns schema ``aft``) is
what limits what a connection can do. Retrieved text is untrusted document
content; retrieval is not a prompt-injection defense. Logs contain ids,
counts and timings, never query or document text.

Not thread-safe: ``EmbeddingService`` is not guaranteed safe for concurrent
use. Use one retriever per thread or worker, or serialize calls.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.rows import dict_row

from backend.database import connect as default_connect
from backend.embeddings import EmbeddingService
from backend.ingestion.chunking import ChunkSpan
from backend.ingestion.contextual import ChapterRef, PageLabel
from backend.retrieval.models import (
    CollectionNotFoundError,
    IncompatibleEmbeddingSpaceError,
    IncompleteCollectionError,
    RetrievalCollection,
    RetrievalDatabaseError,
    RetrievalError,
    RetrievalRequest,
    RetrievalResponse,
    RetrievalTimings,
    RetrievedChunk,
)
from backend.vector_store.ingest import _sanitized, _vector_literal
from backend.vector_store.migrations import MIGRATIONS, MigrationError, _check_recorded

logger = logging.getLogger(__name__)

STATEMENT_TIMEOUT = "10s"

_BEGIN = "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
_TIMEOUT = f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'"

_SCHEMA_SQL = """
SELECT version, sha256 FROM aft.schema_migrations
"""

COLLECTION_SQL = """
SELECT cs.chunk_set_id, cs.edition_id, cs.verification,
       d.document_id, d.publication_number, d.title, d.publication_date,
       d.pdf_fingerprint_verified,
       es.fingerprint AS stored_fingerprint, es.space::text AS space_json,
       es.model_id,
       (SELECT count(*) FROM aft.chunks c
         WHERE c.chunk_set_id = cs.chunk_set_id AND c.eligible) AS eligible_chunks,
       (SELECT count(*) FROM aft.chunk_embeddings e
         WHERE e.chunk_set_id = cs.chunk_set_id
           AND e.space_fingerprint = %(fingerprint)s) AS vectors
FROM aft.chunk_sets cs
JOIN aft.document_editions d ON d.edition_id = cs.edition_id
LEFT JOIN aft.embedding_spaces es ON es.fingerprint = %(fingerprint)s
WHERE cs.chunk_set_id = %(chunk_set_id)s
"""

SEARCH_SQL = """
SELECT c.chunk_id, c.ordinal, c.section_id, c.text, c.text_sha256,
       c.pages, c.page_labels::text AS page_labels_json,
       c.source_spans::text AS source_spans_json,
       c.chapter_number, c.chapter_title,
       c.heading_path, c.contextual_heading_path,
       c.content_class, c.region, c.drill_group_id, c.heading_only, c.damaged,
       e.embedding OPERATOR(extensions.<=>) %(query_vector)s::extensions.vector
           AS distance
FROM aft.chunk_embeddings e
JOIN aft.chunks c
  ON c.chunk_set_id = e.chunk_set_id AND c.chunk_id = e.chunk_id
WHERE e.chunk_set_id = %(chunk_set_id)s
  AND e.space_fingerprint = %(fingerprint)s
  AND c.eligible
  AND (%(chapter)s::integer IS NULL OR c.chapter_number = %(chapter)s::integer)
  AND (%(content_class)s::text IS NULL OR c.content_class = %(content_class)s::text)
ORDER BY distance ASC, c.ordinal ASC
LIMIT %(top_k)s
"""
"""Exact (sequential) cosine-distance search. Ties keep document order
(``ordinal``), as AFT-010's stable sort did. Filters are SQL predicates only:
the query vector is the same with or without them. JSONB columns are read as
text and parsed here, so a connection's custom JSONB loader cannot change
them."""


def space_sha256(space: Mapping[str, Any]) -> str:
    """The fingerprint of a stored space, hashed as ``EmbeddingSpace`` does."""
    canonical = json.dumps(
        space, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@contextmanager
def read_only_transaction(conn: psycopg.Connection) -> Iterator[psycopg.Cursor]:
    """A ``REPEATABLE READ, READ ONLY`` transaction with a statement timeout.

    Both settings are transaction-scoped, so the connection is unchanged
    afterwards. Retrieval runs every statement with ``prepare=False``: psycopg
    would otherwise prepare a statement after ``prepare_threshold`` uses and
    leave it in the caller's session. Yields a plain ``psycopg.Cursor`` with ``dict_row``: the
    connection's own ``row_factory`` and ``cursor_factory`` are not used or
    changed, so a caller's ``ClientCursor`` cannot turn server-side parameter
    binding into client-side quoting.
    """
    with conn.transaction(), psycopg.Cursor(conn, row_factory=dict_row) as cur:
        cur.execute(_BEGIN, prepare=False)
        cur.execute(_TIMEOUT, prepare=False)
        yield cur


def _check_schema(cur: psycopg.Cursor) -> None:
    """Every known migration applied, unchanged (as ``check_schema`` checks)."""
    cur.execute(
        "SELECT to_regclass('aft.schema_migrations') IS NOT NULL AS present",
        prepare=False,
    )
    if not cur.fetchone()["present"]:
        raise RetrievalError("the vector store schema is not installed")
    cur.execute(_SCHEMA_SQL, prepare=False)
    applied = {row["version"]: row["sha256"] for row in cur.fetchall()}
    try:
        _check_recorded(applied)
    except MigrationError as error:
        raise RetrievalError(str(error)) from None
    missing = [version for version, _, _ in MIGRATIONS if version not in applied]
    if missing:
        raise RetrievalError(
            f"the vector store schema is not current (missing migrations {missing})"
        )


def _check_collection(
    row: Mapping[str, Any] | None, request: RetrievalRequest, fingerprint: str
) -> RetrievalCollection:
    if row is None:
        raise CollectionNotFoundError(
            f"chunk set {request.chunk_set_id} does not exist"
        )
    if row["space_json"] is None:
        raise IncompatibleEmbeddingSpaceError(
            f"embedding space {fingerprint} is not stored in the database"
        )
    stored = row["stored_fingerprint"].strip()
    if not (space_sha256(json.loads(row["space_json"])) == stored == fingerprint):
        raise IncompatibleEmbeddingSpaceError(
            f"the stored embedding space {stored} does not hash to its fingerprint "
            "or does not match the query embedding service"
        )
    if row["vectors"] == 0:
        raise CollectionNotFoundError(
            f"chunk set {request.chunk_set_id} has no vectors in embedding space "
            f"{fingerprint}"
        )
    if row["vectors"] != row["eligible_chunks"]:
        raise IncompleteCollectionError(
            f"chunk set {request.chunk_set_id} has {row['vectors']} vectors in this "
            f"space for {row['eligible_chunks']} eligible chunks"
        )
    return RetrievalCollection(
        chunk_set_id=row["chunk_set_id"],
        edition_id=row["edition_id"],
        document_id=row["document_id"],
        publication_number=row["publication_number"],
        title=row["title"],
        publication_date=row["publication_date"],
        verification=row["verification"],
        pdf_fingerprint_verified=row["pdf_fingerprint_verified"],
        space_fingerprint=stored,
        model_id=row["model_id"],
        eligible_chunks=row["eligible_chunks"],
    )


def _result(
    rank: int, row: Mapping[str, Any], collection: RetrievalCollection
) -> RetrievedChunk:
    distance = float(row["distance"])
    chapter = (
        None
        if row["chapter_number"] is None
        else ChapterRef(number=row["chapter_number"], title=row["chapter_title"])
    )
    return RetrievedChunk(
        rank=rank,
        chunk_id=row["chunk_id"],
        chunk_set_id=collection.chunk_set_id,
        ordinal=row["ordinal"],
        document_id=collection.document_id,
        edition_id=collection.edition_id,
        section_id=row["section_id"],
        text=row["text"],
        text_sha256=row["text_sha256"],
        distance=distance,
        similarity=1.0 - distance,
        chapter=chapter,
        heading_path=tuple(row["heading_path"]),
        contextual_heading_path=tuple(row["contextual_heading_path"]),
        pages=tuple(row["pages"]),
        page_labels=tuple(
            PageLabel(page_number=p["page_number"], label=p["label"])
            for p in json.loads(row["page_labels_json"])
        ),
        source_spans=tuple(
            ChunkSpan(page_number=s["page_number"], start=s["start"], end=s["end"])
            for s in json.loads(row["source_spans_json"])
        ),
        content_class=row["content_class"],
        region=row["region"],
        drill_group_id=row["drill_group_id"],
        heading_only=row["heading_only"],
        damaged=row["damaged"],
        space_fingerprint=collection.space_fingerprint,
    )


def search_parameters(request: RetrievalRequest, query_vector: str) -> dict[str, Any]:
    return {
        "query_vector": query_vector,
        "chunk_set_id": request.chunk_set_id,
        "fingerprint": request.space_fingerprint,
        "chapter": request.chapter,
        "content_class": request.content_class,
        "top_k": request.top_k,
    }


def _ms(seconds: float) -> float:
    return seconds * 1000.0


def _require_idle(conn: psycopg.Connection) -> None:
    if conn.closed or conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
        raise RetrievalError(
            "the connection must be open and idle (no transaction in progress)"
        )


def semantic_rows(
    cur: psycopg.Cursor,
    request: RetrievalRequest,
    query_vector: str,
    service_fingerprint: str,
) -> tuple[RetrievalCollection, list[dict[str, Any]]]:
    """Schema, collection and space checks, then the exact search, inside the
    caller's read-only transaction (AFT-016 reuses it for hybrid search)."""
    _check_schema(cur)
    cur.execute(
        COLLECTION_SQL,
        {
            "chunk_set_id": request.chunk_set_id,
            "fingerprint": request.space_fingerprint,
        },
        prepare=False,
    )
    collection = _check_collection(cur.fetchone(), request, service_fingerprint)
    # Never server-side prepared (as every statement here): a prepared
    # search can switch to a generic plan, which cannot drop the
    # "IS NULL OR" filters and was measured at 12-70 ms (nested loop)
    # instead of about 3 ms (hash join) on a reused connection.
    # Values stay bound parameters.
    cur.execute(SEARCH_SQL, search_parameters(request, query_vector), prepare=False)
    return collection, cur.fetchall()


class SemanticRetriever:
    """Exact cosine-distance retrieval with one reused embedding service.

    ``connect`` opens a new connection when :meth:`search` is not given one
    (default: :func:`backend.database.connect`, configured by the PG*
    variables). No pool: one connection per search, as measured in the
    README; pooling is deferred until concurrency requires it.
    """

    def __init__(
        self,
        service: EmbeddingService,
        *,
        connect: Callable[[], psycopg.Connection] = default_connect,
    ) -> None:
        self._service = service
        self._connect = connect

    @property
    def service(self) -> EmbeddingService:
        return self._service

    def search(
        self, request: RetrievalRequest, *, conn: psycopg.Connection | None = None
    ) -> RetrievalResponse:
        """Return the ``top_k`` nearest eligible chunks of the collection.

        ``conn``, if given, must be open and idle (autocommit or not); it is
        used for one read-only transaction and left open, idle and unchanged.

        Raises:
            IncompatibleEmbeddingSpaceError: The request's space is not the
                service's, or the stored space does not match it.
            CollectionNotFoundError, IncompleteCollectionError: See their docs.
            EmbeddingInputError (InputTooLongError): The query exceeds the
                token budget (it is never truncated).
            RetrievalDatabaseError: A sanitized database error.
            RetrievalError: A caller connection that is not idle; an outdated
                schema.
            DatabaseConfigError, DatabaseConnectionError: From ``connect``
                (already sanitized).
        """
        if not isinstance(request, RetrievalRequest):
            raise TypeError("request must be a RetrievalRequest")
        started = time.perf_counter()
        fingerprint = self._service.fingerprint
        if request.space_fingerprint != fingerprint:
            raise IncompatibleEmbeddingSpaceError(
                f"the query embedding service's space is {fingerprint}, not the "
                f"requested {request.space_fingerprint}; vectors from different "
                "spaces are not comparable, even with equal dimensions"
            )
        if conn is not None:
            _require_idle(conn)

        t = time.perf_counter()
        query_vector = _vector_literal(self._service.embed_query(request.query))
        encoding_ms = _ms(time.perf_counter() - t)

        connection_ms: float | None = None
        if conn is None:
            # The whole lifetime of an owned connection is inside the boundary:
            # opening it, the transaction, and the commit and close on exit.
            with _sanitized(RetrievalDatabaseError):
                t = time.perf_counter()
                owned = self._connect()
                connection_ms = _ms(time.perf_counter() - t)
                with owned:
                    collection, rows, database_ms = self._run(
                        owned, request, query_vector
                    )
        else:
            collection, rows, database_ms = self._run(conn, request, query_vector)

        results = tuple(
            _result(rank, row, collection) for rank, row in enumerate(rows, start=1)
        )
        timings = RetrievalTimings(
            encoding_ms=encoding_ms,
            connection_ms=connection_ms,
            database_ms=database_ms,
            total_ms=_ms(time.perf_counter() - started),
        )
        logger.info(
            "Retrieved %d of top %d from chunk set %d (space %s, chapter=%s, "
            "class=%s) in %.1f ms (encode %.1f, connect %s, database %.1f)",
            len(results),
            request.top_k,
            request.chunk_set_id,
            fingerprint[:12],
            request.chapter,
            request.content_class,
            timings.total_ms,
            encoding_ms,
            "-" if connection_ms is None else f"{connection_ms:.1f}",
            database_ms,
        )
        return RetrievalResponse(
            collection=collection, results=results, timings=timings
        )

    def _run(
        self, conn: psycopg.Connection, request: RetrievalRequest, query_vector: str
    ) -> tuple[RetrievalCollection, list[dict[str, Any]], float]:
        t = time.perf_counter()
        with _sanitized(RetrievalDatabaseError), read_only_transaction(conn) as cur:
            collection, rows = semantic_rows(
                cur, request, query_vector, self._service.fingerprint
            )
        return collection, rows, _ms(time.perf_counter() - t)
