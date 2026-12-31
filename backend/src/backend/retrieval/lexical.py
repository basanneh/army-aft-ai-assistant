"""Lexical retrieval with PostgreSQL full-text search (AFT-016).

Searches the **original chunk text** through ``aft.chunks.search_vector``,
the stored ``to_tsvector('english', text)`` added by migration 2 (GIN
indexed). The query is parsed with ``plainto_tsquery('english', ...)``,
matched with ``@@`` and ranked with ``ts_rank_cd`` (cover density). The
English configuration is named explicitly, never taken from the session.

``ts_rank_cd`` is not BM25: it weighs how many query terms occur and how
close together, with no inverse document frequency and no length
saturation. Scores are comparable only within one query. For BM25 see
:mod:`backend.retrieval.bm25`.

Guarantees shared with AFT-014 (same helpers): one ``REPEATABLE READ, READ
ONLY`` transaction with a statement timeout; the schema must be current;
the chunk set must exist; only its ``eligible`` chunks are searched; chapter
and content-class filters are SQL predicates; constant SQL with bound
parameters, never server-side prepared; sanitized database errors; a
caller's connection must be idle and is left unchanged.

Fewer than ``top_k`` matches, or none (including a query of stop words
only), is a valid result, not an error. Logs hold ids, counts and timings,
never query or document text. Retrieved text is untrusted content.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

import psycopg

from backend.database import connect as default_connect
from backend.ingestion.chunking import ChunkSpan
from backend.ingestion.contextual import ChapterRef, PageLabel
from backend.retrieval.models import (
    TS_RANK_CD,
    ChunkSource,
    CollectionNotFoundError,
    LexicalChunk,
    LexicalCollection,
    LexicalRequest,
    LexicalResponse,
    RetrievalDatabaseError,
    RetrievalTimings,
)
from backend.retrieval.semantic import (
    _check_schema,
    _ms,
    _require_idle,
    read_only_transaction,
)
from backend.vector_store.ingest import _sanitized

logger = logging.getLogger(__name__)

LEXICAL_COLLECTION_SQL = """
SELECT cs.chunk_set_id, cs.edition_id, cs.verification,
       d.document_id, d.publication_number, d.title, d.publication_date,
       d.pdf_fingerprint_verified,
       (SELECT count(*) FROM aft.chunks c
         WHERE c.chunk_set_id = cs.chunk_set_id AND c.eligible) AS eligible_chunks
FROM aft.chunk_sets cs
JOIN aft.document_editions d ON d.edition_id = cs.edition_id
WHERE cs.chunk_set_id = %(chunk_set_id)s
"""

LEXICAL_SEARCH_SQL = """
WITH q AS (SELECT plainto_tsquery('english'::regconfig, %(query)s) AS tsq)
SELECT c.chunk_id, c.ordinal, c.section_id, c.text, c.text_sha256,
       c.pages, c.page_labels::text AS page_labels_json,
       c.source_spans::text AS source_spans_json,
       c.chapter_number, c.chapter_title,
       c.heading_path, c.contextual_heading_path,
       c.content_class, c.region, c.drill_group_id, c.heading_only, c.damaged,
       ts_rank_cd(c.search_vector, q.tsq) AS lexical_score
FROM aft.chunks c
CROSS JOIN q
WHERE c.chunk_set_id = %(chunk_set_id)s
  AND c.eligible
  AND (%(chapter)s::integer IS NULL OR c.chapter_number = %(chapter)s::integer)
  AND (%(content_class)s::text IS NULL OR c.content_class = %(content_class)s::text)
  AND c.search_vector @@ q.tsq
ORDER BY lexical_score DESC, c.ordinal ASC
LIMIT %(top_k)s
"""
"""Ties keep document order (``ordinal`` is unique within a chunk set)."""


def lexical_parameters(request: LexicalRequest) -> dict[str, Any]:
    return {
        "query": request.query,
        "chunk_set_id": request.chunk_set_id,
        "chapter": request.chapter,
        "content_class": request.content_class,
        "top_k": request.top_k,
    }


def chunk_source(
    row: Mapping[str, Any], *, chunk_set_id: int, document_id: str, edition_id: str
) -> ChunkSource:
    """A stored row's identity, text and citation metadata, copied as stored."""
    chapter = (
        None
        if row["chapter_number"] is None
        else ChapterRef(number=row["chapter_number"], title=row["chapter_title"])
    )
    return ChunkSource(
        chunk_id=row["chunk_id"],
        chunk_set_id=chunk_set_id,
        ordinal=row["ordinal"],
        document_id=document_id,
        edition_id=edition_id,
        section_id=row["section_id"],
        text=row["text"],
        text_sha256=row["text_sha256"],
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
    )


def _check_lexical_collection(
    row: Mapping[str, Any] | None, chunk_set_id: int
) -> LexicalCollection:
    if row is None:
        raise CollectionNotFoundError(f"chunk set {chunk_set_id} does not exist")
    if row["eligible_chunks"] == 0:
        raise CollectionNotFoundError(
            f"chunk set {chunk_set_id} has no eligible chunks"
        )
    return LexicalCollection(
        chunk_set_id=row["chunk_set_id"],
        edition_id=row["edition_id"],
        document_id=row["document_id"],
        publication_number=row["publication_number"],
        title=row["title"],
        publication_date=row["publication_date"],
        verification=row["verification"],
        pdf_fingerprint_verified=row["pdf_fingerprint_verified"],
        eligible_chunks=row["eligible_chunks"],
    )


def search_rows(cur: psycopg.Cursor, request: LexicalRequest) -> list[dict[str, Any]]:
    """Run the full-text search inside the caller's (read-only) transaction."""
    cur.execute(LEXICAL_SEARCH_SQL, lexical_parameters(request), prepare=False)
    return cur.fetchall()


class LexicalRetriever:
    """Full-text retrieval over one chunk set; no model is needed.

    ``connect`` opens a connection when :meth:`search` is not given one.
    """

    method = TS_RANK_CD

    def __init__(
        self, *, connect: Callable[[], psycopg.Connection] = default_connect
    ) -> None:
        self._connect = connect

    def search(
        self, request: LexicalRequest, *, conn: psycopg.Connection | None = None
    ) -> LexicalResponse:
        """Return up to ``top_k`` matching eligible chunks, best first.

        Raises:
            CollectionNotFoundError: No such chunk set, or no eligible chunks.
            RetrievalDatabaseError: A sanitized database error.
            RetrievalError: A caller connection that is not idle; an outdated
                schema.
            DatabaseConfigError, DatabaseConnectionError: From ``connect``.
        """
        if not isinstance(request, LexicalRequest):
            raise TypeError("request must be a LexicalRequest")
        started = time.perf_counter()
        if conn is not None:
            _require_idle(conn)
        connection_ms: float | None = None
        if conn is None:
            with _sanitized(RetrievalDatabaseError):
                t = time.perf_counter()
                owned = self._connect()
                connection_ms = _ms(time.perf_counter() - t)
                with owned:
                    collection, rows, database_ms = self._run(owned, request)
        else:
            collection, rows, database_ms = self._run(conn, request)

        results = tuple(
            LexicalChunk(
                rank=rank,
                lexical_score=float(row["lexical_score"]),
                source=chunk_source(
                    row,
                    chunk_set_id=collection.chunk_set_id,
                    document_id=collection.document_id,
                    edition_id=collection.edition_id,
                ),
            )
            for rank, row in enumerate(rows, start=1)
        )
        timings = RetrievalTimings(
            encoding_ms=0.0,
            connection_ms=connection_ms,
            database_ms=database_ms,
            total_ms=_ms(time.perf_counter() - started),
        )
        logger.info(
            "Lexical (%s): %d of top %d from chunk set %d (chapter=%s, class=%s) in "
            "%.1f ms (database %.1f)",
            self.method,
            len(results),
            request.top_k,
            request.chunk_set_id,
            request.chapter,
            request.content_class,
            timings.total_ms,
            database_ms,
        )
        return LexicalResponse(
            collection=collection,
            results=results,
            timings=timings,
            method=self.method,
        )

    def rows(
        self, cur: psycopg.Cursor, request: LexicalRequest
    ) -> list[dict[str, Any]]:
        """The ranked rows, inside the caller's read-only transaction."""
        return search_rows(cur, request)

    def _run(
        self, conn: psycopg.Connection, request: LexicalRequest
    ) -> tuple[LexicalCollection, list[dict[str, Any]], float]:
        t = time.perf_counter()
        with _sanitized(RetrievalDatabaseError), read_only_transaction(conn) as cur:
            _check_schema(cur)
            cur.execute(
                LEXICAL_COLLECTION_SQL,
                {"chunk_set_id": request.chunk_set_id},
                prepare=False,
            )
            collection = _check_lexical_collection(cur.fetchone(), request.chunk_set_id)
            rows = self.rows(cur, request)
        return collection, rows, _ms(time.perf_counter() - t)
