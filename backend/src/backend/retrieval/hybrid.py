"""Hybrid retrieval: semantic and lexical candidates fused by RRF (AFT-016).

Order of work for :meth:`HybridRetriever.search`:

1. The request validated itself on construction.
2. The requested embedding space must be the semantic service's.
3. The query is encoded **once** (``embed_query``); lexical search needs no
   encoding.
4. One ``REPEATABLE READ, READ ONLY`` transaction, so both methods see the
   same snapshot: the AFT-014 schema, collection, space and coverage checks;
   the exact semantic search; the lexical search. Both take
   ``candidate_k`` candidates with the same chunk set, chapter and
   content-class predicates.
5. :func:`~backend.retrieval.fusion.reciprocal_rank_fusion` over the two
   rankings, keyed by ``(chunk_set_id, chunk_id)``; the top ``top_k`` unique
   chunks are returned with both original ranks and scores.

The lexical method is the injected retriever's: PostgreSQL ``ts_rank_cd``
(:class:`LexicalRetriever`, the original experiment) or BM25
(:class:`~backend.retrieval.bm25.Bm25Retriever`, the API's hybrid mode).

A valid empty lexical ranking is a normal input to fusion (the result is
then the semantic order). Any failure in either method raises: there is no
silent fallback to one method. ``candidate_k``, ``top_k`` and
``rank_constant`` defaults are experimental, not approved production
defaults; semantic retrieval keeps its own defaults unchanged.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import psycopg

from backend.database import connect as default_connect
from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.lexical import LexicalRetriever, chunk_source
from backend.retrieval.models import (
    HybridChunk,
    HybridRequest,
    HybridResponse,
    IncompatibleEmbeddingSpaceError,
    LexicalRequest,
    RetrievalCollection,
    RetrievalDatabaseError,
    RetrievalRequest,
    RetrievalTimings,
)
from backend.retrieval.semantic import (
    SemanticRetriever,
    _ms,
    _require_idle,
    read_only_transaction,
    semantic_rows,
)
from backend.vector_store.ingest import _sanitized, _vector_literal

logger = logging.getLogger(__name__)

SEMANTIC = "semantic"
LEXICAL = "lexical"


def method_requests(request: HybridRequest) -> tuple[RetrievalRequest, LexicalRequest]:
    """The per-method candidate requests: identical collection and filters."""
    filters: dict[str, Any] = {
        "query": request.query,
        "chunk_set_id": request.chunk_set_id,
        "top_k": request.candidate_k,
        "chapter": request.chapter,
        "content_class": request.content_class,
    }
    return (
        RetrievalRequest(space_fingerprint=request.space_fingerprint, **filters),
        LexicalRequest(**filters),
    )


class HybridRetriever:
    """Semantic + lexical retrieval fused by RRF, in one database snapshot.

    Reuses the semantic retriever's loaded embedding service and the lexical
    retriever's search. Not thread-safe (the embedding service is not).
    """

    def __init__(
        self,
        semantic: SemanticRetriever,
        lexical: LexicalRetriever,
        *,
        connect: Callable[[], psycopg.Connection] = default_connect,
    ) -> None:
        self._semantic = semantic
        self._lexical = lexical
        self._connect = connect

    @property
    def service(self):
        return self._semantic.service

    def search(
        self, request: HybridRequest, *, conn: psycopg.Connection | None = None
    ) -> HybridResponse:
        """Return at most ``top_k`` fused unique chunks.

        Raises: as :meth:`SemanticRetriever.search` (space, collection,
        coverage, input length, sanitized database errors, a busy caller
        connection); any lexical failure too.
        """
        if not isinstance(request, HybridRequest):
            raise TypeError("request must be a HybridRequest")
        started = time.perf_counter()
        service = self._semantic.service
        fingerprint = service.fingerprint
        if request.space_fingerprint != fingerprint:
            raise IncompatibleEmbeddingSpaceError(
                f"the query embedding service's space is {fingerprint}, not the "
                f"requested {request.space_fingerprint}; vectors from different "
                "spaces are not comparable, even with equal dimensions"
            )
        if conn is not None:
            _require_idle(conn)
        semantic_request, lexical_request = method_requests(request)

        t = time.perf_counter()
        query_vector = _vector_literal(service.embed_query(request.query))
        encoding_ms = _ms(time.perf_counter() - t)

        connection_ms: float | None = None
        if conn is None:
            with _sanitized(RetrievalDatabaseError):
                t = time.perf_counter()
                owned = self._connect()
                connection_ms = _ms(time.perf_counter() - t)
                with owned:
                    collection, semantic, lexical, database_ms = self._run(
                        owned, semantic_request, lexical_request, query_vector
                    )
        else:
            collection, semantic, lexical, database_ms = self._run(
                conn, semantic_request, lexical_request, query_vector
            )

        results = fuse(collection, semantic, lexical, request)
        timings = RetrievalTimings(
            encoding_ms=encoding_ms,
            connection_ms=connection_ms,
            database_ms=database_ms,
            total_ms=_ms(time.perf_counter() - started),
        )
        logger.info(
            "Hybrid: %d of top %d from chunk set %d (space %s, candidates %d "
            "semantic / %d %s, k=%d) in %.1f ms (encode %.1f, database %.1f)",
            len(results),
            request.top_k,
            request.chunk_set_id,
            fingerprint[:12],
            len(semantic),
            len(lexical),
            self._lexical.method,
            request.rank_constant,
            timings.total_ms,
            encoding_ms,
            database_ms,
        )
        return HybridResponse(
            collection=collection,
            results=results,
            timings=timings,
            semantic_candidates=len(semantic),
            lexical_candidates=len(lexical),
            lexical_method=self._lexical.method,
        )

    def _run(
        self,
        conn: psycopg.Connection,
        semantic_request: RetrievalRequest,
        lexical_request: LexicalRequest,
        query_vector: str,
    ) -> tuple[RetrievalCollection, list[dict[str, Any]], list[dict[str, Any]], float]:
        t = time.perf_counter()
        with _sanitized(RetrievalDatabaseError), read_only_transaction(conn) as cur:
            collection, semantic = semantic_rows(
                cur, semantic_request, query_vector, self._semantic.service.fingerprint
            )
            lexical = self._lexical.rows(cur, lexical_request)
        return collection, semantic, lexical, _ms(time.perf_counter() - t)


def fuse(
    collection: RetrievalCollection,
    semantic: list[dict[str, Any]],
    lexical: list[dict[str, Any]],
    request: HybridRequest,
) -> tuple[HybridChunk, ...]:
    """RRF over both candidate lists; rows from one snapshot, so a chunk in
    both lists is the same stored row (its semantic row is used)."""
    set_id = collection.chunk_set_id
    rows: dict[tuple[int, str], dict[str, Any]] = {}
    for row in (*lexical, *semantic):  # semantic row wins for shared chunks
        rows[(set_id, row["chunk_id"])] = row
    semantic_by_key = {(set_id, r["chunk_id"]): r for r in semantic}
    lexical_by_key = {(set_id, r["chunk_id"]): r for r in lexical}
    fused = reciprocal_rank_fusion(
        {
            SEMANTIC: [(set_id, r["chunk_id"]) for r in semantic],
            LEXICAL: [(set_id, r["chunk_id"]) for r in lexical],
        },
        rank_constant=request.rank_constant,
    )
    results = []
    for rank, item in enumerate(fused[: request.top_k], start=1):
        s = semantic_by_key.get(item.key)
        x = lexical_by_key.get(item.key)
        results.append(
            HybridChunk(
                rank=rank,
                rrf_score=item.score,
                semantic_rank=item.ranks[SEMANTIC],
                semantic_similarity=None if s is None else 1.0 - float(s["distance"]),
                lexical_rank=item.ranks[LEXICAL],
                lexical_score=None if x is None else float(x["lexical_score"]),
                source=chunk_source(
                    rows[item.key],
                    chunk_set_id=set_id,
                    document_id=collection.document_id,
                    edition_id=collection.edition_id,
                ),
            )
        )
    return tuple(results)
