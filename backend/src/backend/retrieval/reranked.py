"""Retrieve, then rerank (AFT-017).

:class:`RerankedRetriever` wraps an existing retriever (AFT-014
:class:`~backend.retrieval.semantic.SemanticRetriever` or AFT-016
:class:`~backend.retrieval.hybrid.HybridRetriever`), calls it unchanged and
reranks its results with a :class:`~backend.retrieval.reranking.Reranker`.
Three settings, each validated:

* **initial retrieval depth**: the base request's own ``top_k`` (for hybrid,
  the number of fused results; ``candidate_k`` per method is unchanged);
* **candidate depth** (``candidate_depth``, default the retrieval depth): the
  first N retrieved results passed to the reranker;
* **final result count** (``top_k``), at most the candidate depth.

The batch size is a property of the reranking service.

The base retriever's SQL, filters, collection checks and embeddings are used
as they are: reranking reads only retrieved rows, never re-embeds or changes
stored data, and cannot add a chunk the retriever did not return. Semantic
retrieval without reranking remains the default everywhere; nothing here
changes it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import psycopg

from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.models import (
    HybridRequest,
    HybridResponse,
    InvalidRetrievalRequestError,
    RetrievalCollection,
    RetrievalRequest,
    RetrievalResponse,
    _check_count,
)
from backend.retrieval.reranking import (
    RerankCandidate,
    RerankedChunk,
    Reranker,
    RerankingError,
    RerankTimings,
)
from backend.retrieval.semantic import SemanticRetriever

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RerankedTimings:
    retrieval_ms: float
    """The base retriever's own total (encoding, connection, database)."""
    encoding_ms: float
    database_ms: float
    rerank: RerankTimings
    total_ms: float

    @property
    def rerank_ms(self) -> float:
        return self.rerank.total_ms


@dataclass(frozen=True, slots=True)
class RerankedResponse:
    collection: RetrievalCollection
    results: tuple[RerankedChunk, ...]
    """At most ``top_k`` unique chunks from the retrieved candidates."""
    retrieval: RetrievalResponse | HybridResponse
    """The complete, unchanged base response (every retrieved candidate)."""
    candidate_depth: int
    candidates: int
    """Candidates actually reranked (fewer than ``candidate_depth`` when the
    retriever returned fewer)."""
    max_pair_tokens: int
    timings: RerankedTimings


class RerankedRetriever:
    """A base retriever followed by a reranker. Not thread-safe."""

    def __init__(
        self, base: SemanticRetriever | HybridRetriever, reranker: Reranker
    ) -> None:
        if not isinstance(base, (SemanticRetriever, HybridRetriever)):
            raise TypeError("base must be a SemanticRetriever or HybridRetriever")
        self._base = base
        self._reranker = reranker

    @property
    def base(self) -> SemanticRetriever | HybridRetriever:
        return self._base

    @property
    def service(self):
        """The base retriever's embedding service."""
        return self._base.service

    def search(
        self,
        request: RetrievalRequest | HybridRequest,
        *,
        top_k: int,
        candidate_depth: int | None = None,
        conn: psycopg.Connection | None = None,
    ) -> RerankedResponse:
        """Retrieve ``request.top_k`` results, rerank the first
        ``candidate_depth`` and return at most ``top_k``.

        Raises:
            TypeError: ``request`` does not match the base retriever.
            InvalidRetrievalRequestError: ``top_k`` or ``candidate_depth``
                invalid, or ``top_k <= candidate_depth <= request.top_k``
                does not hold.
            RetrievalError: As the base retriever; ``RerankingError`` from
                the reranker (including a token-limit rejection). There is no
                fallback to the retrieval order.
        """
        expected = (
            RetrievalRequest
            if isinstance(self._base, SemanticRetriever)
            else HybridRequest
        )
        if type(request) is not expected:
            raise TypeError(f"{type(self._base).__name__} needs a {expected.__name__}")
        depth = request.top_k if candidate_depth is None else candidate_depth
        _check_count("top_k", top_k)
        _check_count("candidate_depth", depth)
        if not top_k <= depth <= request.top_k:
            raise InvalidRetrievalRequestError(
                f"need top_k ({top_k}) <= candidate_depth ({depth}) <= retrieval "
                f"depth ({request.top_k})"
            )
        started = time.perf_counter()
        response = self._base.search(request, conn=conn)
        results = response.results
        to_candidate = (
            RerankCandidate.from_semantic
            if isinstance(response, RetrievalResponse)
            else RerankCandidate.from_hybrid
        )
        candidates = [to_candidate(r) for r in results[:depth]]
        set_id = response.collection.chunk_set_id
        if set_id != request.chunk_set_id or any(
            c.key[0] != set_id for c in candidates
        ):
            raise RerankingError(
                "a retrieved candidate is outside the selected collection"
            )
        reranked = self._reranker.rerank(request.query, candidates, top_k=top_k)
        keys = {c.key for c in candidates}
        out = reranked.results
        if (
            len({r.candidate.key for r in out}) != len(out)
            or any(r.candidate.key not in keys for r in out)
            or len(out) > top_k
        ):
            raise RerankingError(
                "the reranker returned a chunk that was not a candidate"
            )
        timings = RerankedTimings(
            retrieval_ms=response.timings.total_ms,
            encoding_ms=response.timings.encoding_ms,
            database_ms=response.timings.database_ms,
            rerank=reranked.timings,
            total_ms=(time.perf_counter() - started) * 1000,
        )
        logger.info(
            "Reranked retrieval: %d of %d candidates (retrieved %d) from chunk "
            "set %d in %.1f ms (retrieval %.1f, rerank %.1f)",
            len(out),
            len(candidates),
            len(results),
            set_id,
            timings.total_ms,
            timings.retrieval_ms,
            timings.rerank_ms,
        )
        return RerankedResponse(
            collection=response.collection,
            results=out,
            retrieval=response,
            candidate_depth=depth,
            candidates=len(candidates),
            max_pair_tokens=reranked.max_pair_tokens,
            timings=timings,
        )
