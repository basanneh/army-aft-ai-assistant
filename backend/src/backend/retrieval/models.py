"""Request, result and error types for semantic retrieval (AFT-014).

No I/O here. A :class:`RetrievalRequest` validates itself on construction,
so an invalid request never reaches the model or the database.

Citation metadata reuses the AFT-009 types (:class:`PageLabel`,
:class:`ChapterRef`, :class:`ChunkSpan`) and is copied from the stored rows
exactly: missing values stay ``None``; nothing is reconstructed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from backend.ingestion.chunking import ChunkSpan
from backend.ingestion.contextual import ChapterRef, PageLabel
from backend.ingestion.schema import CONTENT_CLASSES

DEFAULT_TOP_K = 5
MAX_TOP_K = 100
MAX_CHAPTER = 2**31 - 1  # PostgreSQL integer
_FINGERPRINT = re.compile(r"[0-9a-f]{64}")


class RetrievalError(RuntimeError):
    """Base class for retrieval failures."""


class InvalidRetrievalRequestError(RetrievalError, ValueError):
    """A query or retrieval parameter is invalid."""


class IncompatibleEmbeddingSpaceError(RetrievalError):
    """The query embedding space is not the collection's embedding space."""


class CollectionNotFoundError(RetrievalError):
    """No such chunk set, or it has no vectors in the requested space."""


class IncompleteCollectionError(RetrievalError):
    """The collection's vectors do not cover all of its eligible chunks."""


class LexicalIndexError(RetrievalError):
    """An in-memory lexical index cannot be built from, or no longer matches,
    the stored collection."""


class RetrievalDatabaseError(RetrievalError):
    """A database error, reduced to its class, SQLSTATE and constraint."""


def _is_int(value: Any) -> bool:
    return type(value) is int  # rejects bool, float and int subclasses


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    """One search: a query against one explicitly selected collection.

    A collection is a chunk set *and* a complete embedding-space fingerprint;
    a fingerprint prefix is rejected. A chapter or class that matches nothing
    is a valid search with an empty result.

    Raises:
        InvalidRetrievalRequestError: Any invalid field (named, value not echoed
            for the query).
    """

    query: str
    chunk_set_id: int
    space_fingerprint: str
    top_k: int = DEFAULT_TOP_K
    chapter: int | None = None
    content_class: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.query, str):
            raise InvalidRetrievalRequestError(
                f"query must be str, not {type(self.query).__name__}"
            )
        if not self.query.strip():
            raise InvalidRetrievalRequestError("query is empty or whitespace only")
        if not _is_int(self.chunk_set_id) or self.chunk_set_id < 1:
            raise InvalidRetrievalRequestError(
                f"chunk_set_id must be a positive integer, not {self.chunk_set_id!r}"
            )
        if not isinstance(self.space_fingerprint, str) or not _FINGERPRINT.fullmatch(
            self.space_fingerprint
        ):
            raise InvalidRetrievalRequestError(
                "space_fingerprint must be the complete 64-character lower-case "
                "hex SHA-256 of the embedding space (a prefix is not accepted)"
            )
        if not _is_int(self.top_k) or not 1 <= self.top_k <= MAX_TOP_K:
            raise InvalidRetrievalRequestError(
                f"top_k must be an integer in 1..{MAX_TOP_K}, not {self.top_k!r}"
            )
        if self.chapter is not None and (
            not _is_int(self.chapter) or not 1 <= self.chapter <= MAX_CHAPTER
        ):
            raise InvalidRetrievalRequestError(
                f"chapter must be a positive integer, not {self.chapter!r}"
            )
        if self.content_class is not None and self.content_class not in (
            CONTENT_CLASSES
        ):
            raise InvalidRetrievalRequestError(
                f"content_class must be one of {list(CONTENT_CLASSES)}, "
                f"not {self.content_class!r}"
            )


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """One ranked result with its original text and citation metadata.

    ``similarity`` is ``1 - distance`` (cosine). It measures closeness in the
    embedding space; it is **not** the probability that the chunk answers the
    question. ``text`` is the original chunk text, untrusted document content.
    """

    rank: int
    chunk_id: str
    chunk_set_id: int
    ordinal: int
    document_id: str
    edition_id: str
    section_id: str
    text: str
    text_sha256: str
    distance: float
    similarity: float
    chapter: ChapterRef | None
    heading_path: tuple[str, ...]
    contextual_heading_path: tuple[str, ...]
    pages: tuple[int, ...]
    """Physical PDF page numbers (1-based)."""
    page_labels: tuple[PageLabel, ...]
    """Printed page labels; ``label`` is ``None`` where the page has none."""
    source_spans: tuple[ChunkSpan, ...]
    content_class: str
    region: str
    drill_group_id: str | None
    heading_only: bool
    damaged: bool
    space_fingerprint: str


@dataclass(frozen=True, slots=True)
class RetrievalCollection:
    """The searched collection, as stored.

    ``verification`` is passed through from ingestion: ``chunked-source``
    means the contextual checkpoint was re-derived from its chunked source,
    one level up; it is not verification against the PDF.
    ``pdf_fingerprint_verified`` is the AFT-004 value for the original PDF.
    """

    chunk_set_id: int
    edition_id: str
    document_id: str
    publication_number: str | None
    title: str | None
    publication_date: str | None
    verification: str
    pdf_fingerprint_verified: bool
    space_fingerprint: str
    model_id: str
    eligible_chunks: int


@dataclass(frozen=True, slots=True)
class RetrievalTimings:
    """Wall-clock milliseconds per stage (``perf_counter``)."""

    encoding_ms: float
    connection_ms: float | None
    """``None`` when the caller supplied the connection."""
    database_ms: float
    """Transaction: schema and collection checks, search, fetch."""
    total_ms: float


@dataclass(frozen=True, slots=True)
class RetrievalResponse:
    collection: RetrievalCollection
    results: tuple[RetrievedChunk, ...]
    timings: RetrievalTimings


# --- AFT-016: lexical and hybrid retrieval --------------------------------------

TS_RANK_CD = "ts_rank_cd"
BM25 = "bm25"
"""How a lexical ranking was scored. Two different methods: see
``LexicalRetriever`` and ``Bm25Retriever``."""

MAX_QUERY_CHARS = 1000
"""Lexical and hybrid query limit (the golden dataset's query limit)."""
DEFAULT_CANDIDATE_K = 20
DEFAULT_HYBRID_TOP_K = 10
DEFAULT_RANK_CONSTANT = 60
"""Experimental starting values for hybrid retrieval, not approved production
defaults. The semantic default (``DEFAULT_TOP_K``) is unchanged."""


def _check_query(query: Any) -> None:
    if not isinstance(query, str):
        raise InvalidRetrievalRequestError(
            f"query must be str, not {type(query).__name__}"
        )
    if not query.strip():
        raise InvalidRetrievalRequestError("query is empty or whitespace only")
    if len(query) > MAX_QUERY_CHARS:
        raise InvalidRetrievalRequestError(
            f"query has {len(query)} characters; the limit is {MAX_QUERY_CHARS}"
        )
    if "\x00" in query:
        raise InvalidRetrievalRequestError("query contains a NUL character")


def _check_filters(chunk_set_id: Any, chapter: Any, content_class: Any) -> None:
    if not _is_int(chunk_set_id) or chunk_set_id < 1:
        raise InvalidRetrievalRequestError(
            f"chunk_set_id must be a positive integer, not {chunk_set_id!r}"
        )
    if chapter is not None and (
        not _is_int(chapter) or not 1 <= chapter <= MAX_CHAPTER
    ):
        raise InvalidRetrievalRequestError(
            f"chapter must be a positive integer, not {chapter!r}"
        )
    if content_class is not None and content_class not in CONTENT_CLASSES:
        raise InvalidRetrievalRequestError(
            f"content_class must be one of {list(CONTENT_CLASSES)}, "
            f"not {content_class!r}"
        )


def _check_count(name: str, value: Any) -> None:
    if not _is_int(value) or not 1 <= value <= MAX_TOP_K:
        raise InvalidRetrievalRequestError(
            f"{name} must be an integer in 1..{MAX_TOP_K}, not {value!r}"
        )


@dataclass(frozen=True, slots=True)
class LexicalRequest:
    """One full-text search in one chunk set (no embedding space involved).

    The query is parsed by ``plainto_tsquery('english', ...)``: plain words,
    no operators. A query of stop words only is valid and matches nothing.

    Raises:
        InvalidRetrievalRequestError: Any invalid field (the query is never
            echoed).
    """

    query: str
    chunk_set_id: int
    top_k: int = DEFAULT_TOP_K
    chapter: int | None = None
    content_class: str | None = None

    def __post_init__(self) -> None:
        _check_query(self.query)
        _check_filters(self.chunk_set_id, self.chapter, self.content_class)
        _check_count("top_k", self.top_k)


@dataclass(frozen=True, slots=True)
class HybridRequest:
    """One hybrid search: semantic and lexical candidates fused by RRF.

    ``candidate_k`` candidates are taken from each method, fused, and the top
    ``top_k`` unique chunks returned (``top_k <= candidate_k``). The defaults
    are experimental starting values, not approved production defaults.
    """

    query: str
    chunk_set_id: int
    space_fingerprint: str
    top_k: int = DEFAULT_HYBRID_TOP_K
    candidate_k: int = DEFAULT_CANDIDATE_K
    rank_constant: int = DEFAULT_RANK_CONSTANT
    chapter: int | None = None
    content_class: str | None = None

    def __post_init__(self) -> None:
        _check_query(self.query)
        _check_filters(self.chunk_set_id, self.chapter, self.content_class)
        if not isinstance(self.space_fingerprint, str) or not _FINGERPRINT.fullmatch(
            self.space_fingerprint
        ):
            raise InvalidRetrievalRequestError(
                "space_fingerprint must be the complete 64-character lower-case "
                "hex SHA-256 of the embedding space (a prefix is not accepted)"
            )
        _check_count("top_k", self.top_k)
        _check_count("candidate_k", self.candidate_k)
        if self.top_k > self.candidate_k:
            raise InvalidRetrievalRequestError(
                f"top_k ({self.top_k}) must not exceed candidate_k ({self.candidate_k})"
            )
        if not _is_int(self.rank_constant) or self.rank_constant < 1:
            raise InvalidRetrievalRequestError(
                f"rank_constant must be a positive integer, not {self.rank_constant!r}"
            )


@dataclass(frozen=True, slots=True)
class ChunkSource:
    """A stored chunk's identity, original text and citation metadata.

    Copied from the row as stored (missing values stay ``None``). ``text`` is
    untrusted document content.
    """

    chunk_id: str
    chunk_set_id: int
    ordinal: int
    document_id: str
    edition_id: str
    section_id: str
    text: str
    text_sha256: str
    chapter: ChapterRef | None
    heading_path: tuple[str, ...]
    contextual_heading_path: tuple[str, ...]
    pages: tuple[int, ...]
    page_labels: tuple[PageLabel, ...]
    source_spans: tuple[ChunkSpan, ...]
    content_class: str
    region: str
    drill_group_id: str | None
    heading_only: bool
    damaged: bool


@dataclass(frozen=True, slots=True)
class LexicalChunk:
    """One lexical match.

    What ``lexical_score`` means depends on the response's ``method``.
    ``ts_rank_cd`` is PostgreSQL's cover density of the query against the
    chunk's English ``tsvector``: **not BM25** (no inverse document frequency,
    no length saturation). ``bm25`` is a BM25 score. Either is comparable only
    within one query and method, and is not a probability of relevance.
    """

    rank: int
    lexical_score: float
    source: ChunkSource


@dataclass(frozen=True, slots=True)
class HybridChunk:
    """One fused result, with both original rankings kept for diagnostics.

    ``rrf_score`` is a Reciprocal Rank Fusion score (a sum of
    ``1 / (rank_constant + rank)``): it orders results and is **not** a
    probability or confidence. A method's rank and score are ``None`` when
    the chunk was not among that method's candidates.
    """

    rank: int
    rrf_score: float
    semantic_rank: int | None
    semantic_similarity: float | None
    lexical_rank: int | None
    lexical_score: float | None
    source: ChunkSource


@dataclass(frozen=True, slots=True)
class LexicalCollection:
    """The searched chunk set, as stored (no embedding space is involved)."""

    chunk_set_id: int
    edition_id: str
    document_id: str
    publication_number: str | None
    title: str | None
    publication_date: str | None
    verification: str
    pdf_fingerprint_verified: bool
    eligible_chunks: int


@dataclass(frozen=True, slots=True)
class LexicalResponse:
    collection: LexicalCollection
    results: tuple[LexicalChunk, ...]
    """At most ``top_k``; fewer, or none, when fewer chunks match."""
    timings: RetrievalTimings
    """``encoding_ms`` is 0.0: lexical search encodes nothing."""
    method: str = TS_RANK_CD


@dataclass(frozen=True, slots=True)
class HybridResponse:
    collection: RetrievalCollection
    results: tuple[HybridChunk, ...]
    timings: RetrievalTimings
    semantic_candidates: int
    lexical_candidates: int
    """Candidate counts before fusion (lexical may be fewer, or zero)."""
    lexical_method: str = TS_RANK_CD
