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
