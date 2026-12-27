"""Context assembly models and errors (AFT-021).

Records reuse the existing retrieval and ingestion types: chunk provenance is
the stored :class:`~backend.retrieval.models.ChunkSource`, publication
metadata is the stored :class:`~backend.retrieval.models.RetrievalCollection`,
and the complete original result (with its score and score meaning) is kept
unchanged. Nothing here is written back to the database.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.ingestion.chunking import ChunkSpan
from backend.ingestion.contextual import ChapterRef, PageLabel
from backend.retrieval.models import (
    ChunkSource,
    HybridChunk,
    RetrievalCollection,
    RetrievedChunk,
)


class ContextAssemblyError(Exception):
    """Base class for context assembly failures. Messages carry positions and
    counts only: never chunk text, metadata values or questions."""


class InvalidContextBudgetError(ContextAssemblyError, ValueError):
    """``max_chars`` is not a strictly positive integer."""


class InvalidRetrievalInputError(ContextAssemblyError):
    """The retrieval response or one of its results is malformed."""


class SourceMetadataMismatchError(ContextAssemblyError):
    """A result belongs to a different chunk set, document or edition than
    the response's collection."""


class ConflictingDuplicateError(ContextAssemblyError):
    """The same chunk identity appears twice with different text or
    provenance."""


@dataclass(frozen=True, slots=True)
class ContextSource:
    """One included chunk and its complete provenance.

    ``source_id`` is the label in the formatted context (``[Source 1]``...),
    assigned 1..n after deduplication and budgeting. ``rank`` is the original
    retrieval rank, unchanged; the two differ when duplicates were removed.

    ``chunk``, ``collection`` and ``result`` are the original records: this
    mapping, not the rendered string, is authoritative for citations.
    """

    source_id: int
    rank: int
    chunk: ChunkSource
    collection: RetrievalCollection
    """Stored publication metadata. ``verification`` and
    ``pdf_fingerprint_verified`` are passed through as recorded; they make no
    stronger provenance claim than the ingestion records do."""
    result: RetrievedChunk | HybridChunk
    """The original result: cosine ``similarity``/``distance`` for semantic
    retrieval, ``rrf_score`` and per-method ranks for hybrid retrieval."""

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def chunk_set_id(self) -> int:
        return self.chunk.chunk_set_id

    @property
    def document_id(self) -> str:
        return self.chunk.document_id

    @property
    def edition_id(self) -> str:
        return self.chunk.edition_id

    @property
    def text(self) -> str:
        return self.chunk.text

    @property
    def chapter(self) -> ChapterRef | None:
        return self.chunk.chapter

    @property
    def pages(self) -> tuple[int, ...]:
        return self.chunk.pages

    @property
    def page_labels(self) -> tuple[PageLabel, ...]:
        return self.chunk.page_labels

    @property
    def source_spans(self) -> tuple[ChunkSpan, ...]:
        return self.chunk.source_spans

    @property
    def publication_number(self) -> str | None:
        return self.collection.publication_number

    @property
    def publication_title(self) -> str | None:
        return self.collection.title


@dataclass(frozen=True, slots=True)
class AssembledContext:
    """Formatted, budgeted evidence and its source mapping.

    Invariants (checked on construction):
    ``input_chunks == unique_chunks + duplicates_removed``,
    ``unique_chunks == included_chunks + excluded_chunks``,
    ``included_chunks == len(sources)``, ``context_chars == len(context)``
    and ``context_chars <= max_chars``.
    """

    context: str
    sources: tuple[ContextSource, ...]
    collection: RetrievalCollection
    input_chunks: int
    unique_chunks: int
    duplicates_removed: int
    included_chunks: int
    excluded_chunks: int
    context_chars: int
    max_chars: int

    def __post_init__(self) -> None:
        if not (
            self.input_chunks == self.unique_chunks + self.duplicates_removed
            and self.unique_chunks == self.included_chunks + self.excluded_chunks
            and self.included_chunks == len(self.sources)
            and self.context_chars == len(self.context)
            and self.context_chars <= self.max_chars
            and [s.source_id for s in self.sources]
            == list(range(1, len(self.sources) + 1))
            and (self.context == "") == (not self.sources)
        ):
            raise ContextAssemblyError("assembled context accounting is inconsistent")

    @property
    def is_empty(self) -> bool:
        """No evidence fits (or none was retrieved). AFT-022 decides what to do."""
        return not self.sources
