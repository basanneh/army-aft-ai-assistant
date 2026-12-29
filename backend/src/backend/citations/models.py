"""Citation reference and resolution models (AFT-023).

Every type is immutable and checks its own invariants when created. A
resolved citation holds the original AFT-021 :class:`ContextSource` object:
provenance (chunk, publication, pages, spans, verification) is read from it,
never copied or rebuilt.

Resolution proves *membership*: the cited label named a source that was in
the context supplied to the model. It does not prove that the source supports
the statement it is attached to (claim-level evaluation is AFT-040).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

from backend.context import ContextSource
from backend.ingestion.chunking import ChunkSpan
from backend.ingestion.contextual import ChapterRef, PageLabel
from backend.retrieval import RetrievalCollection

CitationStatus = Literal[
    "resolved",
    "invalid_references",
    "missing_references",
    "not_applicable",
]
"""Outcome of citation resolution for one RAG result.

- ``resolved``: the generated answer has at least one well-formed reference,
  every one names a supplied source, and nothing is malformed.
- ``invalid_references``: at least one reference names a source that was not
  supplied, or at least one citation-like marker is malformed.
- ``missing_references``: a generated answer contains no citation at all.
  This is not proof of a hallucination, and it is also what a model-written
  abstention produces.
- ``not_applicable``: there is no completed generated answer (RAG status
  ``insufficient_evidence``, ``context_budget_exhausted``, ``incomplete`` or
  ``empty_output``); nothing was extracted.
"""

CITATION_STATUSES: tuple[CitationStatus, ...] = (
    "resolved",
    "invalid_references",
    "missing_references",
    "not_applicable",
)

MalformedReason = Literal[
    "zero",
    "negative",
    "leading_zero",
    "oversized",
    "non_numeric",
    "unterminated",
    "bad_format",
    "link",
]
"""Why a citation-like marker is not a canonical ``[Source N]`` reference.
These fixed codes, never the marker text, are what logs and errors report."""

MALFORMED_REASONS: tuple[MalformedReason, ...] = (
    "zero",
    "negative",
    "leading_zero",
    "oversized",
    "non_numeric",
    "unterminated",
    "bad_format",
    "link",
)

MAX_SOURCE_ID_DIGITS = 6
"""Longest accepted source number. Six digits keep ``int()`` bounded; any
well-formed number that names no supplied source is *unresolved*, whatever
its size within this limit."""

MAX_SOURCE_ID = 10**MAX_SOURCE_ID_DIGITS - 1


class CitationError(Exception):
    """Base class for citation failures. Messages carry counts, positions and
    fixed codes only: never answer text, evidence or questions."""


class CitationMappingError(CitationError):
    """The supplied sources do not form one unambiguous source-ID mapping."""


class CitationIntegrityError(CitationError, ValueError):
    """A citation model's fields contradict each other or the answer."""


def _is_int(value: object) -> bool:
    return type(value) is int


@dataclass(frozen=True, slots=True)
class AnswerSpan:
    """Character offsets ``[start, end)`` of one marker in the answer, so a
    consumer can highlight it without the marker text being stored again."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if not (
            _is_int(self.start) and _is_int(self.end) and 0 <= self.start < self.end
        ):
            raise CitationIntegrityError("span offsets must satisfy 0 <= start < end")


@dataclass(frozen=True, slots=True)
class SourceReference:
    """A well-formed ``[Source N]`` reference and every place it appears.
    ``spans`` are in answer order; the first one is its first appearance."""

    source_id: int
    spans: tuple[AnswerSpan, ...]

    def __post_init__(self) -> None:
        if not (_is_int(self.source_id) and 1 <= self.source_id <= MAX_SOURCE_ID):
            raise CitationIntegrityError(
                f"source_id must be an integer in 1..{MAX_SOURCE_ID}"
            )
        if not (
            isinstance(self.spans, tuple)
            and self.spans
            and all(type(s) is AnswerSpan for s in self.spans)
        ):
            raise CitationIntegrityError("spans must be a non-empty tuple of spans")
        width = len(self.marker)
        if any(s.end - s.start != width for s in self.spans):
            raise CitationIntegrityError("span width does not match the marker")
        if any(a.end > b.start for a, b in pairwise(self.spans)):
            raise CitationIntegrityError("spans must be ordered and disjoint")

    @property
    def marker(self) -> str:
        """The canonical marker, ``[Source N]``."""
        return f"[Source {self.source_id}]"

    @property
    def first(self) -> AnswerSpan:
        return self.spans[0]

    @property
    def occurrences(self) -> int:
        return len(self.spans)


@dataclass(frozen=True, slots=True)
class MalformedReference:
    """A citation-like marker that is not canonical. Only a fixed reason code
    and offsets are kept; slice the answer with ``span`` to show it."""

    reason: MalformedReason
    span: AnswerSpan

    def __post_init__(self) -> None:
        if self.reason not in MALFORMED_REASONS:
            raise CitationIntegrityError("unknown malformed-reference reason")
        if type(self.span) is not AnswerSpan:
            raise CitationIntegrityError("span must be an AnswerSpan")


@dataclass(frozen=True, slots=True)
class ExtractedReferences:
    """Extraction output: unique well-formed references in order of first
    appearance, and every malformed marker in answer order."""

    references: tuple[SourceReference, ...]
    malformed: tuple[MalformedReference, ...]

    def __post_init__(self) -> None:
        if not (
            isinstance(self.references, tuple)
            and all(type(r) is SourceReference for r in self.references)
            and isinstance(self.malformed, tuple)
            and all(type(m) is MalformedReference for m in self.malformed)
        ):
            raise CitationIntegrityError("references and malformed must be tuples")
        ids = [r.source_id for r in self.references]
        if len(set(ids)) != len(ids):
            raise CitationIntegrityError("duplicate source IDs in references")
        firsts = [r.first.start for r in self.references]
        if firsts != sorted(firsts):
            raise CitationIntegrityError("references are not in appearance order")
        starts = [m.span.start for m in self.malformed]
        if starts != sorted(starts):
            raise CitationIntegrityError("malformed markers are not in answer order")
        spans = sorted(
            [s for r in self.references for s in r.spans]
            + [m.span for m in self.malformed],
            key=lambda s: s.start,
        )
        if any(a.end > b.start for a, b in pairwise(spans)):
            raise CitationIntegrityError("marker spans overlap")

    @property
    def source_ids(self) -> tuple[int, ...]:
        return tuple(r.source_id for r in self.references)


@dataclass(frozen=True, slots=True)
class ResolvedCitation:
    """A reference that names a supplied source, with that exact source.

    ``source`` is the identical object from ``RagResult.sources``. The
    properties read provenance from it and never restate it.
    """

    reference: SourceReference
    source: ContextSource

    def __post_init__(self) -> None:
        if type(self.reference) is not SourceReference:
            raise CitationIntegrityError("reference must be a SourceReference")
        if not isinstance(self.source, ContextSource):
            raise CitationIntegrityError("source must be a ContextSource")
        if self.reference.source_id != self.source.source_id:
            raise CitationIntegrityError(
                "reference source ID differs from the context source ID"
            )

    @property
    def source_id(self) -> int:
        """Request-scoped label: meaningful only within this result."""
        return self.source.source_id

    @property
    def rank(self) -> int:
        """Original retrieval rank."""
        return self.source.rank

    @property
    def chunk_id(self) -> str:
        return self.source.chunk_id

    @property
    def chunk_set_id(self) -> int:
        return self.source.chunk_set_id

    @property
    def document_id(self) -> str:
        return self.source.document_id

    @property
    def edition_id(self) -> str:
        return self.source.edition_id

    @property
    def collection(self) -> RetrievalCollection:
        return self.source.collection

    @property
    def publication_number(self) -> str | None:
        return self.source.publication_number

    @property
    def publication_title(self) -> str | None:
        return self.source.publication_title

    @property
    def chapter(self) -> ChapterRef | None:
        return self.source.chapter

    @property
    def pages(self) -> tuple[int, ...]:
        """Physical PDF page numbers."""
        return self.source.pages

    @property
    def page_labels(self) -> tuple[PageLabel, ...]:
        """Printed page labels (for example ``5-9``)."""
        return self.source.page_labels

    @property
    def source_spans(self) -> tuple[ChunkSpan, ...]:
        return self.source.source_spans

    @property
    def verification(self) -> str:
        """Provenance verification as recorded at ingestion, unchanged."""
        return self.source.collection.verification

    @property
    def pdf_fingerprint_verified(self) -> bool:
        return self.source.collection.pdf_fingerprint_verified

    @property
    def spans(self) -> tuple[AnswerSpan, ...]:
        return self.reference.spans

    @property
    def occurrences(self) -> int:
        return self.reference.occurrences


@dataclass(frozen=True, slots=True)
class UnresolvedReference:
    """A well-formed reference whose number names no supplied source.

    It is an *unavailable source reference*: the label was not in the context
    given to the model. That alone does not prove a hallucination.
    """

    reference: SourceReference

    def __post_init__(self) -> None:
        if type(self.reference) is not SourceReference:
            raise CitationIntegrityError("reference must be a SourceReference")

    @property
    def source_id(self) -> int:
        return self.reference.source_id

    @property
    def spans(self) -> tuple[AnswerSpan, ...]:
        return self.reference.spans

    @property
    def occurrences(self) -> int:
        return self.reference.occurrences
