"""Structured citations for grounded RAG answers (AFT-023).

- :mod:`~backend.citations.extraction`: deterministic, bounded extraction of
  canonical ``[Source N]`` references and malformed markers.
- :mod:`~backend.citations.resolution`: :func:`resolve_citations`, which
  resolves references against ``RagResult.sources`` only.
- :mod:`~backend.citations.results`: :class:`CitedRagResult` and the status
  rules.
- :mod:`~backend.citations.models`: references, resolved and unresolved
  citations, malformed markers and errors.

A resolved citation proves source *membership*, not semantic support:
claim-level groundedness and citation support are evaluated in AFT-040.
Citation validation is not prompt-injection protection.
"""

from backend.citations.extraction import MAX_BODY_CHARS, extract_references
from backend.citations.models import (
    CITATION_STATUSES,
    MALFORMED_REASONS,
    MAX_SOURCE_ID,
    MAX_SOURCE_ID_DIGITS,
    AnswerSpan,
    CitationError,
    CitationIntegrityError,
    CitationMappingError,
    CitationStatus,
    ExtractedReferences,
    MalformedReason,
    MalformedReference,
    ResolvedCitation,
    SourceReference,
    UnresolvedReference,
)
from backend.citations.resolution import index_sources, resolve_citations
from backend.citations.results import CitedRagResult, citation_status

__all__ = [
    "CITATION_STATUSES",
    "MALFORMED_REASONS",
    "MAX_BODY_CHARS",
    "MAX_SOURCE_ID",
    "MAX_SOURCE_ID_DIGITS",
    "AnswerSpan",
    "CitationError",
    "CitationIntegrityError",
    "CitationMappingError",
    "CitationStatus",
    "CitedRagResult",
    "ExtractedReferences",
    "MalformedReason",
    "MalformedReference",
    "ResolvedCitation",
    "SourceReference",
    "UnresolvedReference",
    "citation_status",
    "extract_references",
    "index_sources",
    "resolve_citations",
]
