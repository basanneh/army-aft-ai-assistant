"""Authoritative citation resolution (AFT-023).

References are resolved only against ``RagResult.sources``: the sources
actually supplied in the context. Chunks excluded by the context budget,
database records, publication details written by the model and markers that
occur inside evidence text are never consulted. There is no database query,
embedding computation or LLM call here.

A resolved citation proves that the cited source was supplied to the model.
It does not prove that the source supports the statement (AFT-040).
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Iterable

from backend.citations.extraction import extract_references
from backend.citations.models import (
    MALFORMED_REASONS,
    CitationMappingError,
    ResolvedCitation,
    UnresolvedReference,
)
from backend.citations.results import CitedRagResult, citation_status
from backend.context import ContextSource
from backend.rag import RagResult
from backend.retrieval import RetrievalCollection

logger = logging.getLogger(__name__)


def resolve_citations(result: RagResult) -> CitedRagResult:
    """Resolve the ``[Source N]`` references in ``result.answer``.

    ``result`` is not changed. Only a ``generated`` answer is examined; any
    other RAG status gives ``not_applicable`` with nothing extracted. Valid
    citations are kept when other references are unresolved or malformed;
    nothing is repaired, renumbered or replaced.

    Raises :class:`TypeError` for a non-``RagResult`` and
    :class:`CitationMappingError` if the sources do not form one unambiguous
    mapping (``AssembledContext`` already prevents this; checked again here).
    """
    if not isinstance(result, RagResult):
        raise TypeError("result must be a RagResult")

    started = time.perf_counter()
    citations: list[ResolvedCitation] = []
    unresolved: list[UnresolvedReference] = []
    malformed = ()
    if result.status == "generated":
        index = index_sources(result.sources, result.collection)
        extracted = extract_references(result.answer)
        for reference in extracted.references:
            source = index.get(reference.source_id)
            if source is None:
                unresolved.append(UnresolvedReference(reference))
            else:
                citations.append(ResolvedCitation(reference, source))
        malformed = extracted.malformed
    citation_ms = (time.perf_counter() - started) * 1000

    cited = CitedRagResult(
        rag=result,
        status=citation_status(
            result.status,
            resolved=len(citations),
            unresolved=len(unresolved),
            malformed=len(malformed),
        ),
        citations=tuple(citations),
        unresolved=tuple(unresolved),
        malformed=malformed,
        citation_ms=citation_ms,
    )
    _log(cited)
    return cited


def index_sources(
    sources: Iterable[ContextSource], collection: RetrievalCollection
) -> dict[int, ContextSource]:
    """Map source ID to source, rejecting any contradictory or ambiguous
    mapping. Errors report positions only."""
    index: dict[int, ContextSource] = {}
    chunks: set[tuple[int, str]] = set()
    for position, source in enumerate(sources, start=1):
        if not isinstance(source, ContextSource):
            raise CitationMappingError(f"source {position} is not a ContextSource")
        if (
            source.collection is not collection
            or source.chunk_set_id != collection.chunk_set_id
            or source.document_id != collection.document_id
            or source.edition_id != collection.edition_id
        ):
            raise CitationMappingError(
                f"source {position} does not belong to the result's collection"
            )
        if source.source_id in index:
            raise CitationMappingError(
                f"source {position} repeats an earlier source ID"
            )
        key = (source.chunk_set_id, source.chunk_id)
        if key in chunks:
            raise CitationMappingError(
                f"source {position} repeats an earlier chunk under another ID"
            )
        index[source.source_id] = source
        chunks.add(key)
    return index


def _log(cited: CitedRagResult) -> None:
    # Fixed vocabularies and counts only: never the answer, question,
    # evidence, marker text, source IDs, provider or model.
    reasons = Counter(m.reason for m in cited.malformed)
    breakdown = ",".join(
        f"{reason}:{reasons[reason]}" for reason in MALFORMED_REASONS if reasons[reason]
    )
    logger.info(
        "citations %s: rag_status=%s references=%d resolved=%d unresolved=%d "
        "malformed=%d malformed_reasons=%s; %.3f ms",
        cited.status,
        cited.rag_status,
        len(cited.citations) + len(cited.unresolved),
        len(cited.citations),
        len(cited.unresolved),
        len(cited.malformed),
        breakdown or "-",
        cited.citation_ms,
    )
