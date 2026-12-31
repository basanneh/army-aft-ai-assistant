"""The cited RAG result and its status rules (AFT-023)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from backend.citations.extraction import extract_references
from backend.citations.models import (
    CITATION_STATUSES,
    CitationIntegrityError,
    CitationStatus,
    MalformedReference,
    ResolvedCitation,
    SourceReference,
    UnresolvedReference,
)
from backend.context import AssembledContext, ContextSource
from backend.llm import TokenUsage
from backend.prompts import PromptIdentity
from backend.rag import RagResult, RagStatus, RagTimings
from backend.retrieval import HybridResponse, RetrievalCollection, RetrievalResponse


def citation_status(
    rag_status: RagStatus, *, resolved: int, unresolved: int, malformed: int
) -> CitationStatus:
    """The citation status for a RAG status and resolution counts.

    Only a ``generated`` answer is examined. Application-level abstention,
    budget exhaustion, incomplete and empty output are ``not_applicable``.
    """
    if rag_status != "generated":
        return "not_applicable"
    if unresolved or malformed:
        return "invalid_references"
    if not resolved:
        return "missing_references"
    return "resolved"


@dataclass(frozen=True, slots=True)
class CitedRagResult:
    """An unchanged :class:`RagResult` plus its citation resolution.

    ``rag`` is the original result: answer, statuses, retrieval, context,
    prompt identity, provider, model, usage and timings are read from it.
    ``citation_ms`` is extraction and resolution time; it is not part of
    ``rag.timings``.

    Invariants (checked on construction): for a generated answer, the
    references and malformed markers are exactly those the extractor finds
    in ``rag.answer``; each resolved citation holds the identical source
    object from ``rag.sources`` with the same source ID; unresolved IDs name
    no supplied source; and ``status`` follows :func:`citation_status`.
    Otherwise all three collections are empty and the status is
    ``not_applicable``.
    """

    rag: RagResult
    status: CitationStatus
    citations: tuple[ResolvedCitation, ...]
    unresolved: tuple[UnresolvedReference, ...]
    malformed: tuple[MalformedReference, ...]
    citation_ms: float

    def __post_init__(self) -> None:
        if not isinstance(self.rag, RagResult):
            raise CitationIntegrityError("rag must be a RagResult")
        if self.status not in CITATION_STATUSES:
            raise CitationIntegrityError("unknown citation status")
        if not (
            isinstance(self.citations, tuple)
            and all(type(c) is ResolvedCitation for c in self.citations)
            and isinstance(self.unresolved, tuple)
            and all(type(u) is UnresolvedReference for u in self.unresolved)
            and isinstance(self.malformed, tuple)
            and all(type(m) is MalformedReference for m in self.malformed)
        ):
            raise CitationIntegrityError(
                "citations, unresolved and malformed must be tuples of their types"
            )
        ms = self.citation_ms
        if not (type(ms) in (int, float) and math.isfinite(ms) and ms >= 0):
            raise CitationIntegrityError("citation_ms must be finite and >= 0")

        if self.rag.status != "generated":
            if self.citations or self.unresolved or self.malformed:
                raise CitationIntegrityError(
                    "only a generated answer can carry references"
                )
        else:
            self._check_against_answer()

        expected = citation_status(
            self.rag.status,
            resolved=len(self.citations),
            unresolved=len(self.unresolved),
            malformed=len(self.malformed),
        )
        if self.status != expected:
            raise CitationIntegrityError(
                "citation status does not match the resolution outcome"
            )

    def _check_against_answer(self) -> None:
        resolved_ids = [c.source_id for c in self.citations]
        unresolved_ids = [u.source_id for u in self.unresolved]
        if len(set(resolved_ids)) != len(resolved_ids):
            raise CitationIntegrityError("duplicate resolved source IDs")
        if len(set(unresolved_ids)) != len(unresolved_ids):
            raise CitationIntegrityError("duplicate unresolved source IDs")
        if set(resolved_ids) & set(unresolved_ids):
            raise CitationIntegrityError("a source ID is both resolved and unresolved")
        for records in (self.citations, self.unresolved):
            firsts = [r.reference.first.start for r in records]
            if firsts != sorted(firsts):
                raise CitationIntegrityError(
                    "citations are not in order of first appearance"
                )

        sources = self.rag.sources
        supplied_ids = {s.source_id for s in sources}
        for citation in self.citations:
            if not any(citation.source is s for s in sources):
                raise CitationIntegrityError(
                    "a resolved citation's source is not one of rag.sources"
                )
        if supplied_ids & set(unresolved_ids):
            raise CitationIntegrityError("an unresolved source ID was supplied")

        extracted = extract_references(self.rag.answer)
        if self.references != extracted.references:
            raise CitationIntegrityError("references do not match the answer's markers")
        if self.malformed != extracted.malformed:
            raise CitationIntegrityError("malformed markers do not match the answer")

    # ---------------------------------------------------------------- views

    @property
    def references(self) -> tuple[SourceReference, ...]:
        """Every well-formed reference, resolved or not, by first appearance."""
        refs = [c.reference for c in self.citations] + [
            u.reference for u in self.unresolved
        ]
        return tuple(sorted(refs, key=lambda r: r.first.start))

    @property
    def answer(self) -> str:
        """The original answer, unchanged."""
        return self.rag.answer

    @property
    def rag_status(self) -> RagStatus:
        return self.rag.status

    @property
    def retrieval(self) -> RetrievalResponse | HybridResponse:
        return self.rag.retrieval

    @property
    def context(self) -> AssembledContext:
        return self.rag.context

    @property
    def collection(self) -> RetrievalCollection:
        return self.rag.collection

    @property
    def sources(self) -> tuple[ContextSource, ...]:
        """All sources supplied to the model, cited or not."""
        return self.rag.sources

    @property
    def prompt(self) -> PromptIdentity | None:
        return self.rag.prompt

    @property
    def provider(self) -> str | None:
        return self.rag.provider

    @property
    def model(self) -> str | None:
        return self.rag.model

    @property
    def usage(self) -> TokenUsage | None:
        return self.rag.usage

    @property
    def timings(self) -> RagTimings:
        """The unchanged RAG timings; see ``citation_ms`` for this step."""
        return self.rag.timings
