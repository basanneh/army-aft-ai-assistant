"""AFT-023: structured citations. Offline.

Real retrieval models, the real AFT-021 assembler, the real AFT-020 registry
and the real AFT-022 ``RagService`` with ``MockProvider``. The retriever is
the AFT-022 fake returning real ``RetrievalResponse`` objects. No database,
embedding model, network, credentials or paid calls.
"""

from __future__ import annotations

import dataclasses
import logging
from itertools import pairwise
from typing import Any

import pytest
from test_context_assembly import collection
from test_rag_service import (
    ANSWER,
    EVIDENCE,
    OPTIONS,
    QUESTION,
    backend_log_fields,
    chunk,
    no_network,  # noqa: F401  (autouse: refuses sockets)
    pipeline,
    question,
    response,
)

from backend.citations import (
    CITATION_STATUSES,
    MALFORMED_REASONS,
    MAX_BODY_CHARS,
    MAX_SOURCE_ID,
    AnswerSpan,
    CitationError,
    CitationIntegrityError,
    CitationMappingError,
    CitedRagResult,
    ExtractedReferences,
    MalformedReference,
    ResolvedCitation,
    SourceReference,
    UnresolvedReference,
    citation_status,
    extract_references,
    index_sources,
    resolve_citations,
)
from backend.citations import extraction as extraction_module
from backend.context import SEPARATOR
from backend.llm import MockProvider
from backend.prompts import GROUNDED_ANSWER, PromptIdentity
from backend.rag import (
    CONTEXT_BUDGET_EXHAUSTED_ANSWER,
    INSUFFICIENT_EVIDENCE_ANSWER,
    RagOptions,
    RagResult,
)

CONFIDENTIAL_MODEL = "CONFIDENTIAL-MODEL-SENTINEL-72"
MARKER_SENTINEL = "SENTINEL-71"


# --------------------------------------------------------------------- helpers


def refs(answer: str) -> list[tuple[int, list[tuple[int, int]]]]:
    return [
        (r.source_id, [(s.start, s.end) for s in r.spans])
        for r in extract_references(answer).references
    ]


def bad(answer: str) -> list[tuple[str, int, int]]:
    return [
        (m.reason, m.span.start, m.span.end)
        for m in extract_references(answer).malformed
    ]


def rag(
    text: str,
    *chunks: Any,
    options: RagOptions = OPTIONS,
    **provider: Any,
) -> RagResult:
    """A real RagResult from RagService + MockProvider over three sources."""
    results = chunks or (chunk(1), chunk(2), chunk(3))
    service, _, _ = pipeline(response(*results), MockProvider(text=text, **provider))
    return service.answer(question(), options)


def cited(text: str, *chunks: Any, **kw: Any) -> CitedRagResult:
    return resolve_citations(rag(text, *chunks, **kw))


# ------------------------------------------------------------ C2 extraction


def test_one_valid_citation() -> None:
    assert refs("Five exercises [Source 1].") == [(1, [(15, 25)])]
    assert bad("Five exercises [Source 1].") == []


def test_multiple_valid_citations_in_first_appearance_order() -> None:
    assert [i for i, _ in refs("a [Source 3] b [Source 1] c [Source 2]")] == [3, 1, 2]


def test_repeated_references_deduplicated_with_every_span_kept() -> None:
    answer = "a [Source 2] b [Source 1] c [Source 2] [Source 2]"
    extracted = extract_references(answer)
    assert extracted.source_ids == (2, 1)
    two = extracted.references[0]
    assert two.occurrences == 3
    assert two.first == AnswerSpan(2, 12)
    for span in two.spans:
        assert answer[span.start : span.end] == "[Source 2]" == two.marker


def test_no_references() -> None:
    assert extract_references("No citation here.") == ExtractedReferences((), ())
    assert extract_references("") == ExtractedReferences((), ())


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("[Source 0]", "zero"),
        ("[Source 000]", "zero"),
        ("[Source -1]", "negative"),
        ("[Source -0]", "negative"),
        ("[Source 01]", "leading_zero"),
        ("[Source 007]", "leading_zero"),
        ("[Source 1234567]", "oversized"),
        ("[Source abc]", "non_numeric"),
        ("[Source 1.5]", "non_numeric"),
        ("[Source +1]", "non_numeric"),
        ("[Source 1a]", "non_numeric"),
        ("[Source \u0661]", "non_numeric"),  # Arabic-Indic digit: not ASCII
        (f"[Source {MARKER_SENTINEL}]", "non_numeric"),
        ("[Source 1", "unterminated"),
        ("[Source 1\n]", "unterminated"),
        ("[Source ", "unterminated"),
        ("[source 1]", "bad_format"),
        ("[SOURCE 1]", "bad_format"),
        ("[Sources 1]", "bad_format"),
        ("[sources 1]", "bad_format"),
        ("[Source1]", "bad_format"),
        ("[Source  1]", "bad_format"),
        ("[Source 1 ]", "bad_format"),
        ("[Source 1, 2]", "bad_format"),
        ("[Source 1; 2]", "bad_format"),
        ("[Source: 1]", "bad_format"),
        ("[Source_1]", "bad_format"),
        ("[Source]", "bad_format"),
        ("[Source ]", "bad_format"),
        ("[Source 1](https://example.test)", "link"),
        ("[source 2](x)", "link"),
        # Any bracket that starts with the word "Source" is a citation attempt.
        ("[Source material](url)", "link"),
        ("[Source material]", "non_numeric"),
    ],
)
def test_malformed_markers(answer: str, reason: str) -> None:
    extracted = extract_references(answer)
    assert extracted.references == ()
    assert [m.reason for m in extracted.malformed] == [reason]
    span = extracted.malformed[0].span
    assert span.start == 0 and answer[span.start] == "["


def test_canonical_reference_is_valid_not_malformed() -> None:
    assert refs("[Source 1]") == [(1, [(0, 10)])]
    assert bad("[Source 1]") == []


def test_six_digit_limit_is_well_formed() -> None:
    assert refs("[Source 999999]") == [(MAX_SOURCE_ID, [(0, 15)])]
    assert refs("[Source 101]") == [(101, [(0, 12)])]  # above MAX_TOP_K: still valid


@pytest.mark.parametrize("digits", [7, MAX_BODY_CHARS, 10_000, 1_000_000])
def test_very_long_numbers_are_oversized_without_int_conversion(
    digits: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    real_int = int

    def bounded_int(value: Any, *args: Any) -> int:
        calls.append(value)
        return real_int(value, *args)

    monkeypatch.setattr(extraction_module, "int", bounded_int, raising=False)
    answer = f"x [Source {'9' * digits}] y [Source 2]"
    extracted = extract_references(answer)
    assert [m.reason for m in extracted.malformed] == ["oversized"]
    span = extracted.malformed[0].span
    assert answer[span.start : span.end] == f"[Source {'9' * digits}]"
    assert extracted.source_ids == (2,)
    assert calls == ["2"]  # only the bounded valid number was converted


def test_long_negative_and_long_unterminated_numbers() -> None:
    answer = "[Source -" + "1" * 500 + " tail"
    assert [r for r, _, _ in bad(answer)] == ["negative"]
    answer = "[Source " + "4" * 500
    assert bad(answer) == [("oversized", 0, len(answer))]


def test_long_body_without_close_is_unterminated() -> None:
    answer = "[Source " + "x" * 100 + "] then [Source 2]"
    assert bad(answer)[0][0] == "unterminated"
    assert [i for i, _ in refs(answer)] == [2]


def test_missing_delimiters() -> None:
    assert extract_references("Source 1] and Source 2").references == ()
    assert bad("Source 1] and Source 2") == []
    assert bad("[Source 1 [Source 2]") == [("unterminated", 0, 10)]
    assert refs("[Source 1 [Source 2]") == [(2, [(10, 20)])]


@pytest.mark.parametrize(
    "answer",
    [
        "See [ATP 7-22.02](https://example.test).",
        "[note] [1] [a] [Sourcebook] [Sourced] [Sourcing data]",
        "![image](x.png) **bold** `code` [x][y]",
        "[Open source](url) [Resource 1](url) [the Source 1] [ Source 1]",
        "",
    ],
)
def test_ordinary_markdown_is_not_a_citation(answer: str) -> None:
    extracted = extract_references(answer)
    assert extracted.references == () and extracted.malformed == ()


def test_mixed_valid_and_malformed_keeps_valid_references() -> None:
    answer = "a [Source 1] b [Source 0] c [source 2] d [Source 3](u) e [Source 2]"
    assert [i for i, _ in refs(answer)] == [1, 2]
    assert [r for r, _, _ in bad(answer)] == ["zero", "bad_format", "link"]


def test_extraction_does_not_change_the_answer() -> None:
    answer = "x [Source 01] y [Source 1]"
    before = str(answer)
    extract_references(answer)
    assert answer == before


@pytest.mark.parametrize("value", [None, b"[Source 1]", 1, ["[Source 1]"]])
def test_extraction_requires_str(value: object) -> None:
    with pytest.raises(TypeError):
        extract_references(value)  # type: ignore[arg-type]


# --------------------------------------------- C2 bounded, linear parsing


class CountingPattern:
    """Wraps a compiled pattern and records the start position of each call."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.positions: list[int] = []

    def search(self, text: str, pos: int) -> Any:
        self.positions.append(pos)
        return self.inner.search(text, pos)

    def match(self, text: str, pos: int) -> Any:
        self.positions.append(pos)
        return self.inner.match(text, pos)


@pytest.mark.parametrize(
    ("answer", "references", "malformed"),
    [
        ("[Source " * 20_000, 0, 20_000),  # repeated unterminated markers
        ("[Source 1" * 20_000, 0, 20_000),
        ("[Source 0]" * 20_000, 0, 20_000),  # repeated malformed markers
        ("[Source 1]" * 20_000, 1, 0),
        ("[" * 200_000, 0, 0),
        ("[Sour" * 40_000, 0, 0),
        ("[Source " + "9" * 200_000 + "]", 0, 1),
        ("[Source " + "x" * 200_000, 0, 1),
    ],
)
def test_adversarial_input_is_scanned_once_left_to_right(
    answer: str, references: int, malformed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Linear behaviour, shown structurally rather than by wall-clock time:
    each candidate search starts strictly after the previous marker, there is
    exactly one search per marker plus a final one, and each body read is
    bounded by MAX_BODY_CHARS (digit runs are consumed once, forward)."""
    candidate = CountingPattern(extraction_module._CANDIDATE)
    body = CountingPattern(extraction_module._BODY)
    monkeypatch.setattr(extraction_module, "_CANDIDATE", candidate)
    monkeypatch.setattr(extraction_module, "_BODY", body)

    extracted = extract_references(answer)

    found = sum(r.occurrences for r in extracted.references) + len(extracted.malformed)
    assert len(extracted.references) == references
    assert len(extracted.malformed) == malformed
    assert len(candidate.positions) == found + 1
    assert all(a < b for a, b in pairwise(candidate.positions))
    assert len(body.positions) == found
    for marker in extracted.malformed:
        if marker.reason not in ("oversized", "negative"):  # digit runs excepted
            width = marker.span.end - marker.span.start
            assert width <= len("[Sources") + MAX_BODY_CHARS + 1


# ------------------------------------------------------------ C1 models


def test_answer_span_validation() -> None:
    for start, end in [(-1, 2), (3, 3), (4, 2), (True, 2), (0, 1.0)]:
        with pytest.raises(CitationIntegrityError):
            AnswerSpan(start, end)  # type: ignore[arg-type]


def test_source_reference_validation() -> None:
    ok = AnswerSpan(0, 10)
    SourceReference(1, (ok,))
    for source_id in (0, -1, MAX_SOURCE_ID + 1, True, 1.0, "1"):
        with pytest.raises(CitationIntegrityError):
            SourceReference(source_id, (ok,))  # type: ignore[arg-type]
    for spans in ((), [ok], ((0, 10),), (AnswerSpan(0, 9),)):
        with pytest.raises(CitationIntegrityError):
            SourceReference(1, spans)  # type: ignore[arg-type]
    with pytest.raises(CitationIntegrityError, match="ordered"):
        SourceReference(1, (AnswerSpan(20, 30), AnswerSpan(0, 10)))
    with pytest.raises(CitationIntegrityError, match="ordered"):
        SourceReference(1, (ok, AnswerSpan(5, 15)))


def test_malformed_reference_validation() -> None:
    with pytest.raises(CitationIntegrityError):
        MalformedReference("made_up", AnswerSpan(0, 1))  # type: ignore[arg-type]
    with pytest.raises(CitationIntegrityError):
        MalformedReference("zero", (0, 1))  # type: ignore[arg-type]


def test_extracted_references_validation() -> None:
    one = SourceReference(1, (AnswerSpan(0, 10),))
    later_one = SourceReference(1, (AnswerSpan(20, 30),))
    two = SourceReference(2, (AnswerSpan(20, 30),))
    with pytest.raises(CitationIntegrityError, match="tuples"):
        ExtractedReferences([one], ())  # type: ignore[arg-type]
    with pytest.raises(CitationIntegrityError, match="duplicate"):
        ExtractedReferences((one, later_one), ())
    with pytest.raises(CitationIntegrityError, match="appearance order"):
        ExtractedReferences((two, one), ())
    m1 = MalformedReference("zero", AnswerSpan(40, 50))
    m0 = MalformedReference("zero", AnswerSpan(12, 15))
    with pytest.raises(CitationIntegrityError, match="answer order"):
        ExtractedReferences((), (m1, m0))
    with pytest.raises(CitationIntegrityError, match="overlap"):
        ExtractedReferences((one,), (MalformedReference("zero", AnswerSpan(5, 12)),))


def test_statuses_and_reasons_are_fixed() -> None:
    assert CITATION_STATUSES == (
        "resolved",
        "invalid_references",
        "missing_references",
        "not_applicable",
    )
    assert set(MALFORMED_REASONS) == {
        "zero",
        "negative",
        "leading_zero",
        "oversized",
        "non_numeric",
        "unterminated",
        "bad_format",
        "link",
    }
    assert issubclass(CitationMappingError, CitationError)
    assert issubclass(CitationIntegrityError, ValueError)


# ------------------------------------------------------ C3 resolution


def test_resolved_citation_holds_the_identical_source_object() -> None:
    result = cited("Five [Source 2] and [Source 1].")
    assert result.status == "resolved"
    assert [c.source_id for c in result.citations] == [2, 1]
    for citation in result.citations:
        assert citation.source is result.rag.sources[citation.source_id - 1]
        assert citation.reference.source_id == citation.source.source_id


def test_resolved_citation_exposes_authoritative_provenance() -> None:
    result = cited("Drill [Source 2].")
    (citation,) = result.citations
    source = result.sources[1]
    assert citation.rank == source.rank == 2
    assert citation.chunk_id == "chunk-002"
    assert citation.chunk_set_id == 47
    assert (citation.document_id, citation.edition_id) == ("doc-1", "ed-1")
    assert citation.collection is result.collection
    assert citation.publication_number == "TEST-PUB 1-01"
    assert citation.publication_title == "Test Publication Title"
    assert citation.chapter is source.chunk.chapter
    assert citation.chapter.number == 5
    assert citation.pages == (102,)
    assert citation.page_labels is source.chunk.page_labels
    assert citation.page_labels[0].label == "5-2"
    assert citation.source_spans is source.chunk.source_spans
    assert citation.verification == "chunked-source"
    assert citation.pdf_fingerprint_verified is True
    assert citation.occurrences == 1
    assert citation.spans == citation.reference.spans


def test_rank_is_preserved_when_it_differs_from_source_id() -> None:
    # A duplicate is removed during assembly: source 2 has retrieval rank 3.
    result = cited("x [Source 2]", chunk(1), chunk(1), chunk(3))
    (citation,) = result.citations
    assert citation.source_id == 2 and citation.rank == 3


def test_mixed_valid_and_fabricated_references() -> None:
    result = cited("a [Source 1] b [Source 9] c [Source 3] d [Source 99]")
    assert result.status == "invalid_references"
    assert [c.source_id for c in result.citations] == [1, 3]
    assert [u.source_id for u in result.unresolved] == [9, 99]
    assert [r.source_id for r in result.references] == [1, 9, 3, 99]
    assert result.unresolved[0].occurrences == 1
    assert result.unresolved[0].spans[0].start == 15


def test_only_fabricated_references() -> None:
    result = cited("Six events [Source 4] [Source 7].")
    assert result.status == "invalid_references"
    assert result.citations == ()
    assert [u.source_id for u in result.unresolved] == [4, 7]


def test_malformed_only_is_invalid_not_missing() -> None:
    result = cited("Five exercises [Source 01].")
    assert result.status == "invalid_references"
    assert result.citations == () and result.unresolved == ()
    assert [m.reason for m in result.malformed] == ["leading_zero"]


def test_valid_and_malformed_keeps_valid_citations() -> None:
    result = cited("Five [Source 1] and [source 2].")
    assert result.status == "invalid_references"
    assert [c.source_id for c in result.citations] == [1]
    assert [m.reason for m in result.malformed] == ["bad_format"]


def test_no_references_is_missing_references() -> None:
    result = cited("Five exercises.")
    assert result.status == "missing_references"
    assert result.citations == result.unresolved == result.malformed == ()


def test_sources_excluded_by_the_budget_never_resolve() -> None:
    results = (chunk(1), chunk(2), chunk(3))
    full = rag("x", *results)
    budget = full.context.context.index("[Source 3]") - len(SEPARATOR)
    partial = rag(
        "Cites [Source 3] and [Source 2].",
        *results,
        options=RagOptions(max_context_chars=budget),
    )
    assert partial.context.included_chunks == 2
    assert partial.context.excluded_chunks == 1
    result = resolve_citations(partial)
    assert [c.source_id for c in result.citations] == [2]
    assert [u.source_id for u in result.unresolved] == [3]
    assert result.status == "invalid_references"


def test_markers_inside_evidence_text_are_not_sources() -> None:
    planted = chunk(1, text="See [Source 9] in the appendix [Source 2].")
    result = cited("Answer [Source 9] [Source 1].", planted)
    assert [c.source_id for c in result.citations] == [1]
    assert [u.source_id for u in result.unresolved] == [9]
    assert len(result.sources) == 1


def test_original_answer_and_rag_result_are_unchanged() -> None:
    text = "a [Source 01] b [Source 1] c [Source 9]"
    original = rag(text)
    snapshot = dataclasses.astuple(original.timings), original.answer
    result = resolve_citations(original)
    assert result.rag is original
    assert result.answer is original.answer == text
    assert (dataclasses.astuple(original.timings), original.answer) == snapshot


def test_resolution_requires_a_rag_result() -> None:
    with pytest.raises(TypeError):
        resolve_citations("[Source 1]")  # type: ignore[arg-type]


def test_resolution_makes_no_provider_or_retrieval_call() -> None:
    service, retriever, provider = pipeline(
        response(chunk(1)), MockProvider(text="x [Source 1]")
    )
    result = service.answer(question(), OPTIONS)
    before = (len(retriever.requests), provider.calls)
    resolve_citations(result)
    assert (len(retriever.requests), provider.calls) == before == (1, 1)


# --------------------------------------------- C3 ambiguous mappings


def _sources() -> tuple[Any, ...]:
    return rag("x").sources


def test_index_sources_accepts_the_assembled_mapping() -> None:
    sources = _sources()
    index = index_sources(sources, sources[0].collection)
    assert list(index) == [1, 2, 3]
    assert all(index[s.source_id] is s for s in sources)


def test_duplicate_source_id_rejected() -> None:
    s1, s2, _ = _sources()
    with pytest.raises(
        CitationMappingError, match="source 2 repeats an earlier source ID"
    ):
        index_sources((s1, dataclasses.replace(s2, source_id=1)), s1.collection)


def test_same_chunk_under_two_ids_rejected() -> None:
    s1, _, _ = _sources()
    with pytest.raises(CitationMappingError, match="chunk under another ID"):
        index_sources((s1, dataclasses.replace(s1, source_id=2)), s1.collection)


def test_foreign_collection_rejected() -> None:
    s1, _, _ = _sources()
    lookalike = dataclasses.replace(
        s1, collection=collection(space_fingerprint="a" * 64)
    )
    with pytest.raises(CitationMappingError, match="collection"):
        index_sources((lookalike,), s1.collection)


@pytest.mark.parametrize(
    "field", [("document_id", "doc-2"), ("edition_id", "ed-2"), ("chunk_set_id", 48)]
)
def test_inconsistent_source_identity_rejected(field: tuple[str, Any]) -> None:
    s1, _, _ = _sources()
    name, value = field
    moved = dataclasses.replace(
        s1, chunk=dataclasses.replace(s1.chunk, **{name: value})
    )
    with pytest.raises(CitationMappingError, match="collection"):
        index_sources((moved,), s1.collection)


def test_non_context_source_rejected() -> None:
    s1, _, _ = _sources()
    with pytest.raises(CitationMappingError, match="source 1 is not a ContextSource"):
        index_sources(({"source_id": 1},), s1.collection)  # type: ignore[arg-type]


# --------------------------------------------- C4 statuses


@pytest.mark.parametrize(
    ("rag_status", "counts", "expected"),
    [
        ("generated", (1, 0, 0), "resolved"),
        ("generated", (1, 1, 0), "invalid_references"),
        ("generated", (1, 0, 1), "invalid_references"),
        ("generated", (0, 0, 1), "invalid_references"),
        ("generated", (0, 1, 0), "invalid_references"),
        ("generated", (0, 0, 0), "missing_references"),
        ("incomplete", (1, 0, 0), "not_applicable"),
        ("empty_output", (0, 0, 0), "not_applicable"),
        ("insufficient_evidence", (0, 0, 0), "not_applicable"),
        ("context_budget_exhausted", (0, 0, 0), "not_applicable"),
    ],
)
def test_citation_status_rules(
    rag_status: str, counts: tuple[int, int, int], expected: str
) -> None:
    resolved, unresolved, malformed = counts
    assert (
        citation_status(
            rag_status,  # type: ignore[arg-type]
            resolved=resolved,
            unresolved=unresolved,
            malformed=malformed,
        )
        == expected
    )


def test_model_written_abstention_is_missing_references_not_app_abstention() -> None:
    model_abstained = cited(INSUFFICIENT_EVIDENCE_ANSWER)
    service, _, provider = pipeline(response())
    app_abstained = resolve_citations(service.answer(question(), OPTIONS))

    # Same text, different meaning: only the RAG status distinguishes them.
    assert model_abstained.answer == app_abstained.answer
    assert model_abstained.rag_status == "generated"
    assert model_abstained.status == "missing_references"
    assert app_abstained.rag_status == "insufficient_evidence"
    assert app_abstained.status == "not_applicable"
    assert provider.calls == 0


# ---------------------------------------- C6/A2 cited result integrity


def _valid() -> CitedRagResult:
    return cited("a [Source 1] b [Source 9] c [Source 0] d [Source 2]")


def test_cited_result_passes_through_the_rag_result() -> None:
    result = cited("Five [Source 1].", usage=None)
    r = result.rag
    assert result.answer is r.answer
    assert result.rag_status == r.status == "generated"
    assert result.retrieval is r.retrieval
    assert result.context is r.context
    assert result.collection is r.collection
    assert result.sources is r.sources
    assert result.prompt == r.prompt == PromptIdentity(GROUNDED_ANSWER, "1.1.0")
    assert result.provider == r.provider == "mock"
    assert result.model == r.model
    assert result.usage is r.usage is None
    assert result.timings is r.timings
    assert result.citation_ms >= 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda v: {"rag": "x"}, "RagResult"),
        (lambda v: {"status": "ok"}, "unknown citation status"),
        (lambda v: {"citations": list(v.citations)}, "tuples"),
        (lambda v: {"unresolved": (v.citations[0],)}, "tuples"),
        (lambda v: {"malformed": ("zero",)}, "tuples"),
        (lambda v: {"citation_ms": -1.0}, "citation_ms"),
        (lambda v: {"citation_ms": float("nan")}, "citation_ms"),
        (lambda v: {"citation_ms": float("inf")}, "citation_ms"),
        (lambda v: {"citation_ms": True}, "citation_ms"),
        (lambda v: {"status": "resolved"}, "does not match the resolution outcome"),
        (
            lambda v: {"citations": v.citations + v.citations[:1]},
            "duplicate resolved",
        ),
        (
            lambda v: {"unresolved": v.unresolved + v.unresolved},
            "duplicate unresolved",
        ),
        (
            lambda v: {
                "unresolved": v.unresolved
                + (UnresolvedReference(v.citations[0].reference),)
            },
            "both resolved and unresolved",
        ),
        (
            lambda v: {
                "unresolved": (UnresolvedReference(v.citations[1].reference),),
                "citations": v.citations[:1],
            },
            "unresolved source ID was supplied",
        ),
        (lambda v: {"citations": v.citations[:1]}, "references do not match"),
        (lambda v: {"unresolved": ()}, "references do not match"),
        (lambda v: {"malformed": ()}, "malformed markers do not match"),
        (
            lambda v: {
                "malformed": (MalformedReference("bad_format", v.malformed[0].span),)
            },
            "malformed markers do not match",
        ),
        (
            lambda v: {
                "citations": (
                    ResolvedCitation(
                        v.citations[0].reference,
                        dataclasses.replace(v.citations[0].source),
                    ),
                )
                + v.citations[1:]
            },
            "not one of rag.sources",
        ),
    ],
)
def test_cited_result_invariants(change: Any, message: str) -> None:
    valid = _valid()
    with pytest.raises(CitationIntegrityError, match=message) as info:
        dataclasses.replace(valid, **change(valid))
    assert ANSWER not in str(info.value)


def test_shifted_offsets_are_rejected() -> None:
    valid = _valid()
    first = valid.citations[0]
    shifted = SourceReference(
        1, (AnswerSpan(first.spans[0].start + 1, first.spans[0].end + 1),)
    )
    with pytest.raises(CitationIntegrityError, match="references do not match"):
        dataclasses.replace(
            valid,
            citations=(ResolvedCitation(shifted, first.source),) + valid.citations[1:],
        )


@pytest.mark.parametrize("field", ["citations", "unresolved"])
def test_records_out_of_appearance_order_are_rejected(field: str) -> None:
    # Review finding F1: reordered records were accepted because the
    # combined `references` view sorts before comparing with the answer.
    result = cited("a [Source 1] b [Source 9] c [Source 2] d [Source 8]")
    records = getattr(result, field)
    assert len(records) == 2
    with pytest.raises(CitationIntegrityError, match="order of first appearance"):
        dataclasses.replace(result, **{field: records[::-1]})


def test_wrong_occurrence_count_is_rejected() -> None:
    result = cited("[Source 1] and [Source 1]")
    (citation,) = result.citations
    assert citation.occurrences == 2
    single = SourceReference(1, citation.spans[:1])
    with pytest.raises(CitationIntegrityError, match="references do not match"):
        dataclasses.replace(
            result, citations=(ResolvedCitation(single, citation.source),)
        )


def test_resolved_citation_ids_must_agree() -> None:
    valid = _valid()
    with pytest.raises(CitationIntegrityError, match="differs"):
        ResolvedCitation(valid.citations[1].reference, valid.citations[0].source)
    with pytest.raises(CitationIntegrityError, match="SourceReference"):
        ResolvedCitation(1, valid.citations[0].source)  # type: ignore[arg-type]
    with pytest.raises(CitationIntegrityError, match="ContextSource"):
        ResolvedCitation(valid.citations[0].reference, object())  # type: ignore[arg-type]
    with pytest.raises(CitationIntegrityError, match="SourceReference"):
        UnresolvedReference(9)  # type: ignore[arg-type]


def test_not_applicable_result_cannot_carry_references() -> None:
    valid = _valid()
    incomplete = cited("x [Source 1]", finish_reason="length")
    with pytest.raises(CitationIntegrityError, match="only a generated answer"):
        dataclasses.replace(incomplete, citations=valid.citations)


def test_spans_slice_the_original_answer() -> None:
    result = _valid()
    for reference in result.references:
        for span in reference.spans:
            assert result.answer[span.start : span.end] == reference.marker
    for marker in result.malformed:
        assert result.answer[marker.span.start : marker.span.end] == "[Source 0]"


# ------------------------------------------------ C7 logging and errors


def test_logs_are_counts_and_fixed_codes_only(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    text = (
        f"{ANSWER} [Source 1] [Source 9] [Source {MARKER_SENTINEL}] "
        "[Source 0](u) [Source 01]"
    )
    result = cited(text, model=CONFIDENTIAL_MODEL)
    assert result.status == "invalid_references"

    records = [r for r in caplog.records if r.name == "backend.citations.resolution"]
    assert len(records) == 1
    assert records[0].getMessage() == (
        "citations invalid_references: rag_status=generated references=2 "
        "resolved=1 unresolved=1 malformed=3 "
        f"malformed_reasons=leading_zero:1,non_numeric:1,link:1; "
        f"{result.citation_ms:.3f} ms"
    )
    everything = backend_log_fields(caplog)
    for value in (
        ANSWER,
        QUESTION,
        EVIDENCE,
        MARKER_SENTINEL,
        CONFIDENTIAL_MODEL,
        "mock",
    ):
        assert value not in everything
    assert "[Source" not in everything


def test_not_applicable_log_line(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="backend.citations")
    cited("x", options=RagOptions(max_context_chars=1))
    (record,) = [r for r in caplog.records if r.name == "backend.citations.resolution"]
    assert record.getMessage().startswith(
        "citations not_applicable: rag_status=context_budget_exhausted references=0 "
        "resolved=0 unresolved=0 malformed=0 malformed_reasons=-;"
    )


def test_mapping_errors_contain_no_source_text() -> None:
    s1, _, _ = _sources()
    with pytest.raises(CitationMappingError) as info:
        index_sources((s1, dataclasses.replace(s1, source_id=2)), s1.collection)
    assert EVIDENCE not in str(info.value) and "chunk-001" not in str(info.value)


# ------------------------------- integration: RagService + MockProvider


def test_integration_valid_citation_resolution() -> None:
    service, _, provider = pipeline(
        response(chunk(1), chunk(2)),
        MockProvider(text="Five exercises [Source 2]."),
    )
    result = resolve_citations(service.answer(question(), OPTIONS))
    assert provider.calls == 1
    assert result.status == "resolved"
    (citation,) = result.citations
    assert citation.source is result.rag.context.sources[1]
    assert citation.source.result is result.retrieval.results[1]


def test_integration_fabricated_reference_rejected_valid_kept() -> None:
    service, _, _ = pipeline(
        response(chunk(1), chunk(2)),
        MockProvider(text="Five [Source 1]; six events [Source 5]."),
    )
    result = resolve_citations(service.answer(question(), OPTIONS))
    assert result.status == "invalid_references"
    assert [c.source_id for c in result.citations] == [1]
    assert [u.source_id for u in result.unresolved] == [5]


def test_integration_generated_answer_without_citations() -> None:
    result = cited("Five exercises.")
    assert result.rag_status == "generated"
    assert result.status == "missing_references"


def test_integration_application_insufficient_evidence_no_provider_call() -> None:
    service, _, provider = pipeline(response())
    result = resolve_citations(service.answer(question(), OPTIONS))
    assert provider.calls == 0
    assert result.rag_status == "insufficient_evidence"
    assert result.status == "not_applicable"
    assert result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert result.prompt is None and result.usage is None


def test_integration_budget_exhaustion_no_provider_call() -> None:
    service, _, provider = pipeline(response(chunk(1)))
    result = resolve_citations(
        service.answer(question(), RagOptions(max_context_chars=1))
    )
    assert provider.calls == 0
    assert result.rag_status == "context_budget_exhausted"
    assert result.status == "not_applicable"  # not a successful abstention
    assert result.answer == CONTEXT_BUDGET_EXHAUSTED_ANSWER


@pytest.mark.parametrize(
    ("provider", "rag_status"),
    [
        (
            {"text": "Partial [Source 1] [Source 9", "finish_reason": "length"},
            "incomplete",
        ),
        ({"text": "Refused [Source 1]", "finish_reason": "other"}, "incomplete"),
        ({"text": "  \n "}, "empty_output"),
    ],
)
def test_integration_incomplete_and_empty_generation(
    provider: dict[str, Any], rag_status: str
) -> None:
    result = cited(**provider)
    assert result.rag_status == rag_status
    assert result.status == "not_applicable"
    assert result.citations == result.unresolved == result.malformed == ()


def test_integration_explicit_prompt_1_2_0() -> None:
    service, _, provider = pipeline(
        response(chunk(1)), MockProvider(text="Five [Source 1].")
    )
    rag_result = service.answer(
        question(),
        RagOptions(
            max_context_chars=8_000, max_output_tokens=256, prompt_version="1.2.0"
        ),
    )
    result = resolve_citations(rag_result)
    assert result.prompt == PromptIdentity(GROUNDED_ANSWER, "1.2.0")
    (request,) = provider.requests
    assert "Cite only labels that start an evidence block." in request.system_prompt
    assert "[Source 1]\nPublication:" in request.messages[-1].content
    assert result.status == "resolved"


def test_integration_default_prompt_is_still_1_1_0() -> None:
    result = cited("Five [Source 1].")
    assert result.prompt == PromptIdentity(GROUNDED_ANSWER, "1.1.0")


def test_integration_resolution_is_not_groundedness() -> None:
    """A valid citation on a claim its source does not support still
    resolves: resolution proves membership, not support (AFT-040)."""
    evidence = chunk(1, text="Conditioning Drill 2 consists of five exercises.")
    result = cited("The test has 42 events [Source 1].", evidence)
    assert result.status == "resolved"
    (citation,) = result.citations
    assert "42" not in citation.source.text
