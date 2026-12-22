"""Retrieval metrics against source-anchored golden evidence (AFT-015, step 3).

Pure functions: no database, model or retriever. A ranking is a list of
``RankedChunk`` (rank, chunk id, document and edition ids, source spans in
cleaned-page coordinates), so any retriever (exact, hybrid, reranked) can be
scored the same way.

Two families of measures, kept apart:

**Chunk-level** (binary chunk relevance). A retrieved chunk is *relevant* when
it overlaps, by at least one character, an evidence segment of any
alternative of an **essential** requirement. Chunks that overlap only
supporting evidence are counted separately and are not relevant.

- ``precision@K`` = relevant chunks in the top K / K (K, not the number
  returned: a short ranking is not rewarded). Empty ranking: 0.
- ``hit@K`` = 1 if a relevant chunk is in the top K, else 0.
- ``reciprocal_rank@K`` = 1 / rank of the first relevant chunk in the top K,
  else 0. Its macro mean over queries is MRR@K.

**Requirement-level** (source evidence; chunk ids never compared). For each
requirement, the top-K chunk spans are merged into a union of intervals per
page, so overlapping chunks never count twice.

- ``coverage`` of an alternative = characters of its segments inside the
  union / its characters. A requirement's coverage is the best of its
  alternatives (any one alternative suffices).
- A requirement is *touched* if some retrieved chunk overlaps any of its
  alternatives (even one character), and *satisfied* if some alternative is
  covered completely. Satisfied implies touched, not the reverse.

Four essential-evidence measures, from weakest to strictest:

- ``requirement_recall@K`` = touched essential requirements / essential
  requirements. Requirement-level, not chunk-level: chunk ids are not
  comparable across chunkings, and alternatives would inflate a chunk
  denominator.
- ``essential_coverage@K`` = mean fractional coverage of the essential
  requirements (0..1 each).
- ``requirement_satisfaction@K`` = fully satisfied essential requirements /
  essential requirements.
- ``evidence_complete@K`` = 1 if every essential requirement is satisfied,
  else 0 (binary per query; its mean is the completeness rate).

Supporting requirements never affect these; their coverage is reported
separately. No F1 is reported: precision is chunk-level and requirement
recall is requirement-level, so their harmonic mean would mix units.
- ``attribution@K`` = top-K chunks whose document and edition equal the golden
  source / chunks returned (``None`` for an empty ranking). It checks
  retrieved metadata only: no generated answer or citation is evaluated.

Aggregates are macro-averages over queries (each query weighs the same).
Malformed inputs raise ``EvaluationInputError``; nothing is silently skipped.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from backend.evaluation.golden import EvidenceRequirement, EvidenceSpan, GoldenQuery


class EvaluationInputError(ValueError):
    """An evaluation input is malformed (ranking, K, spans, or dataset)."""


@dataclass(frozen=True, slots=True)
class Interval:
    """``[start, end)`` on one physical page of the cleaned text."""

    page: int
    start: int
    end: int

    def __post_init__(self) -> None:
        if not (
            type(self.page) is int
            and type(self.start) is int
            and type(self.end) is int
            and self.page >= 1
            and 0 <= self.start < self.end
        ):
            raise EvaluationInputError(
                f"invalid interval page={self.page!r} [{self.start!r}:{self.end!r})"
            )


@dataclass(frozen=True, slots=True)
class RankedChunk:
    rank: int
    chunk_id: str
    document_id: str
    edition_id: str
    spans: tuple[Interval, ...]


def validate_ranking(ranking: Sequence[RankedChunk]) -> None:
    """Ranks are 1..n in order and chunk ids are unique.

    Raises:
        EvaluationInputError: Malformed ranking.
    """
    seen: set[str] = set()
    for position, chunk in enumerate(ranking, start=1):
        if chunk.rank != position:
            raise EvaluationInputError(
                f"rank {chunk.rank!r} at position {position}: ranks must be 1..n in order"
            )
        if chunk.chunk_id in seen:
            raise EvaluationInputError(f"chunk {chunk.chunk_id} is ranked twice")
        seen.add(chunk.chunk_id)


def _check_k(k: object) -> int:
    if type(k) is not int or k < 1:
        raise EvaluationInputError(f"K must be a positive integer, not {k!r}")
    return k


# --- intervals -------------------------------------------------------------------


def union(intervals: Iterable[Interval]) -> dict[int, list[tuple[int, int]]]:
    """Merge intervals per page (overlapping or touching ranges become one)."""
    by_page: dict[int, list[tuple[int, int]]] = {}
    for iv in sorted(intervals, key=lambda i: (i.page, i.start, i.end)):
        ranges = by_page.setdefault(iv.page, [])
        if ranges and iv.start <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], iv.end))
        else:
            ranges.append((iv.start, iv.end))
    return by_page


def _covered(segment: Interval, merged: Mapping[int, list[tuple[int, int]]]) -> int:
    return sum(
        max(0, min(segment.end, end) - max(segment.start, start))
        for start, end in merged.get(segment.page, ())
    )


def overlaps(a: Interval, b: Interval) -> bool:
    return a.page == b.page and max(a.start, b.start) < min(a.end, b.end)


def span_intervals(span: EvidenceSpan) -> tuple[Interval, ...]:
    return tuple(Interval(s.page_number, s.start, s.end) for s in span.segments)


def alternative_coverage(
    span: EvidenceSpan, merged: Mapping[int, list[tuple[int, int]]]
) -> tuple[int, int]:
    """(covered characters, total characters) of one alternative."""
    segments = span_intervals(span)
    total = sum(s.end - s.start for s in segments)
    return sum(_covered(s, merged) for s in segments), total


# --- per query ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RequirementResult:
    requirement_id: str
    relevance: str
    coverage: float
    """Best alternative's covered fraction (0..1)."""
    touched: bool
    satisfied: bool
    satisfied_at_rank: int | None
    """Smallest rank at which the requirement became satisfied (within the
    ranking given), or None."""


@dataclass(frozen=True, slots=True)
class QueryMetrics:
    query_id: str
    k: int
    returned: int
    """Chunks returned within the top K (may be fewer than K)."""
    relevant_retrieved: int
    supporting_only_retrieved: int
    precision: float
    requirement_recall: float
    requirement_satisfaction: float
    hit: float
    reciprocal_rank: float
    first_relevant_rank: int | None
    essential_coverage: float
    supporting_coverage: float | None
    evidence_complete: bool
    attribution: float | None
    requirements: tuple[RequirementResult, ...]

    @property
    def essential(self) -> tuple[RequirementResult, ...]:
        return tuple(r for r in self.requirements if r.relevance == "essential")


def _touches(requirement: EvidenceRequirement, chunk: RankedChunk) -> bool:
    return any(
        overlaps(c, e)
        for span in requirement.alternatives
        for e in span_intervals(span)
        for c in chunk.spans
    )


def _requirement_result(
    requirement: EvidenceRequirement, ranking: Sequence[RankedChunk]
) -> RequirementResult:
    merged = union(iv for chunk in ranking for iv in chunk.spans)
    best = 0.0
    satisfied = False
    for span in requirement.alternatives:
        covered, total = alternative_coverage(span, merged)
        best = max(best, covered / total)
        satisfied = satisfied or covered == total
    satisfied_at = None
    if satisfied:
        for n in range(1, len(ranking) + 1):
            prefix = union(iv for chunk in ranking[:n] for iv in chunk.spans)
            if any(
                alternative_coverage(span, prefix)[0]
                == alternative_coverage(span, prefix)[1]
                for span in requirement.alternatives
            ):
                satisfied_at = n
                break
    return RequirementResult(
        requirement_id=requirement.requirement_id,
        relevance=requirement.relevance,
        coverage=best,
        touched=any(_touches(requirement, c) for c in ranking),
        satisfied=satisfied,
        satisfied_at_rank=satisfied_at,
    )


def evaluate_query(
    query: GoldenQuery,
    ranking: Sequence[RankedChunk],
    *,
    k: int,
    source: tuple[str, str],
) -> QueryMetrics:
    """Metrics for one query from its ranking, cut at ``k``.

    ``source`` is the golden (document_id, edition_id) for attribution.

    Raises:
        EvaluationInputError: Malformed ranking or K.
    """
    k = _check_k(k)
    validate_ranking(ranking)
    top = list(ranking[:k])
    essential = [r for r in query.evidence if r.relevance == "essential"]
    supporting = [r for r in query.evidence if r.relevance == "supporting"]
    if not essential:
        raise EvaluationInputError(f"{query.query_id} has no essential requirement")

    relevant = [c for c in top if any(_touches(r, c) for r in essential)]
    supporting_only = [
        c for c in top if c not in relevant and any(_touches(r, c) for r in supporting)
    ]
    results = tuple(_requirement_result(r, top) for r in query.evidence)
    ess = [r for r in results if r.relevance == "essential"]
    sup = [r for r in results if r.relevance == "supporting"]

    precision = len(relevant) / k
    first = next((c.rank for c in top if c in relevant), None)
    attributed = [(c.document_id, c.edition_id) == source for c in top]
    return QueryMetrics(
        query_id=query.query_id,
        k=k,
        returned=len(top),
        relevant_retrieved=len(relevant),
        supporting_only_retrieved=len(supporting_only),
        precision=precision,
        requirement_recall=sum(r.touched for r in ess) / len(ess),
        requirement_satisfaction=sum(r.satisfied for r in ess) / len(ess),
        hit=1.0 if first is not None else 0.0,
        reciprocal_rank=0.0 if first is None else 1.0 / first,
        first_relevant_rank=first,
        essential_coverage=statistics.fmean(r.coverage for r in ess),
        supporting_coverage=statistics.fmean(r.coverage for r in sup) if sup else None,
        evidence_complete=all(r.satisfied for r in ess),
        attribution=(sum(attributed) / len(attributed)) if attributed else None,
        requirements=results,
    )


# --- aggregation ---------------------------------------------------------------------

AGGREGATED = (
    "precision",
    "hit",
    "reciprocal_rank",
    "requirement_recall",
    "essential_coverage",
    "requirement_satisfaction",
    "evidence_complete",
)


def aggregate(results: Sequence[QueryMetrics]) -> dict[str, float | int | None]:
    """Macro-averages over queries. ``reciprocal_rank`` averages to MRR@K.

    ``supporting_coverage`` averages over queries that have supporting
    evidence, and ``attribution`` over queries with a non-empty ranking; their
    query counts are reported. An empty input raises (no score for nothing).

    Raises:
        EvaluationInputError: No results, or mixed K.
    """
    if not results:
        raise EvaluationInputError("no query results to aggregate")
    if len({r.k for r in results}) != 1:
        raise EvaluationInputError("query results were computed at different K")
    out: dict[str, float | int | None] = {"queries": len(results), "k": results[0].k}
    for name in AGGREGATED:
        out[name] = statistics.fmean(float(getattr(r, name)) for r in results)
    out["mrr"] = out.pop("reciprocal_rank")
    support = [
        r.supporting_coverage for r in results if r.supporting_coverage is not None
    ]
    out["supporting_coverage"] = statistics.fmean(support) if support else None
    out["queries_with_supporting"] = len(support)
    attribution = [r.attribution for r in results if r.attribution is not None]
    out["attribution"] = statistics.fmean(attribution) if attribution else None
    out["queries_with_results"] = len(attribution)
    return out
