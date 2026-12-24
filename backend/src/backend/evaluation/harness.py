"""Retrieval evaluation harness (AFT-015, step 3).

``evaluate`` runs every query of a golden dataset through a *ranker* (any
callable returning ranked chunks), scores it with ``metrics`` and classifies
it. The harness knows nothing about how ranking works: ``semantic_ranker``
adapts the AFT-014 ``SemanticRetriever``; ``lexical_ranker`` and
``hybrid_ranker`` adapt the AFT-016 retrievers; ``reranked_ranker`` adapts
the AFT-017 retrieve-then-rerank pipeline (its diagnostic depth D is the
reranked candidate pool, so "ranking miss" means "in the pool, below K").

Each query is ranked twice: at K (the scored run, also used for latency) and
at a deeper diagnostic depth D, only to tell ranking misses from evidence that
is not near the top at all. Exact search is deterministic, so the top K of the
deep run must equal the K run; a difference is recorded as a failure.

Failure classes (one per query, checked in this order):

- ``complete``: evidence complete in the top K (every essential requirement
  fully covered).
- ``ranking_miss``: not complete in the top K, but evidence complete within
  the top D. Only completeness at D counts: partial evidence at D does not
  make a ranking miss.
- ``partial``: some essential evidence covered in the top K, and still not
  complete within the top D (the deep run may hold more partial evidence).
- ``no_relevant_evidence_in_top_k``: no essential evidence covered in the top
  K, and not complete within the top D (some evidence may appear between K and
  D).
- ``evidence_missing_from_collection``: decided by evidence mapping, not by
  retrieval: no eligible chunk set of the collection can cover an essential
  requirement, so no ranker could succeed. Evidence that is merely not
  retrieved within D is **not** reported as absent from the collection.
- ``retrieval_error``: the ranker failed (message sanitized), or the K and D
  runs disagreed.

The classes describe what happened, not why: a miss can come from chunking,
contextual text, the query wording or the embedding model.

Holdout datasets are refused unless ``allow_holdout=True``: the holdout split
is for final evaluation only and is never used for tuning.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import psycopg

from backend.embeddings import EmbeddingInputError
from backend.evaluation.golden import GoldenDataset
from backend.evaluation.mapping import EvidenceMap
from backend.evaluation.metrics import (
    EvaluationInputError,
    Interval,
    QueryMetrics,
    RankedChunk,
    aggregate,
    evaluate_query,
)
from backend.ingestion.schema import bounded_text
from backend.retrieval import (
    HybridRequest,
    HybridRetriever,
    LexicalRequest,
    LexicalRetriever,
    RerankedRetriever,
    RetrievalError,
    RetrievalRequest,
    SemanticRetriever,
)
from backend.retrieval.__main__ import summarize
from backend.retrieval.models import ChunkSource

DEFAULT_K = 5
DEFAULT_DEPTH = 20

CLASSES = (
    "complete",
    "ranking_miss",
    "partial",
    "no_relevant_evidence_in_top_k",
    "evidence_missing_from_collection",
    "retrieval_error",
)


@dataclass(frozen=True, slots=True)
class Ranking:
    chunks: tuple[RankedChunk, ...]
    timings: Mapping[str, float | None] = field(default_factory=dict)
    """Stage latencies in ms (``encoding_ms``, ``database_ms``, ``total_ms``)."""


Ranker = Callable[[str, int], Ranking]
"""(query text, top_k) -> ranking of at most top_k chunks."""

RANKER_ERRORS = (RetrievalError, EmbeddingInputError)
"""Expected per-query failures; anything else is a bug and propagates."""


def semantic_ranker(
    retriever: SemanticRetriever,
    *,
    chunk_set_id: int,
    conn: psycopg.Connection,
    content_class: str | None = None,
) -> Ranker:
    """Rank with AFT-014 exact search over one collection, reusing ``conn``
    and the retriever's loaded model (no document is re-embedded).

    ``content_class`` uses the retriever's existing inclusion filter (only
    that class is searched); ``None`` searches every eligible chunk."""

    def rank(query: str, top_k: int) -> Ranking:
        response = retriever.search(
            RetrievalRequest(
                query=query,
                chunk_set_id=chunk_set_id,
                space_fingerprint=retriever.service.fingerprint,
                top_k=top_k,
                content_class=content_class,
            ),
            conn=conn,
        )
        return Ranking(
            chunks=tuple(
                RankedChunk(
                    rank=r.rank,
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    edition_id=r.edition_id,
                    spans=tuple(
                        Interval(s.page_number, s.start, s.end) for s in r.source_spans
                    ),
                )
                for r in response.results
            ),
            timings={
                "encoding_ms": response.timings.encoding_ms,
                "database_ms": response.timings.database_ms,
                "total_ms": response.timings.total_ms,
            },
        )

    return rank


def _ranked(rank: int, source: ChunkSource) -> RankedChunk:
    return RankedChunk(
        rank=rank,
        chunk_id=source.chunk_id,
        document_id=source.document_id,
        edition_id=source.edition_id,
        spans=tuple(
            Interval(s.page_number, s.start, s.end) for s in source.source_spans
        ),
    )


def _timings(timings) -> dict[str, float | None]:
    return {
        "encoding_ms": timings.encoding_ms,
        "database_ms": timings.database_ms,
        "total_ms": timings.total_ms,
    }


def lexical_ranker(
    retriever: LexicalRetriever, *, chunk_set_id: int, conn: psycopg.Connection
) -> Ranker:
    """Rank with AFT-016 full-text search. Fewer than ``top_k`` matches, or
    none, is passed through as is: never padded (metrics still divide
    precision by K)."""

    def rank(query: str, top_k: int) -> Ranking:
        response = retriever.search(
            LexicalRequest(query=query, chunk_set_id=chunk_set_id, top_k=top_k),
            conn=conn,
        )
        return Ranking(
            chunks=tuple(_ranked(r.rank, r.source) for r in response.results),
            timings=_timings(response.timings),
        )

    return rank


def hybrid_ranker(
    retriever: HybridRetriever,
    *,
    chunk_set_id: int,
    conn: psycopg.Connection,
    candidate_k: int,
    rank_constant: int,
) -> Ranker:
    """Rank with AFT-016 RRF fusion. ``candidate_k`` is fixed for every
    ``top_k`` (including the diagnostic depth, which must not exceed it), so
    the top K of a deeper run is the K run."""

    def rank(query: str, top_k: int) -> Ranking:
        response = retriever.search(
            HybridRequest(
                query=query,
                chunk_set_id=chunk_set_id,
                space_fingerprint=retriever.service.fingerprint,
                top_k=top_k,
                candidate_k=candidate_k,
                rank_constant=rank_constant,
            ),
            conn=conn,
        )
        return Ranking(
            chunks=tuple(_ranked(r.rank, r.source) for r in response.results),
            timings=_timings(response.timings),
        )

    return rank


def reranked_ranker(
    retriever: RerankedRetriever,
    *,
    request: Callable[[str], RetrievalRequest | HybridRequest],
    candidate_depth: int,
    conn: psycopg.Connection,
) -> Ranker:
    """Rank with AFT-017 retrieve-then-rerank. ``request(query)`` builds the
    base request (its ``top_k`` is the retrieval depth); the candidate pool is
    fixed for every ``top_k``, so a deeper run's top K is the K run, and the
    harness's diagnostic depth must not exceed ``candidate_depth`` (deeper
    ranks do not exist: the pool is the whole reranked list)."""

    def rank(query: str, top_k: int) -> Ranking:
        response = retriever.search(
            request(query), top_k=top_k, candidate_depth=candidate_depth, conn=conn
        )
        return Ranking(
            chunks=tuple(_ranked(r.rank, r.source) for r in response.results),
            timings={
                "encoding_ms": response.timings.encoding_ms,
                "database_ms": response.timings.database_ms,
                "retrieval_ms": response.timings.retrieval_ms,
                "rerank_ms": response.timings.rerank_ms,
                "total_ms": response.timings.total_ms,
            },
        )

    return rank


@dataclass(frozen=True, slots=True)
class QueryOutcome:
    query_id: str
    category: str
    difficulty: str
    classification: str
    metrics: QueryMetrics | None
    """Metrics at K (None for missing evidence or a retrieval error)."""
    complete_at_depth: bool | None
    satisfied_at_rank: Mapping[str, int | None]
    """Essential requirement id -> first rank (≤ D) at which it was satisfied."""
    unsatisfied_essential_at_k: tuple[str, ...]
    """Essential requirements not fully covered in the top K (retrieval)."""
    not_coverable_in_collection: tuple[str, ...]
    """Essential requirements no eligible chunk can cover (collection)."""
    retrieved: tuple[str, ...]
    """Top-K chunk ids."""
    timings: Mapping[str, float | None]
    error: str | None = None


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    k: int
    depth: int
    outcomes: tuple[QueryOutcome, ...]
    wall_seconds: float

    @property
    def scored(self) -> tuple[QueryOutcome, ...]:
        return tuple(o for o in self.outcomes if o.metrics is not None)


def _classify(at_k: QueryMetrics, at_depth: QueryMetrics) -> str:
    if at_k.evidence_complete:
        return "complete"
    if at_depth.evidence_complete:
        return "ranking_miss"
    if any(r.coverage > 0 for r in at_k.essential):
        return "partial"
    return "no_relevant_evidence_in_top_k"


def evaluate(
    dataset: GoldenDataset,
    ranker: Ranker,
    evidence: EvidenceMap,
    *,
    k: int = DEFAULT_K,
    depth: int = DEFAULT_DEPTH,
    allow_holdout: bool = False,
) -> EvaluationRun:
    """Rank, score and classify every query of ``dataset``.

    Raises:
        EvaluationInputError: Holdout data without ``allow_holdout``, K or
            depth invalid, or a malformed ranking from the ranker.
    """
    if type(k) is not int or type(depth) is not int or not 1 <= k <= depth:
        raise EvaluationInputError(
            f"need 1 <= K <= depth, got K={k!r}, depth={depth!r}"
        )
    if not allow_holdout and any(q.split == "holdout" for q in dataset.queries):
        raise EvaluationInputError(
            "holdout queries are for final evaluation only and are refused here"
        )
    source = (
        evidence.collection.document_id,
        evidence.collection.edition_id,
    )
    started = time.perf_counter()
    outcomes = []
    for query in dataset.queries:
        base = {
            "query_id": query.query_id,
            "category": query.category,
            "difficulty": query.difficulty,
        }
        if query.query_id in evidence.unresolved:
            outcomes.append(
                QueryOutcome(
                    **base,
                    classification="evidence_missing_from_collection",
                    metrics=None,
                    complete_at_depth=None,
                    satisfied_at_rank={},
                    unsatisfied_essential_at_k=(),
                    not_coverable_in_collection=evidence.unresolved[query.query_id],
                    retrieved=(),
                    timings={},
                )
            )
            continue
        try:
            scored = ranker(query.query, k)
            deep = ranker(query.query, depth)
        except RANKER_ERRORS as error:
            outcomes.append(
                QueryOutcome(
                    **base,
                    classification="retrieval_error",
                    metrics=None,
                    complete_at_depth=None,
                    satisfied_at_rank={},
                    unsatisfied_essential_at_k=(),
                    not_coverable_in_collection=(),
                    retrieved=(),
                    timings={},
                    error=bounded_text(f"{type(error).__name__}: {error}", 300),
                )
            )
            continue
        if len(scored.chunks) > k or len(deep.chunks) > depth:
            raise EvaluationInputError(
                f"{query.query_id}: ranker returned too many chunks"
            )
        at_k = evaluate_query(query, scored.chunks, k=k, source=source)
        at_depth = evaluate_query(query, deep.chunks, k=depth, source=source)
        error = None
        if [c.chunk_id for c in deep.chunks[:k]] != [c.chunk_id for c in scored.chunks]:
            error = (
                "top K differs between the K and depth runs (non-deterministic ranking)"
            )
        outcomes.append(
            QueryOutcome(
                **base,
                classification="retrieval_error"
                if error
                else _classify(at_k, at_depth),
                metrics=None if error else at_k,
                complete_at_depth=at_depth.evidence_complete,
                satisfied_at_rank={
                    r.requirement_id: r.satisfied_at_rank for r in at_depth.essential
                },
                unsatisfied_essential_at_k=tuple(
                    r.requirement_id for r in at_k.essential if not r.satisfied
                ),
                not_coverable_in_collection=(),
                retrieved=tuple(c.chunk_id for c in scored.chunks),
                timings=dict(scored.timings),
                error=error,
            )
        )
    return EvaluationRun(k, depth, tuple(outcomes), time.perf_counter() - started)


# --- report -------------------------------------------------------------------------


def _group(run: EvaluationRun, key: str) -> dict[str, Any]:
    groups: dict[str, list[QueryMetrics]] = {}
    for o in run.scored:
        groups.setdefault(getattr(o, key), []).append(o.metrics)
    return {name: aggregate(items) for name, items in sorted(groups.items())}


RERANK_STAGES = ("retrieval_ms", "rerank_ms")
"""Extra stages reported only by reranked rankers (AFT-017)."""


def _latency(run: EvaluationRun) -> dict[str, Any]:
    """Median/P95 per stage. The AFT-017 reranking stages appear only when a
    ranker reported them, so earlier reports keep their exact shape."""
    out = {}
    for stage in ("encoding_ms", "database_ms", "total_ms", *RERANK_STAGES):
        samples = [
            o.timings[stage] for o in run.scored if o.timings.get(stage) is not None
        ]
        if stage in RERANK_STAGES and not samples:
            continue
        out[stage] = summarize(samples) if samples else None
    return out


def build_report(
    run: EvaluationRun,
    *,
    dataset: GoldenDataset,
    dataset_sha256: str,
    evidence: EvidenceMap,
    provenance: Mapping[str, str] | None,
    model: Mapping[str, Any],
) -> dict[str, Any]:
    """A JSON-serializable, reproducible description of the run and its results.

    Contains ids, hashes, configuration, metrics and failures; no chunk text.
    """
    collection = evidence.collection
    splits = sorted({q.split for q in dataset.queries})
    stage = "final-holdout" if splits == ["holdout"] else "development"
    classes = {
        c: [o.query_id for o in run.outcomes if o.classification == c] for c in CLASSES
    }
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "story": (
            "AFT-015 final holdout evaluation"
            if stage == "final-holdout"
            else "AFT-015 development evaluation"
        ),
        "evaluation_stage": stage,
        "dataset": {
            "dataset_id": dataset.dataset_id,
            "schema_version": dataset.schema_version,
            "sha256": dataset_sha256,
            "queries": len(dataset.queries),
            "splits": sorted({q.split for q in dataset.queries}),
        },
        "collection": {
            **{k: v for k, v in asdict(collection).items() if k != "chunking_config"},
            "chunking_config": dict(collection.chunking_config),
            "text_basis_sha256": [s.text_basis.sha256 for s in dataset.sources],
            "provenance_chain": dict(provenance)
            if provenance
            else "not verified (checkpoint files not supplied)",
            "text_agreement_checks": evidence.text_checks,
        },
        "embedding": dict(model),
        "retrieval": {
            "method": "exact cosine distance (pgvector, AFT-014 SemanticRetriever)",
            "top_k": run.k,
            "diagnostic_depth": run.depth,
            "filters": None,
        },
        "aggregate": aggregate([o.metrics for o in run.scored]) if run.scored else None,
        "by_category": _group(run, "category"),
        "by_difficulty": _group(run, "difficulty"),
        "classes": {
            c: {"count": len(ids), "queries": ids} for c, ids in classes.items()
        },
        "latency_ms": _latency(run),
        "wall_seconds": round(run.wall_seconds, 3),
        "queries": [
            {
                "query_id": o.query_id,
                "category": o.category,
                "difficulty": o.difficulty,
                "classification": o.classification,
                "complete_at_depth": o.complete_at_depth,
                "unsatisfied_essential_at_k": list(o.unsatisfied_essential_at_k),
                "not_coverable_in_collection": list(o.not_coverable_in_collection),
                "satisfied_at_rank": dict(o.satisfied_at_rank),
                "retrieved": list(o.retrieved),
                "evidence_chunks": {
                    m.requirement_id: {
                        "relevance": m.relevance,
                        "alternatives": [list(a.chunk_ids) for a in m.alternatives],
                    }
                    for m in evidence.requirements.get(o.query_id, ())
                },
                "metrics": None
                if o.metrics is None
                else {
                    **{
                        k: v
                        for k, v in asdict(o.metrics).items()
                        if k != "requirements"
                    },
                    "requirements": [asdict(r) for r in o.metrics.requirements],
                },
                "timings": dict(o.timings),
                "error": o.error,
            }
            for o in run.outcomes
        ],
        "limitations": [
            "Retrieval only: no generated answer or citation was evaluated.",
            "Attribution checks retrieved chunk metadata, not answer citations; "
            "with a single-document collection it checks metadata integrity.",
            "A requirement is satisfied only when one alternative is covered "
            "completely; coverage reports partial overlap.",
            "Evidence not retrieved within the diagnostic depth is not claimed to "
            "be absent from the collection; only evidence mapping decides that.",
            "No F1 is reported: precision is chunk-level and requirement recall is "
            "requirement-level.",
            "Failure classes describe outcomes, not causes.",
            f"{len(dataset.queries)} {' and '.join(splits)} questions on one "
            "publication: small-sample, single-run measurements with no "
            "confidence intervals.",
            "Latency is local and single-user; not a service-level measurement.",
        ],
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def render_markdown(report: Mapping[str, Any]) -> str:
    """A human-readable summary of ``build_report``'s output."""
    agg = report["aggregate"] or {}
    c = report["collection"]
    lines = [
        f"# Retrieval evaluation: {report['dataset']['dataset_id']}",
        "",
        f"Generated {report['generated_at']} ({report['story']}). Retrieval only: no "
        "generated answer or citation was evaluated.",
        "",
        "## Configuration",
        "",
        f"- Dataset: `{report['dataset']['dataset_id']}` ({report['dataset']['queries']} "
        f"queries, splits {report['dataset']['splits']}), SHA-256 `{report['dataset']['sha256']}`",
        f"- Collection: chunk set {c['chunk_set_id']}, `{c['edition_id']}`, PDF "
        f"`{c['source_pdf_sha256'][:16]}…`, contextual checkpoint `{c['checkpoint_sha256'][:16]}…`",
        f"- Chunking: `{c['chunking_config_id']}` {c['chunking_config']}",
        f"- Provenance chain: {c['provenance_chain']}",
        f"- Text agreement checks: {c['text_agreement_checks']} overlaps, all equal",
        f"- Embedding: {report['embedding']}",
        f"- Retrieval: {report['retrieval']['method']}, top K = {report['retrieval']['top_k']}, "
        f"diagnostic depth = {report['retrieval']['diagnostic_depth']}, no filters",
        "",
        "## Aggregate (macro-averaged)",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for name in (
        "queries",
        "precision",
        "hit",
        "mrr",
        "requirement_recall",
        "essential_coverage",
        "requirement_satisfaction",
        "evidence_complete",
        "supporting_coverage",
        "queries_with_supporting",
        "attribution",
    ):
        lines.append(f"| {name} | {_fmt(agg.get(name))} |")
    lines += [
        "",
        "## Classification",
        "",
        "| Class | Count | Queries |",
        "|---|---|---|",
    ]
    for name, item in report["classes"].items():
        lines.append(
            f"| {name} | {item['count']} | {', '.join(item['queries']) or '-'} |"
        )
    for title, key in (
        ("By category", "by_category"),
        ("By difficulty", "by_difficulty"),
    ):
        lines += [
            "",
            f"## {title}",
            "",
            "| Group | n | P@K | Hit | MRR | Req. recall | Coverage | Req. satisfied "
            "| Complete |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for group, a in report[key].items():
            lines.append(
                f"| {group} | {a['queries']} | {_fmt(a['precision'])} | {_fmt(a['hit'])} | "
                f"{_fmt(a['mrr'])} | {_fmt(a['requirement_recall'])} | "
                f"{_fmt(a['essential_coverage'])} | {_fmt(a['requirement_satisfaction'])} | "
                f"{_fmt(a['evidence_complete'])} |"
            )
    lines += [
        "",
        "## Latency (ms, scored top-K run)",
        "",
        "| Stage | Median | P95 |",
        "|---|---|---|",
    ]
    for stage, s in report["latency_ms"].items():
        lines.append(
            f"| {stage} | {_fmt(s and s['median'])} | {_fmt(s and s['p95'])} |"
        )
    lines += [
        "",
        "## Per query",
        "",
        "| Query | Class | P@K | RR | Req. recall | Coverage | Req. satisfied "
        "| Unsatisfied at K | Not coverable in collection | Satisfied at rank (≤ D) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for q in report["queries"]:
        m = q["metrics"] or {}
        lines.append(
            f"| {q['query_id']} | {q['classification']} | {_fmt(m.get('precision'))} | "
            f"{_fmt(m.get('reciprocal_rank'))} | {_fmt(m.get('requirement_recall'))} | "
            f"{_fmt(m.get('essential_coverage'))} | "
            f"{_fmt(m.get('requirement_satisfaction'))} | "
            f"{', '.join(q['unsatisfied_essential_at_k']) or '-'} | "
            f"{', '.join(q['not_coverable_in_collection']) or '-'} | "
            f"{q['satisfied_at_rank'] or '-'} |"
        )
    lines += ["", "## Limitations", ""] + [
        f"- {item}" for item in report["limitations"]
    ]
    return "\n".join(lines) + "\n"
