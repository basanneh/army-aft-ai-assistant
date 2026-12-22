"""Retrieval configuration experiments (AFT-015, step 4).

Compares retrieval depths and content-class filtering on the **development**
golden dataset with the step 3 harness, against one fixed collection and
embedding space. Nothing is re-embedded and the collection is only read.

Configurations:

- **Unfiltered, K ∈ {1, 3, 5, 10, 20}.** Quality comes from one real top-100
  exact search per query, sliced to each K (exact search is deterministic:
  the top K of a deeper search is the top-K search). Latency is measured
  separately with real top-K requests per K, never from slices.
- **Exercise only, K ∈ {5, 10}.** The retriever's existing inclusion filter
  (``content_class="exercise"``): real searches for quality and latency.
- **Excluding contents and index, K ∈ {5, 10}** — an **offline diagnostic**.
  The retriever has no exclusion filter, and none is added for this
  experiment: the cached top-100 ranking is filtered after retrieval and
  re-ranked. It is valid only where at least the diagnostic depth of chunks
  survives in the top 100; the report says so per query.

Relevance labels are identical in every configuration. A filter can make a
requirement unreachable (all its evidence is in excluded classes); that is
reported as a filter-induced failure, not as missing evidence.

Context size is the sum of retrieved chunk texts in characters and in BGE
WordPiece tokens (the embedding tokenizer): an estimate of LLM context, not
an LLM token count.

Usage (from ``backend/``, PG* variables available)::

    HF_HUB_OFFLINE=1 uv run --group embeddings python -m backend.evaluation.experiments \\
        [--baseline ../reports/evaluation/<step-3 report>.json] [--out ../reports/evaluation]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psycopg

from backend.database import connect
from backend.embeddings import EmbeddingService
from backend.evaluation.golden import GoldenDataset
from backend.evaluation.harness import (
    CLASSES,
    EvaluationRun,
    Ranker,
    Ranking,
    _group,
    evaluate,
    semantic_ranker,
)
from backend.evaluation.mapping import (
    CollectionChunk,
    EvidenceMap,
    check_identity,
    load_chunks,
    map_evidence,
    resolve_collection,
)
from backend.evaluation.metrics import (
    EvaluationInputError,
    aggregate,
    alternative_coverage,
    union,
)
from backend.evaluation.splits import load_development
from backend.ingestion.chunking_strategies import ChunkingConfig
from backend.retrieval import RetrievalRequest, SemanticRetriever
from backend.retrieval.__main__ import summarize
from backend.retrieval.models import RetrievalDatabaseError
from backend.retrieval.semantic import read_only_transaction
from backend.vector_store.ingest import _sanitized

logger = logging.getLogger("backend.evaluation.experiments")

KS = (1, 3, 5, 10, 20)
FILTER_KS = (5, 10)
DEPTH = 20
CACHE_DEPTH = 100
EXCLUDED_CLASSES = ("contents", "index")
TARGETS = ("atp-d004", "atp-d010", "atp-d015", "atp-d016", "atp-d017",
           "atp-d020", "atp-d025", "atp-d027", "atp-d028")  # fmt: skip
WARMUP = 2

_CLASSES_SQL = """
SELECT chunk_id, content_class FROM aft.chunks WHERE chunk_set_id = %(chunk_set_id)s
"""


def load_content_classes(conn: psycopg.Connection, chunk_set_id: int) -> dict[str, str]:
    with _sanitized(RetrievalDatabaseError), read_only_transaction(conn) as cur:
        cur.execute(_CLASSES_SQL, {"chunk_set_id": chunk_set_id}, prepare=False)
        return {r["chunk_id"]: r["content_class"] for r in cur.fetchall()}


# --- rankers -----------------------------------------------------------------------


def cache_rankings(
    dataset: GoldenDataset, ranker: Ranker, depth: int = CACHE_DEPTH
) -> dict[str, Ranking]:
    """One deep ranking per query (query text -> ranking)."""
    return {q.query: ranker(q.query, depth) for q in dataset.queries}


def sliced(cache: Mapping[str, Ranking]) -> Ranker:
    """Serve the top ``k`` of a cached ranking (quality only: no timings)."""

    def rank(query: str, top_k: int) -> Ranking:
        return Ranking(cache[query].chunks[:top_k])

    return rank


def excluding(
    cache: Mapping[str, Ranking],
    classes: Mapping[str, str],
    excluded: Iterable[str] = EXCLUDED_CLASSES,
) -> Ranker:
    """Offline diagnostic: drop chunks of excluded classes from a cached
    ranking and renumber ranks. Not a production filter."""
    excluded = frozenset(excluded)

    def rank(query: str, top_k: int) -> Ranking:
        kept = [c for c in cache[query].chunks if classes[c.chunk_id] not in excluded]
        return Ranking(
            tuple(replace(c, rank=i) for i, c in enumerate(kept[:top_k], start=1))
        )

    return rank


def exclusion_sufficiency(
    cache: Mapping[str, Ranking],
    classes: Mapping[str, str],
    *,
    need: int = DEPTH,
    excluded: Iterable[str] = EXCLUDED_CLASSES,
    cache_depth: int = CACHE_DEPTH,
) -> dict[str, int]:
    """Query text -> chunks surviving exclusion in the cache, for queries where
    fewer than ``need`` survive from a full (``cache_depth``) cache, i.e.
    where the offline diagnostic is not valid. Empty means valid everywhere."""
    excluded = frozenset(excluded)
    short = {}
    for query, ranking in cache.items():
        kept = sum(classes[c.chunk_id] not in excluded for c in ranking.chunks)
        if kept < need and len(ranking.chunks) == cache_depth:
            short[query] = kept
    return short


def unreachable(
    dataset: GoldenDataset,
    evidence: EvidenceMap,
    chunks: Mapping[str, CollectionChunk],
    classes: Mapping[str, str],
    allowed: Callable[[str], bool],
) -> dict[str, tuple[str, ...]]:
    """Query id -> essential requirements that the allowed-class chunks cannot
    fully cover (in any alternative). Only the chunks overlapping an
    alternative matter, and they need not all be allowed: the allowed ones
    must cover it completely."""
    out = {}
    for query in dataset.queries:
        lost = []
        for requirement, mapped in zip(
            query.evidence, evidence.requirements[query.query_id], strict=True
        ):
            if requirement.relevance != "essential":
                continue
            reachable = False
            for span, alternative in zip(
                requirement.alternatives, mapped.alternatives, strict=True
            ):
                kept = [
                    iv
                    for cid in alternative.chunk_ids
                    if allowed(classes[cid])
                    for iv in chunks[cid].spans
                ]
                covered, total = alternative_coverage(span, union(kept))
                reachable = reachable or covered == total
            if not reachable:
                lost.append(requirement.requirement_id)
        if lost:
            out[query.query_id] = tuple(lost)
    return out


# --- measurements ------------------------------------------------------------------


def context_size(
    run: EvaluationRun, chunk_tokens: Mapping[str, int], chunk_chars: Mapping[str, int]
) -> dict[str, Any]:
    """Summed size of each query's top-K chunk texts (scored queries)."""
    tokens = [sum(chunk_tokens[c] for c in o.retrieved) for o in run.scored]
    chars = [sum(chunk_chars[c] for c in o.retrieved) for o in run.scored]
    return {
        "bge_tokens": _spread(tokens),
        "characters": _spread(chars),
        "note": "BGE WordPiece tokens of chunk text: an estimate, not LLM tokens",
    }


def _spread(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "median": round(float(np.median(array)), 1),
        "p95": round(float(np.percentile(array, 95)), 1),
        "max": round(float(array.max()), 1),
    }


def time_requests(
    retriever: SemanticRetriever,
    conn: psycopg.Connection,
    *,
    chunk_set_id: int,
    queries: Sequence[str],
    k: int,
    content_class: str | None = None,
) -> dict[str, Any]:
    """Real top-``k`` requests, one per query after warm-ups (reused connection)."""

    def search(text: str):
        return retriever.search(
            RetrievalRequest(
                query=text,
                chunk_set_id=chunk_set_id,
                space_fingerprint=retriever.service.fingerprint,
                top_k=k,
                content_class=content_class,
            ),
            conn=conn,
        )

    for text in queries[:WARMUP]:
        search(text)
    timings = [search(text).timings for text in queries]
    return {
        stage: summarize([getattr(t, stage) for t in timings])
        for stage in ("encoding_ms", "database_ms", "total_ms")
    }


def summarize_run(run: EvaluationRun) -> dict[str, Any]:
    return {
        "aggregate": aggregate([o.metrics for o in run.scored]),
        "by_category": _group(run, "category"),
        "by_difficulty": _group(run, "difficulty"),
        "classes": {
            c: [o.query_id for o in run.outcomes if o.classification == c]
            for c in CLASSES
        },
        "per_query": {
            o.query_id: {
                "classification": o.classification,
                "unsatisfied_essential_at_k": list(o.unsatisfied_essential_at_k),
                "satisfied_at_rank": dict(o.satisfied_at_rank),
                "retrieved": list(o.retrieved),
            }
            for o in run.outcomes
        },
    }


def compare_with_baseline(
    summary: Mapping[str, Any], baseline: Mapping[str, Any]
) -> dict[str, Any]:
    """Does a K=5 summary reproduce a step 3 report exactly?"""
    same_rankings = all(
        summary["per_query"][q["query_id"]]["retrieved"] == q["retrieved"]
        for q in baseline["queries"]
    )
    agg, old = summary["aggregate"], baseline["aggregate"]
    same_metrics = all(agg[name] == old[name] for name in old)
    return {
        "baseline_generated_at": baseline["generated_at"],
        "rankings_identical": same_rankings,
        "aggregate_identical": same_metrics,
    }


# --- experiment ---------------------------------------------------------------------


def run_experiments(
    dataset: GoldenDataset,
    retriever: SemanticRetriever,
    conn: psycopg.Connection,
    evidence: EvidenceMap,
    *,
    chunks: Mapping[str, CollectionChunk],
    classes: Mapping[str, str],
    chunk_tokens: Mapping[str, int],
    chunk_chars: Mapping[str, int],
) -> dict[str, Any]:
    if any(q.split != "development" for q in dataset.queries):
        raise EvaluationInputError("experiments use the development split only")
    chunk_set_id = evidence.collection.chunk_set_id
    base = semantic_ranker(retriever, chunk_set_id=chunk_set_id, conn=conn)
    cache = cache_rankings(dataset, base)
    queries = [q.query for q in dataset.queries]
    configs: dict[str, Any] = {}

    for k in KS:
        run = evaluate(dataset, sliced(cache), evidence, k=k, depth=max(DEPTH, k))
        configs[f"unfiltered-k{k}"] = {
            "filter": None,
            "k": k,
            "quality_source": f"real top-{CACHE_DEPTH} exact search, sliced to K",
            **summarize_run(run),
            "context": context_size(run, chunk_tokens, chunk_chars),
            "latency_ms": time_requests(
                retriever, conn, chunk_set_id=chunk_set_id, queries=queries, k=k
            ),
        }

    exercise = semantic_ranker(
        retriever, chunk_set_id=chunk_set_id, conn=conn, content_class="exercise"
    )
    exercise_unreachable = unreachable(
        dataset, evidence, chunks, classes, lambda c: c == "exercise"
    )
    for k in FILTER_KS:
        run = evaluate(dataset, exercise, evidence, k=k, depth=DEPTH)
        configs[f"exercise-only-k{k}"] = {
            "filter": "content_class = exercise (existing inclusion filter)",
            "k": k,
            "quality_source": "real filtered exact search",
            "unreachable_essential": exercise_unreachable,
            **summarize_run(run),
            "context": context_size(run, chunk_tokens, chunk_chars),
            "latency_ms": time_requests(
                retriever,
                conn,
                chunk_set_id=chunk_set_id,
                queries=queries,
                k=k,
                content_class="exercise",
            ),
        }

    short = exclusion_sufficiency(cache, classes)
    excluded_unreachable = unreachable(
        dataset, evidence, chunks, classes, lambda c: c not in EXCLUDED_CLASSES
    )
    for k in FILTER_KS:
        run = evaluate(dataset, excluding(cache, classes), evidence, k=k, depth=DEPTH)
        configs[f"exclude-contents-index-k{k}"] = {
            "filter": "OFFLINE DIAGNOSTIC: contents and index removed after retrieval",
            "k": k,
            "quality_source": f"cached top-{CACHE_DEPTH}, filtered and re-ranked",
            "diagnostic_valid": not short,
            "insufficient_queries": short,
            "unreachable_essential": excluded_unreachable,
            **summarize_run(run),
            "context": context_size(run, chunk_tokens, chunk_chars),
            "latency_ms": None,
        }
    return configs


def render(report: Mapping[str, Any]) -> str:
    def f(v: Any) -> str:
        return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)

    cfg = report["configurations"]
    lines = [
        "# Retrieval configuration experiments (AFT-015 step 4)",
        "",
        f"Generated {report['generated_at']}. Development split only "
        f"({report['dataset']['queries']} queries, `{report['dataset']['sha256'][:16]}…`); "
        f"chunk set {report['collection']['chunk_set_id']}, space "
        f"`{report['collection']['space_fingerprint'][:16]}…`. Retrieval only.",
        "",
        f"Top-5 reproduces the step 3 baseline: {report.get('baseline_check', 'not checked')}",
        "",
        "## Quality",
        "",
        "| Config | P@K | Hit | MRR | Req. recall | Coverage | Req. satisfied | "
        "Complete | Supporting | Hard complete |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, c in cfg.items():
        a = c["aggregate"]
        hard = c["by_difficulty"].get("hard", {}).get("evidence_complete")
        lines.append(
            f"| {name} | {f(a['precision'])} | {f(a['hit'])} | {f(a['mrr'])} | "
            f"{f(a['requirement_recall'])} | {f(a['essential_coverage'])} | "
            f"{f(a['requirement_satisfaction'])} | {f(a['evidence_complete'])} | "
            f"{f(a['supporting_coverage'])} | {f(hard)} |"
        )
    lines += ["", "## Completeness by difficulty and category", ""]
    groups = sorted({g for c in cfg.values() for g in c["by_category"]})
    header = ["easy", "medium", "hard", *groups]
    lines += [
        "| Config | " + " | ".join(header) + " |",
        "|---" * (len(header) + 1) + "|",
    ]
    for name, c in cfg.items():
        cells = [
            c["by_difficulty"].get(g, {}).get("evidence_complete") for g in header[:3]
        ]
        cells += [c["by_category"].get(g, {}).get("evidence_complete") for g in groups]
        lines.append(f"| {name} | " + " | ".join(f(v) for v in cells) + " |")
    lines += ["", "## Context size and latency", "",
              "| Config | BGE tokens median / P95 | Characters median / P95 | "
              "Total ms median / P95 | Encoding ms median | Database ms median / P95 |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for name, c in cfg.items():
        t, ch, lat = (
            c["context"]["bge_tokens"],
            c["context"]["characters"],
            c["latency_ms"],
        )
        timing = (
            "offline (not timed)"
            if lat is None
            else f"{f(lat['total_ms']['median'])} / {f(lat['total_ms']['p95'])} | "
            f"{f(lat['encoding_ms']['median'])} | "
            f"{f(lat['database_ms']['median'])} / {f(lat['database_ms']['p95'])}"
        )
        if lat is None:
            timing += " | - | -"
        lines.append(
            f"| {name} | {f(t['median'])} / {f(t['p95'])} | {f(ch['median'])} / "
            f"{f(ch['p95'])} | {timing} |"
        )
    lines += ["", "## Target queries (class per configuration)", "",
              "| Query | " + " | ".join(cfg) + " |", "|---" * (len(cfg) + 1) + "|"]  # fmt: skip
    for q in report["targets"]:
        lines.append(
            f"| {q} | "
            + " | ".join(c["per_query"][q]["classification"] for c in cfg.values())
            + " |"
        )
    lines += ["", "## Filter reachability", ""]
    for name, c in cfg.items():
        if "unreachable_essential" in c:
            lines.append(
                f"- {name}: unreachable essential evidence {c['unreachable_essential'] or 'none'}"
            )
        if "diagnostic_valid" in c:
            lines.append(
                f"- {name}: diagnostic valid for every query: {c['diagnostic_valid']}"
            )
    lines += ["", "## Notes", "", *[f"- {n}" for n in report["notes"]]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.evaluation.experiments")
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[4] / "reports" / "evaluation",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    dataset, dataset_sha = load_development()
    service = EmbeddingService.load("bge-small", offline=True)
    retriever = SemanticRetriever(service)
    with connect() as conn:
        conn.autocommit = True
        collection = resolve_collection(
            conn,
            edition_id=dataset.sources[0].edition_id,
            chunking=ChunkingConfig(strategy="recursive", chunk_size=1000, overlap=0),
            space_fingerprint=service.fingerprint,
        )
        check_identity(dataset, collection)
        chunks = load_chunks(conn, collection.chunk_set_id)
        evidence = map_evidence(dataset, collection, chunks)
        classes = load_content_classes(conn, collection.chunk_set_id)
        tokens = {c.chunk_id: service.count_tokens(c.text) for c in chunks}
        chars = {c.chunk_id: len(c.text) for c in chunks}
        configs = run_experiments(
            dataset, retriever, conn, evidence,
            chunks={c.chunk_id: c for c in chunks},
            classes=classes, chunk_tokens=tokens, chunk_chars=chars,
        )  # fmt: skip

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "story": "AFT-015 step 4",
        "dataset": {
            "dataset_id": dataset.dataset_id,
            "sha256": dataset_sha,
            "queries": len(dataset.queries),
        },  # fmt: skip
        "collection": {
            "chunk_set_id": collection.chunk_set_id,
            "edition_id": collection.edition_id,
            "chunking_config_id": collection.chunking_config_id,
            "chunk_count": collection.chunk_count,
            "space_fingerprint": collection.space_fingerprint,
            "content_classes": dict(Counter(classes.values()).most_common()),
        },  # fmt: skip
        "targets": list(TARGETS),
        "configurations": configs,
        "notes": [
            "Development split only; the holdout split is not loaded.",
            "Unfiltered quality uses one real top-100 search per query, sliced to K; "
            "latency uses separate real top-K requests (one per query, 2 warm-ups).",
            "Exercise-only uses the retriever's existing inclusion filter.",
            "Excluding contents and index is an offline diagnostic over the cached "
            "top-100 ranking; it is not a supported filter and has no latency.",
            "Diagnostic depth 20 for every configuration (K=20: no ranking misses possible).",
            "Context sizes are BGE WordPiece estimates of chunk text, not LLM tokens.",
            "30 questions, single run: differences of one query are 0.033.",
        ],
    }
    if args.baseline is not None:
        report["baseline_check"] = compare_with_baseline(
            configs["unfiltered-k5"],
            json.loads(args.baseline.read_text(encoding="utf-8")),
        )
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = (
        f"experiments-{dataset.dataset_id}-{collection.chunking_config_id[:8]}-{stamp}"
    )
    (args.out / f"{name}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / f"{name}.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    print(f"Wrote {args.out / name}.{{json,md}}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
