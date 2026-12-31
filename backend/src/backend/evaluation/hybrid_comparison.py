"""Semantic, lexical and hybrid retrieval on the development split (AFT-016).

Runs every configuration in ``CONFIGS`` with the AFT-015 harness, mapping and
metrics, against the locked collection (recursive 1000, pinned BGE Small space).
Two different lexical methods are compared, alone and fused with semantic
retrieval: ``lexical`` and ``hybrid`` use PostgreSQL ``ts_rank_cd`` (the original
AFT-016 experiment), ``bm25`` and ``bm25-hybrid`` use BM25 (the follow-up).
Reports written before the follow-up contain ``ts_rank_cd`` only.
Every configuration uses real searches (no slicing), at diagnostic depth 20
(``max(20, K)``). Hybrid uses ``candidate_k = 20`` per method and
``rank_constant = 60``: experimental starting values, not a tuned or
production configuration. No hyperparameter search is performed.

**Only the development dataset is loaded** (``load_development``); the
holdout file is never opened.

Metric denominators (AFT-015, unchanged): Precision@K divides by K even when
fewer than K chunks are returned (no padding); Hit@K and MRR@K, requirement
recall, essential coverage, requirement satisfaction and evidence
completeness average over all scored queries; supporting coverage over
queries that have supporting evidence; attribution over queries with a
non-empty ranking. No F1.

Latency: the harness's real top-K request per query, after 2 warm-up
queries, on one reused connection. Context size: BGE WordPiece tokens of the
retrieved chunk texts (an estimate, not LLM tokens).

Usage (from ``backend/``, PG* variables in the environment)::

    HF_HUB_OFFLINE=1 uv run --group embeddings python -m backend.evaluation.hybrid_comparison \\
        [--baseline ../reports/evaluation/<step-4 experiments>.json] [--out ../reports/evaluation]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg

from backend.database import connect
from backend.embeddings import EmbeddingService
from backend.evaluation.__main__ import _EXPECTED, _describe
from backend.evaluation.experiments import (
    EXCLUDED_CLASSES,
    WARMUP,
    context_size,
    load_content_classes,
    summarize_run,
)
from backend.evaluation.golden import GoldenDataset
from backend.evaluation.harness import (
    CLASSES,
    RANKER_ERRORS,
    EvaluationRun,
    Ranker,
    _latency,
    evaluate,
    hybrid_ranker,
    lexical_ranker,
    semantic_ranker,
)
from backend.evaluation.mapping import (
    EvidenceMap,
    check_identity,
    load_chunks,
    map_evidence,
    resolve_collection,
)
from backend.evaluation.metrics import EvaluationInputError
from backend.evaluation.splits import load_development
from backend.ingestion.chunking_strategies import ChunkingConfig
from backend.ingestion.pdf_extractor import write_json_atomic
from backend.ingestion.schema import bounded_text
from backend.retrieval import (
    Bm25Retriever,
    HybridRetriever,
    LexicalRetriever,
    SemanticRetriever,
)
from backend.retrieval.bm25 import K1, B

logger = logging.getLogger("backend.evaluation.hybrid_comparison")

DEPTH = 20
CANDIDATE_K = 20
RANK_CONSTANT = 60
CONFIGS: tuple[tuple[str, str, int], ...] = (
    ("semantic-k5", "semantic", 5),
    ("semantic-k10", "semantic", 10),
    ("semantic-k20", "semantic", 20),
    ("lexical-k5", "lexical", 5),
    ("lexical-k10", "lexical", 10),
    ("hybrid-k5", "hybrid", 5),
    ("hybrid-k10", "hybrid", 10),
    ("bm25-k5", "bm25", 5),
    ("bm25-k10", "bm25", 10),
    ("bm25-k20", "bm25", 20),
    ("bm25-hybrid-k5", "bm25-hybrid", 5),
    ("bm25-hybrid-k10", "bm25-hybrid", 10),
    ("bm25-hybrid-k20", "bm25-hybrid", 20),
)
AFT015_COMPLETE = {"semantic-k5": 21, "semantic-k10": 25, "semantic-k20": 28}
"""AFT-015 development evidence completeness (of 30), as reported."""
TARGETS = ("atp-d004", "atp-d010")
ABBREVIATION = re.compile(r"\b[A-Z]{2,}\b|\b\d+-\d+(?:\.\d+)?\b")
"""Stated rule for "abbreviation or code" questions: an all-capitals word of
2+ letters (ATP, AFT) or a hyphenated number (7-22.02). The dataset has no
abbreviation category; this rule is a deterministic proxy."""


def rankers(
    method: str,
    *,
    semantic: SemanticRetriever,
    lexical: LexicalRetriever,
    hybrid: HybridRetriever,
    bm25: Bm25Retriever,
    bm25_hybrid: HybridRetriever,
    chunk_set_id: int,
    conn: psycopg.Connection,
) -> Ranker:
    if method == "semantic":
        return semantic_ranker(semantic, chunk_set_id=chunk_set_id, conn=conn)
    if method == "lexical":
        return lexical_ranker(lexical, chunk_set_id=chunk_set_id, conn=conn)
    if method == "bm25":
        return lexical_ranker(bm25, chunk_set_id=chunk_set_id, conn=conn)
    return hybrid_ranker(
        {"hybrid": hybrid, "bm25-hybrid": bm25_hybrid}[method],
        chunk_set_id=chunk_set_id,
        conn=conn,
        candidate_k=CANDIDATE_K,
        rank_constant=RANK_CONSTANT,
    )


def navigation(run: EvaluationRun, classes: Mapping[str, str]) -> dict[str, Any]:
    """Contents and index chunks in each query's top K."""
    per_query = {
        o.query_id: sum(classes[c] in EXCLUDED_CLASSES for c in o.retrieved)
        for o in run.outcomes
    }
    return {
        "chunks": sum(per_query.values()),
        "retrieved_chunks": sum(len(o.retrieved) for o in run.outcomes),
        "queries_affected": sorted(q for q, n in per_query.items() if n),
    }


def complete_ids(config: Mapping[str, Any]) -> set[str]:
    return set(config["classes"]["complete"])


def compare(configs: Mapping[str, Any], dataset: GoldenDataset) -> dict[str, Any]:
    """Per-question improvements and regressions against semantic at the same K."""
    out: dict[str, Any] = {}
    for k in (5, 10, 20):
        for method in ("lexical", "hybrid", "bm25", "bm25-hybrid"):
            if f"{method}-k{k}" not in configs:
                continue
            base = complete_ids(configs[f"semantic-k{k}"])
            other = complete_ids(configs[f"{method}-k{k}"])
            out[f"{method}-k{k}-vs-semantic-k{k}"] = {
                "improved": sorted(other - base),
                "regressed": sorted(base - other),
                "both_complete": len(base & other),
                "neither_complete": len(dataset.queries) - len(base | other),
            }
    return out


def question_changes(configs: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Every question whose missing essential evidence or best evidence rank
    differs from semantic retrieval at the same K. Completeness alone hides
    partial gains, losses and evidence that moved."""

    def state(entry: Mapping[str, Any], k: int) -> dict[str, Any]:
        ranks = [
            r for r in entry["satisfied_at_rank"].values() if r is not None and r <= k
        ]
        return {
            "missing": sorted(entry["unsatisfied_essential_at_k"]),
            "first_rank": min(ranks, default=None),
        }

    out: dict[str, list[dict[str, Any]]] = {}
    for method in ("bm25", "bm25-hybrid"):
        for k in (5, 10, 20):
            base = configs[f"semantic-k{k}"]["per_query"]
            changed = []
            for qid, entry in configs[f"{method}-k{k}"]["per_query"].items():
                old, new = base[qid], entry
                if "retrieval_error" in (old["classification"], new["classification"]):
                    continue
                before, after = state(old, k), state(new, k)
                if before != after:
                    lost = len(after["missing"]) - len(before["missing"])
                    effect = "loss" if lost > 0 else "gain" if lost < 0 else "moved"
                    changed.append(
                        {
                            "query_id": qid,
                            "effect": effect,
                            "semantic": before,
                            method: after,
                        }
                    )
            out[f"{method}-k{k}-vs-semantic-k{k}"] = changed
    return out


def index_resources(build: Callable[[], Bm25Retriever]) -> dict[str, Any]:
    """What a BM25 index costs. Time and memory come from separate builds,
    because tracing memory slows Python down."""
    started = time.perf_counter()
    retriever = build()
    build_ms = (time.perf_counter() - started) * 1000
    tracemalloc.start()
    try:
        kept = build()
        held, peak = tracemalloc.get_traced_memory()
        del kept
    finally:
        tracemalloc.stop()
    return {
        "chunks": len(retriever.index),
        "terms": retriever.index.terms,
        "postings": retriever.index.postings,
        "average_length": retriever.index.average_length,
        "k1": K1,
        "b": B,
        "build_ms": build_ms,
        "python_bytes_held": held,
        "python_bytes_peak": peak,
        "identity": asdict(retriever.identity),
    }


def subsets(dataset: GoldenDataset) -> dict[str, list[str]]:
    return {
        "terminology": [
            q.query_id for q in dataset.queries if q.category == "terminology"
        ],
        "abbreviation_or_code": [
            q.query_id for q in dataset.queries if ABBREVIATION.search(q.query)
        ],
        "multi_evidence": [
            q.query_id
            for q in dataset.queries
            if sum(r.relevance == "essential" for r in q.evidence) >= 2
        ],
    }


def subset_counts(
    configs: Mapping[str, Any], groups: Mapping[str, Sequence[str]]
) -> dict[str, dict[str, int]]:
    return {
        group: {
            name: len(set(ids) & complete_ids(config))
            for name, config in configs.items()
        }
        for group, ids in groups.items()
    }


def targets(configs: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        qid: {
            name: {
                "classification": config["per_query"][qid]["classification"],
                "satisfied_at_rank": config["per_query"][qid]["satisfied_at_rank"],
            }
            for name, config in configs.items()
        }
        for qid in TARGETS
        if all(qid in c["per_query"] for c in configs.values())
    }


BASELINE_KS = (5, 10, 20)
BASELINE_METRICS = (
    "precision", "hit", "mrr", "requirement_recall", "essential_coverage",
    "requirement_satisfaction", "evidence_complete",
)  # fmt: skip


def _bad_baseline(problem: str) -> EvaluationInputError:
    return EvaluationInputError(
        bounded_text(
            f"--baseline is not a usable AFT-015 step 4 experiments report: {problem}",
            500,
        )
    )


def _number(value: Any) -> bool:
    return type(value) in (int, float)  # bool excluded


def validate_baseline(baseline: Any, dataset: GoldenDataset) -> None:
    """Check an AFT-015 step 4 report before any model or database work.

    Raises:
        EvaluationInputError: A missing field, a wrong type, a missing
            ``unfiltered-k5/10/20`` configuration or metric, or query ids
            that differ from the development dataset.
    """
    if not isinstance(baseline, dict):
        raise _bad_baseline("the top level must be a JSON object")
    if not isinstance(baseline.get("generated_at"), str):
        raise _bad_baseline("'generated_at' must be a string")
    configs = baseline.get("configurations")
    if not isinstance(configs, dict):
        raise _bad_baseline("'configurations' must be an object")
    expected_ids = {q.query_id for q in dataset.queries}
    for k in BASELINE_KS:
        name = f"unfiltered-k{k}"
        config = configs.get(name)
        if not isinstance(config, dict):
            raise _bad_baseline(f"configuration '{name}' is missing")
        aggregate = config.get("aggregate")
        if not isinstance(aggregate, dict):
            raise _bad_baseline(f"'{name}.aggregate' must be an object")
        missing = [m for m in BASELINE_METRICS if not _number(aggregate.get(m))]
        if missing:
            raise _bad_baseline(f"'{name}.aggregate' lacks numeric {missing}")
        classes = config.get("classes")
        if not isinstance(classes, dict) or not isinstance(
            classes.get("complete"), list
        ):
            raise _bad_baseline(f"'{name}.classes.complete' must be a list")
        per_query = config.get("per_query")
        if not isinstance(per_query, dict):
            raise _bad_baseline(f"'{name}.per_query' must be an object")
        if set(per_query) != expected_ids:
            extra = sorted(set(per_query) - expected_ids)[:5]
            absent = sorted(expected_ids - set(per_query))[:5]
            raise _bad_baseline(
                f"'{name}' query ids differ from the development dataset "
                f"(unexpected {extra}, missing {absent})"
            )
        for qid, entry in per_query.items():
            retrieved = entry.get("retrieved") if isinstance(entry, dict) else None
            if not isinstance(retrieved, list) or not all(
                isinstance(c, str) for c in retrieved
            ):
                raise _bad_baseline(
                    f"'{name}.per_query.{qid}.retrieved' must be a list of ids"
                )


def historical_check(
    configs: Mapping[str, Any], baseline: Mapping[str, Any]
) -> dict[str, Any]:
    """Current semantic rankings against an AFT-015 step-4 report (independent:
    a different run on an earlier day)."""
    out = {"baseline_generated_at": baseline["generated_at"]}
    for k in (5, 10, 20):
        old = baseline["configurations"][f"unfiltered-k{k}"]
        new = configs[f"semantic-k{k}"]
        differing = sorted(
            q
            for q, entry in old["per_query"].items()
            if entry["retrieved"] != new["per_query"][q]["retrieved"]
        )
        out[f"k{k}"] = {
            "rankings_identical": not differing,
            "differing_queries": differing,
            "complete_then": len(old["classes"]["complete"]),
            "complete_now": len(new["classes"]["complete"]),
            "aggregate_identical": new["aggregate"] is not None
            and all(
                old["aggregate"][m] == new["aggregate"][m] for m in BASELINE_METRICS
            ),
        }
    return out


def run_comparison(
    dataset: GoldenDataset,
    evidence: EvidenceMap,
    conn: psycopg.Connection,
    *,
    semantic: SemanticRetriever,
    lexical: LexicalRetriever,
    hybrid: HybridRetriever,
    bm25: Bm25Retriever,
    bm25_hybrid: HybridRetriever,
    classes: Mapping[str, str],
    chunk_tokens: Mapping[str, int],
    chunk_chars: Mapping[str, int],
) -> dict[str, Any]:
    if any(q.split != "development" for q in dataset.queries):
        raise EvaluationInputError("the comparison uses the development split only")
    chunk_set_id = evidence.collection.chunk_set_id
    configs: dict[str, Any] = {}
    for name, method, k in CONFIGS:
        ranker = rankers(
            method, semantic=semantic, lexical=lexical, hybrid=hybrid,
            bm25=bm25, bm25_hybrid=bm25_hybrid,
            chunk_set_id=chunk_set_id, conn=conn,
        )  # fmt: skip
        warmup_failures = warm_up(ranker, dataset, k)
        run = evaluate(dataset, ranker, evidence, k=k, depth=max(DEPTH, k))
        configs[name] = {
            "method": method,
            "k": k,
            "depth": max(DEPTH, k),
            "candidate_k": CANDIDATE_K if "hybrid" in method else None,
            "rank_constant": RANK_CONSTANT if "hybrid" in method else None,
            "queries": {
                "attempted": len(run.outcomes),
                "scored": len(run.scored),
                "failed": len(run.outcomes) - len(run.scored),
            },
            "warmup_failures": warmup_failures,
            **summarize(run),
            "returned": {
                "fewer_than_k": sorted(
                    o.query_id for o in run.scored if len(o.retrieved) < k
                ),
                "zero": sorted(o.query_id for o in run.scored if not o.retrieved),
            },
            "navigation": navigation(run, classes),
            "context": (
                context_size(run, chunk_tokens, chunk_chars)
                if run.scored
                else {
                    "bge_tokens": None,
                    "characters": None,
                    "note": "unavailable: no scored queries",
                }
            ),  # fmt: skip
            "latency_ms": _latency(run),  # a stage is None without samples
        }
    return configs


def warm_up(ranker: Ranker, dataset: GoldenDataset, k: int) -> list[dict[str, str]]:
    """Unscored warm-up requests. An expected per-query failure (the harness's
    ``RANKER_ERRORS``) is recorded and the scored run still happens, where
    the same failure is classified per query; anything else propagates."""
    failures = []
    for query in dataset.queries[:WARMUP]:
        try:
            ranker(query.query, k)
        except RANKER_ERRORS as error:
            failures.append(
                {
                    "query_id": query.query_id,
                    "error": bounded_text(f"{type(error).__name__}: {error}", 300),
                }
            )
    return failures


def summarize(run: EvaluationRun) -> dict[str, Any]:
    """``summarize_run``, or, when no query was scored, the same shape with
    unavailable (``None``) metrics: never a measured zero."""
    if run.scored:
        return summarize_run(run)
    return {
        "aggregate": None,
        "by_category": {},
        "by_difficulty": {},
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


def render(report: Mapping[str, Any]) -> str:
    def f(v: Any) -> str:
        if v is None:
            return "–"
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    configs = report["configurations"]
    n = report["dataset"]["queries"]
    lines = [
        "# AFT-016 hybrid retrieval comparison (development split)",
        "",
        f"Generated {report['generated_at']}; dataset `{report['dataset']['dataset_id']}` "
        f"(`{report['dataset']['sha256'][:16]}…`, {n} questions); chunk set "
        f"{report['collection']['chunk_set_id']} ({report['collection']['chunk_count']} "
        f"chunks), space `{report['collection']['space_fingerprint'][:16]}…`.",
        "",
        "| Config | Complete | P@K | Hit@K | MRR@K | Req. recall | Ess. coverage | "
        "Req. satisfaction | Supporting cov. | Attribution |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, c in configs.items():
        a = c["aggregate"]
        complete = len(c["classes"]["complete"])
        if a is None:
            lines.append(
                f"| {name} | unavailable: 0 of {c['queries']['attempted']} queries "
                "scored | – | – | – | – | – | – | – | – |"
            )
            continue
        lines.append(
            f"| {name} | {complete}/{n} ({complete / n:.1%}) | {f(a['precision'])} | "
            f"{f(a['hit'])} | {f(a['mrr'])} | {f(a['requirement_recall'])} | "
            f"{f(a['essential_coverage'])} | {f(a['requirement_satisfaction'])} | "
            f"{f(a['supporting_coverage'])} (n={a['queries_with_supporting']}) | "
            f"{f(a['attribution'])} (n={a['queries_with_results']}) |"
        )
    lines += [
        "",
        "| Config | Classes | Fewer than K / zero | Navigation chunks (queries) | "
        "BGE tokens median / P95 | Total ms median / P95 | Database ms median / P95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in configs.items():
        counts = ", ".join(f"{k} {len(v)}" for k, v in c["classes"].items() if v)
        r, nav = c["returned"], c["navigation"]
        tokens = c["context"]["bge_tokens"] or {}
        total = c["latency_ms"]["total_ms"] or {}
        database = c["latency_ms"]["database_ms"] or {}
        lines.append(
            f"| {name} | {counts} | {len(r['fewer_than_k'])} / {len(r['zero'])} | "
            f"{nav['chunks']}/{nav['retrieved_chunks']} ({len(nav['queries_affected'])}) | "
            f"{f(tokens.get('median'))} / {f(tokens.get('p95'))} | "
            f"{f(total.get('median'))} / {f(total.get('p95'))} | "
            f"{f(database.get('median'))} / {f(database.get('p95'))} |"
        )
    failing = {
        name: (c["queries"], len(c["warmup_failures"]))
        for name, c in configs.items()
        if c["queries"]["failed"] or c["warmup_failures"]
    }
    if failing:
        lines += ["", "## Failures", ""]
        for name, (q, warm) in failing.items():
            lines.append(
                f"- **{name}:** {q['failed']} of {q['attempted']} queries failed "
                f"(scored {q['scored']}); {warm} warm-up failure(s)"
            )
    lines += ["", "## Improvements and regressions (evidence complete)", ""]
    for key, v in report["comparison"].items():
        lines.append(
            f"- **{key}:** improved {len(v['improved'])} {v['improved']}; regressed "
            f"{len(v['regressed'])} {v['regressed']}; both {v['both_complete']}, "
            f"neither {v['neither_complete']}"
        )
    lines += ["", "## Changed questions (essential evidence, BM25)", ""]
    for key, changed in report["question_changes"].items():
        lines.append(f"- **{key}:** {len(changed)} changed")
        method = key.partition("-k")[0]
        for c in changed:
            old, new = c["semantic"], c[method]
            lines.append(
                f"  - {c['query_id']} ({c['effect']}): missing {old['missing']} → "
                f"{new['missing']}, first evidence at rank {old['first_rank']} → "
                f"{new['first_rank']}"
            )
    r = report["bm25_index"]
    lines += [
        "",
        "## BM25 index",
        "",
        f"{r['chunks']} chunks, {r['terms']} terms, {r['postings']} postings; built in "
        f"{r['build_ms']:.1f} ms; {r['python_bytes_held'] / 1e6:.1f} MB held, "
        f"{r['python_bytes_peak'] / 1e6:.1f} MB peak while building (Python "
        "allocations).",
    ]
    lines += ["", "## Subsets (complete questions)", ""]
    for group, ids in report["subsets"].items():
        counts = ", ".join(
            f"{name} {c}" for name, c in report["subset_complete"][group].items()
        )
        lines.append(f"- **{group}** ({len(ids)}: {', '.join(ids)}): {counts}")
    lines += ["", "## Targets", ""]
    for qid, by_config in report["targets"].items():
        lines.append(f"- **{qid}:** " + "; ".join(
            f"{name} {v['classification']} {v['satisfied_at_rank']}"
            for name, v in by_config.items()
        ))  # fmt: skip
    if "historical_check" in report:
        lines += ["", "## Historical check (AFT-015 step 4 report)", ""]
        for key, v in report["historical_check"].items():
            lines.append(f"- {key}: {v}")
    lines += ["", "## Notes", "", *[f"- {note}" for note in report["notes"]]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.evaluation.hybrid_comparison"
    )
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[4] / "reports" / "evaluation",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    try:
        return _run(args)
    except _EXPECTED + RANKER_ERRORS + (json.JSONDecodeError,) as error:
        # Class and SQLSTATE only for database errors: no server message,
        # parameters, connection details or document text.
        logger.error("%s: %s", type(error).__name__, _describe(error))
        return 1


def _run(args: argparse.Namespace) -> int:
    baseline = (
        None
        if args.baseline is None
        else json.loads(args.baseline.read_text(encoding="utf-8"))
    )  # read first: a bad path fails before the model or the database
    dataset, dataset_sha = load_development()
    if baseline is not None:
        validate_baseline(baseline, dataset)  # before the model and the database
    service = EmbeddingService.load("bge-small", offline=True)
    semantic = SemanticRetriever(service)
    lexical = LexicalRetriever()
    hybrid = HybridRetriever(semantic, lexical)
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

        def build() -> Bm25Retriever:
            return Bm25Retriever.build(collection.chunk_set_id)

        resources = index_resources(build)
        bm25 = build()
        configs = run_comparison(
            dataset, evidence, conn,
            semantic=semantic, lexical=lexical, hybrid=hybrid, bm25=bm25,
            bm25_hybrid=HybridRetriever(semantic, bm25), classes=classes,
            chunk_tokens={c.chunk_id: service.count_tokens(c.text) for c in chunks},
            chunk_chars={c.chunk_id: len(c.text) for c in chunks},
        )  # fmt: skip

    groups = subsets(dataset)
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "story": "AFT-016",
        "evaluation_stage": "development",
        "dataset": {
            "dataset_id": dataset.dataset_id,
            "sha256": dataset_sha,
            "queries": len(dataset.queries),
        },
        "collection": {
            "chunk_set_id": collection.chunk_set_id,
            "edition_id": collection.edition_id,
            "chunking_config_id": collection.chunking_config_id,
            "chunk_count": collection.chunk_count,
            "space_fingerprint": collection.space_fingerprint,
        },
        "configurations": configs,
        "aft015_complete": AFT015_COMPLETE,
        "comparison": compare(configs, dataset),
        "question_changes": question_changes(configs),
        "bm25_index": resources,
        "subsets": groups,
        "subset_complete": subset_counts(configs, groups),
        "targets": targets(configs),
        "notes": [
            "Development split only; the holdout dataset is not loaded.",
            "Hybrid: candidate_k=20 per method, rank_constant=60 (experimental, "
            "untuned); RRF scores order results and are not probabilities.",
            "lexical and hybrid: PostgreSQL ts_rank_cd over to_tsvector('english', "
            "text), every query word required; not BM25.",
            f"bm25 and bm25-hybrid: BM25 (Lucene IDF, k1={K1}, b={B}, untuned) over the "
            "same stored lexemes, collection-wide statistics.",
            "Precision@K divides by K even when fewer than K chunks are returned.",
            "Latency: real top-K requests after 2 warm-ups, one reused connection.",
            "Context sizes are BGE WordPiece estimates of chunk text, not LLM tokens.",
            f"{len(dataset.queries)} questions, single run: one question is "
            f"{1 / len(dataset.queries):.3f}.",
            "abbreviation_or_code uses a stated regex proxy (no dataset category).",
        ],
    }
    if baseline is not None:
        report["historical_check"] = historical_check(configs, baseline)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = f"hybrid-comparison-{dataset.dataset_id}-{collection.chunking_config_id[:8]}-{stamp}"
    markdown = render(report)
    (args.out / f"{name}.md").write_text(markdown, encoding="utf-8")
    write_json_atomic(report, args.out / f"{name}.json")
    print(markdown)
    print(f"Wrote {args.out / name}.{{json,md}}", file=sys.stderr)
    failed = sorted(
        {
            q
            for config in configs.values()
            for cls in ("retrieval_error", "evidence_missing_from_collection")
            for q in config["classes"][cls]
        }
    )
    if failed:
        logger.error("Queries failed or lack evidence in a configuration: %s", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
