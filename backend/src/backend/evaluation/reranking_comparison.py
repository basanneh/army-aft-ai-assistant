"""Cross-encoder reranking on the development split (AFT-017).

Seven configurations, scored with the unchanged AFT-015 harness, mapping and
metrics against the locked collection (recursive 1000, pinned BGE Small
space):

=========================  ===============  =======
Configuration              Candidate depth  Final K
=========================  ===============  =======
semantic-k5/k10/k20        (no reranking)   5/10/20
semantic-rerank-c10-k5     10               5
semantic-rerank-c20-k5     20               5
semantic-rerank-c20-k10    20               10
hybrid-rerank-c20-k10      20 fused         10
=========================  ===============  =======

Hybrid keeps ``candidate_k = 20`` per method and ``rank_constant = 60``.
Reranking uses batch size 16. No hyperparameter search is performed.

**Diagnostic depth.** Semantic baselines keep D = ``max(20, K)``. A reranked
configuration's D is its candidate pool (10 or 20): deeper ranks do not
exist, and the pool is never enlarged to fit the harness. So for a reranked
configuration ``ranking_miss`` means "complete within the pool, cut by K".

**Scoring once.** The harness ranks each query twice (K and D), and
``c20-k5`` and ``c20-k10`` share a pool. Quality runs use
:class:`MemoReranker`, an evaluation-only memo keyed by the query and the
exact candidate list (keys and text hashes), so identical pairs are scored
once. It is not part of the production retrieval path. Latency is measured
separately on the **uncached** request path (real retrieval and reranking,
after 2 warm-ups), and that pass's final rankings are compared with the
memoized ones.

**Only the development dataset is loaded** (``load_development``); the
holdout file is never opened.

Usage (from ``backend/``, PG* variables in the environment)::

    HF_HUB_OFFLINE=1 uv run --group embeddings python -m backend.evaluation.reranking_comparison \\
        [--baseline ../reports/evaluation/<AFT-016 hybrid-comparison>.json] [--out ../reports/evaluation]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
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
)
from backend.evaluation.golden import GoldenDataset, GoldenQuery
from backend.evaluation.harness import (
    RANKER_ERRORS,
    EvaluationRun,
    Ranker,
    _latency,
    _ranked,
    evaluate,
    hybrid_ranker,
    reranked_ranker,
    semantic_ranker,
)
from backend.evaluation.hybrid_comparison import (
    BASELINE_METRICS,
    navigation,
    subset_counts,
    subsets,
    summarize,
    warm_up,
)
from backend.evaluation.mapping import (
    EvidenceMap,
    check_identity,
    load_chunks,
    map_evidence,
    resolve_collection,
)
from backend.evaluation.metrics import EvaluationInputError, evaluate_query
from backend.evaluation.splits import load_development
from backend.ingestion.chunking_strategies import ChunkingConfig
from backend.ingestion.pdf_extractor import write_json_atomic
from backend.ingestion.schema import bounded_text
from backend.retrieval import (
    HybridRequest,
    HybridRetriever,
    LexicalRetriever,
    RerankCandidate,
    RerankedResponse,
    RerankedRetriever,
    Reranker,
    RerankingService,
    RerankResult,
    RetrievalRequest,
    SemanticRetriever,
)
from backend.retrieval.__main__ import summarize as latency_summary

logger = logging.getLogger("backend.evaluation.reranking_comparison")

DEPTH = 20
HYBRID_CANDIDATE_K = 20
RANK_CONSTANT = 60
BATCH_SIZE = 16
TARGETS = ("atp-d004", "atp-d010")


@dataclass(frozen=True, slots=True)
class Config:
    name: str
    method: str  # "semantic" or "hybrid"
    pool: int | None  # reranked candidate depth; None = no reranking
    k: int

    @property
    def reranked(self) -> bool:
        return self.pool is not None

    @property
    def depth(self) -> int:
        return self.pool if self.pool is not None else max(DEPTH, self.k)


CONFIGS = (
    Config("semantic-k5", "semantic", None, 5),
    Config("semantic-k10", "semantic", None, 10),
    Config("semantic-k20", "semantic", None, 20),
    Config("semantic-rerank-c10-k5", "semantic", 10, 5),
    Config("semantic-rerank-c20-k5", "semantic", 20, 5),
    Config("semantic-rerank-c20-k10", "semantic", 20, 10),
    Config("hybrid-rerank-c20-k10", "hybrid", 20, 10),
)


# --- evaluation-only memo -----------------------------------------------------------


class MemoReranker:
    """Evaluation-only memo around a reranker (never used in production).

    Keyed by the query and the exact ordered candidate list (chunk keys and
    text hashes): a hit returns the stored full ordering cut to ``top_k``,
    which equals a fresh call because the ordering is a deterministic total
    order of the same scores. Errors are not memoized. Timings of a hit are
    the original call's and must not be used as latency.
    """

    def __init__(self, inner: Reranker) -> None:
        self._inner = inner
        self._memo: dict[Any, RerankResult] = {}
        self.hits = 0
        self.misses = 0
        self.pairs_scored = 0

    def rerank(
        self, query: str, candidates: Sequence[RerankCandidate], *, top_k: int
    ) -> RerankResult:
        key = (query, tuple((c.key, c.source.text_sha256) for c in candidates))
        full = self._memo.get(key)
        if full is None:
            self.misses += 1
            full = self._inner.rerank(query, candidates, top_k=max(1, len(candidates)))
            self.pairs_scored += full.scored
            self._memo[key] = full
        else:
            self.hits += 1
        return RerankResult(
            results=full.results[:top_k],
            scored=full.scored,
            max_pair_tokens=full.max_pair_tokens,
            timings=full.timings,
        )


class Recorder:
    """Records each query's last reranked response (the depth run: the whole
    reranked pool with scores) for failure analysis; delegates searches."""

    def __init__(self, retriever: RerankedRetriever) -> None:
        self._retriever = retriever
        self.last: dict[str, RerankedResponse] = {}

    @property
    def service(self):
        return self._retriever.service

    def search(self, request, **kwargs) -> RerankedResponse:
        response = self._retriever.search(request, **kwargs)
        self.last[request.query] = response
        return response


def base_request(
    config: Config, *, chunk_set_id: int, fingerprint: str
) -> Callable[[str], RetrievalRequest | HybridRequest]:
    """The unchanged base request: retrieval depth = the candidate pool."""
    assert config.pool is not None
    if config.method == "semantic":
        return lambda q: RetrievalRequest(
            query=q, chunk_set_id=chunk_set_id, space_fingerprint=fingerprint,
            top_k=config.pool,
        )  # fmt: skip
    return lambda q: HybridRequest(
        query=q, chunk_set_id=chunk_set_id, space_fingerprint=fingerprint,
        top_k=config.pool, candidate_k=HYBRID_CANDIDATE_K, rank_constant=RANK_CONSTANT,
    )  # fmt: skip


# --- analysis (pure) ----------------------------------------------------------------


UNRANKED = ("retrieval_error", "evidence_missing_from_collection")
"""Outcomes the harness never ranked (an empty *scored* ranking is ranked)."""


def pool_coverage(
    query: GoldenQuery, response: RerankedResponse, source: tuple[str, str], depth: int
) -> dict[str, float]:
    """Essential requirement id -> covered fraction (0..1) within the whole
    reranked pool, from the AFT-015 metrics (``evaluate_query``) unchanged:
    the best alternative's union coverage, across however many chunks."""
    chunks = tuple(_ranked(r.rank, r.source) for r in response.results)
    metrics = evaluate_query(query, chunks, k=depth, source=source)
    return {r.requirement_id: r.coverage for r in metrics.essential}


REQUIREMENT_CLASSES = (
    "absent_from_pool", "partial_in_pool", "below_k", "in_k"
)  # fmt: skip


def classify_rerank(
    after: Mapping[str, Any],
    before: Mapping[str, Any],
    k: int,
    coverage: Mapping[str, float],
) -> dict[str, Any]:
    """AFT-017 essential-evidence classes for one query of a reranked config.

    ``after`` / ``before`` are per-query summaries of the reranked run and of
    the same pool in retrieval order (both at depth = pool); ``coverage`` is
    :func:`pool_coverage`. Each essential requirement gets exactly one class:

    - ``absent_from_pool``: zero coverage anywhere in the candidate pool;
    - ``partial_in_pool``: some, but not full, coverage within the pool;
    - ``below_k``: fully covered within the pool, first satisfied below K;
    - ``in_k``: fully covered within the final top K.

    A multi-evidence question can have requirements in different classes.
    The query class is its worst requirement: ``absent_from_pool``, then
    ``partial_in_pool``, then ``removed_by_cutoff`` (a requirement below K),
    else ``complete``. ``ranked_lower`` / ``ranked_higher`` list ``in_k``
    requirements whose satisfying rank got worse / better than in retrieval
    order; a requirement pushed below K is only in ``below_k``.
    ``error`` and ``evidence_missing_from_collection`` pass through.
    """
    cls = after["classification"]
    if cls in UNRANKED:
        return {"class": "error" if cls == "retrieval_error" else cls}
    ranks = after["satisfied_at_rank"]
    old = before.get("satisfied_at_rank", {})
    requirement: dict[str, str] = {}
    for r, rank in ranks.items():
        if rank is not None:
            requirement[r] = "in_k" if rank <= k else "below_k"
        else:
            requirement[r] = (
                "partial_in_pool" if coverage.get(r, 0.0) > 0 else "absent_from_pool"
            )
    by_class = {
        c: sorted(r for r, v in requirement.items() if v == c)
        for c in REQUIREMENT_CLASSES
    }
    moved = {
        r: (old[r], ranks[r])
        for r in by_class["in_k"]
        if old.get(r) is not None and old[r] != ranks[r]
    }
    if by_class["absent_from_pool"]:
        name = "absent_from_pool"
    elif by_class["partial_in_pool"]:
        name = "partial_in_pool"
    elif by_class["below_k"]:
        name = "removed_by_cutoff"
    else:
        name = "complete"
    return {
        "class": name,
        "requirements": requirement,
        **by_class,
        "ranked_lower": sorted(r for r, (b, a) in moved.items() if a > b),
        "ranked_higher": sorted(r for r, (b, a) in moved.items() if a < b),
        "pool_coverage": {r: round(coverage.get(r, 0.0), 4) for r in ranks},
        "ranks_after": dict(ranks),
        "ranks_before": dict(old),
    }


def changes(after: set[str], before: set[str], total: int) -> dict[str, Any]:
    return {
        "improved": sorted(after - before),
        "regressed": sorted(before - after),
        "both_complete": len(after & before),
        "neither_complete": total - len(after | before),
    }


def evidence_chunks(evidence: EvidenceMap) -> dict[str, set[str]]:
    """query_id -> chunks overlapping any evidence alternative (any relevance)."""
    return {
        qid: {c for r in reqs for a in r.alternatives for c in a.chunk_ids}
        for qid, reqs in evidence.requirements.items()
    }


def pool_scores(
    response: RerankedResponse, relevant: set[str], classes: Mapping[str, str]
) -> dict[str, Any]:
    """Distractor diagnostics for one reranked pool (no chunk text)."""
    rows = [
        {
            "rank": r.rank,
            "chunk_id": r.source.chunk_id,
            "retrieval_rank": r.candidate.retrieval_rank,
            "logit": round(r.rerank_score, 4),
            "evidence": r.source.chunk_id in relevant,
            "navigation": classes.get(r.source.chunk_id) in EXCLUDED_CLASSES,
        }
        for r in response.results
    ]
    best_evidence = max((x["logit"] for x in rows if x["evidence"]), default=None)
    distractors_above = [
        x["chunk_id"]
        for x in rows
        if not x["evidence"]
        and best_evidence is not None
        and x["logit"] > best_evidence
    ]
    return {
        "top1_is_distractor": bool(rows) and not rows[0]["evidence"],
        "top1_logit": rows[0]["logit"] if rows else None,
        "best_evidence_logit": best_evidence,
        "distractors_above_best_evidence": distractors_above,
        "max_pair_tokens": response.max_pair_tokens,
        "pool": rows,
    }


# --- runs ---------------------------------------------------------------------------


def config_summary(
    config: Config,
    run: EvaluationRun,
    warmup_failures: list[dict[str, str]],
    *,
    classes: Mapping[str, str],
    chunk_tokens: Mapping[str, int],
    chunk_chars: Mapping[str, int],
) -> dict[str, Any]:
    return {
        "method": config.method,
        "reranked": config.reranked,
        "candidate_depth": config.pool,
        "k": config.k,
        "depth": config.depth,
        "hybrid_candidate_k": HYBRID_CANDIDATE_K if config.method == "hybrid" else None,
        "rank_constant": RANK_CONSTANT if config.method == "hybrid" else None,
        "batch_size": BATCH_SIZE if config.reranked else None,
        "queries": {
            "attempted": len(run.outcomes),
            "scored": len(run.scored),
            "failed": len(run.outcomes) - len(run.scored),
        },
        "errors": {o.query_id: o.error for o in run.outcomes if o.error is not None},
        "warmup_failures": warmup_failures,
        **summarize(run),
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
        # Quality-run latency: real for baselines; memoized for reranked
        # configs, so it is replaced by the uncached timing pass.
        "latency_ms": _latency(run) if not config.reranked else None,
    }


def timing_pass(
    retriever: RerankedRetriever,
    request: Callable[[str], RetrievalRequest | HybridRequest],
    config: Config,
    dataset: GoldenDataset,
    conn: psycopg.Connection,
    memoized: Mapping[str, Sequence[str]],
    excluded: Mapping[str, str],
) -> dict[str, Any]:
    """Uncached request path: warm-up, then every query at K.

    Rankings are compared only for questions the quality run actually ranked
    (``memoized``, which may hold a legitimately empty ranking); questions it
    never ranked (``excluded``: query id -> classification) are not
    comparable. ``rankings_equal_to_memoized`` is ``None`` when nothing is
    comparable, and ``False`` if a comparable ranking differs or the uncached
    request failed."""
    assert config.pool is not None
    for query in dataset.queries[:WARMUP]:
        with contextlib.suppress(*RANKER_ERRORS):  # recorded below, where it reruns
            retriever.search(request(query.query), top_k=config.k,
                             candidate_depth=config.pool, conn=conn)  # fmt: skip
    stages: dict[str, list[float]] = {
        "retrieval_ms": [], "rerank_ms": [], "inference_ms": [], "total_ms": []
    }  # fmt: skip
    failures: dict[str, str] = {}
    differing: list[str] = []
    for query in dataset.queries:
        try:
            response = retriever.search(
                request(query.query), top_k=config.k, candidate_depth=config.pool,
                conn=conn,
            )  # fmt: skip
        except RANKER_ERRORS as error:
            failures[query.query_id] = bounded_text(
                f"{type(error).__name__}: {error}", 300
            )
            continue
        t = response.timings
        stages["retrieval_ms"].append(t.retrieval_ms)
        stages["rerank_ms"].append(t.rerank_ms)
        stages["inference_ms"].append(t.rerank.inference_ms)
        stages["total_ms"].append(t.total_ms)
        ids = [r.source.chunk_id for r in response.results]
        if query.query_id in memoized and ids != list(memoized[query.query_id]):
            differing.append(query.query_id)
    failed_comparable = sorted(q for q in failures if q in memoized)
    return {
        "samples": len(stages["total_ms"]),
        "latency_ms": {s: latency_summary(v) if v else None for s, v in stages.items()},
        "failures": failures,
        "comparable": len(memoized),
        "excluded": dict(sorted(excluded.items())),
        "rankings_equal_to_memoized": (
            None if not memoized else not differing and not failed_comparable
        ),
        "differing_queries": differing,
        "failed_comparable_queries": failed_comparable,
    }


def compare_rankings(
    old: Mapping[str, Any], new: Mapping[str, Any], k: int
) -> dict[str, Any]:
    """Exact ordered top-K rankings of one historical and one current config.

    A question is comparable only if both runs ranked it (an empty scored
    ranking counts); a question either run failed, lacked evidence for, or
    omitted is unavailable, with the reason. ``rankings_identical`` is
    ``True`` only when every question is comparable and equal, ``False`` when
    a comparable ranking differs (length included), else ``None``. The
    aggregates are compared only when both exist (``None`` otherwise, never a
    fabricated match)."""
    out: dict[str, Any] = {"k": k}
    if old.get("k", k) != k:
        out.update(
            rankings_identical=None,
            aggregate_identical=None,
            unavailable_reason=f"historical K is {old.get('k')}, not {k}",
        )
        return out  # fmt: skip
    old_q, new_q = old.get("per_query", {}), new.get("per_query", {})
    differing: list[str] = []
    unavailable: dict[str, str] = {}
    comparable = 0
    for q in sorted(set(old_q) | set(new_q)):
        before, now = old_q.get(q), new_q.get(q)
        if before is None or now is None:
            side = "historical report" if before is None else "current run"
            unavailable[q] = f"missing from the {side}"
        elif before["classification"] in UNRANKED:
            unavailable[q] = f"historical {before['classification']}"
        elif now["classification"] in UNRANKED:
            unavailable[q] = f"current {now['classification']}"
        else:
            comparable += 1
            if list(before["retrieved"]) != list(now["retrieved"]):
                differing.append(q)
    if differing:
        identical = False
    elif unavailable or not comparable:
        identical = None
    else:
        identical = True
    old_agg, new_agg = old.get("aggregate"), new.get("aggregate")
    if old_agg is None or new_agg is None:
        aggregate_identical = None
        aggregate_reason = (
            "historical aggregate unavailable" if old_agg is None
            else "current aggregate unavailable"
        )  # fmt: skip
    else:
        aggregate_identical = all(
            m in old_agg and m in new_agg and old_agg[m] == new_agg[m]
            for m in BASELINE_METRICS
        )
        aggregate_reason = None
    out.update(
        rankings_identical=identical,
        comparable_queries=comparable,
        differing_queries=differing,
        unavailable_queries=unavailable,
        complete_then=len(old.get("classes", {}).get("complete", [])),
        complete_now=len(new.get("classes", {}).get("complete", [])),
        aggregate_identical=aggregate_identical,
        aggregate_unavailable_reason=aggregate_reason,
    )
    return out


def historical_check(
    baseline: Mapping[str, Any],
    configs: Mapping[str, Any],
    pre_rerank: Mapping[str, Any],
    *,
    dataset_sha: str,
    chunk_set_id: int,
    space: str,
) -> dict[str, Any]:
    """Compare live baselines with the AFT-016 development report; its numbers
    are reused only where rankings and aggregates are verified identical.
    ``verified`` is ``False`` (with reasons) whenever any comparison differs
    or cannot be completed."""
    compatible = (
        baseline.get("story") == "AFT-016"
        and baseline.get("dataset", {}).get("sha256") == dataset_sha
        and baseline.get("collection", {}).get("chunk_set_id") == chunk_set_id
        and baseline.get("collection", {}).get("space_fingerprint") == space
    )
    out: dict[str, Any] = {
        "baseline_generated_at": baseline.get("generated_at"),
        "compatible_identity": compatible,
    }
    reasons: list[str] = []
    if not compatible:
        reasons.append("the baseline's story, dataset or collection does not match")
    else:
        pairs = [(f"semantic-k{k}", configs[f"semantic-k{k}"], k) for k in (5, 10, 20)]
        pairs.append(("hybrid-k10", pre_rerank["hybrid-rerank-c20-k10"], 10))
        for old_name, new, k in pairs:
            old = baseline.get("configurations", {}).get(old_name)
            if old is None:
                out[old_name] = {"available": False}
                reasons.append(f"{old_name}: not in the baseline")
                continue
            result = compare_rankings(old, new, k)
            out[old_name] = result
            if result["rankings_identical"] is not True:
                reasons.append(f"{old_name}: rankings not verified identical")
            if result["aggregate_identical"] is not True:
                reasons.append(f"{old_name}: aggregate not verified identical")
    out["verified"] = not reasons
    out["unverified_reasons"] = reasons
    return out


def run_comparison(
    dataset: GoldenDataset,
    evidence: EvidenceMap,
    conn: psycopg.Connection,
    *,
    semantic: SemanticRetriever,
    hybrid: HybridRetriever,
    reranker: Reranker,
    classes: Mapping[str, str],
    chunk_tokens: Mapping[str, int],
    chunk_chars: Mapping[str, int],
) -> dict[str, Any]:
    if any(q.split != "development" for q in dataset.queries):
        raise EvaluationInputError("the comparison uses the development split only")
    chunk_set_id = evidence.collection.chunk_set_id
    fingerprint = semantic.service.fingerprint
    memo = MemoReranker(reranker)
    relevant = evidence_chunks(evidence)
    configs: dict[str, Any] = {}
    pre: dict[str, Any] = {}
    analysis: dict[str, Any] = {}
    timing: dict[str, Any] = {}
    texts = {q.query: q.query_id for q in dataset.queries}
    by_id = {q.query_id: q for q in dataset.queries}
    source = (evidence.collection.document_id, evidence.collection.edition_id)
    common = {
        "classes": classes,
        "chunk_tokens": chunk_tokens,
        "chunk_chars": chunk_chars,
    }
    for config in CONFIGS:
        if not config.reranked:
            ranker = semantic_ranker(semantic, chunk_set_id=chunk_set_id, conn=conn)
            failures = warm_up(ranker, dataset, config.k)
            run = evaluate(dataset, ranker, evidence, k=config.k, depth=config.depth)
            configs[config.name] = config_summary(config, run, failures, **common)
            continue
        request = base_request(
            config, chunk_set_id=chunk_set_id, fingerprint=fingerprint
        )
        base = semantic if config.method == "semantic" else hybrid
        # The same pool in retrieval order (no reranking), same K and depth.
        if config.method == "semantic":
            plain: Ranker = semantic_ranker(
                semantic, chunk_set_id=chunk_set_id, conn=conn
            )
        else:
            plain = hybrid_ranker(
                hybrid, chunk_set_id=chunk_set_id, conn=conn,
                candidate_k=HYBRID_CANDIDATE_K, rank_constant=RANK_CONSTANT,
            )  # fmt: skip
        pre_run = evaluate(dataset, plain, evidence, k=config.k, depth=config.depth)
        pre[config.name] = summarize(pre_run)

        recorder = Recorder(RerankedRetriever(base, memo))
        ranker = reranked_ranker(
            recorder,
            request=request,
            candidate_depth=config.pool,
            conn=conn,  # type: ignore[arg-type]
        )
        failures = warm_up(ranker, dataset, config.k)
        run = evaluate(dataset, ranker, evidence, k=config.k, depth=config.depth)
        summary = config_summary(config, run, failures, **common)
        configs[config.name] = summary
        per_query = summary["per_query"]
        coverage = {
            texts[q]: pool_coverage(by_id[texts[q]], r, source, config.depth)
            for q, r in recorder.last.items()
            if q in texts
        }
        analysis[config.name] = {
            "classes": {
                qid: classify_rerank(
                    per_query[qid],
                    pre[config.name]["per_query"][qid],
                    config.k,
                    coverage.get(qid, {}),
                )
                for qid in per_query
            },
            "pools": {
                texts[q]: pool_scores(r, relevant.get(texts[q], set()), classes)
                for q, r in recorder.last.items()
                if q in texts
            },
        }
        memoized = {qid: v["retrieved"] for qid, v in per_query.items()
                    if v["classification"] not in UNRANKED}  # fmt: skip
        excluded = {qid: v["classification"] for qid, v in per_query.items()
                    if v["classification"] in UNRANKED}  # fmt: skip
        timing[config.name] = timing_pass(
            RerankedRetriever(base, reranker), request, config, dataset, conn,
            memoized, excluded,
        )  # fmt: skip
        configs[config.name]["latency_ms"] = timing[config.name]["latency_ms"]
    return {
        "configurations": configs,
        "pre_rerank": pre,
        "analysis": analysis,
        "timing": timing,
        "memo": {
            "hits": memo.hits,
            "misses": memo.misses,
            "pairs_scored": memo.pairs_scored,
        },
    }


def failure_analysis(
    result: Mapping[str, Any], dataset: GoldenDataset
) -> dict[str, Any]:
    configs, pre, analysis = (
        result["configurations"],
        result["pre_rerank"],
        result["analysis"],
    )
    n = len(dataset.queries)

    def complete(summary: Mapping[str, Any]) -> set[str]:
        return set(summary["classes"]["complete"])

    out: dict[str, Any] = {"vs_retrieval_order": {}, "vs_semantic_baseline": {}}
    for name, a in analysis.items():
        k = configs[name]["k"]
        out["vs_retrieval_order"][name] = changes(
            complete(configs[name]), complete(pre[name]), n
        )
        out["vs_semantic_baseline"][name] = changes(
            complete(configs[name]), complete(configs[f"semantic-k{k}"]), n
        )
        counts: dict[str, int] = {}
        for v in a["classes"].values():
            counts[v["class"]] = counts.get(v["class"], 0) + 1
        out.setdefault("classes", {})[name] = {
            "counts": counts,
            "absent_from_pool": sorted(
                q for q, v in a["classes"].items() if v["class"] == "absent_from_pool"
            ),
            "partial_in_pool": sorted(
                q for q, v in a["classes"].items() if v["class"] == "partial_in_pool"
            ),
            "removed_by_cutoff": sorted(
                q for q, v in a["classes"].items() if v["class"] == "removed_by_cutoff"
            ),
            "requirements": {
                c: sum(len(v.get(c, [])) for v in a["classes"].values())
                for c in REQUIREMENT_CLASSES
            },
            "ranked_lower": sorted(
                q for q, v in a["classes"].items() if v.get("ranked_lower")
            ),
            "ranked_higher": sorted(
                q for q, v in a["classes"].items() if v.get("ranked_higher")
            ),
            "errors": sorted(
                q for q, v in a["classes"].items() if v["class"] == "error"
            ),
        }
        pools = a["pools"]
        out.setdefault("distractors", {})[name] = {
            "top1_distractor": sorted(
                q for q, p in pools.items() if p["top1_is_distractor"]
            ),
            "distractor_above_best_evidence": {
                q: p["distractors_above_best_evidence"]
                for q, p in pools.items()
                if p["distractors_above_best_evidence"]
            },
            "max_pair_tokens": max(
                (p["max_pair_tokens"] for p in pools.values()), default=0
            ),
        }
    c10, c20 = configs["semantic-rerank-c10-k5"], configs["semantic-rerank-c20-k5"]
    out["depth_10_vs_20_k5"] = {
        **changes(complete(c20), complete(c10), n),
        "absent_from_pool_c10": out["classes"]["semantic-rerank-c10-k5"][
            "absent_from_pool"
        ],
        "absent_from_pool_c20": out["classes"]["semantic-rerank-c20-k5"][
            "absent_from_pool"
        ],
        "partial_in_pool_c10": out["classes"]["semantic-rerank-c10-k5"][
            "partial_in_pool"
        ],
        "partial_in_pool_c20": out["classes"]["semantic-rerank-c20-k5"][
            "partial_in_pool"
        ],
    }
    token_limit = sorted(
        {
            q
            for c in configs.values()
            for q, e in c["errors"].items()
            if e and e.startswith("RerankTokenLimitError")
        }
    )
    out["token_limit_questions"] = token_limit
    out["token_limit_by_config"] = {
        name: sorted(
            q for q, e in configs[name]["errors"].items()
            if e and e.startswith("RerankTokenLimitError")
        )
        for name in analysis
    }  # fmt: skip
    out["scored_subset"] = {}
    for name in analysis:
        k = configs[name]["k"]
        after, before = configs[name]["per_query"], pre[name]["per_query"]
        baseline = configs[f"semantic-k{k}"]["per_query"]
        ok = sorted(
            q for q, v in after.items() if v["classification"] != "retrieval_error"
        )

        def done(per_query, ids=ok):
            return {q for q in ids if per_query[q]["classification"] == "complete"}

        out["scored_subset"][name] = {
            "queries": len(ok),
            "complete_reranked": len(done(after)),
            "complete_retrieval_order": len(done(before)),
            "complete_semantic_baseline": len(done(baseline)),
            "improved_by_ranking": sorted(done(after) - done(before)),
            "regressed_by_ranking": sorted(done(before) - done(after)),
            "regressed_by_error": sorted(
                {q for q in done(before, before) if q not in ok}
            ),
        }
    out["targets"] = {
        qid: {
            name: {
                "classification": c["per_query"][qid]["classification"],
                "satisfied_at_rank": c["per_query"][qid]["satisfied_at_rank"],
                **(
                    {"rerank_class": analysis[name]["classes"][qid]["class"]}
                    if name in analysis
                    else {}
                ),
            }
            for name, c in configs.items()
            if qid in c["per_query"]
        }
        for qid in TARGETS
    }
    return out


# --- report -------------------------------------------------------------------------


def render(report: Mapping[str, Any]) -> str:
    def f(v: Any) -> str:
        if v is None:
            return "–"
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    def lat(stages: Mapping[str, Any] | None, stage: str) -> str:
        s = (stages or {}).get(stage) or {}
        return f"{f(s.get('median'))} / {f(s.get('p95'))}"

    configs = report["configurations"]
    n = report["dataset"]["queries"]
    lines = [
        "# AFT-017 cross-encoder reranking comparison (development split)",
        "",
        f"Generated {report['generated_at']}; dataset `{report['dataset']['dataset_id']}` "
        f"(`{report['dataset']['sha256'][:16]}…`, {n} questions); chunk set "
        f"{report['collection']['chunk_set_id']} ({report['collection']['chunk_count']} "
        f"chunks), space `{report['collection']['space_fingerprint'][:16]}…`; reranker "
        f"`{report['reranker']['model_id']}@{report['reranker']['revision'][:12]}`.",
        "",
        "| Config | Pool | K | D | Complete | P@K | Hit@K | MRR@K | Req. recall | "
        "Ess. coverage | Req. satisfaction | Supporting cov. | Attribution |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, c in configs.items():
        a = c["aggregate"]
        complete = len(c["classes"]["complete"])
        head = f"| {name} | {c['candidate_depth'] or '–'} | {c['k']} | {c['depth']} |"
        if a is None:
            lines.append(f"{head} unavailable: 0 of {c['queries']['attempted']} scored |"
                         + " – |" * 8)  # fmt: skip
            continue
        lines.append(
            f"{head} {complete}/{n} | {f(a['precision'])} | {f(a['hit'])} | "
            f"{f(a['mrr'])} | {f(a['requirement_recall'])} | {f(a['essential_coverage'])} | "
            f"{f(a['requirement_satisfaction'])} | {f(a['supporting_coverage'])} "
            f"(n={a['queries_with_supporting']}) | {f(a['attribution'])} "
            f"(n={a['queries_with_results']}) |"
        )
    lines += [
        "",
        "Latency (ms, median / P95; reranked configs from the uncached timing pass):",
        "",
        "| Config | Retrieval | Reranking | Combined | Classes | Navigation chunks "
        "(queries) | BGE tokens median / P95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in configs.items():
        stages = c["latency_ms"]
        retrieval = (
            lat(stages, "retrieval_ms") if c["reranked"] else lat(stages, "total_ms")
        )
        counts = ", ".join(f"{k} {len(v)}" for k, v in c["classes"].items() if v)
        nav = c["navigation"]
        tokens = c["context"]["bge_tokens"] or {}
        lines.append(
            f"| {name} | {retrieval} | {lat(stages, 'rerank_ms') if c['reranked'] else '–'} "
            f"| {lat(stages, 'total_ms')} | {counts} | {nav['chunks']}/"
            f"{nav['retrieved_chunks']} ({len(nav['queries_affected'])}) | "
            f"{f(tokens.get('median'))} / {f(tokens.get('p95'))} |"
        )
    fa = report["failure_analysis"]
    lines += ["", "## Changes in evidence completeness", ""]
    for scope in ("vs_retrieval_order", "vs_semantic_baseline"):
        for name, v in fa[scope].items():
            lines.append(
                f"- **{name} {scope.replace('_', ' ')}:** improved "
                f"{len(v['improved'])} {v['improved']}; regressed {len(v['regressed'])} "
                f"{v['regressed']}; both {v['both_complete']}, neither {v['neither_complete']}"
            )
    d = fa["depth_10_vs_20_k5"]
    lines += [
        "",
        "## Candidate depth 10 vs 20 (K=5)",
        "",
        f"- c20 complete but not c10: {d['improved']}; c10 but not c20: {d['regressed']}",
        f"- absent from pool: c10 {d['absent_from_pool_c10']}; c20 {d['absent_from_pool_c20']}",
        f"- partially in pool: c10 {d['partial_in_pool_c10']}; c20 {d['partial_in_pool_c20']}",
        "",
        "## Essential-evidence classes (reranked configs)",
        "",
    ]
    for name, v in fa["classes"].items():
        lines.append(
            f"- **{name}:** {v['counts']}; absent from pool {v['absent_from_pool']}; "
            f"partially in pool {v['partial_in_pool']}; "
            f"removed by cutoff {v['removed_by_cutoff']}; essential requirements "
            f"{v['requirements']}; ranked lower (still in K) "
            f"{v['ranked_lower']}; ranked higher {v['ranked_higher']}; errors {v['errors']}"
        )
    lines += ["", "## Distractors (no mapped evidence) with high scores", ""]
    for name, v in fa["distractors"].items():
        lines.append(
            f"- **{name}:** rank-1 distractor {len(v['top1_distractor'])} "
            f"{v['top1_distractor']}; distractor above best evidence "
            f"{len(v['distractor_above_best_evidence'])}; max pair tokens "
            f"{v['max_pair_tokens']}"
        )
    lines += ["", "## Subsets (complete questions)", ""]
    for group, ids in report["subsets"].items():
        counts = ", ".join(
            f"{name} {c}" for name, c in report["subset_complete"][group].items()
        )
        lines.append(f"- **{group}** ({len(ids)}): {counts}")
    lines += ["", "## Targets", ""]
    for qid, by_config in fa["targets"].items():
        lines.append(f"- **{qid}:** " + "; ".join(
            f"{name} {v['classification']}"
            + (f"/{v['rerank_class']}" if "rerank_class" in v else "")
            + f" {v['satisfied_at_rank']}"
            for name, v in by_config.items()
        ))  # fmt: skip
    lines += ["", "## Questions reranked successfully (no error)", ""]
    for name, v in fa["scored_subset"].items():
        lines.append(
            f"- **{name}:** {v['queries']} scored; complete reranked "
            f"{v['complete_reranked']}, retrieval order {v['complete_retrieval_order']}, "
            f"semantic baseline {v['complete_semantic_baseline']}; improved by ranking "
            f"{v['improved_by_ranking']}; regressed by ranking "
            f"{v['regressed_by_ranking']}; lost to errors {len(v['regressed_by_error'])}"
        )
    lines += [
        "",
        "## Token limit, memo and timing-pass equivalence",
        "",
        f"- Questions rejected by the token budget (any config): "
        f"{len(fa['token_limit_questions'])} {fa['token_limit_questions']}",
        *[
            f"- {name}: {len(ids)} rejected"
            for name, ids in fa["token_limit_by_config"].items()
        ],
        f"- Memo: {report['memo']}",
    ]
    for name, t in report["timing"].items():
        lines.append(
            f"- {name}: {t['samples']} uncached samples; {t['comparable']} comparable, "
            f"{len(t['excluded'])} excluded (never ranked); rankings equal to memoized: "
            f"{t['rankings_equal_to_memoized']} {t['differing_queries']}; failures "
            f"{sorted(t['failures'])}"
        )
    if "historical_check" in report:
        lines += ["", "## Historical check (AFT-016 report)", ""]
        for key, v in report["historical_check"].items():
            lines.append(f"- {key}: {v}")
    lines += ["", "## Notes", "", *[f"- {note}" for note in report["notes"]]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.evaluation.reranking_comparison"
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
        # Class and SQLSTATE only: no server message, parameters, connection
        # details, query or document text.
        logger.error("%s: %s", type(error).__name__, _describe(error))
        return 1


def _run(args: argparse.Namespace) -> int:
    baseline = (
        None
        if args.baseline is None
        else json.loads(args.baseline.read_text(encoding="utf-8"))
    )  # read first: a bad path fails before the models or the database
    if baseline is not None and not isinstance(baseline, dict):
        raise EvaluationInputError("--baseline is not a JSON object")
    dataset, dataset_sha = load_development()
    service = EmbeddingService.load("bge-small", offline=True)
    reranker = RerankingService.load(batch_size=BATCH_SIZE, offline=True)
    semantic = SemanticRetriever(service)
    hybrid = HybridRetriever(semantic, LexicalRetriever())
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
        result = run_comparison(
            dataset, evidence, conn,
            semantic=semantic, hybrid=hybrid, reranker=reranker, classes=classes,
            chunk_tokens={c.chunk_id: service.count_tokens(c.text) for c in chunks},
            chunk_chars={c.chunk_id: len(c.text) for c in chunks},
        )  # fmt: skip

    groups = subsets(dataset)
    spec, described = reranker.spec, reranker.description
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "story": "AFT-017",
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
        "reranker": {
            "model_id": spec.model_id,
            "revision": spec.revision,
            "license": spec.license,
            "max_length": reranker.max_length,
            "batch_size": reranker.batch_size,
            "activation": described.activation,
            "device": described.device,
        },
        **result,
        "failure_analysis": failure_analysis(result, dataset),
        "subsets": groups,
        "subset_complete": subset_counts(result["configurations"], groups),
        "notes": [
            "Development split only; the holdout dataset is not loaded.",
            "Reranking scores are relevance logits, not probabilities.",
            "Reranked configs: diagnostic depth D = candidate pool, so ranking_miss "
            "means complete within the pool but cut by K.",
            "Quality runs use an evaluation-only memo; latency for reranked configs "
            "comes from a separate uncached pass after 2 warm-ups.",
            "Hybrid: candidate_k=20 per method, rank_constant=60, 20 fused candidates.",
            "Distractor = a chunk overlapping no evidence alternative of the question.",
            "Context sizes are BGE WordPiece estimates of chunk text, not LLM tokens.",
            f"{len(dataset.queries)} questions, single run: one question is "
            f"{1 / len(dataset.queries):.3f}.",
        ],
    }
    if baseline is not None:
        report["historical_check"] = historical_check(
            baseline, result["configurations"], result["pre_rerank"],
            dataset_sha=dataset_sha, chunk_set_id=collection.chunk_set_id,
            space=collection.space_fingerprint,
        )  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = (
        f"reranking-comparison-{dataset.dataset_id}-"
        f"{collection.chunking_config_id[:8]}-{stamp}"
    )
    markdown = render(report)
    (args.out / f"{name}.md").write_text(markdown, encoding="utf-8")
    write_json_atomic(report, args.out / f"{name}.json")
    print(markdown)
    print(f"Wrote {args.out / name}.{{json,md}}", file=sys.stderr)
    return exit_code(result, report.get("historical_check"))


def exit_code(result: Mapping[str, Any], historical: Mapping[str, Any] | None) -> int:
    """1 if any query failed or lacked evidence, an uncached request failed,
    or a requested historical verification could not be completed."""
    failed = sorted(
        {
            q
            for config in result["configurations"].values()
            for cls in UNRANKED
            for q in config["classes"][cls]
        }
        | {q for t in result["timing"].values() for q in t["failures"]}
    )
    if failed:
        logger.error("Queries failed or lack evidence in a configuration: %s", failed)
    if historical is not None and not historical.get("verified"):
        logger.error(
            "Historical verification not completed: %d reason(s)",
            len(historical.get("unverified_reasons", [])),
        )
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
