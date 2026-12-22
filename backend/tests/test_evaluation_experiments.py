"""Retrieval configuration experiments (AFT-015 step 4): the pieces that are
not the step 3 harness. Synthetic data from ``test_evaluation``."""

from __future__ import annotations

import types

import pytest
from test_evaluation import CHUNKS, collection, dataset, ranked

from backend.evaluation.experiments import (
    compare_with_baseline,
    context_size,
    excluding,
    exclusion_sufficiency,
    sliced,
    unreachable,
)
from backend.evaluation.harness import Ranking, evaluate, semantic_ranker
from backend.evaluation.mapping import map_evidence

pytestmark = pytest.mark.unit

CLASSES = {
    "cA": "exercise",
    "cB": "exercise",
    "cC": "contents",
    "cD": "index",
    "cE": "exercise",
    "cF": "glossary",
    "cX": "contents",
    "cX2": "exercise",
    "cX3": "exercise",
}
QUERY = "question q-1?"
CACHE = {QUERY: Ranking(ranked("cX", "cA", "cC", "cB", "cE", "cD"))}


def test_sliced_rankings_are_prefixes():
    assert [c.chunk_id for c in sliced(CACHE)(QUERY, 3).chunks] == ["cX", "cA", "cC"]


def test_exclusion_removes_classes_and_renumbers_ranks():
    kept = excluding(CACHE, CLASSES)(QUERY, 4).chunks
    assert [(c.rank, c.chunk_id) for c in kept] == [(1, "cA"), (2, "cB"), (3, "cE")]


def test_exclusion_is_flagged_when_the_cache_is_too_shallow():
    # 6 cached chunks, 3 survive: invalid for depth 5 only if the cache was full.
    assert exclusion_sufficiency(CACHE, CLASSES, need=5, cache_depth=6) == {QUERY: 3}
    assert exclusion_sufficiency(CACHE, CLASSES, need=5, cache_depth=100) == {}
    assert exclusion_sufficiency(CACHE, CLASSES, need=3, cache_depth=6) == {}


def test_filters_that_remove_all_evidence_make_requirements_unreachable():
    data = dataset()
    evidence = map_evidence(data, collection(), list(CHUNKS.values()))
    # r1's chunks cA, cB, cC: cC is contents, so excluding contents loses
    # nothing (cA + cB still cover it); r2 has alternatives cD (index), cE.
    assert (
        unreachable(
            data, evidence, CHUNKS, CLASSES, lambda c: c not in ("contents", "index")
        )
        == {}
    )
    assert unreachable(data, evidence, CHUNKS, CLASSES, lambda c: c == "glossary") == {
        "q-1": ("r1", "r2")
    }


def test_context_size_sums_retrieved_chunks():
    data = dataset()
    evidence = map_evidence(data, collection(), list(CHUNKS.values()))
    run = evaluate(data, sliced(CACHE), evidence, k=2, depth=4)
    tokens = dict.fromkeys(CHUNKS, 10)
    chars = {cid: len(c.text) for cid, c in CHUNKS.items()}
    size = context_size(run, tokens, chars)
    assert size["bge_tokens"]["median"] == 20
    assert size["characters"]["median"] == len(CHUNKS["cX"].text) + len(
        CHUNKS["cA"].text
    )


def test_baseline_comparison_detects_differences():
    summary = {
        "aggregate": {"precision": 0.5},
        "per_query": {"q": {"retrieved": ["a"]}},
    }
    base = {"generated_at": "t", "aggregate": {"precision": 0.5},
            "queries": [{"query_id": "q", "retrieved": ["a"]}]}  # fmt: skip
    assert compare_with_baseline(summary, base)["rankings_identical"]
    base["queries"][0]["retrieved"] = ["b"]
    base["aggregate"]["precision"] = 0.4
    check = compare_with_baseline(summary, base)
    assert not check["rankings_identical"] and not check["aggregate_identical"]


def test_semantic_ranker_passes_the_existing_content_class_filter():
    seen = []

    class FakeRetriever:
        service = types.SimpleNamespace(fingerprint="f" * 64)

        def search(self, request, *, conn):
            seen.append(request.content_class)
            return types.SimpleNamespace(
                results=(),
                timings=types.SimpleNamespace(
                    encoding_ms=1.0, database_ms=1.0, total_ms=2.0
                ),
            )

    semantic_ranker(
        FakeRetriever(), chunk_set_id=1, conn=None, content_class="exercise"
    )("q", 5)
    semantic_ranker(FakeRetriever(), chunk_set_id=1, conn=None)("q", 5)
    assert seen == ["exercise", None]
