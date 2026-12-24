"""AFT-017 cross-encoder reranking: service, integration and evaluation units.

A fake cross-encoder stands in for the real model: whitespace "tokens", a
pair costs ``3 + len(query) + len(passage)`` tokens (``[CLS]`` and two
``[SEP]``), and scores come from a lookup or a word-overlap rule.
"""

from __future__ import annotations

import logging
import types

import numpy as np
import pytest
from test_evaluation import CHUNKS, EDITION, collection, harness_dataset

from backend.embeddings.models import ModelLoadError
from backend.evaluation import reranking_comparison as rc
from backend.evaluation.harness import (
    RANKER_ERRORS,
    _latency,
    evaluate,
    reranked_ranker,
)
from backend.evaluation.mapping import map_evidence
from backend.retrieval import (
    ChunkSource,
    HybridChunk,
    HybridRequest,
    HybridResponse,
    HybridRetriever,
    InvalidRetrievalRequestError,
    RerankCandidate,
    RerankedRetriever,
    RerankerConfigError,
    RerankerSpec,
    RerankingError,
    RerankingService,
    RerankInputError,
    RerankResult,
    RerankScoreError,
    RerankTimings,
    RerankTokenLimitError,
    RetrievalCollection,
    RetrievalError,
    RetrievalRequest,
    RetrievalResponse,
    RetrievalTimings,
    RetrievedChunk,
    SemanticRetriever,
)
from backend.retrieval import reranking as reranking_module
from backend.retrieval.models import ChunkSpan, PageLabel

FP = "a" * 64
LIMIT = 32
SPEC = RerankerSpec(
    model_id="fake/cross-encoder",
    revision="0" * 40,
    license="test",
    license_source="test",
    base_model="test",
    training_data="test",
    max_position_embeddings=LIMIT,
    max_length=LIMIT,
    num_labels=1,
)


# --- fake model ---------------------------------------------------------------------


class Identity:
    pass


class Sigmoid:
    pass


class FakeTokenizer:
    truncation_side = "right"
    do_lower_case = True

    def __len__(self) -> int:
        return 100

    def __call__(self, queries, passages, *, add_special_tokens, truncation):
        assert add_special_tokens is True and truncation is False
        return {
            "input_ids": [
                [0] * (3 + len(q.split()) + len(p.split()))
                for q, p in zip(queries, passages, strict=True)
            ]
        }


class FakeCrossEncoder:
    def __init__(self, scores=None, *, max_length=LIMIT, preprocess_extra=0):
        self.tokenizer = FakeTokenizer()
        self.num_labels = 1
        self.activation_fn = Identity()
        self.max_seq_length = max_length
        self.config = types.SimpleNamespace(
            architectures=["BertForSequenceClassification"],
            max_position_embeddings=LIMIT,
        )
        self.device = "cpu"
        self.scores = scores  # passage text -> score; None = word overlap
        self.calls: list[list[tuple[str, str]]] = []
        self.output = None  # override the next predict result
        self.preprocess_extra = preprocess_extra

    def preprocess(self, pairs):
        ((q, p),) = pairs
        n = min(3 + len(q.split()) + len(p.split()), self.max_seq_length)
        return {"input_ids": np.zeros((1, n + self.preprocess_extra))}

    def predict(self, pairs, *, batch_size, show_progress_bar, convert_to_numpy):
        assert batch_size == len(pairs) and show_progress_bar is False
        self.calls.append(list(pairs))
        if self.output is not None:
            return self.output
        if self.scores is not None:
            return np.array([self.scores[p] for _, p in pairs], dtype=np.float32)
        return np.array(
            [len(set(q.split()) & set(p.split())) for q, p in pairs], dtype=np.float32
        )


def make_service(model=None, *, batch_size=2):
    return RerankingService(
        model or FakeCrossEncoder(), spec=SPEC, batch_size=batch_size
    )


def source(cid: str, text: str | None = None, *, chunk_set_id: int = 1) -> ChunkSource:
    return ChunkSource(
        chunk_id=cid,
        chunk_set_id=chunk_set_id,
        ordinal=1,
        document_id="drill-doc",
        edition_id=EDITION,
        section_id="s",
        text=text if text is not None else f"text of {cid}",
        text_sha256="f" * 64,
        chapter=None,
        heading_path=("Drills",),
        contextual_heading_path=("Drills",),
        pages=(70,),
        page_labels=(PageLabel(70, "5-6"),),
        source_spans=(ChunkSpan(70, 0, 9),),
        content_class="exercise",
        region="body",
        drill_group_id=None,
        heading_only=False,
        damaged=False,
    )


def candidates(*texts: str) -> list[RerankCandidate]:
    return [
        RerankCandidate(source(f"c{i}", t), i, 1 - i / 10, "similarity", object())
        for i, t in enumerate(texts, start=1)
    ]


# --- C2: service --------------------------------------------------------------------


def test_pairs_use_candidate_text_and_are_scored_in_batches():
    model = FakeCrossEncoder()
    service = make_service(model, batch_size=2)
    texts = ["alpha", "beta", "gamma alpha", "delta", "alpha beta"]
    result = service.rerank("alpha beta", candidates(*texts), top_k=5)
    assert [len(b) for b in model.calls] == [2, 2, 1]
    assert [p for b in model.calls for p in b] == [("alpha beta", t) for t in texts]
    assert result.scored == 5
    assert result.max_pair_tokens == 3 + 2 + 2


def test_results_sort_by_descending_score_with_retrieval_rank_tie_break():
    scores = {"a": 1.0, "b": 3.0, "c": 3.0, "d": -2.0}
    service = make_service(FakeCrossEncoder(scores))
    first = service.rerank("q", candidates("a", "b", "c", "d"), top_k=4)
    assert [r.candidate.source.text for r in first.results] == ["b", "c", "a", "d"]
    assert [r.rank for r in first.results] == [1, 2, 3, 4]
    assert [r.rerank_score for r in first.results] == [3.0, 3.0, 1.0, -2.0]
    again = service.rerank("q", candidates("a", "b", "c", "d"), top_k=4)
    assert [r.candidate.key for r in again.results] == [
        r.candidate.key for r in first.results
    ]


def test_top_k_limits_output_but_every_candidate_is_scored():
    service = make_service(FakeCrossEncoder({"a": 1, "b": 2, "c": 3}))
    result = service.rerank("q", candidates("a", "b", "c"), top_k=2)
    assert [r.source.text for r in result.results] == ["c", "b"]
    assert result.scored == 3
    assert len(service.rerank("q", candidates("a"), top_k=5).results) == 1


def test_original_result_and_citation_metadata_are_preserved():
    service = make_service()
    cands = candidates("alpha", "q words")
    result = service.rerank("q words", cands, top_k=2)
    top = result.results[0]
    assert top.candidate is cands[1]
    assert top.candidate.original is cands[1].original
    assert top.source == source("c2", "q words")
    assert (top.candidate.retrieval_rank, top.candidate.retrieval_score) == (2, 0.8)


def test_empty_candidates_return_nothing_without_running_the_model():
    model = FakeCrossEncoder()
    result = make_service(model).rerank("q", [], top_k=3)
    assert result.results == () and result.scored == 0 and model.calls == []
    assert result.max_pair_tokens == 0


@pytest.mark.parametrize("query", ["", "   ", None, 3, "x" * 1001, "nul\x00"], ids=repr)
def test_invalid_queries_are_rejected(query):
    with pytest.raises(RerankInputError):
        make_service().rerank(query, candidates("a"), top_k=1)


@pytest.mark.parametrize("top_k", [0, -1, 101, True, 2.0, "3"], ids=repr)
def test_invalid_top_k_is_rejected(top_k):
    with pytest.raises(RerankInputError):
        make_service().rerank("q", candidates("a"), top_k=top_k)


@pytest.mark.parametrize("batch_size", [0, 257, True, 1.5])
def test_invalid_batch_size_is_rejected(batch_size):
    with pytest.raises(RerankInputError):
        make_service(batch_size=batch_size)
    with pytest.raises(RerankInputError):
        RerankingService.load(
            spec=SPEC, batch_size=batch_size, loader=lambda *a, **k: 1
        )


def _with(cands, index, **changes):
    c = cands[index]
    fields = {
        "source": c.source,
        "retrieval_rank": c.retrieval_rank,
        "retrieval_score": c.retrieval_score,
        "retrieval_score_name": c.retrieval_score_name,
        "original": c.original,
    }
    cands[index] = RerankCandidate(**(fields | changes))
    return cands


@pytest.mark.parametrize(
    "build",
    [
        lambda: "not a list",
        lambda: [object()],
        lambda: candidates(*["t"] * 101),
        lambda: _with(candidates("a", "b"), 1, retrieval_rank=1),  # not increasing
        lambda: _with(candidates("a", "b"), 1, retrieval_rank=0),
        lambda: _with(candidates("a", "b"), 1, source=source("c1", "b")),  # duplicate
        lambda: _with(candidates("a", "b"), 1, source=source("c9", chunk_set_id=2)),
        lambda: _with(candidates("a"), 0, source=source("c1", "  ")),
        lambda: _with(candidates("a"), 0, source=source("c1", "x" * 20_001)),
    ],
    ids=[
        "string",
        "wrong-type",
        "too-many",
        "rank-order",
        "rank-zero",
        "duplicate",
        "mixed-collection",
        "empty-text",
        "huge-text",
    ],  # fmt: skip
)
def test_invalid_candidates_are_rejected_before_the_model(build):
    model = FakeCrossEncoder()
    with pytest.raises(RerankInputError):
        make_service(model).rerank("q", build(), top_k=1)
    assert model.calls == []


def test_duplicate_candidates_are_rejected_explicitly():
    cands = _with(candidates("a", "b"), 1, source=source("c1", "b"))
    with pytest.raises(RerankInputError, match="duplicates"):
        make_service().rerank("q", cands, top_k=2)


@pytest.mark.parametrize(
    ("output", "match"),
    [
        (np.array([1.0, np.nan]), "non-finite"),
        (np.array([1.0, np.inf]), "non-finite"),
        (np.array([[1.0], [2.0]]), "shape"),
        (np.array([1.0]), "shape"),
        (np.array([1.0, 2.0, 3.0]), "shape"),
        (np.array(["a", "b"]), "scores"),
    ],
    ids=["nan", "inf", "2d", "too-few", "too-many", "strings"],
)
def test_invalid_model_scores_are_rejected(output, match):
    model = FakeCrossEncoder()
    model.output = output
    with pytest.raises(RerankScoreError, match=match):
        make_service(model, batch_size=8).rerank("q", candidates("a", "b"), top_k=2)


def test_pairs_over_the_token_budget_reject_the_whole_request():
    model = FakeCrossEncoder()
    service = make_service(model)
    fits = " ".join(["w"] * (LIMIT - 4))  # 3 special + 1 query word + LIMIT-4
    assert service.pair_tokens("q", [fits]) == [LIMIT]
    service.rerank("q", candidates(fits), top_k=1)  # exactly the limit is accepted
    model.calls.clear()
    secret_passage = "secret " * (LIMIT - 3)
    with pytest.raises(RerankTokenLimitError) as info:
        service.rerank("q", candidates("ok", secret_passage), top_k=2)
    assert (info.value.index, info.value.tokens, info.value.limit) == (
        1,
        LIMIT + 1,
        LIMIT,
    )
    assert "secret" not in str(info.value)
    assert model.calls == []  # nothing skipped, truncated or partly scored
    long_query = " ".join(["confidential"] * (LIMIT - 3))
    with pytest.raises(RerankTokenLimitError) as info:
        service.rerank(long_query, candidates("a"), top_k=1)
    assert "confidential" not in str(info.value)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda m: setattr(m, "activation_fn", Sigmoid()), "activation"),
        (lambda m: setattr(m, "num_labels", 2), "num_labels"),
        (lambda m: setattr(m, "max_seq_length", 16), "max_length"),
        (lambda m: setattr(m, "device", "cuda:0"), "device"),
        (lambda m: setattr(m, "preprocess_extra", 1), "tokenize differently"),
    ],
)
def test_a_model_that_does_not_match_the_spec_is_refused(change, match):
    model = FakeCrossEncoder()
    change(model)
    with pytest.raises(RerankerConfigError, match=match):
        make_service(model)


def test_a_model_that_truncates_below_the_limit_is_refused():
    model = FakeCrossEncoder()
    original = model.preprocess
    model.preprocess = lambda pairs: (
        {"input_ids": np.zeros((1, LIMIT - 1))}
        if len(pairs[0][1].split()) > 2
        else original(pairs)
    )
    with pytest.raises(RerankerConfigError, match="truncates"):
        make_service(model)


def test_a_model_changed_after_construction_is_refused():
    model = FakeCrossEncoder()
    service = make_service(model)
    model.max_seq_length = 16
    with pytest.raises(RerankerConfigError, match="max_length"):
        service.rerank("q", candidates("a"), top_k=1)
    model.max_seq_length = LIMIT
    model.tokenizer = FakeTokenizer()
    with pytest.raises(RerankerConfigError, match="tokenizer"):
        service.rerank("q", candidates("a"), top_k=1)


def test_load_uses_the_model_once_and_reuses_it(monkeypatch):
    monkeypatch.setattr(reranking_module, "apply_offline_mode", lambda: None)
    loads = []

    def loader(spec, *, offline):
        loads.append((spec, offline))
        return FakeCrossEncoder()

    service = RerankingService.load(spec=SPEC, loader=loader)
    for _ in range(3):
        service.rerank("q", candidates("a", "b"), top_k=1)
    assert loads == [(SPEC, True)]
    assert service.batch_size == 16 and service.max_length == LIMIT


def test_load_errors_are_sanitized(monkeypatch):
    monkeypatch.setattr(reranking_module, "apply_offline_mode", lambda: None)

    def loader(spec, *, offline):
        raise OSError("/home/user/.cache/token=hf_SECRET not found")

    with pytest.raises(ModelLoadError) as info:
        RerankingService.load(spec=SPEC, loader=loader)
    assert "SECRET" not in str(info.value) and ".cache" not in str(info.value)
    assert "OSError" in str(info.value) and info.value.__cause__ is None


def test_online_load_is_refused_when_offline_mode_is_active(monkeypatch):
    monkeypatch.setattr(reranking_module, "offline_mode_active", lambda: True)
    with pytest.raises(RerankerConfigError, match="offline mode"):
        RerankingService.load(spec=SPEC, offline=False, loader=lambda *a, **k: None)


@pytest.mark.parametrize(
    "change", [{"revision": "main"}, {"max_length": 600}, {"num_labels": 2}]
)
def test_invalid_specs_are_refused(change):
    import dataclasses

    with pytest.raises(RerankerConfigError):
        RerankingService(FakeCrossEncoder(), spec=dataclasses.replace(SPEC, **change))


def test_logs_contain_no_query_or_passage_text(caplog):
    caplog.set_level(logging.DEBUG, logger="backend.retrieval")
    make_service().rerank("private question", candidates("hidden passage"), top_k=1)
    assert caplog.records
    assert "private" not in caplog.text and "hidden" not in caplog.text


def test_reranking_errors_are_retrieval_errors_for_the_harness():
    assert issubclass(RerankingError, RetrievalError)
    assert issubclass(RerankTokenLimitError, RANKER_ERRORS)


# --- C3: integration with the existing retrievers ----------------------------------


COLLECTION = RetrievalCollection(
    chunk_set_id=1,
    edition_id=EDITION,
    document_id="drill-doc",
    publication_number=None,
    title=None,
    publication_date=None,
    verification="chunked-source",
    pdf_fingerprint_verified=True,
    space_fingerprint=FP,
    model_id="fake",
    eligible_chunks=9,
)
TIMINGS = RetrievalTimings(
    encoding_ms=1.0, connection_ms=None, database_ms=2.0, total_ms=4.0
)


def retrieved(rank: int, src: ChunkSource) -> RetrievedChunk:
    return RetrievedChunk(
        rank=rank, distance=rank / 10, similarity=1 - rank / 10,
        space_fingerprint=FP, **{f: getattr(src, f) for f in ChunkSource.__slots__},
    )  # fmt: skip


class FakeSemantic(SemanticRetriever):
    """The real class (for the type check) with a scripted ``search``."""

    def __init__(self, sources_by_query):
        self.sources = sources_by_query
        self.requests: list[RetrievalRequest] = []

    @property
    def service(self):
        return types.SimpleNamespace(fingerprint=FP)

    def search(self, request, *, conn=None):
        self.requests.append(request)
        srcs = self.sources[request.query][: request.top_k]
        return RetrievalResponse(
            COLLECTION, tuple(retrieved(i, s) for i, s in enumerate(srcs, 1)), TIMINGS
        )


class FakeHybrid(HybridRetriever):
    def __init__(self, sources):
        self.sources = sources
        self.requests: list[HybridRequest] = []

    @property
    def service(self):
        return types.SimpleNamespace(fingerprint=FP)

    def search(self, request, *, conn=None):
        self.requests.append(request)
        results = tuple(
            HybridChunk(
                rank=i,
                rrf_score=1 / (60 + i),
                semantic_rank=i,
                semantic_similarity=0.5,
                lexical_rank=None,
                lexical_score=None,
                source=s,
            )  # fmt: skip
            for i, s in enumerate(self.sources[: request.top_k], 1)
        )
        return HybridResponse(COLLECTION, results, TIMINGS, len(results), 0)


def semantic_request(**changes) -> RetrievalRequest:
    fields = {"query": "alpha", "chunk_set_id": 1, "space_fingerprint": FP, "top_k": 20}
    return RetrievalRequest(**(fields | changes))


def test_semantic_retrieval_depth_candidate_depth_and_final_k():
    texts = ["x"] * 6 + ["alpha"]  # the best passage is retrieved 7th
    base = FakeSemantic({"alpha": [source(f"s{i}", t) for i, t in enumerate(texts, 1)]})
    model = FakeCrossEncoder()
    retriever = RerankedRetriever(base, make_service(model))

    shallow = retriever.search(semantic_request(top_k=7), top_k=2, candidate_depth=5)
    assert base.requests[-1].top_k == 7  # retrieval depth is the request's own
    assert shallow.candidates == 5 and shallow.candidate_depth == 5
    assert sum(len(b) for b in model.calls) == 5  # only the pool is scored
    assert "s7" not in [r.source.chunk_id for r in shallow.results]
    assert len(shallow.retrieval.results) == 7  # complete base response kept

    deep = retriever.search(semantic_request(top_k=7), top_k=2)  # depth = retrieval
    assert deep.results[0].source.chunk_id == "s7"
    top = deep.results[0].candidate
    assert isinstance(top.original, RetrievedChunk)
    assert top.original is deep.retrieval.results[6]
    assert (top.retrieval_rank, top.retrieval_score_name) == (7, "similarity")
    assert top.source.page_labels == (PageLabel(70, "5-6"),)
    assert deep.timings.retrieval_ms == 4.0 and deep.timings.rerank_ms >= 0


def test_hybrid_results_keep_both_original_rankings():
    base = FakeHybrid([source("h1", "x"), source("h2", "alpha")])
    request = HybridRequest(
        query="alpha", chunk_set_id=1, space_fingerprint=FP, top_k=20, candidate_k=20
    )
    response = RerankedRetriever(base, make_service()).search(request, top_k=1)
    (top,) = response.results
    assert isinstance(top.candidate.original, HybridChunk)
    assert top.candidate.original.semantic_rank == 2
    assert top.candidate.retrieval_score == pytest.approx(1 / 62)
    assert top.candidate.retrieval_score_name == "rrf_score"
    assert base.requests[0].candidate_k == 20 and base.requests[0].rank_constant == 60


@pytest.mark.parametrize(
    ("top_k", "depth"), [(6, 5), (2, 21), (0, 5), (2, 0), (True, 5)]
)
def test_invalid_depths_are_rejected_before_retrieval(top_k, depth):
    base = FakeSemantic({"alpha": [source("s1")]})
    retriever = RerankedRetriever(base, make_service())
    with pytest.raises(InvalidRetrievalRequestError):
        retriever.search(semantic_request(), top_k=top_k, candidate_depth=depth)
    assert base.requests == []


def test_request_type_must_match_the_base_retriever():
    retriever = RerankedRetriever(FakeSemantic({}), make_service())
    hybrid = HybridRequest(query="q", chunk_set_id=1, space_fingerprint=FP)
    with pytest.raises(TypeError):
        retriever.search(hybrid, top_k=1)
    with pytest.raises(TypeError):
        RerankedRetriever(object(), make_service())  # type: ignore[arg-type]


def test_candidates_outside_the_selected_collection_are_refused():
    base = FakeSemantic({"alpha": [source("s1", chunk_set_id=2)]})
    with pytest.raises(RerankingError, match="outside"):
        RerankedRetriever(base, make_service()).search(semantic_request(), top_k=1)


def test_a_reranker_returning_a_foreign_or_duplicate_chunk_is_refused():
    class Rogue:
        def rerank(self, query, candidates, *, top_k):
            foreign = RerankCandidate(source("zz"), 99, 0.0, "similarity", None)
            from backend.retrieval import RerankedChunk

            return RerankResult(
                (RerankedChunk(1, 1.0, foreign),), 1, 5, RerankTimings(0, 0, 0)
            )

    base = FakeSemantic({"alpha": [source("s1")]})
    with pytest.raises(RerankingError, match="not a candidate"):
        RerankedRetriever(base, Rogue()).search(semantic_request(), top_k=1)


def test_a_reranking_failure_has_no_retrieval_order_fallback():
    base = FakeSemantic({"alpha": [source("s1", "w " * LIMIT)]})
    with pytest.raises(RerankTokenLimitError):
        RerankedRetriever(base, make_service()).search(semantic_request(), top_k=1)


def test_empty_retrieval_reranks_to_an_empty_result():
    base = FakeSemantic({"alpha": []})
    response = RerankedRetriever(base, make_service()).search(
        semantic_request(), top_k=3
    )
    assert response.results == () and response.candidates == 0


# --- C4: harness adapter and evaluation-only helpers -------------------------------


def _harness_source(cid: str, text: str | None = None) -> ChunkSource:
    spans = tuple(ChunkSpan(i.page, i.start, i.end) for i in CHUNKS[cid].spans)
    base = source(cid, text or cid)
    return ChunkSource(
        **{f: getattr(base, f) for f in ChunkSource.__slots__ if f != "source_spans"},
        source_spans=spans,
    )


def _harness(fail: frozenset[str] = frozenset()):
    data = harness_dataset()
    order = ["cX", "cX2", "cA", "cB", "cD"]
    pools = {
        q.query: [_harness_source("cX", "w " * LIMIT)]
        if q.query_id in fail
        else [_harness_source(c) for c in order]
        for q in data.queries
    }
    scores = {"cX": 0.0, "cX2": -1.0, "cA": 5.0, "cB": 4.0, "cD": 3.0}
    retriever = RerankedRetriever(
        FakeSemantic(pools), make_service(FakeCrossEncoder(scores))
    )
    mapped = map_evidence(data, collection(), list(CHUNKS.values()))
    ranker = reranked_ranker(
        retriever,
        request=lambda q: semantic_request(query=q, top_k=5),
        candidate_depth=5,
        conn=None,  # type: ignore[arg-type]
    )
    return data, mapped, ranker


def test_reranked_ranker_moves_evidence_up_and_reports_stage_timings():
    data, mapped, ranker = _harness()
    run = evaluate(data, ranker, mapped, k=3, depth=5)
    assert {o.classification for o in run.outcomes} == {"complete"}
    assert all(o.retrieved == ("cA", "cB", "cD") for o in run.outcomes)
    latency = _latency(run)
    assert {"retrieval_ms", "rerank_ms", "total_ms"} <= set(latency)


def test_one_failing_query_is_a_retrieval_error_and_the_rest_are_scored():
    data, mapped, ranker = _harness(fail=frozenset({"q-2"}))
    run = evaluate(data, ranker, mapped, k=3, depth=5)
    classes = {o.query_id: o.classification for o in run.outcomes}
    assert classes.pop("q-2") == "retrieval_error"
    assert set(classes.values()) == {"complete"}
    failed = next(o for o in run.outcomes if o.query_id == "q-2")
    assert "RerankTokenLimitError" in failed.error and "w w" not in failed.error
    assert "question" not in failed.error


def test_all_queries_failing_are_all_retrieval_errors():
    data, mapped, ranker = _harness(fail=frozenset(f"q-{n}" for n in range(1, 6)))
    run = evaluate(data, ranker, mapped, k=3, depth=5)
    assert {o.classification for o in run.outcomes} == {"retrieval_error"}
    assert run.scored == ()


def test_latency_keeps_its_earlier_shape_without_reranking_stages():
    from test_evaluation import RANKINGS, run

    _, _, result = run(RANKINGS)
    assert set(_latency(result)) == {"encoding_ms", "database_ms", "total_ms"}


def test_memo_scores_identical_pools_once_and_matches_a_fresh_call():
    model = FakeCrossEncoder({"a": 1.0, "b": 2.0, "c": 3.0})
    service = make_service(model)
    memo = rc.MemoReranker(service)
    cands = candidates("a", "b", "c")
    first = memo.rerank("q", cands, top_k=1)
    deep = memo.rerank("q", cands, top_k=3)
    assert (memo.misses, memo.hits, memo.pairs_scored) == (1, 1, 3)
    assert sum(len(b) for b in model.calls) == 3
    fresh = service.rerank("q", cands, top_k=3)
    assert [r.candidate.key for r in deep.results] == [
        r.candidate.key for r in fresh.results
    ]
    assert [r.candidate.key for r in first.results] == [fresh.results[0].candidate.key]
    memo.rerank("q", cands[:2], top_k=2)  # a different pool is a miss
    assert memo.misses == 2


def test_memo_does_not_store_errors():
    memo = rc.MemoReranker(make_service())
    bad = candidates("w " * LIMIT)
    for _ in range(2):
        with pytest.raises(RerankTokenLimitError):
            memo.rerank("q", bad, top_k=1)
    assert memo.misses == 2 and memo.hits == 0


def _summary(cls, ranks):
    return {"classification": cls, "satisfied_at_rank": ranks}


def test_essential_evidence_classes_distinguish_pool_cutoff_and_rank_changes():
    absent = rc.classify_rerank(
        _summary("partial", {"r1": 2, "r2": None}),
        _summary("partial", {"r1": 1, "r2": None}), 5, {"r1": 1.0, "r2": 0.0},
    )  # fmt: skip
    assert absent["class"] == "absent_from_pool" and absent["absent_from_pool"] == [
        "r2"
    ]
    lower = rc.classify_rerank(
        _summary("complete", {"r1": 4, "r2": 1}),
        _summary("complete", {"r1": 2, "r2": 3}), 5, {"r1": 1.0, "r2": 1.0},
    )  # fmt: skip
    assert lower["class"] == "complete"
    assert (lower["ranked_lower"], lower["ranked_higher"]) == (["r1"], ["r2"])
    assert rc.classify_rerank(_summary("retrieval_error", {}), {}, 5, {}) == {
        "class": "error"
    }


# C10: below K is removed by cutoff, never also "ranked lower (still in K)".
def test_evidence_moved_from_rank_3_to_8_at_k5_is_removed_by_cutoff_only():
    out = rc.classify_rerank(
        _summary("ranking_miss", {"r1": 8}), _summary("complete", {"r1": 3}), 5,
        {"r1": 1.0},
    )  # fmt: skip
    assert out["class"] == "removed_by_cutoff"
    assert out["below_k"] == ["r1"] and out["in_k"] == []
    assert out["ranked_lower"] == [] and out["ranked_higher"] == []
    assert out["requirements"] == {"r1": "below_k"}


def test_a_multi_evidence_question_can_mix_requirement_classes():
    out = rc.classify_rerank(
        _summary("ranking_miss", {"r1": 4, "r2": 9, "r3": None}),
        _summary("complete", {"r1": 2, "r2": 1, "r3": None}), 5,
        {"r1": 1.0, "r2": 1.0, "r3": 0.4},
    )  # fmt: skip
    assert out["requirements"] == {
        "r1": "in_k", "r2": "below_k", "r3": "partial_in_pool"
    }  # fmt: skip
    assert out["class"] == "partial_in_pool"  # the worst requirement
    assert out["ranked_lower"] == ["r1"]  # r2 is counted once, as below K
    sizes = [len(out[c]) for c in rc.REQUIREMENT_CLASSES]
    assert sum(sizes) == 3  # each requirement in exactly one class


# C11: coverage from the AFT-015 metrics over the whole pool.
def _pool(*ids):
    return types.SimpleNamespace(
        results=[
            types.SimpleNamespace(rank=i, source=_harness_source(c))
            for i, c in enumerate(ids, start=1)
        ]
    )


@pytest.mark.parametrize(
    ("pool", "expected"),
    [
        (("cX2", "cX3"), {"r1": "absent_from_pool", "r2": "absent_from_pool"}),
        (("cA", "cX2"), {"r1": "partial_in_pool", "r2": "absent_from_pool"}),
        # r1 needs cA and cB together: full coverage across two chunks
        (("cX2", "cA", "cD", "cX3", "cB", "cX"), {"r1": "below_k", "r2": "in_k"}),
        (("cA", "cB", "cD"), {"r1": "in_k", "r2": "in_k"}),
    ],
    ids=["zero", "partial", "full-across-chunks-below-k", "full-in-k"],
)
def test_pool_coverage_separates_absent_partial_and_full_evidence(pool, expected):
    data = harness_dataset()
    query = data.queries[0]
    source = ("drill-doc", EDITION)
    coverage = rc.pool_coverage(query, _pool(*pool), source, depth=10)
    from backend.evaluation.metrics import evaluate_query

    metrics = evaluate_query(query, tuple(_ranked_from(pool)), k=10, source=source)
    ranks = {r.requirement_id: r.satisfied_at_rank for r in metrics.essential}
    cls = "complete" if all(r is not None and r <= 3 for r in ranks.values()) else "x"
    out = rc.classify_rerank(_summary(cls, ranks), _summary(cls, ranks), 3, coverage)
    assert out["requirements"] == expected
    if "partial_in_pool" in expected.values():
        assert 0 < coverage["r1"] < 1
    if expected["r1"] == "absent_from_pool":
        assert coverage["r1"] == 0


def _ranked_from(ids):
    from backend.evaluation.harness import _ranked

    return [_ranked(i, _harness_source(c)) for i, c in enumerate(ids, start=1)]


def test_changes_lists_improvements_and_regressions():
    out = rc.changes({"a", "b"}, {"b", "c"}, total=5)
    assert out == {"improved": ["a"], "regressed": ["c"], "both_complete": 1,
                   "neither_complete": 2}  # fmt: skip


def test_pool_scores_flags_distractors_without_text():
    base = FakeSemantic({"alpha": [source("e1", "x"), source("d1", "alpha")]})
    response = RerankedRetriever(base, make_service()).search(
        semantic_request(), top_k=2
    )
    out = rc.pool_scores(response, relevant={"e1"}, classes={"d1": "index"})
    assert out["top1_is_distractor"] is True
    assert out["distractors_above_best_evidence"] == ["d1"]
    assert out["pool"][0]["navigation"] is True
    assert "alpha" not in repr(out)


def test_comparison_configurations_match_the_story():
    table = [(c.name, c.method, c.pool, c.k, c.depth) for c in rc.CONFIGS]
    assert table == [
        ("semantic-k5", "semantic", None, 5, 20),
        ("semantic-k10", "semantic", None, 10, 20),
        ("semantic-k20", "semantic", None, 20, 20),
        ("semantic-rerank-c10-k5", "semantic", 10, 5, 10),
        ("semantic-rerank-c20-k5", "semantic", 20, 5, 20),
        ("semantic-rerank-c20-k10", "semantic", 20, 10, 20),
        ("hybrid-rerank-c20-k10", "hybrid", 20, 10, 20),
    ]
    assert (rc.HYBRID_CANDIDATE_K, rc.RANK_CONSTANT, rc.BATCH_SIZE) == (20, 60, 16)


def test_comparison_refuses_holdout_queries():
    from test_evaluation import Q1, dataset

    from backend.evaluation.metrics import EvaluationInputError

    holdout = dataset(Q1, split="holdout")
    with pytest.raises(EvaluationInputError, match="development"):
        rc.run_comparison(
            holdout, None, None, semantic=None, hybrid=None, reranker=None,  # type: ignore[arg-type]
            classes={}, chunk_tokens={}, chunk_chars={},
        )  # fmt: skip


def test_comparison_module_names_no_holdout_loader():
    import inspect

    text = inspect.getsource(rc)
    assert "load_holdout" not in text and "load_development" in text


def test_historical_check_refuses_an_incompatible_baseline():
    out = rc.historical_check(
        {"story": "AFT-015", "dataset": {"sha256": "x"}}, {}, {},
        dataset_sha="y", chunk_set_id=47, space=FP,
    )  # fmt: skip
    assert out["compatible_identity"] is False and out["verified"] is False
    assert out["unverified_reasons"]


AGG = {m: 0.5 for m in rc.BASELINE_METRICS}


def _config(per_query, *, k=5, aggregate=AGG):
    classes = {"complete": [q for q, v in per_query.items()
                            if v["classification"] == "complete"]}  # fmt: skip
    return {"k": k, "per_query": per_query, "classes": classes, "aggregate": aggregate}


def _entry(retrieved, cls="complete"):
    return {"classification": cls, "retrieved": list(retrieved)}


FIVE = ["a", "b", "c", "d", "e"]


def _historical(old_configs, new_semantic, new_hybrid):
    baseline = {
        "story": "AFT-016", "generated_at": "t",
        "dataset": {"sha256": "d"},
        "collection": {"chunk_set_id": 47, "space_fingerprint": FP},
        "configurations": old_configs,
    }  # fmt: skip
    return rc.historical_check(
        baseline, new_semantic, {"hybrid-rerank-c20-k10": new_hybrid},
        dataset_sha="d", chunk_set_id=47, space=FP,
    )  # fmt: skip


def _all(per_query_by_k, hybrid_per_query, **kw):
    sem = {f"semantic-k{k}": _config(per_query_by_k(k), k=k) for k in (5, 10, 20)}
    return sem, _config(hybrid_per_query, k=10, **kw)


def test_historical_check_verifies_identical_rankings_and_aggregates():
    sem, hyb = _all(lambda k: {"q1": _entry(FIVE)}, {"q1": _entry(FIVE)})
    out = _historical({**sem, "hybrid-k10": hyb}, sem, hyb)
    assert out["verified"] is True
    assert out["semantic-k5"]["rankings_identical"] is True
    assert out["semantic-k5"]["comparable_queries"] == 1


# C12: a failed live query is unavailable, never identical.
def test_a_failed_live_query_is_unavailable_not_identical():
    old_sem, hyb = _all(lambda k: {"q1": _entry(FIVE), "q2": _entry(FIVE)},
                        {"q1": _entry(FIVE)})  # fmt: skip
    new_sem, _ = _all(
        lambda k: {"q1": _entry(FIVE), "q2": _entry([], "retrieval_error")},
        {"q1": _entry(FIVE)},
    )
    out = _historical({**old_sem, "hybrid-k10": hyb}, new_sem, hyb)
    k5 = out["semantic-k5"]
    assert k5["rankings_identical"] is None and k5["differing_queries"] == []
    assert k5["unavailable_queries"] == {"q2": "current retrieval_error"}
    assert out["verified"] is False


def test_length_differences_differ_and_empty_scored_rankings_compare():
    old_sem, hyb = _all(lambda k: {"q1": _entry(FIVE), "q2": _entry([], "partial")},
                        {"q1": _entry(FIVE)})  # fmt: skip
    new_sem, _ = _all(lambda k: {"q1": _entry(FIVE[:4]), "q2": _entry([], "partial")},
                      {"q1": _entry(FIVE)})  # fmt: skip
    out = _historical({**old_sem, "hybrid-k10": hyb}, new_sem, hyb)
    k5 = out["semantic-k5"]
    assert k5["rankings_identical"] is False and k5["differing_queries"] == ["q1"]
    assert k5["comparable_queries"] == 2  # an empty scored ranking is comparable


def test_a_different_historical_k_is_unavailable():
    sem, hyb = _all(lambda k: {"q1": _entry(FIVE)}, {"q1": _entry(FIVE)})
    old = dict(sem, **{"semantic-k5": _config({"q1": _entry(FIVE)}, k=10)})
    out = _historical({**old, "hybrid-k10": hyb}, sem, hyb)
    assert out["semantic-k5"]["rankings_identical"] is None
    assert "historical K is 10" in out["semantic-k5"]["unavailable_reason"]
    assert out["verified"] is False


# C13: an AFT-016 configuration with no scored query (aggregate: null).
def test_a_null_historical_aggregate_is_unavailable_and_does_not_crash():
    failed = {"q1": _entry([], "retrieval_error")}
    sem, hyb = _all(lambda k: {"q1": _entry(FIVE)}, {"q1": _entry(FIVE)})
    old = dict(sem, **{"semantic-k10": _config(failed, k=10, aggregate=None)})
    out = _historical({**old, "hybrid-k10": hyb}, sem, hyb)
    k10 = out["semantic-k10"]
    assert k10["aggregate_identical"] is None
    assert k10["aggregate_unavailable_reason"] == "historical aggregate unavailable"
    assert k10["rankings_identical"] is None
    assert out["verified"] is False
    result = {"configurations": {}, "timing": {}}
    assert rc.exit_code(result, out) == 1  # verification could not be completed
    assert rc.exit_code(result, {"verified": True}) == 0
    assert rc.exit_code(result, None) == 0


# C9: only questions the quality run ranked are compared.
class _TimingRetriever:
    def __init__(self, ids_by_query):
        self.ids = ids_by_query

    def search(self, request, *, top_k, candidate_depth, conn):
        ids = self.ids[request.query]
        if ids is None:
            raise RerankTokenLimitError(0, 600, 512)
        t = types.SimpleNamespace(
            retrieval_ms=1.0, rerank_ms=2.0, total_ms=3.0,
            rerank=types.SimpleNamespace(inference_ms=1.5),
        )  # fmt: skip
        return types.SimpleNamespace(
            results=[types.SimpleNamespace(source=types.SimpleNamespace(chunk_id=c))
                     for c in ids],
            timings=t,
        )  # fmt: skip


def _timing(ids_by_qid, memoized, excluded):
    data = harness_dataset()
    by_text = {q.query: ids_by_qid[q.query_id] for q in data.queries}
    return rc.timing_pass(
        _TimingRetriever(by_text), lambda q: types.SimpleNamespace(query=q),
        rc.CONFIGS[3], data, None, memoized, excluded,  # type: ignore[arg-type]
    )  # fmt: skip


def test_an_unresolved_evidence_query_with_uncached_results_is_not_a_difference():
    ids = {f"q-{n}": ["cA", "cB"] for n in range(1, 6)}
    memoized = {f"q-{n}": ["cA", "cB"] for n in range(1, 5)}
    memoized["q-4"] = ["cA", "cB"]
    out = _timing(ids, memoized, {"q-5": "evidence_missing_from_collection"})
    assert out["rankings_equal_to_memoized"] is True
    assert out["differing_queries"] == [] and out["comparable"] == 4
    assert out["excluded"] == {"q-5": "evidence_missing_from_collection"}


def test_empty_scored_rankings_compare_and_differences_are_reported():
    ids = {"q-1": [], "q-2": ["cB"], "q-3": ["cA"], "q-4": None, "q-5": ["cA"]}
    memoized = {"q-1": [], "q-2": ["cA"], "q-3": ["cA"], "q-4": ["cA"]}
    out = _timing(ids, memoized, {"q-5": "retrieval_error"})
    assert out["differing_queries"] == ["q-2"]
    assert out["failed_comparable_queries"] == ["q-4"]
    assert out["rankings_equal_to_memoized"] is False


def test_no_comparable_queries_is_not_equivalence():
    ids = {f"q-{n}": None for n in range(1, 6)}
    excluded = {f"q-{n}": "retrieval_error" for n in range(1, 6)}
    out = _timing(ids, {}, excluded)
    assert out["comparable"] == 0 and out["rankings_equal_to_memoized"] is None
    assert len(out["failures"]) == 5 and out["samples"] == 0
