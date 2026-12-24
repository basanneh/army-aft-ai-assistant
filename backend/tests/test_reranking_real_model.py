"""AFT-017 reranking with the real pinned cross-encoder (offline, opt-in).

``AFT_EMBEDDING_MODELS=1``: the cached ``cross-encoder/ms-marco-MiniLM-L6-v2``
at the pinned revision, loaded with no network access. The database test
also needs ``AFT_DB_TESTS=1`` and the locked collection (chunk set of
recursive 1000 with the pinned BGE Small space); it only reads.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from backend.retrieval import (
    DEFAULT_RERANKER,
    ChunkSource,
    RerankCandidate,
    RerankingService,
    RerankTokenLimitError,
)
from backend.retrieval.models import ChunkSpan, PageLabel

pytestmark = pytest.mark.integration

REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
QUERY = "What is the first exercise in Conditioning Drill 2?"
PASSAGES = (
    "Running improves cardiovascular endurance.",
    "The Turn and Lunge is the first exercise in Conditioning Drill 2.",
    "The Preparation Drill contains ten exercises.",
    "The Power Jump is an exercise in Conditioning Drill 1.",
    "Conditioning Drill 2 develops strength and agility.",
)


@pytest.fixture(scope="module")
def service() -> RerankingService:
    if os.environ.get("AFT_EMBEDDING_MODELS") != "1":
        pytest.skip("set AFT_EMBEDDING_MODELS=1 to run (cached model, offline)")
    return RerankingService.load(offline=True)


def source(cid: str, text: str) -> ChunkSource:
    return ChunkSource(
        chunk_id=cid, chunk_set_id=1, ordinal=1, document_id="d", edition_id="e",
        section_id="s", text=text, text_sha256="f" * 64, chapter=None,
        heading_path=(), contextual_heading_path=(), pages=(1,),
        page_labels=(PageLabel(1, None),), source_spans=(ChunkSpan(1, 0, 1),),
        content_class="exercise", region="body", drill_group_id=None,
        heading_only=False, damaged=False,
    )  # fmt: skip


def candidates(texts) -> list[RerankCandidate]:
    return [
        RerankCandidate(source(f"c{i}", t), i, 0.0, "similarity", None)
        for i, t in enumerate(texts, start=1)
    ]


def test_the_pinned_model_loads_offline_on_cpu_with_logit_output(service):
    d = service.description
    assert (d.model_id, d.revision) == (DEFAULT_RERANKER.model_id, REVISION)
    assert DEFAULT_RERANKER.revision == REVISION
    assert (d.num_labels, d.activation, d.device) == (1, "Identity", "cpu")
    assert (d.max_length, d.max_position_embeddings) == (512, 512)
    assert d.architecture == "BertForSequenceClassification"
    assert (d.vocab_size, d.do_lower_case) == (30522, True)
    assert service.batch_size == 16


def test_the_answer_passage_ranks_first_and_scores_are_logits(service):
    result = service.rerank(QUERY, candidates(PASSAGES), top_k=5)
    assert result.results[0].source.chunk_id == "c2"
    scores = [r.rerank_score for r in result.results]
    assert scores == sorted(scores, reverse=True)
    assert all(np.isfinite(scores))
    assert scores[0] > 1 and scores[-1] < 0  # unbounded logits, not probabilities


def test_batch_size_does_not_change_the_ranking(service):
    single = RerankingService(service._model, batch_size=1)  # same loaded model
    a = service.rerank(QUERY, candidates(PASSAGES), top_k=5)
    b = single.rerank(QUERY, candidates(PASSAGES), top_k=5)
    assert [r.candidate.key for r in a.results] == [r.candidate.key for r in b.results]
    np.testing.assert_allclose(
        [r.rerank_score for r in a.results], [r.rerank_score for r in b.results],
        atol=1e-4,
    )  # fmt: skip


def test_the_real_token_budget_is_exact_and_never_truncates(service):
    query_tokens = service.pair_tokens("word", ["word"])[0]  # [CLS] w [SEP] w [SEP]
    assert query_tokens == 5
    fits = " ".join(["word"] * (512 - 4))
    assert service.pair_tokens("word", [fits]) == [512]
    service.rerank("word", candidates([fits]), top_k=1)
    with pytest.raises(RerankTokenLimitError) as info:
        service.rerank("word", candidates([fits + " word"]), top_k=1)
    assert info.value.tokens == 513
    dots = "Chapter 1 " + "." * 600  # a table-of-contents dot leader
    with pytest.raises(RerankTokenLimitError):
        service.rerank("contents", candidates([dots]), top_k=1)


# --- database: the locked collection -----------------------------------------------


@pytest.fixture(scope="module")
def locked(service):
    if os.environ.get("AFT_DB_TESTS") != "1":
        pytest.skip("set AFT_DB_TESTS=1 to run")
    from backend.database import connect
    from backend.embeddings import EmbeddingService
    from backend.evaluation.mapping import resolve_collection
    from backend.ingestion.chunking_strategies import ChunkingConfig
    from backend.retrieval import SemanticRetriever

    embedder = EmbeddingService.load("bge-small", offline=True)
    with connect() as conn:
        collection = resolve_collection(
            conn,
            edition_id="atp-7-22-02@2020-10-01",
            chunking=ChunkingConfig(strategy="recursive", chunk_size=1000, overlap=0),
            space_fingerprint=embedder.fingerprint,
        )
    return SemanticRetriever(embedder), collection.chunk_set_id


def test_semantic_reranking_on_the_locked_collection(service, locked):
    from backend.database import connect
    from backend.retrieval import RerankedRetriever, RetrievalRequest

    semantic, set_id = locked
    request = RetrievalRequest(
        query="How is the Turn and Lunge performed?", chunk_set_id=set_id,
        space_fingerprint=semantic.service.fingerprint, top_k=10,
        content_class="exercise",  # existing filter: no contents pages in the pool
    )  # fmt: skip
    with connect() as conn:
        response = RerankedRetriever(semantic, service).search(
            request, top_k=5, candidate_depth=10, conn=conn
        )
        before = semantic.search(request, conn=conn)
    assert len(response.results) == 5 and response.candidates == 10
    retrieved = {r.chunk_id: r for r in before.results}
    keys = [r.candidate.key for r in response.results]
    assert len(set(keys)) == 5
    for r in response.results:
        original = r.candidate.original
        assert r.source.chunk_set_id == set_id
        assert original == retrieved[r.source.chunk_id]  # unchanged, same snapshot
        assert r.source.text_sha256 == original.text_sha256
        assert r.source.source_spans == original.source_spans
    assert response.max_pair_tokens <= 512
