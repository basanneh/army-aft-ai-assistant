"""Semantic retrieval on the real ATP 7-22.02 corpus with the real BGE model
(AFT-014): historical regression against AFT-010 run r07.

Opt-in: ``AFT_DB_TESTS=1`` and ``AFT_EMBEDDING_MODELS=1`` (offline, cached
model). Read-only: the corpus is never ingested, changed or deleted here.

Two verifications are kept apart:

- **Ranking:** the top-5 chunk ids, in order, for the 10 queries of
  ``queries.v1.json`` must equal the committed r07 fixture. Needs the fixture
  (hash-checked) and the stored collection made from r07's checkpoint.
- **Numerical:** stored vectors against the saved r07 vectors, and pgvector
  distances against NumPy. Needs the git-ignored r07 ``.npy``: if it is
  missing the test skips ("numerical NOT verified"); if it exists with a
  different SHA-256 it **fails** (corrupted or replaced artifact).

A fixture whose SHA-256 differs from the one recorded in
``tests/fixtures/README.md`` also fails: fixtures are never regenerated.
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pytest
from test_embedding_service_integration import BASELINE, EXPERIMENTS
from test_vector_ingestion_real_model import GOLDEN_SPACE

from backend.database import connect
from backend.embeddings import EmbeddingService
from backend.retrieval import RetrievalRequest, SemanticRetriever

pytestmark = pytest.mark.integration

FIXTURE_SHA256 = "9b09be8df184e67936b07a8f41bb14415a6f6a0721543330ef5b4de23f03bc99"
R07_VECTORS = EXPERIMENTS / "aft-010.report.r07.npy"
NEAR_TIE = 1e-4
VECTOR_TOLERANCE = 1e-6
DISTANCE_TOLERANCE = 1e-5


@pytest.fixture(scope="module")
def baseline():
    if (
        os.environ.get("AFT_DB_TESTS") != "1"
        or os.environ.get("AFT_EMBEDDING_MODELS") != "1"
    ):
        pytest.skip("set AFT_DB_TESTS=1 and AFT_EMBEDDING_MODELS=1 to run")
    raw = BASELINE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FIXTURE_SHA256, (
        "the historical fixture changed; it must never be regenerated"
    )
    return json.loads(raw)


@pytest.fixture(scope="module")
def queries(baseline):
    from backend.embedding_experiments.retrieval import load_query_set
    from backend.embedding_experiments.runner import PACKAGE_QUERY_SET

    loaded, _, sha = load_query_set(PACKAGE_QUERY_SET)
    assert sha == baseline["query_set"]["sha256"]
    return {q.id: q.query for q in loaded}


@pytest.fixture(scope="module")
def chunk_set_id(baseline) -> int:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT chunk_set_id FROM aft.chunk_sets WHERE checkpoint_sha256 = %s",
            (baseline["runs"]["r07"]["checkpoint_sha256"],),
        )
        row = cur.fetchone()
    if row is None:
        pytest.skip("the r07 collection is not ingested: ranking NOT verified")
    return row[0]


@pytest.fixture(scope="module")
def retriever(baseline):
    service = EmbeddingService.load("bge-small", offline=True)
    assert service.fingerprint == GOLDEN_SPACE
    return SemanticRetriever(service)


def historical_vectors(baseline) -> np.ndarray:
    """The saved r07 vectors: missing skips, a hash mismatch fails."""
    if not R07_VECTORS.is_file():
        pytest.skip(f"{R07_VECTORS.name} is missing: numerical NOT verified")
    digest = hashlib.sha256(R07_VECTORS.read_bytes()).hexdigest()
    expected = baseline["runs"]["r07"]["vectors_sha256"]
    if digest != expected:
        pytest.fail(
            f"{R07_VECTORS.name} has SHA-256 {digest}, not the baseline's {expected}: "
            "the historical artifact is corrupted or replaced"
        )
    return np.load(R07_VECTORS, allow_pickle=False)


def run(retriever, chunk_set_id, query, **kwargs):
    request = RetrievalRequest(query, chunk_set_id, GOLDEN_SPACE, **kwargs)
    return retriever.search(request)


# --- ranking ------------------------------------------------------------------


def test_top5_ranking_matches_the_historical_r07_baseline(
    retriever, chunk_set_id, baseline, queries
):
    expected = {
        row["id"]: row["top5_chunk_ids"] for row in baseline["runs"]["r07"]["per_query"]
    }
    actual, scores = {}, {}
    for query_id, query in queries.items():
        results = run(retriever, chunk_set_id, query, top_k=5).results
        actual[query_id] = [r.chunk_id for r in results]
        scores[query_id] = [round(r.similarity, 4) for r in results]
    assert actual == expected, json.dumps(scores, indent=1)


def test_collection_metadata_is_the_ingested_r07_collection(retriever, chunk_set_id):
    response = run(retriever, chunk_set_id, "How do I perform the turn and lunge?")
    c = response.collection
    assert (c.edition_id, c.publication_number, c.eligible_chunks) == (
        "atp-7-22-02@2020-10-01", "ATP 7-22.02", 667,
    )  # fmt: skip
    assert c.verification == "chunked-source"  # not a PDF verification
    assert c.model_id == "BAAI/bge-small-en-v1.5"


def test_filters_on_the_real_corpus(retriever, chunk_set_id):
    query = "How do I perform the Turn and Lunge exercise?"
    combined = run(retriever, chunk_set_id, query, chapter=5, content_class="exercise")
    assert combined.results[0].chunk_id.endswith("1-turn-and-lunge@0-957")
    assert all(
        r.chapter.number == 5 and r.content_class == "exercise"
        for r in combined.results
    )
    glossary = run(retriever, chunk_set_id, query, content_class="glossary").results
    assert glossary and {r.content_class for r in glossary} == {"glossary"}


def test_retrieval_never_encodes_documents(
    retriever, chunk_set_id, queries, monkeypatch
):
    model = retriever.service._model

    def refuse(*_args, **_kwargs):
        raise AssertionError("documents must not be encoded during retrieval")

    monkeypatch.setattr(model, "encode_document", refuse)
    for query in queries.values():
        assert run(retriever, chunk_set_id, query).results


# --- numerical ----------------------------------------------------------------


def test_pgvector_distances_match_numpy_on_the_historical_vectors(
    retriever, chunk_set_id, baseline, queries
):
    historical = historical_vectors(baseline)
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT c.chunk_id, e.embedding::text FROM aft.chunk_embeddings e"
            " JOIN aft.chunks c USING (chunk_set_id, chunk_id)"
            " WHERE e.chunk_set_id = %s AND e.space_fingerprint = %s ORDER BY c.ordinal",
            (chunk_set_id, GOLDEN_SPACE),
        )
        rows = cur.fetchall()
    ids = [r[0] for r in rows]
    stored = np.array([json.loads(r[1]) for r in rows], dtype=np.float32)
    assert stored.shape == historical.shape == (667, 384)
    assert float(np.max(np.abs(stored - historical))) <= VECTOR_TOLERANCE

    near_ties, largest = [], 0.0
    for query_id, query in queries.items():
        q = retriever.service.embed_query(query).astype(np.float64)
        distances = 1.0 - historical.astype(np.float64) @ q
        order = np.argsort(distances, kind="stable")
        results = run(retriever, chunk_set_id, query, top_k=6).results
        assert [r.chunk_id for r in results] == [ids[i] for i in order[:6]], query_id
        for r, i in zip(results, order[:6], strict=True):
            difference = abs(r.distance - distances[i])
            largest = max(largest, difference)
            assert difference <= DISTANCE_TOLERANCE, query_id
        gaps = np.diff([r.distance for r in results])
        near_ties += [
            f"{query_id} ranks {k + 1}/{k + 2} gap {gap:.2e}"
            for k, gap in enumerate(gaps)
            if gap < NEAR_TIE
        ]
    print(f"largest |pgvector - NumPy| distance difference: {largest:.2e}")
    print("near ties (gap < 1e-4) in top 6:", near_ties or "none")
