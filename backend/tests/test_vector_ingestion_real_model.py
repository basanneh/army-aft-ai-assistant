"""Real ATP 7-22.02 corpus in the database, with the real BGE model (AFT-013).

Opt-in: ``AFT_DB_TESTS=1`` and ``AFT_EMBEDDING_MODELS=1`` (offline, cached
model). These tests never ingest or delete the real corpus: ingest it once
with the CLI first (README "Vector Ingestion"); otherwise they skip.

- The stored vectors are compared with AFT-010 run r07's vectors only when
  that local artifact exists and its SHA-256 matches the committed baseline;
  otherwise the comparison skips and historical compatibility is NOT verified.
- An identical repeat ingestion must perform zero inference and zero inserts.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from test_embedding_service_integration import BASELINE, CHECKPOINT, _historical_vectors

from backend.database import connect
from backend.embeddings import EmbeddingService
from backend.vector_store.ingest import CHUNKED_SOURCE, ingest_checkpoint

pytestmark = pytest.mark.integration

CHUNKED = CHECKPOINT.with_name(CHECKPOINT.name.replace(".contextual.", ".chunked."))
GOLDEN_SPACE = "d68cd1289ee824165dd5656b94b6583fc34d98c33fd9164b35dd549d081bc972"


@pytest.fixture(scope="module")
def baseline():
    if (
        os.environ.get("AFT_DB_TESTS") != "1"
        or os.environ.get("AFT_EMBEDDING_MODELS") != "1"
    ):
        pytest.skip("set AFT_DB_TESTS=1 and AFT_EMBEDDING_MODELS=1 to run")
    if not (CHECKPOINT.is_file() and CHUNKED.is_file()):
        pytest.skip("the local ATP checkpoints are not available")
    return json.loads(BASELINE.read_text())


@pytest.fixture(scope="module")
def stored(baseline):
    r07 = baseline["runs"]["r07"]
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT chunk_set_id, verification, chunk_count FROM aft.chunk_sets"
            " WHERE checkpoint_sha256 = %s",
            (r07["checkpoint_sha256"],),
        )
        row = cur.fetchone()
        if row is None:
            pytest.skip("the real corpus is not ingested; run the CLI first")
        chunk_set_id, verification, count = row
        cur.execute(
            "SELECT e.embedding::text FROM aft.chunk_embeddings e JOIN aft.chunks c"
            " USING (chunk_set_id, chunk_id) WHERE e.chunk_set_id = %s"
            " AND e.space_fingerprint = %s ORDER BY c.ordinal",
            (chunk_set_id, GOLDEN_SPACE),
        )
        vectors = np.array([json.loads(r[0]) for r in cur.fetchall()], dtype=np.float32)
    return {"verification": verification, "count": count, "vectors": vectors}


def test_real_corpus_is_stored_completely_with_trusted_verification(stored, baseline):
    assert stored["verification"] == CHUNKED_SOURCE
    assert stored["count"] == baseline["runs"]["r07"]["chunks"] == 667
    assert stored["vectors"].shape == (667, 384)


def test_stored_vectors_match_the_historical_aft010_r07_vectors(stored, baseline):
    historical = _historical_vectors(baseline, "r07")
    if historical is None:
        pytest.skip(
            "hash-verified r07 vectors unavailable: historical compatibility NOT verified"
        )
    difference = float(np.max(np.abs(stored["vectors"] - historical)))
    assert difference <= 1e-6, difference


def test_identical_repeat_performs_no_inference_and_no_inserts(stored):
    """Counted at the model itself, not through the service or the report."""
    service = EmbeddingService.load("bge-small", offline=True)
    model = service._model  # the loaded SentenceTransformer
    calls: dict[str, int] = {"encode_document": 0, "encode": 0, "forward": 0}

    def counted(name):
        original = getattr(model, name)

        def wrapper(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)

        return wrapper

    for name in calls:  # instance attributes: this model only
        setattr(model, name, counted(name))
    # The counters work: one real document encoding goes through all three.
    service.embed_document("probe")
    assert all(count >= 1 for count in calls.values()), calls
    calls.update(dict.fromkeys(calls, 0))

    report = ingest_checkpoint(
        CHECKPOINT,
        connect=connect,
        load_service=lambda: service,
        chunked_source=CHUNKED,
    )

    assert calls == {"encode_document": 0, "encode": 0, "forward": 0}
    assert (
        report.embedded_chunks,
        report.inserted_chunks,
        report.inserted_vectors,
    ) == (0, 0, 0)
    assert report.space_fingerprint == GOLDEN_SPACE
