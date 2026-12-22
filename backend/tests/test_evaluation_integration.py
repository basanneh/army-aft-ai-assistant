"""Retrieval evaluation on the real corpus (AFT-015 step 3).

Opt-in: ``AFT_DB_TESTS=1`` and ``AFT_EMBEDDING_MODELS=1`` (offline, cached
model). Read-only: the collection is resolved, never ingested or changed.
Only the **development** golden dataset is evaluated; the holdout split is
never loaded here.

The run is cross-checked against history: for the AFT-010 questions whose
wording is unchanged, the top 5 must equal run r07's, and AFT-010's
chunk-id evidence labels must agree with the source-anchored completeness.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from test_embedding_service_integration import BASELINE
from test_semantic_retrieval_real_model import FIXTURE_SHA256
from test_vector_ingestion_real_model import GOLDEN_SPACE

from backend.database import connect
from backend.embeddings import EmbeddingService
from backend.evaluation import load_development
from backend.evaluation.harness import evaluate, semantic_ranker
from backend.evaluation.mapping import (
    CollectionCompatibilityError,
    check_identity,
    load_chunks,
    map_evidence,
    resolve_collection,
    verify_provenance_chain,
)
from backend.ingestion.chunking_strategies import ChunkingConfig
from backend.retrieval import SemanticRetriever

pytestmark = pytest.mark.integration

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
BASELINE_CHUNKING = ChunkingConfig(strategy="recursive", chunk_size=1000, overlap=0)
# AFT-010 question -> development record with the same wording.
UNCHANGED_AFT010 = {
    "q01": "atp-d001",
    "q02": "atp-d013",
    "q05": "atp-d014",
    "q06": "atp-d018",
    "q08": "atp-d017",
    "q09": "atp-d022",
}


@pytest.fixture(scope="module")
def setup():
    if (
        os.environ.get("AFT_DB_TESTS") != "1"
        or os.environ.get("AFT_EMBEDDING_MODELS") != "1"
    ):
        pytest.skip("set AFT_DB_TESTS=1 and AFT_EMBEDDING_MODELS=1 to run")
    dataset, _ = load_development()
    service = EmbeddingService.load("bge-small", offline=True)
    assert service.fingerprint == GOLDEN_SPACE
    with connect() as conn:
        conn.autocommit = True
        collection = resolve_collection(
            conn,
            edition_id=dataset.sources[0].edition_id,
            chunking=BASELINE_CHUNKING,
            space_fingerprint=service.fingerprint,
        )
        evidence = map_evidence(
            dataset, collection, load_chunks(conn, collection.chunk_set_id)
        )
        run = evaluate(
            dataset,
            semantic_ranker(
                SemanticRetriever(service),
                chunk_set_id=collection.chunk_set_id,
                conn=conn,
            ),
            evidence,
        )
    return dataset, service, collection, evidence, run


def test_the_baseline_collection_is_compatible_with_the_dataset(setup):
    dataset, _, collection, evidence, _ = setup
    source = check_identity(dataset, collection)
    assert (
        collection.chunk_count == 667
        and collection.chunking_config["chunk_size"] == 1000
    )
    assert not evidence.unresolved and evidence.text_checks > 0
    if not (PROCESSED / "atp-7-22-02.segmented.json").is_file():
        pytest.skip("checkpoint files missing: provenance chain NOT verified")
    chain = verify_provenance_chain(
        source,
        collection,
        chunked_path=PROCESSED / "atp-7-22-02.recursive-1000.chunked.json",
        segmented_path=PROCESSED / "atp-7-22-02.segmented.json",
    )
    assert chain["cleaned"] == source.text_basis.sha256


def test_every_development_query_is_scored(setup):
    dataset, _, _, _, run = setup
    assert len(run.outcomes) == 30 and len(run.scored) == 30
    assert all(o.metrics.attribution == 1.0 for o in run.scored)
    assert {o.query_id for o in run.outcomes} == {q.query_id for q in dataset.queries}


def test_run_agrees_with_aft010_history(setup):
    import hashlib
    import json

    raw = BASELINE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FIXTURE_SHA256
    r07 = {q["id"]: q for q in json.loads(raw)["runs"]["r07"]["per_query"]}
    outcomes = {o.query_id: o for o in setup[4].outcomes}
    for old, new in UNCHANGED_AFT010.items():
        assert list(outcomes[new].retrieved) == r07[old]["top5_chunk_ids"], new
        assert (
            outcomes[new].metrics.evidence_complete == r07[old]["evidence_complete"]
        ), new


def test_an_unknown_chunking_configuration_is_rejected(setup):
    dataset, service, *_ = setup
    with (
        connect() as conn,
        pytest.raises(CollectionCompatibilityError, match="ingest it first"),
    ):
        resolve_collection(
            conn,
            edition_id=dataset.sources[0].edition_id,
            chunking=ChunkingConfig(strategy="recursive", chunk_size=999, overlap=0),
            space_fingerprint=service.fingerprint,
        )
