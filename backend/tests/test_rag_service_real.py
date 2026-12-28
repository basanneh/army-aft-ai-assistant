"""AFT-022: real semantic retrieval -> context -> prompt -> MockProvider.

Opt-in: ``AFT_DB_TESTS=1`` and ``AFT_EMBEDDING_MODELS=1``. Uses the stored
r07 collection and the locally cached BGE model (``offline=True``).
Read-only: ``SemanticRetriever`` runs in a read-only transaction; nothing is
embedded into storage, ingested, migrated or changed. No paid API call: the
provider is MockProvider.
"""

from __future__ import annotations

import hashlib
import json
import os

import psycopg
import pytest
from test_embedding_service_integration import BASELINE
from test_semantic_retrieval_real_model import FIXTURE_SHA256
from test_vector_ingestion_real_model import GOLDEN_SPACE

from backend.database import connect
from backend.embeddings import EmbeddingService
from backend.llm import GenerationRequest, GenerationResponse, MockProvider
from backend.rag import (
    CONTEXT_BUDGET_EXHAUSTED_ANSWER,
    INSUFFICIENT_EVIDENCE_ANSWER,
    RagOptions,
    RagService,
)
from backend.retrieval import RetrievalRequest, SemanticRetriever
from backend.retrieval.models import MAX_CHAPTER

pytestmark = pytest.mark.integration

QUERY = "How many exercises are in Conditioning Drill 2?"
OPTIONS = RagOptions(max_context_chars=8_000, max_output_tokens=256)  # illustrative


@pytest.fixture(scope="module")
def chunk_set_id() -> int:
    if (
        os.environ.get("AFT_DB_TESTS") != "1"
        or os.environ.get("AFT_EMBEDDING_MODELS") != "1"
    ):
        pytest.skip("set AFT_DB_TESTS=1 and AFT_EMBEDDING_MODELS=1 to run")
    raw = BASELINE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FIXTURE_SHA256
    checkpoint = json.loads(raw)["runs"]["r07"]["checkpoint_sha256"]
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT chunk_set_id FROM aft.chunk_sets WHERE checkpoint_sha256 = %s",
            (checkpoint,),
        )
        row = cur.fetchone()
    if row is None:
        pytest.skip("the r07 collection is not ingested")
    return row[0]


@pytest.fixture(scope="module")
def service_parts(
    chunk_set_id: int,  # the opt-in check runs first: no model load when skipped
) -> tuple[EmbeddingService, list[psycopg.Connection]]:
    opened: list[psycopg.Connection] = []
    return EmbeddingService.load("bge-small", offline=True), opened


class ClosedConnectionCheck:
    """MockProvider that asserts every retriever-owned connection is closed
    (no transaction, no checked-out connection) when generation starts."""

    def __init__(self, opened: list[psycopg.Connection]) -> None:
        self.opened = opened
        self.inner = MockProvider(text="Mock answer for the integration test.")
        self.calls = 0

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls += 1
        assert self.opened, "the retriever did not open its own connection"
        assert all(conn.closed for conn in self.opened)
        return self.inner.generate(request)


def make_service(
    parts: tuple[EmbeddingService, list[psycopg.Connection]],
) -> tuple[RagService, ClosedConnectionCheck]:
    embedding, opened = parts

    def tracked_connect() -> psycopg.Connection:
        conn = connect()
        opened.append(conn)
        return conn

    provider = ClosedConnectionCheck(opened)
    return RagService(
        SemanticRetriever(embedding, connect=tracked_connect), provider
    ), (provider)


def test_real_rag_with_mock_provider(chunk_set_id: int, service_parts) -> None:
    service, provider = make_service(service_parts)
    result = service.answer(
        RetrievalRequest(QUERY, chunk_set_id, GOLDEN_SPACE), OPTIONS
    )

    assert provider.calls == 1
    assert result.status == "generated"
    assert result.provider == "mock"
    assert result.prompt is not None and result.prompt.version == "1.1.0"
    assert result.collection.chunk_set_id == chunk_set_id
    assert result.collection.space_fingerprint == GOLDEN_SPACE
    assert result.sources and len(result.sources) == result.context.included_chunks
    assert result.context.context_chars <= 8_000
    for source in result.sources:
        assert source.collection is result.collection
        assert source.result in result.retrieval.results
    t = result.timings
    assert t.generation_ms is not None and t.total_ms >= t.retrieval_ms


def test_real_rag_budget_exhausted_when_nothing_fits(
    chunk_set_id: int, service_parts
) -> None:
    service, provider = make_service(service_parts)
    result = service.answer(
        RetrievalRequest(QUERY, chunk_set_id, GOLDEN_SPACE),
        RagOptions(max_context_chars=1),
    )
    assert result.status == "context_budget_exhausted"
    assert result.answer == CONTEXT_BUDGET_EXHAUSTED_ANSWER
    assert provider.calls == 0
    assert result.context.unique_chunks > 0
    assert result.context.excluded_chunks == result.context.unique_chunks
    assert result.sources == () and result.prompt is None


def test_real_rag_insufficient_evidence_when_nothing_is_retrieved(
    chunk_set_id: int, service_parts
) -> None:
    service, provider = make_service(service_parts)
    # A chapter number no document has: a valid search with an empty result.
    result = service.answer(
        RetrievalRequest(QUERY, chunk_set_id, GOLDEN_SPACE, chapter=MAX_CHAPTER),
        OPTIONS,
    )
    assert result.status == "insufficient_evidence"
    assert result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert provider.calls == 0
    assert result.retrieval.results == () and result.context.input_chunks == 0
    assert result.collection.chunk_set_id == chunk_set_id
