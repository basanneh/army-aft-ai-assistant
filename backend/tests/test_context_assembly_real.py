"""AFT-021: real retrieval -> context assembly -> AFT-020 prompt builder.

Opt-in: ``AFT_DB_TESTS=1`` and ``AFT_EMBEDDING_MODELS=1``. Uses the stored
r07 collection and the locally cached BGE model (``offline=True``).
Read-only: ``SemanticRetriever`` runs in a read-only transaction; nothing is
embedded into storage, ingested, migrated or changed. No LLM or paid API call.
"""

from __future__ import annotations

import hashlib
import json
import os
from xml.sax.saxutils import escape

import pytest
from test_embedding_service_integration import BASELINE
from test_semantic_retrieval_real_model import FIXTURE_SHA256
from test_vector_ingestion_real_model import GOLDEN_SPACE

from backend.context import SEPARATOR, assemble_context
from backend.context.assembly import format_source
from backend.database import connect
from backend.embeddings import EmbeddingService
from backend.prompts import GROUNDED_ANSWER, build_generation_request
from backend.retrieval import RetrievalRequest, SemanticRetriever

pytestmark = pytest.mark.integration

QUERY = "How many exercises are in Conditioning Drill 2?"
BUDGET = 8_000  # illustrative only


@pytest.fixture(scope="module")
def response():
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
    retriever = SemanticRetriever(EmbeddingService.load("bge-small", offline=True))
    return retriever.search(RetrievalRequest(QUERY, row[0], GOLDEN_SPACE))


def test_real_retrieval_to_context_to_prompt(response) -> None:
    assert response.results, "retrieval returned nothing"
    assembled = assemble_context(response, max_chars=BUDGET)

    # Accounting.
    assert assembled.input_chunks == len(response.results)
    assert assembled.input_chunks == (
        assembled.unique_chunks + assembled.duplicates_removed
    )
    assert assembled.unique_chunks == (
        assembled.included_chunks + assembled.excluded_chunks
    )
    assert assembled.included_chunks == len(assembled.sources) >= 1
    assert assembled.context_chars == len(assembled.context) <= BUDGET

    # Order, ranks, scores and provenance come straight from retrieval.
    unique = list({(r.chunk_set_id, r.chunk_id): r for r in reversed(response.results)})
    assert len(unique) == assembled.unique_chunks
    for i, source in enumerate(assembled.sources):
        original = response.results[i] if not assembled.duplicates_removed else None
        if original is not None:
            assert source.result is original
        assert source.rank == source.result.rank
        assert source.text == source.result.text
        assert source.collection is response.collection
        assert source.document_id == response.collection.document_id
        assert source.edition_id == response.collection.edition_id
        assert source.page_labels == source.result.page_labels
        assert source.source_spans == source.result.source_spans
        assert f"[Source {source.source_id}]\n" in assembled.context
        assert source.text in assembled.context

    # Publication metadata is the stored record, not hardcoded.
    publication = response.collection.publication_number
    if publication is not None:
        assert f"Publication: {publication}\n" in assembled.context

    # The exact formatted string is reproducible from the records.
    assert assembled.context == SEPARATOR.join(
        format_source(s.source_id, s.chunk, s.collection) for s in assembled.sources
    )

    # AFT-020 builder: raw context in, escaped exactly once.
    built = build_generation_request(
        GROUNDED_ANSWER, {"context": assembled.context, "question": QUERY}
    )
    user = built.request.messages[0].content
    assert f"<evidence>\n{escape(assembled.context)}\n</evidence>" in user
    assert built.prompt.version == "1.1.0"


def test_real_tight_budget_selects_a_prefix(response) -> None:
    full = assemble_context(response, max_chars=BUDGET)
    first = len(full.context.split(SEPARATOR + "[Source 2]\n")[0])
    tight = assemble_context(response, max_chars=first)
    assert tight.included_chunks == 1
    assert tight.sources[0].chunk == full.sources[0].chunk
    assert tight.excluded_chunks == tight.unique_chunks - 1
    assert tight.context_chars <= first
