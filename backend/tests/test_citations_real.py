"""AFT-023: real semantic retrieval -> RAG -> citation resolution.

Opt-in: ``AFT_DB_TESTS=1`` and ``AFT_EMBEDDING_MODELS=1``. Uses the stored
r07 collection and the locally cached BGE model, as in AFT-022. Read-only:
``SemanticRetriever`` runs in a read-only transaction. No paid API call: the
provider is MockProvider with a scripted answer.
"""

from __future__ import annotations

import pytest
from test_rag_service_real import (  # noqa: F401  (fixtures)
    QUERY,
    chunk_set_id,
    service_parts,
)
from test_vector_ingestion_real_model import GOLDEN_SPACE

from backend.citations import resolve_citations
from backend.llm import MockProvider
from backend.prompts import GROUNDED_ANSWER, PromptIdentity
from backend.rag import RagOptions, RagService
from backend.retrieval import RetrievalRequest, SemanticRetriever

pytestmark = pytest.mark.integration

OPTIONS_1_2_0 = RagOptions(
    max_context_chars=8_000, max_output_tokens=256, prompt_version="1.2.0"
)


def test_real_sources_resolve_and_fabricated_reference_is_rejected(
    chunk_set_id: int,  # noqa: F811
    service_parts,  # noqa: F811
) -> None:
    embedding, _ = service_parts
    service = RagService(
        SemanticRetriever(embedding),
        MockProvider(text="Five exercises [Source 1]. Six events [Source 99]."),
    )
    rag = service.answer(
        RetrievalRequest(QUERY, chunk_set_id, GOLDEN_SPACE), OPTIONS_1_2_0
    )
    assert rag.status == "generated"
    assert rag.prompt == PromptIdentity(GROUNDED_ANSWER, "1.2.0")
    assert 1 <= len(rag.sources) < 99

    cited = resolve_citations(rag)
    assert cited.status == "invalid_references"
    (citation,) = cited.citations
    assert citation.source is rag.sources[0]
    assert citation.chunk_set_id == chunk_set_id
    assert citation.collection is rag.collection
    assert citation.publication_number == rag.collection.publication_number
    assert citation.pages == rag.sources[0].chunk.pages
    assert citation.page_labels == rag.sources[0].chunk.page_labels
    assert citation.source_spans == rag.sources[0].chunk.source_spans
    assert citation.verification == rag.collection.verification
    assert [u.source_id for u in cited.unresolved] == [99]
    assert cited.answer == rag.answer
