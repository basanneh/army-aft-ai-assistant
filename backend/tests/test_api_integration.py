"""The API, RAG and retrieval over a real database (AFT-026), without a model.

Skipped unless ``AFT_DB_TESTS=1`` (see ``test_database_integration.py``). Each test
stores its own synthetic edition with the fake embedding model and deletes it
afterwards. ``MockProvider`` answers, so nothing can cost money. Unlike
``test_api_real.py`` it needs neither the real collection nor the BGE model, so it
runs in CI.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from test_hybrid_retrieval_integration import (  # noqa: F401  (fixtures)
    collection,
    database,
    store,
)

from backend.api.app import StartupError, create_app
from backend.api.runtime import ApiRuntime, build_runtime
from backend.api.settings import ApiSettings
from backend.llm import MockProvider

pytestmark = pytest.mark.integration

URL = "/api/v1/ask"
QUESTION = {"question": "How does the turn and lunge start?"}


def client(settings: ApiSettings, embeddings, provider: MockProvider) -> TestClient:
    @contextmanager
    def factory() -> Iterator[ApiRuntime]:
        yield build_runtime(settings, provider, load_embeddings=lambda: embeddings)

    return TestClient(create_app(runtime_factory=factory))


@pytest.mark.parametrize("strategy", ["semantic", "hybrid"])
def test_question_is_answered_from_the_stored_collection(
    collection,  # noqa: F811
    strategy: str,
) -> None:
    checkpoint, report, embeddings, _ = collection
    provider = MockProvider(text="It starts standing [Source 1]. Unknown [Source 99].")
    settings = ApiSettings(
        report.chunk_set_id, embeddings.fingerprint, retrieval_strategy=strategy
    )
    with client(settings, embeddings, provider) as api:
        assert provider.call_count == 0  # startup never asks the model
        response = api.post(URL, json=QUESTION)

    assert response.status_code == 200
    body = response.json()
    assert provider.call_count == 1
    assert (body["provider"], body["rag_status"]) == ("mock", "generated")
    assert body["citation_status"] == "invalid_references"
    assert [u["source_id"] for u in body["unresolved_references"]] == [99]
    (citation,) = body["citations"]
    stored = {chunk.chunk_id: chunk for chunk in checkpoint.document.chunks}
    chunk = stored[citation["chunk"]["chunk_id"]]
    assert "turn and lunge" in chunk.text.lower()
    assert citation["chunk"]["chunk_set_id"] == report.chunk_set_id
    assert citation["pages"] == list(chunk.pages)
    assert citation["verification"] == "chunked-source"


def test_another_embedding_space_stops_startup(collection) -> None:  # noqa: F811
    _, report, embeddings, _ = collection
    provider = MockProvider()
    settings = ApiSettings(report.chunk_set_id, "0" * 64)
    with pytest.raises(StartupError), client(settings, embeddings, provider):
        pass
    assert provider.call_count == 0
