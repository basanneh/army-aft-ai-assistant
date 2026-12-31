"""AFT-024: the API over real retrieval, with MockProvider.

Opt-in: ``AFT_DB_TESTS=1`` and ``AFT_EMBEDDING_MODELS=1``. Uses the stored r07
collection and the cached BGE model, read-only. No paid API call.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from test_rag_service_real import QUERY, chunk_set_id  # noqa: F401  (fixture)
from test_vector_ingestion_real_model import GOLDEN_SPACE

from backend.api.app import StartupError, create_app
from backend.api.runtime import ApiRuntime, build_runtime
from backend.api.settings import ApiSettings
from backend.llm import MockProvider

pytestmark = pytest.mark.integration

URL = "/api/v1/ask"


def test_real_startup_and_question(chunk_set_id: int) -> None:  # noqa: F811
    provider = MockProvider(text="Five [Source 1]. Six [Source 99].")
    runtimes: list[ApiRuntime] = []

    @contextmanager
    def factory() -> Iterator[ApiRuntime]:
        settings = ApiSettings(chunk_set_id, GOLDEN_SPACE)
        runtimes.append(build_runtime(settings, provider))
        yield runtimes[-1]

    with TestClient(create_app(runtime_factory=factory)) as client:
        assert provider.call_count == 0  # startup never calls the LLM
        first = client.post(URL, json={"question": QUERY})
        second = client.post(URL, json={"question": QUERY})
        too_long = client.post(URL, json={"question": "a " * 500})  # 510 tokens
        dense = client.post(URL, json={"question": "中" * 1000})  # over 512
    assert len(runtimes) == 1

    body = first.json()
    assert first.status_code == second.status_code == 200
    assert body["citations"] == second.json()["citations"]
    assert body["rag_status"] == "generated"
    assert body["citation_status"] == "invalid_references"
    assert body["prompt"] == {"name": "grounded_answer", "version": "1.2.0"}
    (citation,) = body["citations"]
    assert citation["chunk"]["chunk_set_id"] == chunk_set_id
    assert citation["publication_number"] and citation["pages"]
    assert citation["source_spans"] and citation["verification"] == "chunked-source"
    assert [u["source_id"] for u in body["unresolved_references"]] == [99]

    assert too_long.status_code == 200  # within both limits
    assert dense.status_code == 422
    assert dense.json()["error"]["details"] == [
        {"field": "question", "code": "too_long"}
    ]
    assert provider.call_count == 3


def test_hybrid_mode_answers_with_the_same_contract(
    chunk_set_id: int,  # noqa: F811
) -> None:
    bodies = {}
    for strategy in ("semantic", "hybrid"):
        provider = MockProvider(text="Five [Source 1].")

        @contextmanager
        def factory(
            strategy: str = strategy, provider: MockProvider = provider
        ) -> Iterator[ApiRuntime]:
            settings = ApiSettings(
                chunk_set_id, GOLDEN_SPACE, retrieval_strategy=strategy
            )
            yield build_runtime(settings, provider)

        with TestClient(create_app(runtime_factory=factory)) as client:
            assert provider.call_count == 0
            with ThreadPoolExecutor(4) as pool:
                replies = list(
                    pool.map(
                        lambda _, c=client: c.post(URL, json={"question": QUERY}),
                        range(8),
                    )
                )
        answered = [r.json() for r in replies if r.status_code == 200]
        assert answered and {r.status_code for r in replies} <= {200, 503}
        assert all(a["citations"] == answered[0]["citations"] for a in answered)
        bodies[strategy] = answered[0]
    semantic, hybrid = bodies["semantic"], bodies["hybrid"]
    assert semantic.keys() == hybrid.keys()
    assert semantic["prompt"] == hybrid["prompt"]
    assert semantic["citations"][0].keys() == hybrid["citations"][0].keys()
    assert hybrid["citations"][0]["pages"] and hybrid["citation_status"] == "resolved"


def test_incompatible_configuration_stops_startup(
    chunk_set_id: int,  # noqa: F811
) -> None:
    provider = MockProvider()

    @contextmanager
    def factory() -> Iterator[ApiRuntime]:
        yield build_runtime(ApiSettings(chunk_set_id, "0" * 64), provider)

    with (
        pytest.raises(StartupError, match="embedding service's space"),
        TestClient(create_app(runtime_factory=factory)),
    ):
        pass
    assert provider.call_count == 0
