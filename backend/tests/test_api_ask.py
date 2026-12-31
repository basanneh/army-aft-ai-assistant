"""AFT-024: the HTTP contract of ``POST /api/v1/ask``. Offline.

The real application, RagService, citation resolver and prompt registry run
over a fake retriever and MockProvider (or ClaudeProvider on a mock
transport). No model, database, network, credentials or paid calls.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from contextlib import nullcontext
from typing import Any

import httpx2
import pytest
from embedding_fakes import loaded
from fastapi import HTTPException
from fastapi.testclient import TestClient
from test_claude_provider import FAKE_KEY, VENDOR_SECRET, Transport, client_for, raising
from test_claude_provider import status as vendor_status
from test_context_assembly import PUBLICATION
from test_rag_service import (  # noqa: F401  (no_network is an autouse fixture)
    EVIDENCE,
    FP,
    FakeRetriever,
    RecordingProvider,
    chunk,
    no_network,
    response,
)

from backend.api.app import create_app
from backend.api.errors import ERROR_MAP, MESSAGES
from backend.api.observability import RequestMiddleware
from backend.api.routes import get_runtime
from backend.api.runtime import ApiRuntime, SerializedEmbeddings, ServerBusyError
from backend.api.schemas import MAX_QUESTION_CHARS
from backend.api.settings import ApiSettings
from backend.citations import CitationError
from backend.context import ContextAssemblyError
from backend.database import DatabaseConfigError, DatabaseConnectionError
from backend.embeddings import (
    EmbeddingConfigError,
    EmbeddingInputError,
    EmbeddingService,
    EmbeddingValidationError,
    InputTooLongError,
)
from backend.ingestion.contextual import PageLabel
from backend.llm import (
    ClaudeProvider,
    MockProvider,
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from backend.prompts import DEFAULT_PROMPT_REGISTRY, GROUNDED_ANSWER, PromptError
from backend.rag import (
    CONTEXT_BUDGET_EXHAUSTED_ANSWER,
    INSUFFICIENT_EVIDENCE_ANSWER,
    RagError,
    RagService,
)
from backend.retrieval import (
    DEFAULT_TOP_K,
    CollectionNotFoundError,
    IncompatibleEmbeddingSpaceError,
    IncompleteCollectionError,
    InvalidRetrievalRequestError,
    LexicalIndexError,
    RetrievalDatabaseError,
    RetrievalError,
    SemanticRetriever,
)

URL = "/api/v1/ask"
QUESTION = "QUESTION-SENTINEL-81: how many exercises are in CD2?"
SECRET = "SECRET-SENTINEL-82"
SETTINGS = ApiSettings(chunk_set_id=47, space_fingerprint=FP)
_DEFAULT = object()


class Api:
    """A running application with controlled doubles."""

    def __init__(
        self,
        retrieval: Any = _DEFAULT,
        provider: Any = None,
        settings: ApiSettings = SETTINGS,
    ) -> None:
        if retrieval is _DEFAULT:
            retrieval = response(chunk(1), chunk(2))
        self.retriever = FakeRetriever(retrieval)
        self.provider = RecordingProvider(
            provider or MockProvider(text="Five [Source 1]."), retriever=self.retriever
        )
        self.runtime = ApiRuntime(RagService(self.retriever, self.provider), settings)
        self.app = create_app(runtime_factory=lambda: nullcontext(self.runtime))

    def post(self, question: Any = QUESTION, **kwargs: Any) -> httpx2.Response:
        kwargs = kwargs or {"json": {"question": question}}
        with TestClient(self.app) as client:
            return client.post(URL, **kwargs)


def log_text(caplog: pytest.LogCaptureFixture) -> str:
    """Every attribute of every record from any logger but the test client's."""
    return "".join(
        r.getMessage() + repr(vars(r))
        for r in caplog.records
        if not r.name.startswith(("httpx", "httpcore", "asyncio"))
    )


def assert_error(reply: httpx2.Response, status: int, code: str) -> dict[str, Any]:
    assert reply.status_code == status
    body = reply.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"code", "message", "request_id", "details"}
    assert (error["code"], error["message"]) == (code, MESSAGES[code])
    assert error["request_id"] == reply.headers["x-request-id"]
    return error


# ------------------------------------------------------------- request validation


def test_valid_question_is_passed_on_unchanged() -> None:
    api = Api()
    question = "  How many\nexercises?  "
    assert api.post(question).status_code == 200
    (request,) = api.retriever.requests
    assert request.query == question
    assert (request.chunk_set_id, request.space_fingerprint) == (47, FP)
    assert (request.chapter, request.content_class) == (None, None)


JSON = {"content-type": "application/json"}


@pytest.mark.parametrize(
    ("kwargs", "details"),
    [
        ({"json": {"question": ""}}, [("question", "blank")]),
        ({"json": {"question": " \t\n "}}, [("question", "blank")]),
        ({"json": {"question": 5}}, [("question", "not_a_string")]),
        ({"json": {"question": None}}, [("question", "not_a_string")]),
        ({"json": {"question": [SECRET]}}, [("question", "not_a_string")]),
        ({"json": {}}, [("question", "missing")]),
        (
            {"json": {"question": SECRET + "x" * MAX_QUESTION_CHARS}},
            [("question", "too_long")],
        ),
        ({"json": {"question": SECRET + "\x00"}}, [("question", "invalid_characters")]),
        (
            {"content": b'{"question": "\\ud800"}', "headers": JSON},
            [("question", "invalid_characters")],
        ),
        (
            {"json": {"question": "ok", SECRET: 1, "top_k": 99}},
            [("body", "unexpected_field")],
        ),
        (
            {"content": f'{{"question": "{SECRET}'.encode(), "headers": JSON},
            [("body", "malformed_json")],
        ),
        (
            {"content": b'{"question": "\xff"}', "headers": JSON},
            [("body", "malformed_json")],
        ),
        ({"json": [SECRET]}, [("body", "other")]),
        ({"headers": JSON}, [("body", "missing")]),
        ({"content": f'{{"question": "{SECRET}"}}'}, [("body", "other")]),
    ],
)
def test_invalid_requests_are_sanitized_and_never_reach_the_pipeline(
    kwargs: dict[str, Any],
    details: list[tuple[str, str]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    api = Api()
    reply = api.post(**kwargs)
    error = assert_error(reply, 422, "invalid_request")
    assert [(d["field"], d["code"]) for d in error["details"]] == details
    assert SECRET not in reply.text and SECRET not in log_text(caplog)
    assert api.retriever.requests == [] and api.provider.calls == 0


def test_question_length_boundary_counts_characters() -> None:
    assert Api().post("é" * MAX_QUESTION_CHARS).status_code == 200


def test_token_limit_and_instruction_are_client_errors_before_any_connection() -> None:
    def no_connection() -> Any:
        raise AssertionError("connected for a rejected question")

    service = EmbeddingService(loaded("bge-small"), seq_len=64)
    provider = MockProvider()
    retriever = SemanticRetriever(
        SerializedEmbeddings(service),  # type: ignore[arg-type]
        connect=no_connection,
    )
    settings = dataclasses.replace(SETTINGS, space_fingerprint=service.fingerprint)
    runtime = ApiRuntime(RagService(retriever, provider), settings)
    app = create_app(runtime_factory=lambda: nullcontext(runtime))
    with TestClient(app) as client:
        long = client.post(URL, json={"question": "a " * 400})
        prefixed = client.post(
            URL,
            json={
                "question": "Represent this sentence for searching relevant "
                f"passages: {SECRET}"
            },
        )
    error = assert_error(long, 422, "invalid_request")
    assert error["details"] == [{"field": "question", "code": "too_long"}]
    error = assert_error(prefixed, 422, "invalid_request")
    assert error["details"] == [{"field": "question", "code": "other"}]
    assert SECRET not in prefixed.text
    assert provider.call_count == 0


# ------------------------------------------------------------ successful outcomes


def test_complete_response_for_a_valid_citation() -> None:
    text = "Five [Source 2]. Yes [Source 2]."
    body = Api(provider=MockProvider(text=text)).post().json()
    timings = body.pop("timings")
    assert body == {
        "answer": text,
        "rag_status": "generated",
        "citation_status": "resolved",
        "finish_reason": "stop",
        "citations": [
            {
                "source_id": 2,
                "chunk": {
                    "chunk_id": "chunk-002",
                    "chunk_set_id": 47,
                    "document_id": "doc-1",
                    "edition_id": "ed-1",
                },
                "publication_number": PUBLICATION,
                "publication_title": "Test Publication Title",
                "chapter": {"number": 5, "title": "Test Chapter"},
                "pages": [102],
                "page_labels": [{"page_number": 102, "label": "5-2"}],
                "source_spans": [{"page_number": 102, "start": 10, "end": 50}],
                "verification": "chunked-source",
                "pdf_fingerprint_verified": True,
                "answer_spans": [{"start": 5, "end": 15}, {"start": 21, "end": 31}],
            }
        ],
        "unresolved_references": [],
        "malformed_references": [],
        "prompt": {"name": "grounded_answer", "version": "1.2.0"},
        "provider": "mock",
        "model": "mock-model",
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }
    assert set(timings) == {
        "retrieval_ms",
        "context_assembly_ms",
        "prompt_ms",
        "generation_ms",
        "citation_ms",
        "total_ms",
    }
    assert all(value >= 0 for value in timings.values())
    assert timings["total_ms"] >= sum(
        value for name, value in timings.items() if name != "total_ms"
    )


def test_missing_metadata_stays_missing() -> None:
    retrieval = response(
        chunk(1, chapter=None, page_labels=(PageLabel(101, None),)),
        publication_number=None,
        title=None,
        pdf_fingerprint_verified=False,
    )
    (citation,) = Api(retrieval).post().json()["citations"]
    assert citation["publication_number"] is None
    assert citation["publication_title"] is None
    assert citation["chapter"] is None
    assert citation["page_labels"] == [{"page_number": 101, "label": None}]
    assert citation["pdf_fingerprint_verified"] is False


def test_mixed_and_malformed_references_are_kept_apart() -> None:
    text = "💪 A [Source 1] B [Source 9] C [Source 0] D [Source 9]"
    body = Api(provider=MockProvider(text=text)).post().json()
    assert body["citation_status"] == "invalid_references"
    assert [c["source_id"] for c in body["citations"]] == [1]
    (unresolved,) = body["unresolved_references"]
    assert unresolved["source_id"] == 9
    (malformed,) = body["malformed_references"]
    assert malformed["reason"] == "zero"

    def cut(span: dict[str, int]) -> str:
        return body["answer"][span["start"] : span["end"]]

    # Offsets are code points: the emoji counts once.
    assert cut(body["citations"][0]["answer_spans"][0]) == "[Source 1]"
    assert [cut(s) for s in unresolved["answer_spans"]] == ["[Source 9]"] * 2
    assert cut(malformed["answer_span"]) == "[Source 0]"


@pytest.mark.parametrize(
    ("provider", "rag", "citation", "answer", "finish"),
    [
        (MockProvider(text="No."), "generated", "missing_references", "No.", "stop"),
        (
            MockProvider(text="Part [Source 1]", finish_reason="length"),
            "incomplete",
            "not_applicable",
            "Part [Source 1]",
            "length",
        ),
        (
            MockProvider(text="", finish_reason="other"),
            "incomplete",
            "not_applicable",
            "",
            "other",
        ),
        (MockProvider(text=" \n"), "empty_output", "not_applicable", "", "stop"),
    ],
)
def test_other_generation_outcomes_are_200(
    provider: MockProvider, rag: str, citation: str, answer: str, finish: str
) -> None:
    reply = Api(provider=provider).post()
    body = reply.json()
    assert reply.status_code == 200
    assert (body["rag_status"], body["citation_status"]) == (rag, citation)
    assert (body["answer"], body["finish_reason"]) == (answer, finish)
    assert body["citations"] == []


@pytest.mark.parametrize(
    ("retrieval", "budget", "status", "answer"),
    [
        (response(), 12_000, "insufficient_evidence", INSUFFICIENT_EVIDENCE_ANSWER),
        (
            response(chunk(1)),
            10,
            "context_budget_exhausted",
            CONTEXT_BUDGET_EXHAUSTED_ANSWER,
        ),
    ],
)
def test_outcomes_without_generation(
    retrieval: Any, budget: int, status: str, answer: str
) -> None:
    settings = dataclasses.replace(SETTINGS, max_context_chars=budget)
    api = Api(retrieval, settings=settings)
    reply = api.post()
    body = reply.json()
    assert reply.status_code == 200 and api.provider.calls == 0
    assert (body["rag_status"], body["answer"]) == (status, answer)
    assert body["citation_status"] == "not_applicable"
    for name in ("prompt", "provider", "model", "usage", "finish_reason"):
        assert body[name] is None
    assert body["timings"]["prompt_ms"] is None
    assert body["timings"]["generation_ms"] is None


def test_unknown_usage_is_null() -> None:
    provider = MockProvider(text="Five [Source 1].", usage=None)
    assert Api(provider=provider).post().json()["usage"] is None


def test_server_settings_and_prompt_are_applied_and_defaults_unchanged() -> None:
    settings = dataclasses.replace(SETTINGS, top_k=7, max_output_tokens=321)
    api = Api(settings=settings)
    assert api.post().json()["prompt"]["version"] == "1.2.0"
    assert api.retriever.requests[0].top_k == 7
    assert api.provider.requests[0].max_tokens == 321
    assert SETTINGS.top_k == 10 and DEFAULT_TOP_K == 5
    assert DEFAULT_PROMPT_REGISTRY.default_version(GROUNDED_ANSWER) == "1.1.0"


def test_evidence_and_internals_are_not_exposed() -> None:
    api = Api()
    reply = api.post()
    assert reply.status_code == 200
    system_prompt = api.provider.requests[0].system_prompt
    assert system_prompt and system_prompt[:40] not in reply.text
    for hidden in (EVIDENCE, FP, QUESTION, "similarity", "distance", "text_sha256"):
        assert hidden not in reply.text


# --------------------------------------------------------------- failure outcomes

FAILURES: list[tuple[Exception, int, str]] = [
    (EmbeddingInputError(SECRET), 422, "invalid_request"),
    (InputTooLongError(0, 600, 512, "tokens"), 422, "invalid_request"),
    (ServerBusyError(SECRET), 503, "server_busy"),
    (DatabaseConnectionError(SECRET), 503, "retrieval_unavailable"),
    (RetrievalDatabaseError(SECRET), 503, "retrieval_unavailable"),
    (ProviderUnavailableError(SECRET), 503, "provider_unavailable"),
    (ProviderRateLimitError(SECRET), 503, "provider_unavailable"),
    (ProviderTimeoutError(SECRET), 504, "provider_timeout"),
    (ProviderResponseError(SECRET), 502, "provider_error"),
    (ProviderError(SECRET), 502, "provider_error"),
    (ProviderAuthenticationError(SECRET), 500, "server_misconfigured"),
    (ProviderConfigurationError(SECRET), 500, "server_misconfigured"),
    (DatabaseConfigError(SECRET), 500, "server_misconfigured"),
    (EmbeddingConfigError(SECRET), 500, "server_misconfigured"),
    (RetrievalError(SECRET), 500, "server_misconfigured"),
    (InvalidRetrievalRequestError(SECRET), 500, "internal_error"),
    (ProviderRequestError(SECRET), 500, "internal_error"),
    # Subclasses without their own entry, and unmapped errors.
    (CollectionNotFoundError(SECRET), 500, "server_misconfigured"),
    (LexicalIndexError(SECRET), 500, "server_misconfigured"),
    (IncompatibleEmbeddingSpaceError(SECRET), 500, "server_misconfigured"),
    (IncompleteCollectionError(SECRET), 500, "server_misconfigured"),
    (EmbeddingValidationError(SECRET), 500, "internal_error"),
    (ContextAssemblyError(SECRET), 500, "internal_error"),
    (PromptError(SECRET), 500, "internal_error"),
    (RagError(SECRET), 500, "internal_error"),
    (CitationError(SECRET), 500, "internal_error"),
    (RuntimeError(SECRET), 500, "internal_error"),
]


def test_every_table_entry_is_exercised() -> None:
    assert set(ERROR_MAP) <= {type(exc) for exc, _, _ in FAILURES}


@pytest.mark.parametrize(
    ("exc", "status", "code"), FAILURES, ids=lambda v: type(v).__name__
)
def test_exceptions_map_to_sanitized_responses(
    exc: Exception, status: int, code: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    # The client would re-raise anything that escaped the application.
    reply = Api(retrieval=exc).post()
    assert_error(reply, status, code)
    assert ("retry-after" in reply.headers) == (code == "server_busy")
    logs = log_text(caplog)
    for hidden in (SECRET, QUESTION):
        assert hidden not in reply.text and hidden not in logs
    (record,) = [r for r in caplog.records if r.getMessage() == "api request"]
    assert (record.http_status, record.error_code) == (status, code)
    assert record.error_type == type(exc).__name__
    assert record.error_location.startswith("backend.")


@pytest.mark.parametrize(
    ("reply", "status", "code"),
    [
        (vendor_status(401), 500, "server_misconfigured"),
        (vendor_status(402), 500, "server_misconfigured"),
        (vendor_status(403), 500, "server_misconfigured"),
        (vendor_status(429), 503, "provider_unavailable"),
        (vendor_status(529), 503, "provider_unavailable"),
        (vendor_status(400), 500, "internal_error"),
        (vendor_status(409), 502, "provider_error"),
        (raising(httpx2.ReadTimeout), 504, "provider_timeout"),
        (raising(httpx2.ConnectError), 503, "provider_unavailable"),
        (
            lambda r: httpx2.Response(
                200, content=VENDOR_SECRET, headers={"content-type": "application/json"}
            ),
            502,
            "provider_error",
        ),
    ],
)
def test_real_claude_failures_are_mapped_without_vendor_content(
    reply: Any, status: int, code: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    api = Api(provider=ClaudeProvider(client_for(Transport(reply))))
    answer = api.post()
    assert_error(answer, status, code)
    for hidden in (VENDOR_SECRET, FAKE_KEY, QUESTION, EVIDENCE):
        assert hidden not in answer.text and hidden not in log_text(caplog)


# ------------------------------------------------------- logging and request IDs


def test_success_log_is_structured_and_content_free(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    answer = "ANSWER-SENTINEL-83 [Source 1]"
    provider = MockProvider(text=answer, model="confidential-model-84")
    api = Api(provider=provider)
    with TestClient(api.app) as client:
        reply = client.post(
            f"{URL}?q={SECRET}",
            json={"question": QUESTION},
            headers={"X-Request-ID": SECRET},
        )
    assert reply.json()["model"] == "confidential-model-84"
    logs = log_text(caplog)
    for hidden in (QUESTION, answer, EVIDENCE, SECRET, "confidential-model-84"):
        assert hidden not in logs
    (record,) = [r for r in caplog.records if r.getMessage() == "api request"]
    assert record.request_id == reply.headers["x-request-id"] != SECRET
    assert (record.route, record.method, record.http_status) == (URL, "POST", 200)
    assert (record.rag_status, record.citation_status) == ("generated", "resolved")
    assert (record.citations, record.input_tokens, record.output_tokens) == (1, 10, 5)
    assert record.total_ms == reply.json()["timings"]["total_ms"]


def test_unmatched_paths_and_methods_are_sanitized(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    with TestClient(Api().app) as client:
        assert_error(client.get(f"/{SECRET}"), 404, "not_found")
        reply = client.request(SECRET, URL)
        assert_error(reply, 405, "method_not_allowed")
        assert reply.headers["allow"] == "POST"
    assert SECRET not in log_text(caplog)


def test_other_http_errors_are_sanitized(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    api = Api()

    def refuse() -> None:
        raise HTTPException(418, detail=SECRET)

    api.app.add_api_route("/refuse", refuse)
    with TestClient(api.app) as client:
        reply = client.get("/refuse")
    assert_error(reply, 418, "http_error")
    assert SECRET not in reply.text and SECRET not in log_text(caplog)


def test_failure_after_the_response_started_is_not_reraised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    async def broken(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError(SECRET)

    sent: list[Any] = []

    async def send(message: Any) -> None:
        sent.append(message)

    scope = {"type": "http", "method": "GET"}
    asyncio.run(RequestMiddleware(broken)(scope, None, send))  # type: ignore[arg-type]
    assert [m["type"] for m in sent] == ["http.response.start"]
    assert "RuntimeError" in log_text(caplog) and SECRET not in log_text(caplog)


# ------------------------------------------------- dependency override, OpenAPI


def test_dependency_override_replaces_the_service() -> None:
    api, other = Api(retrieval=AssertionError("real runtime used")), Api()
    api.app.dependency_overrides[get_runtime] = lambda: other.runtime
    assert api.post().status_code == 200
    assert api.retriever.requests == [] and other.provider.calls == 1


def test_openapi_documents_the_contract() -> None:
    document = create_app().openapi()
    operation = document["paths"][URL]["post"]
    assert set(operation["responses"]) == {"200", "422", "500", "502", "503", "504"}

    def schema(status: str) -> str:
        content = operation["responses"][status]["content"]["application/json"]
        return content["schema"]["$ref"].rpartition("/")[2]

    assert schema("200") == "AskResponse"
    for status in ("422", "500", "502", "503", "504"):
        assert schema(status) == "ErrorResponse"
    schemas = document["components"]["schemas"]
    assert "HTTPValidationError" not in schemas
    ask = schemas["AskRequest"]
    assert ask["required"] == ["question"] and ask["additionalProperties"] is False
    assert ask["properties"]["question"]["maxLength"] == MAX_QUESTION_CHARS
    assert set(schemas["AskResponse"]["required"]) == set(
        schemas["AskResponse"]["properties"]
    )
    # Every mapped status and code is advertised.
    advertised = {
        (int(status), code)
        for status, entry in operation["responses"].items()
        if status != "200"
        for code in entry["content"]["application/json"]["examples"]
    }
    assert {(s.status, s.code) for s in ERROR_MAP.values()} <= advertised
