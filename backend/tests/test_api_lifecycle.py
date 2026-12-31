"""AFT-024: startup, shutdown, settings, concurrency and logging setup. Offline.

Concurrency tests synchronize on events, never on sleeps. Timeouts only stop
a broken test from hanging.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import Any

import anthropic
import httpx2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from test_api_ask import QUESTION, SECRET, SETTINGS, URL, Api
from test_claude_provider import FAKE_KEY, Transport, client_for, ok
from test_claude_provider import status as vendor_status
from test_rag_service import (  # noqa: F401  (no_network is an autouse fixture)
    FP,
    FakeRetriever,
    chunk,
    no_network,
    response,
)

from backend.api import runtime as runtime_module
from backend.api.app import StartupError, create_app
from backend.api.observability import (
    JsonFormatter,
    configure_logging,
    protect_sdk_logs,
)
from backend.api.runtime import (
    ApiRuntime,
    RequestLimiter,
    SerializedEmbeddings,
    ServerBusyError,
    build_runtime,
    production_runtime,
)
from backend.api.settings import ApiConfigError, ApiSettings
from backend.database import DatabaseConnectionError
from backend.llm import (
    ClaudeProvider,
    MockProvider,
    ProviderConfigurationError,
    ProviderTimeoutError,
)
from backend.rag import RagService
from backend.retrieval import (
    CollectionNotFoundError,
    HybridRequest,
    LexicalIndexError,
    RetrievalRequest,
    SemanticRetriever,
)

WAIT = 10
HYBRID = replace(SETTINGS, retrieval_strategy="hybrid")
ENV = {"AFT_CHUNK_SET_ID": "47", "AFT_EMBEDDING_FINGERPRINT": FP}


# ----------------------------------------------------------------------- settings


def test_settings_defaults() -> None:
    assert ApiSettings.from_env(ENV) == ApiSettings(
        chunk_set_id=47,
        space_fingerprint=FP,
        top_k=10,
        max_context_chars=12_000,
        max_output_tokens=1_024,
        max_concurrent_requests=4,
        retrieval_strategy="semantic",
    )
    options = ApiSettings.from_env({**ENV, "AFT_TOP_K": " "}).rag_options()
    assert options.prompt_version == "1.2.0"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AFT_CHUNK_SET_ID", ""),
        ("AFT_CHUNK_SET_ID", "0"),
        ("AFT_CHUNK_SET_ID", SECRET),
        ("AFT_CHUNK_SET_ID", "9" * 19),
        ("AFT_EMBEDDING_FINGERPRINT", ""),
        ("AFT_EMBEDDING_FINGERPRINT", FP[:12]),
        ("AFT_TOP_K", "101"),
        ("AFT_RETRIEVAL_STRATEGY", "bm25"),
        ("AFT_RETRIEVAL_STRATEGY", "Hybrid"),
        ("AFT_TOP_K", "-1"),
        ("AFT_MAX_CONTEXT_CHARS", "1.5"),
        ("AFT_MAX_OUTPUT_TOKENS", "128001"),
        ("AFT_MAX_CONCURRENT_REQUESTS", "33"),
    ],
)
def test_invalid_settings_name_the_variable_only(name: str, value: str) -> None:
    with pytest.raises(ApiConfigError, match=name) as caught:
        ApiSettings.from_env({**ENV, name: value})
    if value not in ("", "0"):
        assert value not in str(caught.value)


def test_hybrid_retrieval_must_be_chosen() -> None:
    for blank in ({}, {"AFT_RETRIEVAL_STRATEGY": " "}):
        request = ApiSettings.from_env({**ENV, **blank}).retrieval_request("q")
        assert request == RetrievalRequest("q", 47, FP, top_k=10)
    env = {**ENV, "AFT_RETRIEVAL_STRATEGY": "hybrid"}
    assert ApiSettings.from_env(env).retrieval_request("q") == HybridRequest(
        "q", 47, FP, top_k=10, candidate_k=20, rank_constant=60
    )


def test_hybrid_top_k_is_limited_to_the_candidates() -> None:
    env = {**ENV, "AFT_RETRIEVAL_STRATEGY": "hybrid"}
    assert ApiSettings.from_env({**env, "AFT_TOP_K": "20"}).top_k == 20
    with pytest.raises(ApiConfigError, match="AFT_TOP_K must be at most 20"):
        ApiSettings.from_env({**env, "AFT_TOP_K": "21"})
    assert ApiSettings.from_env({**ENV, "AFT_TOP_K": "21"}).top_k == 21


# ----------------------------------------------------------------- app lifecycle


def test_import_and_construction_load_nothing() -> None:
    code = (
        "import sys; from backend.api.app import create_app; create_app();"
        "print([m for m in ('torch','sentence_transformers','huggingface_hub')"
        " if m in sys.modules])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": "src"},  # no settings, credentials or PG* variables
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert done.stdout.strip() == "[]"


def test_runtime_is_created_once_reused_and_closed() -> None:
    events: list[str] = []
    api = Api()

    @contextmanager
    def factory() -> Iterator[ApiRuntime]:
        events.append("open")
        yield api.runtime
        events.append("close")

    app = create_app(runtime_factory=factory)
    assert events == []
    with TestClient(app) as client:
        assert events == ["open"]
        for _ in range(3):
            assert client.post(URL, json={"question": QUESTION}).status_code == 200
        assert client.get("/api/v1/health").status_code == 200
        assert events == ["open"]
    assert events == ["open", "close"]
    assert api.provider.calls == 3
    assert not hasattr(app.state, "runtime")


def test_health_touches_no_dependency() -> None:
    api = Api(retrieval=AssertionError("retrieval used"))
    with TestClient(api.app) as client:
        reply = client.get("/api/v1/health")
    assert (reply.status_code, reply.json()) == (200, {"status": "ok"})
    assert api.retriever.requests == [] and api.provider.calls == 0


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ApiConfigError("AFT_X is not set"), "startup failed: AFT_X is not set"),
        (ValueError(SECRET), "startup failed: unexpected ValueError"),
    ],
)
def test_startup_failure_is_sanitized(error: Exception, expected: str) -> None:
    @contextmanager
    def factory() -> Iterator[ApiRuntime]:
        raise error
        yield

    with (
        pytest.raises(StartupError) as caught,
        TestClient(create_app(runtime_factory=factory)),
    ):
        pass
    assert str(caught.value) == expected
    assert caught.value.__suppress_context__


# ------------------------------------------------------------ production runtime


class FakeEmbeddings:
    fingerprint = FP

    def embed_query(self, text: str) -> np.ndarray:
        return np.zeros(3, dtype=np.float32)


def test_build_runtime_checks_the_collection_without_the_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retriever = FakeRetriever(response(chunk(1)))
    monkeypatch.setattr(runtime_module, "SemanticRetriever", lambda service: retriever)
    provider = MockProvider()
    runtime = build_runtime(SETTINGS, provider, load_embeddings=FakeEmbeddings)  # type: ignore[arg-type]
    (request,) = retriever.requests
    assert (request.chunk_set_id, request.space_fingerprint) == (47, FP)
    assert request.top_k == 1
    assert provider.call_count == 0
    assert isinstance(runtime.service, RagService)


def test_semantic_mode_never_builds_a_bm25_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retriever = FakeRetriever(response(chunk(1)))
    monkeypatch.setattr(runtime_module, "SemanticRetriever", lambda service: retriever)
    for name in ("HybridRetriever", "Bm25Retriever"):
        monkeypatch.setattr(runtime_module, name, None)  # any use would fail
    build_runtime(SETTINGS, MockProvider(), load_embeddings=FakeEmbeddings)  # type: ignore[arg-type]
    assert [type(r) for r in retriever.requests] == [RetrievalRequest]


def test_hybrid_mode_builds_one_index_and_checks_the_collection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    semantic, index = object(), object()
    built: list[Any] = []
    hybrid = FakeRetriever(None)

    def build(chunk_set_id: int) -> object:
        built.append(chunk_set_id)
        return index

    def make_hybrid(first: object, second: object) -> FakeRetriever:
        assert (first, second) == (semantic, index)
        return hybrid

    monkeypatch.setattr(runtime_module, "SemanticRetriever", lambda service: semantic)
    monkeypatch.setattr(runtime_module.Bm25Retriever, "build", build)
    monkeypatch.setattr(runtime_module, "HybridRetriever", make_hybrid)
    provider = MockProvider()
    build_runtime(HYBRID, provider, load_embeddings=FakeEmbeddings)  # type: ignore[arg-type]
    assert built == [47]
    (request,) = hybrid.requests
    assert isinstance(request, HybridRequest) and request.top_k == 1
    assert provider.call_count == 0


def test_a_failed_index_stops_startup_without_a_semantic_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def build(chunk_set_id: int) -> object:
        raise LexicalIndexError("incomplete term frequencies")

    semantic = FakeRetriever(response(chunk(1)))
    monkeypatch.setattr(runtime_module, "SemanticRetriever", lambda service: semantic)
    monkeypatch.setattr(runtime_module.Bm25Retriever, "build", build)

    @contextmanager
    def factory() -> Iterator[ApiRuntime]:
        yield build_runtime(HYBRID, MockProvider(), load_embeddings=FakeEmbeddings)  # type: ignore[arg-type]

    with (
        pytest.raises(StartupError, match="incomplete term frequencies"),
        TestClient(create_app(runtime_factory=factory)),
    ):
        pass
    assert semantic.requests == []


@pytest.fixture
def production(monkeypatch: pytest.MonkeyPatch) -> list[ClaudeProvider]:
    """The production factory with a fake key and no real logging changes.
    Returns the providers it creates."""
    for name, value in {**ENV, "ANTHROPIC_API_KEY": FAKE_KEY}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(runtime_module, "configure_logging", lambda: None)
    created: list[ClaudeProvider] = []
    original = ClaudeProvider.from_env

    def recording() -> ClaudeProvider:
        created.append(original())
        return created[-1]

    monkeypatch.setattr(ClaudeProvider, "from_env", recording)
    return created


def test_production_runtime_uses_claude_and_closes_it(
    production: list[ClaudeProvider], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    def fake_build(settings: ApiSettings, provider: Any) -> ApiRuntime:
        seen.append(provider)
        return ApiRuntime(Api().runtime.service, settings)

    monkeypatch.setattr(runtime_module, "build_runtime", fake_build)
    with TestClient(create_app()) as client:
        (provider,) = production
        assert seen == [provider]
        assert client.get("/api/v1/health").status_code == 200
        assert not provider._client.is_closed()
    assert provider._client.is_closed()


@pytest.mark.parametrize(
    "error", [CollectionNotFoundError("missing"), DatabaseConnectionError("down")]
)
def test_failed_startup_closes_claude(
    error: Exception,
    production: list[ClaudeProvider],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_build(settings: ApiSettings, provider: Any) -> ApiRuntime:
        raise error

    monkeypatch.setattr(runtime_module, "build_runtime", failing_build)
    with pytest.raises(StartupError, match=str(error)), TestClient(create_app()):
        pass
    assert production[0]._client.is_closed()


def test_missing_key_fails_before_the_model_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(runtime_module, "configure_logging", lambda: None)
    monkeypatch.setattr(
        runtime_module, "build_runtime", lambda *a: pytest.fail("model load started")
    )
    with (
        pytest.raises(StartupError, match="ANTHROPIC_API_KEY is not set"),
        TestClient(create_app()),
    ):
        pass


def test_claude_close_respects_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    injected = client_for(Transport(ok()))
    ClaudeProvider(injected).close()
    assert not injected.is_closed()

    owned = ClaudeProvider.from_env(environ={"ANTHROPIC_API_KEY": FAKE_KEY})
    owned.close()
    owned.close()
    assert owned._client.is_closed()

    # A client that never reaches a provider is closed too.
    built: list[anthropic.Anthropic] = []

    class Recording(anthropic.Anthropic):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            built.append(self)

    monkeypatch.setattr(anthropic, "Anthropic", Recording)
    with pytest.raises(ProviderConfigurationError, match="unsupported Claude model"):
        ClaudeProvider.from_env(model="other", environ={"ANTHROPIC_API_KEY": FAKE_KEY})
    assert [client.is_closed() for client in built] == [True]


# -------------------------------------------------------------------- concurrency


class BlockingProvider:
    """Holds each generation until released, then answers or raises."""

    def __init__(self, error: Exception | None = None) -> None:
        self.entered = threading.Semaphore(0)
        self.release = threading.Event()
        self.inner = MockProvider(text="Five [Source 1].")
        self.error = error

    def generate(self, request: Any) -> Any:
        self.entered.release()
        assert self.release.wait(WAIT)
        if self.error is not None:
            raise self.error
        return self.inner.generate(request)


@pytest.mark.parametrize(
    ("error", "status"),
    [(None, 200), (ProviderTimeoutError("t"), 504), (RuntimeError("t"), 500)],
)
def test_full_server_rejects_then_recovers(error: Any, status: int) -> None:
    limit = 2
    settings = ApiSettings(47, FP, max_concurrent_requests=limit)
    provider = BlockingProvider(error)
    runtime = ApiRuntime(
        RagService(FakeRetriever(response(chunk(1))), provider), settings
    )
    app = create_app(runtime_factory=lambda: nullcontext(runtime))
    with TestClient(app) as client, ThreadPoolExecutor(limit) as pool:

        def ask() -> Any:
            return client.post(URL, json={"question": QUESTION})

        for _ in range(2):  # the second round proves every permit came back
            running = [pool.submit(ask) for _ in range(limit)]
            try:
                for _ in range(limit):
                    assert provider.entered.acquire(timeout=WAIT)
                rejected = ask()
                assert rejected.status_code == 503
                assert rejected.json()["error"]["code"] == "server_busy"
                assert client.get("/api/v1/health").status_code == 200
            finally:
                provider.release.set()
            assert [f.result(WAIT).status_code for f in running] == [status] * limit
            provider.release.clear()


def test_permit_is_released_when_the_body_raises() -> None:
    limiter = RequestLimiter(1)
    for _ in range(3):
        with pytest.raises(KeyError), limiter.permit():
            with pytest.raises(ServerBusyError), limiter.permit():
                pass
            raise KeyError


def test_embedding_lock_covers_encoding_only_and_survives_errors() -> None:
    held: list[bool] = []

    class Service(FakeEmbeddings):
        def embed_query(self, text: str) -> np.ndarray:
            held.append(embeddings._lock.locked())
            if text == "fail":
                raise ValueError
            return super().embed_query(text)

    embeddings = SerializedEmbeddings(Service())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        embeddings.embed_query("fail")
    assert not embeddings._lock.locked()

    def connect() -> Any:
        held.append(embeddings._lock.locked())
        raise DatabaseConnectionError("down")

    retriever = SemanticRetriever(embeddings, connect=connect)  # type: ignore[arg-type]
    with pytest.raises(DatabaseConnectionError):
        retriever.search(SETTINGS.retrieval_request("q"))
    assert held == [True, True, False]


def test_encodings_never_overlap() -> None:
    first_inside, let_go = threading.Event(), threading.Event()
    active: list[int] = []
    overlaps: list[int] = []

    class Service(FakeEmbeddings):
        def embed_query(self, text: str) -> np.ndarray:
            active.append(1)
            overlaps.append(len(active))
            if text == "first":
                first_inside.set()
                assert let_go.wait(WAIT)
            active.pop()
            return super().embed_query(text)

    embeddings = SerializedEmbeddings(Service())  # type: ignore[arg-type]
    with ThreadPoolExecutor(8) as pool:
        first = pool.submit(embeddings.embed_query, "first")
        assert first_inside.wait(WAIT)
        others = [pool.submit(embeddings.embed_query, "other") for _ in range(20)]
        let_go.set()
        for future in (first, *others):
            future.result(WAIT)
    assert overlaps == [1] * 21


# ------------------------------------------------------------------ logging setup


@pytest.fixture
def restored_loggers() -> Iterator[None]:
    names = ("backend", "anthropic", "anthropic._base_client", "httpx2", "httpcore2")
    saved = [(n, logging.getLogger(n).level) for n in names]
    handlers = list(logging.getLogger("backend").handlers)
    yield
    for name, level in saved:
        logging.getLogger(name).setLevel(level)
    logging.getLogger("backend").handlers[:] = handlers


def test_sdk_debug_logging_is_turned_down(restored_loggers: None) -> None:
    logging.getLogger("anthropic").setLevel(logging.DEBUG)
    logging.getLogger("anthropic._base_client").setLevel(logging.DEBUG)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    protect_sdk_logs()
    for name in ("anthropic", "anthropic._base_client", "httpcore2"):
        assert not logging.getLogger(name).isEnabledFor(logging.DEBUG)
    assert logging.getLogger("httpx2").level == logging.WARNING  # never lowered


def test_configure_logging_is_idempotent(restored_loggers: None) -> None:
    configure_logging()
    configure_logging()
    app_logger = logging.getLogger("backend")
    ours = [h for h in app_logger.handlers if isinstance(h.formatter, JsonFormatter)]
    assert len(ours) == 1 and app_logger.isEnabledFor(logging.INFO)


def test_json_formatter_renders_an_ordinary_record() -> None:
    record = logging.LogRecord("backend.x", 20, "p", 1, "api %s", ("request",), None)
    record.http_status = 200
    entry = json.loads(JsonFormatter().format(record))
    del entry["time"]
    assert entry == {
        "level": "INFO",
        "logger": "backend.x",
        "message": "api request",
        "http_status": 200,
    }


def test_json_formatter_drops_unlisted_fields_and_exception_text() -> None:
    try:
        raise RuntimeError(SECRET)
    except RuntimeError:
        info = sys.exc_info()
    record = logging.LogRecord("backend.x", 20, "p", 1, "api request", (), info)
    record.http_status = 500
    record.total_ms = 1.23456
    record.question = SECRET
    line = JsonFormatter().format(record)
    entry = json.loads(line)
    assert SECRET not in line
    assert (entry["http_status"], entry["total_ms"]) == (500, 1.235)
    assert entry["exception_type"] == "RuntimeError"


class RecordingTracerProvider(trace.TracerProvider):
    """Stands in for a globally configured OpenTelemetry SDK."""

    def __init__(self) -> None:
        self.recorded: list[Any] = []

    def get_tracer(self, name: str, *args: Any, **kwargs: Any) -> trace.Tracer:
        recorded = self.recorded

        class Span(trace.NonRecordingSpan):
            def is_recording(self) -> bool:
                return True

            def set_attribute(self, key: str, value: Any) -> None:
                recorded.append((key, value))

        class Tracer(trace.NoOpTracer):
            def start_span(self, span: str, *a: Any, **k: Any) -> trace.Span:
                recorded.append((name, span))
                return Span(trace.INVALID_SPAN_CONTEXT)

        return Tracer()


@pytest.mark.parametrize("code", [200, 400])
def test_no_library_telemetry_even_if_the_environment_enables_it(
    code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FastAPI spans can hold exception text; Anthropic SDK spans, whole prompts."""
    tracers = RecordingTracerProvider()
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: tracers)
    monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")
    monkeypatch.setenv("ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE", "content")
    transport = Transport(ok() if code == 200 else vendor_status(code))

    class Offline(anthropic.Anthropic):
        def __init__(self, **kwargs: Any) -> None:
            http_client = httpx2.Client(transport=httpx2.MockTransport(transport))
            super().__init__(http_client=http_client, **kwargs)

    monkeypatch.setattr(anthropic, "Anthropic", Offline)
    provider = ClaudeProvider.from_env(environ={"ANTHROPIC_API_KEY": FAKE_KEY})
    assert Api(provider=provider).post().status_code == (200 if code == 200 else 500)
    assert len(transport.requests) == 1
    assert tracers.recorded == []


def test_production_runtime_is_the_default_factory() -> None:
    assert create_app.__kwdefaults__ == {"runtime_factory": production_runtime}
